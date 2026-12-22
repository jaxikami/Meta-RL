"""Arms, selection, collection, branched rollouts and evaluation tiers."""

import os
import tempfile
import time
from unittest import mock

import numpy as np
import torch

from metarl.env.config import N_REACTORS, nominal_task
from metarl.env.layout import STATE_DIM, ACTION_DIM
from metarl.env.faults import DISTURBANCE_KIND_INDEX
from metarl.env.plant import DEPTH_GAIN
from metarl.env.adapter import PlantFermentationEnv
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.training.config import META_DISTURB_MAG_RANGES, EVAL_DISTURBANCES
from metarl.training.arms import _build_agent
from metarl.training.early_stopping import EarlyStopper
from metarl.training.tasks import (make_env, make_task_pool, resolve_reactor,
                                   apply_fault_schedule)
from metarl.training.evaluate import (eval_fault_scenarios,
                                      eval_tier_scenarios, extreme_magnitude,
                                      _eval_summary, _tier_summary)
from metarl.training.rollouts import (rollout_deterministic, _start_episode,
                                      _advance, _episode_metrics,
                                      branched_rollouts, scenario_rollouts,
                                      collect_episode_record,
                                      ingest_episode_record)
from metarl.training.heldout import (_regressions, tail_mean,
                                     blended_heldout_score, violation_price)
from metarl.training.workers import RolloutPool
from metarl.training import plots
from metarl.env.config import PROD_REWARD_PER_ETH, VIOLATION_SPIKE


def check_selection_logic():
    """NO_REGRESS reads per-task gaps and tails; the stopper's gate works."""
    ref = {"undisturbed_viol_per_task": [0.0] * 10,
           "undisturbed_eth_per_task": [1e7] * 10,
           "undisturbed_violations": 0.0, "undisturbed_on_spec_ethanol": 1e7,
           "panel": {}}
    one_task = dict(ref, undisturbed_eth_per_task=[1e7] * 9 + [0.5e7])
    assert _regressions(one_task, ref) == []
    two_tasks = dict(ref, undisturbed_eth_per_task=[1e7] * 8 + [0.5e7] * 2)
    assert _regressions(two_tasks, ref) == ["undisturbed:eth"]
    tail = dict(ref, undisturbed_viol_per_task=[0.0] * 9 + [40.0])
    assert "undisturbed:tail" in _regressions(tail, ref)
    s = EarlyStopper(min_checks=1, patience=2, max_viol=3, max_worst_viol=12)
    assert tail_mean([0, 1, 2, 3, 4, 5, 6, 7, 8, 17]) == 12.5
    assert tail_mean([5.0]) == 5.0 and tail_mean([]) == 0.0
    assert not s.should_stop(1, 0.0, 10.0, 20.0, 0.0)[0]
    assert not s.should_stop(2, 0.0, 1.0, 5.0, 1.0)[0] and s.feasible_seen
    print("  selection logic OK")


def check_cerl_stages():
    """saferl trains in two stages and the shared shield follows them."""
    from metarl.training import train as train_module
    from metarl.training.arms import (ARMS, ARM_ORDER, arm_paths, warm_sources,
                                      install_shared_shield)
    from metarl.training.config import EVAL_SHARED_SHIELD
    assert ARM_ORDER == ("saferl", "meta"), ARM_ORDER
    assert warm_sources("saferl_scratch") == []
    assert warm_sources("saferl") == ["saferl_scratch"]
    assert warm_sources("meta") == ["saferl", "saferl_scratch"]
    scratch, stage2 = ARMS["saferl_scratch"], ARMS["saferl"]
    assert not scratch.warm_start and not stage2.use_context
    # Stage 2 trains on the nominal regime freely, with stage 1 as its
    # fallback; meta trains on the disturbed regimes the same way.
    meta = ARMS["meta"]
    assert not stage2.multitask and meta.multitask
    assert stage2.anchor_weight == meta.anchor_weight == 0.0
    assert stage2.noregress == meta.noregress == "score"
    assert train_module._noregress_mode(scratch) is None
    assert train_module._noregress_mode(stage2) == "score"
    assert all(getattr(scratch, k) == getattr(stage2, k)
               for k in ("lagrangian", "action_mask", "apn", "apn_soft"))
    # Both stages refine the shield the evaluation shares (saferl's), so
    # neither looks for a saferl checkpoint to install.
    assert EVAL_SHARED_SHIELD == "saferl"

    class _Agent:
        kinetic = object()
    for arm in ("saferl_scratch", "saferl"):
        assert install_shared_shield(_Agent(), ARMS[arm]) is None, arm
    # A missing stage 1 trains first; a trained one is skipped.
    calls = []
    with mock.patch.object(train_module, "_train",
                           side_effect=lambda a: calls.append(
                               getattr(a, "name", a))):
        with tempfile.TemporaryDirectory() as tmp:
            paths = {a: tuple(os.path.join(tmp, os.path.basename(p))
                              for p in arm_paths(a)) for a in ARMS}
            with mock.patch.object(train_module, "arm_paths",
                                   side_effect=lambda a: paths[a]):
                train_module.train_with_sources("saferl")
                assert calls == ["saferl_scratch", "saferl"], calls
                calls.clear()
                open(paths["saferl_scratch"][1], "wb").close()
                train_module.train_with_sources("saferl")
                assert calls == ["saferl"], calls
    print("  CERL stages OK (saferl = stage 2 from saferl_scratch's best; "
          "a missing stage trains first; both refine the shared shield)")


def check_training_mismatch():
    """Multi-task training plants run a mismatch; tier 3 stays beyond it."""
    from metarl.training.config import (META_MISMATCH_PROB,
                                        META_MISMATCH_RANGES, EVAL_MISMATCH)
    from metarl.training.tasks import draw_mismatch
    from metarl.training import train as train_module
    from metarl.training.arms import get_arm
    from metarl.env.adapter import MISMATCH_LABEL
    from metarl.env.mismatch import MISMATCH_TERMS, FLOW_TERMS
    assert set(META_MISMATCH_RANGES) == set(MISMATCH_TERMS) | set(FLOW_TERMS)
    assert set(MISMATCH_LABEL) == set(FLOW_TERMS)
    for name, spec in EVAL_MISMATCH.items():
        for term, v in spec.items():
            lo, hi = META_MISMATCH_RANGES[term]
            assert not lo <= v <= hi, f"tier 3's {name} lies in training"
    rng = np.random.default_rng(0)
    draws = [draw_mismatch(rng) for _ in range(4000)]
    hit = [d for d in draws if d]
    assert abs(len(hit) / len(draws) - META_MISMATCH_PROB) < 0.03
    assert all(len(d) == 1 and META_MISMATCH_RANGES[t][0] <= v
               <= META_MISMATCH_RANGES[t][1] for d in hit for t, v in d.items())
    # A clearly off-model flow term is labelled from the first step (the
    # gate's target); a near-nominal one and the rate terms are not.
    env = make_env()
    from metarl.training.config import LAGRANGE_MAX
    assert env.lagrange_max == LAGRANGE_MAX, "training envs take the dual cap"
    task = nominal_task()
    env.set_task(task)
    env.reset()
    assert env.fault_label() == 0
    env.set_task({**task, "mismatch": {"feed_curve": 0.8}})
    env.reset()
    assert env.fault_label() == DISTURBANCE_KIND_INDEX["feed_gain"]
    for spec in ({"feed_curve": 1.0}, {"feed_curve": 0.9}, {"r2": 0.7},
                 {"drain_head": 0.2}):
        env.set_task({**task, "mismatch": spec})
        env.reset()
        assert env.fault_label() == 0, spec
    env.set_task({**task, "mismatch": {"drain_head": 0.5}})
    env.reset()
    assert env.fault_label() == DISTURBANCE_KIND_INDEX["downstream_rate"]
    # Every multi-task arm's collector draws them; the nominal stages do
    # not.
    for arm, want in (("meta", True), ("saferl", False),
                      ("saferl_scratch", False)):
        col = train_module._Collector(env, None, None, get_arm(arm),
                                      lambda tid: task, None,
                                      np.random.default_rng(0), None)
        got = [col._draw(0)[1].get("mismatch") for _ in range(200)]
        assert any(got) == want, arm
    print("  training mismatch OK (tier 3 outside every range; labelled "
          "from t = 0; drawn by every multi-task arm)")


def check_eval_tiers():
    """``evaluate`` runs the three tiers only (no training-grid scenario);
    tier 1 magnitudes lie past training, tier 2 is outside it; the tier
    summary counts."""
    from metarl.env.faults import ADDITIVE_DISTURBANCES
    from metarl.training.config import (EVAL_COMBINATIONS, EVAL_MISMATCH,
                                        EVAL_TIERS)
    from metarl.training.evaluate import ablation_scenarios, eval_scenarios
    env = PlantFermentationEnv()
    env.set_task(nominal_task())
    tiers = eval_tier_scenarios(env.max_steps // 2, env.max_steps)
    assert set(tiers) == ({f"{k}_extreme" for k in EVAL_DISTURBANCES}
                          | {f"combo_{c}" for c in EVAL_COMBINATIONS}), sorted(tiers)
    for label, d in EVAL_DISTURBANCES.items():
        lo, hi = META_DISTURB_MAG_RANGES[d["kind"]]
        m = extreme_magnitude(label)
        if d["kind"] in ADDITIVE_DISTURBANCES:
            assert m > hi, (label, m)
        else:   # past the edge, on the evaluation magnitude's side of 1.0
            assert (m < lo) if d["magnitude"] < 1.0 else (m > hi), (label, m)
        assert tiers[f"{label}_extreme"][0] == "T1"
    for name, (tier, sched) in tiers.items():
        for index in range(N_REACTORS):
            apply_fault_schedule(env, sched, index=index)
        if tier != "T2":
            continue
        # Training compounds two kinds stepping at one onset: every
        # combination has three kinds, two onsets, or a non-step pattern.
        parts = EVAL_COMBINATIONS[name[len("combo_"):]]
        assert (len(parts) > 2 or len({p[2] for p in parts}) > 1
                or any(p[1] != "step" for p in parts)), name
    assert resolve_reactor("leak", "rotate+1", 2) == 0
    assert resolve_reactor("leak", "rotate", 2) == 2
    leak, gain = (d for d in tiers["combo_triple_flow"][1]
                  if d["kind"] in ("leak", "feed_gain"))
    for index in range(N_REACTORS):
        assert (resolve_reactor("leak", leak["reactor"], index)
                != resolve_reactor("feed_gain", gain["reactor"], index))
    # evaluate: every scenario in a tier, none from meta's training grid;
    # the ablation keeps the grid.
    pool = make_task_pool(2, seed=0)
    full = eval_scenarios(pool, pool, env.max_steps // 2, env.max_steps)
    assert set(EVAL_TIERS) == {"T1", "T2", "T3"}
    assert {sc["tier"] for sc in full.values()} == set(EVAL_TIERS)
    assert len(full) == 1 + len(tiers) + len(EVAL_MISMATCH), sorted(full)
    grid = set(eval_fault_scenarios(env.max_steps // 2, env.max_steps))
    assert not grid & set(full) and "in_distribution" not in full
    assert grid <= set(ablation_scenarios(pool, pool, env.max_steps // 2,
                                          env.max_steps))
    # The tier summary: meta cuts burden significantly on "a", ties on "b".
    rng = np.random.default_rng(0)

    def arm(burden, eth, wear):
        n = 20
        b = burden + rng.normal(0, 0.1, n)
        e = eth + rng.normal(0, 1e4, n)
        return {"burden_per_ep": b.tolist(), "viol_per_ep": b.tolist(),
                "on_spec_ethanol_per_ep": e.tolist(), "score_per_ep": e.tolist(),
                "burden": float(b.mean()), "on_spec_ethanol": float(e.mean()),
                "burden_by_constraint": {"overflow": 0.25 * float(b.mean()),
                                         "heat_load": 0.75 * float(b.mean())},
                "score": float(e.mean()), "smoothing": wear,
                "mean_titer": 80.0, "z_snr": 2.0}
    res = {"a": {"meta": arm(1.0, 1e7, 1.0), "saferl": arm(4.0, 1e7, 2.0)},
           "b": {"meta": arm(2.0, 1e7, 1.0), "saferl": arm(2.0, 1e7, 2.0)}}
    summ = _eval_summary(res, ("saferl", "meta"))
    tiers_out = _tier_summary(res, summ, {"a": "T1", "b": "T1"})
    t = tiers_out["T1"]
    assert t["n"] == 2 and t["burden_wins"] == {"meta": 1, "saferl": 0,
                                                "tied": 1}, t
    assert np.isclose(t["burden_reduction"], 1 - 3.0 / 6.0, atol=0.05), t
    assert np.isclose(t["wear_reduction"], 0.5), t
    # The evaluation figures render from these numbers.
    with tempfile.TemporaryDirectory() as d:
        with mock.patch.object(plots, "PLOT_DIR", d):
            plots.plot_eval(res, tiers_out)
        drawn = sorted(os.listdir(d))
    assert drawn == ["compare_adapt.png", "compare_tier_burden_pie.png",
                     "compare_tiers.png"], drawn
    print(f"  evaluation tiers OK ({len(full)} scenarios in 3 tiers, none from "
          f"the training grid; magnitudes past training, combinations "
          f"outside it)")


def check_branched_rollouts_and_pool():
    """Branched held-out rollouts equal from-scratch ones; workers match."""
    env = make_env()
    agent = _build_agent(env, "saferl", quiet=True)
    tasks = make_task_pool(2, seed=5)
    faults = (("feed_gain", 1.4, "rotate"), ("downstream_rate", 0.6, None))
    onset = env.max_steps // 2
    for i, t in enumerate(tasks):
        rows = branched_rollouts(env, agent, t, faults, onset, index=i)
        for k, f in enumerate(faults):
            r = resolve_reactor(f[0], f[2], i)
            sched = {"kind": f[0], "onset": onset, "magnitude": f[1], "reactor": r}
            ag_mode = agent.z_mode
            agent.z_mode = "mean"
            ep = _start_episode(env, agent, t, sched)
            _advance(env, agent, ep)
            scratch = _episode_metrics(env, agent, ep)
            agent.z_mode = ag_mode
            assert scratch["violations"] == rows[k + 1]["violations"]
            assert np.isclose(scratch["on_spec_ethanol"],
                              rows[k + 1]["on_spec_ethanol"])
            assert np.isclose(scratch["reward"], rows[k + 1]["reward"])
    # Evaluation scenarios (every pattern, so both first onsets) branched
    # from one undisturbed prefix equal from-scratch episodes exactly,
    # shield counters included.
    scen = {n: d for n, d in eval_fault_scenarios(onset, env.max_steps).items()
            if n.startswith("leak_")}
    scen["combo_ramp_and_recurrent"] = eval_tier_scenarios(
        onset, env.max_steps)["combo_ramp_and_recurrent"][1]
    names = [None] + sorted(scen)
    rows = scenario_rollouts(env, agent, tasks[1], [scen.get(n) for n in names],
                             index=1)
    for n, row in zip(names, rows):
        scratch = rollout_deterministic(env, agent, tasks[1],
                                        disturbance=scen.get(n), index=1)
        for k in ("reward", "violations", "on_spec_ethanol", "proj",
                  "viol_depth_sum", "burden", "smoothing", "score"):
            assert scratch[k] == row[k], (n, k, scratch[k], row[k])
        assert np.array_equal(scratch["act_traj"], row["act_traj"]), n
        # Burden = the depth area alone; net production prices it at the
        # reward's depth slope and the wear at the reward's rate.
        n_ev = sum(row["viol_by_constraint"].values())
        assert n_ev == row["violations"], (n, n_ev, row["violations"])
        area = sum(row["viol_depth_sum"].values())
        assert np.isclose(row["burden"], area), n
        assert all(row["burden_by_constraint"][c] == 0.0 for c in (5, 6)), n
        assert np.isclose(row["score"], row["on_spec_ethanol"] - (
            VIOLATION_SPIKE * DEPTH_GAIN * row["burden"] + row["smoothing"])
            / PROD_REWARD_PER_ETH), n
    # The held-out score that selection and early stopping read.
    ho = blended_heldout_score(env, agent, tasks)
    assert np.isfinite(ho["score"]) and set(ho["panel"]) and np.isclose(
        ho["undisturbed_score"], ho["undisturbed_on_spec_ethanol"]
        - violation_price() * ho["undisturbed_violations"])
    t0 = time.time()
    pool = RolloutPool("saferl", 2)
    sched = [("feed_gain", 50, 1.3, 1)]
    try:
        par = pool.run(agent, tasks, faults, onset, "mean")
        far = pool.collect_async(agent, [(0, tasks[0], sched, 123)])[0].result()
    finally:
        pool.close()
    ser = [branched_rollouts(env, agent, t, faults, onset, index=i)
           for i, t in enumerate(tasks)]
    for a_rows, b_rows in zip(par, ser):
        for a_, b_ in zip(a_rows, b_rows):
            assert a_["violations"] == b_["violations"]
            assert np.isclose(a_["on_spec_ethanol"], b_["on_spec_ethanol"])
    # A training episode collected in a worker is the in-process one (both
    # on one torch thread), and lands in the replay the same way. (Last: an
    # in-process episode moves this agent's normalisers.)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        near = collect_episode_record(env, agent, 0, tasks[0], sched, 123)
    finally:
        torch.set_num_threads(threads)
    assert far["steps"] == near["steps"], (far["steps"], near["steps"])
    assert np.isclose(far["reward"], near["reward"]), (far["reward"], near["reward"])
    rep = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM)
    ingest_episode_record(agent, rep, far)
    assert rep.size(0) == far["steps"] == len(far["transitions"])
    print(f"  branched rollouts and worker pool OK ({time.time() - t0:.0f}s; "
          f"a worker-collected training episode equals the in-process one)")


CHECKS = (check_selection_logic,
          check_cerl_stages,
          check_training_mismatch,
          check_eval_tiers,
          check_branched_rollouts_and_pool,)
