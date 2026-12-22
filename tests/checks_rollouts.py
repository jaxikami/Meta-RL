"""Branched rollouts against from-scratch ones, and the worker pool."""

import time

import numpy as np
import torch

from metarl.env.config import PROD_REWARD_PER_ETH, VIOLATION_SPIKE
from metarl.env.layout import STATE_DIM, ACTION_DIM
from metarl.env.step_events import DEPTH_GAIN
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.training.arms import _build_agent
from metarl.training.tasks import make_env, make_task_pool, resolve_reactor
from metarl.evaluation.scenarios import (eval_fault_scenarios,
                                         eval_tier_scenarios)
from metarl.training.rollouts import (rollout_deterministic, _start_episode,
                                      _advance, _episode_metrics,
                                      branched_rollouts, scenario_rollouts,
                                      collect_episode_record,
                                      ingest_episode_record)
from metarl.training.heldout import blended_heldout_score, violation_price
from metarl.training.workers import RolloutPool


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
        par = pool.run(agent, tasks, faults, onset)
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


CHECKS = (check_branched_rollouts_and_pool,)
