"""Evaluation: both arms on every scenario, on both metric axes."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os
import time

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.env.faults import ADDITIVE_DISTURBANCES
from metarl.env.layout import ACTION_DIM_PER_REACTOR
from metarl.training.config import (SEED, EVAL_EPISODES, EVAL_Z_MODE,
                                    EVAL_WORKERS,
                                    EVAL_DISTURBANCES, FAULT_PATTERNS,
                                    EVAL_SPIKE_H, EVAL_GRADUAL_H,
                                    EVAL_RECURRENT_WINDOWS, META_DRIFT_TREADS,
                                    CONSTRAINT_NAMES, DEPTH_CONSTRAINTS,
                                    Z_INFORM_MIN_SNR, Z_INFORM_MIN_PRIOR_SENS,
                                    EVAL_SHARED_SHIELD, LOG_DIR, PLOT_DIR,
                                    DISTURB_PROBES, META_DISTURB_MAG_RANGES,
                                    EVAL_EXTRAPOLATION,
                                    EVAL_COMBINATIONS, EVAL_TIERS,
                                    EVAL_MISMATCH)
from metarl.training.arms import (ARMS, ARM_ORDER, CONTRASTS, arm_paths,
                                  _build_agent,
                                  _load_preferring_best)
from metarl.training.tasks import (seed_everything, make_arm_env, make_task_pool,
                                   as_fault_schedule, pattern_schedule)
from metarl.training.rollouts import scenario_rollouts
from metarl.training.workers import RolloutPool, gather
from metarl.training.metrics import (latent_separability, gate_opening,
                                     gate_opening_in_stage, _finite_mean,
                                     _paired_delta, _verdict_sign, _fmt_delta,
                                     _fmt_delta_sci, _t95, holm,
                                     sign_flip_p)
from metarl.training.logs import _json_default
from metarl.training.plots import (plot_eval, plot_training_curves,
                                   scenario_probe)

# The evaluation's task pools (``eval_task_pools``).
EVAL_ID_SEED = 12345
EVAL_OOD_SEED = 99999


def _recovery_metrics(reward_traj, viol_traj, onset_outer, win=10):
    """Summarise behaviour either side of a disturbance onset."""
    n = len(reward_traj)
    if n < 2:
        return {}
    o = int(min(max(onset_outer, 1), n - 1))
    pre = reward_traj[max(0, o - win):o]
    post = reward_traj[o:]
    pre_r = float(np.nanmean(pre)) if len(pre) else float("nan")
    k = max(1, min(5, len(post)))
    post_sm = np.convolve(np.nan_to_num(post), np.ones(k) / k, mode="same")
    tol = 0.05 * abs(pre_r) + 1e-6
    recovery = None
    for i, v in enumerate(post_sm):
        if v >= pre_r - tol:
            recovery = i
            break
    return {
        "pre_reward": pre_r,
        "post_mean_reward": float(np.nanmean(post)) if len(post) else float("nan"),
        "post_min_reward": float(np.nanmin(post)) if len(post) else float("nan"),
        "recovery_steps": recovery,
        "pre_viol_rate": (float(np.nanmean(viol_traj[max(0, o - win):o]))
                          if o > 0 else float("nan")),
        "post_viol_rate": float(np.nanmean(viol_traj[o:])),
    }


def _z_label(agent):
    """What a report records as an agent's z mode."""
    return EVAL_Z_MODE if agent.use_context else "n/a (z=0)"


def _fault_targets(disturbance, n):
    """Per episode, the reactor its first fault hits (None: none or plant-wide)."""
    targets = []
    for i in range(n):
        sched = as_fault_schedule(disturbance, i)
        targets.append(sched[0]["reactor"] if sched else None)
    return targets


def _pad_mean(seqs, length):
    """Per-step mean over episodes of series up to ``length`` long (NaN-padded)."""
    m = np.full((len(seqs), length), np.nan)
    for i, s in enumerate(seqs):
        m[i, :len(s)] = s
    return np.nanmean(m, axis=0)


def _traces(rows, targets, trace_probe):
    """Each episode's probed actuator, disturbed quantity and storage."""
    key, _, a_idx = DISTURB_PROBES[trace_probe][:3]

    def actuator(r, t):
        act = r["act_traj"].reshape(-1, N_REACTORS, ACTION_DIM_PER_REACTOR)
        return act[:, :, a_idx].mean(axis=1) if t is None else act[:, t, a_idx]

    def quantity(r, t):
        q = r["probe_traj"][key]
        if q.ndim == 1:
            return q
        return q.mean(axis=1) if t is None else q[:, t]

    return {
        "probe": key,
        "reactor": [(-1 if t is None else int(t)) for t in targets],
        "act": [np.round(actuator(r, t), 4).tolist()
                for r, t in zip(rows, targets)],
        "quantity": [[float(f"{v:.5g}") for v in quantity(r, t)]
                     for r, t in zip(rows, targets)],
        "storage": [np.round(r["storage_traj"], 1).tolist() for r in rows],
    }


def _gate_openings(rows, targets, split):
    """Mean gate opening before and after the outer step ``split`` (None: no gate)."""
    out = {}
    for k, lo, hi in (("gate_pre", 0, split + 1), ("gate_post", split + 1, None)):
        v = _finite_mean([gate_opening(r["gate_traj"], lo, hi) for r in rows])
        out[k] = v if np.isfinite(v) else None
    for k, stage in (("gate_post_ferment", 2), ("gate_post_unload", 3)):
        v = _finite_mean([gate_opening_in_stage(r["gate_traj"], r["stage_traj"],
                                                stage, t, split + 1)
                          for r, t in zip(rows, targets)])
        out[k] = v if np.isfinite(v) else None
    return out


def _aggregate_rows(rows, disturbance, interval, z_label, trace_probe=None):
    """Both metric axes of one arm on one scenario, from its episode rows.

    Args:
        rows: One ``_episode_metrics`` dict per task, in task order.
        disturbance: The scenario's fault schedule (None: undisturbed).
        interval: The environment's control interval, in inner steps.
        z_label: What the report records as the z mode.
        trace_probe: ``DISTURB_PROBES`` key to trace, or None.
    """
    calls, _, _, moved = np.sum([r["proj"] for r in rows], axis=0)
    targets = _fault_targets(disturbance, len(rows))

    def col(k):
        return np.array([r[k] for r in rows], dtype=float)

    z_mus = np.stack([r["z_mu"] for r in rows])
    sep = latent_separability(z_mus, [r["z_sigma_sq"] for r in rows])
    acts = np.stack([r["act_mean"] for r in rows])            # (E, N, 3)
    L = max(len(r["reward_traj"]) for r in rows)
    mean_r = _pad_mean([r["reward_traj"] for r in rows], L)
    mean_v = _pad_mean([r["viol_traj"] for r in rows], L)
    by_c = {cid: [float(r["viol_by_constraint"].get(cid, 0)) for r in rows]
            for cid in CONSTRAINT_NAMES}
    burden_c = {cid: [float(r["burden_by_constraint"].get(cid, 0.0))
                      for r in rows]
                for cid in CONSTRAINT_NAMES}

    out = {
        "z_mode": z_label,
        "reward": float(np.mean(col("reward"))),
        "reward_std": float(np.std(col("reward"))),
        "violations": float(np.mean(col("violations"))),
        "violations_std": float(np.std(col("violations"))),
        "violations_median": float(np.median(col("violations"))),
        "violations_p90": float(np.percentile(col("violations"), 90)),
        "violations_worst": float(np.max(col("violations"))),
        "episodes_violated": int(np.sum(col("violations") > 0)),
        "episodes": len(rows),
        # Violation burden (metrics.violation_burden) and net production
        # (metrics.net_production): the two numbers a report leads with.
        "burden": float(np.mean(col("burden"))),
        "burden_std": float(np.std(col("burden"))),
        "burden_p90": float(np.percentile(col("burden"), 90)),
        "burden_by_constraint": {CONSTRAINT_NAMES[cid]: float(np.mean(v))
                                 for cid, v in burden_c.items()},
        "score": float(np.mean(col("score"))),
        "score_std": float(np.std(col("score"))),
        # The reward's flow-change penalty over an episode (reward units).
        "smoothing": float(np.mean(col("smoothing"))),
        "feasible_rate": float(np.mean(col("feasible"))),
        "viol_by_constraint": {CONSTRAINT_NAMES[cid]: float(np.mean(v))
                               for cid, v in by_c.items()},
        "viol_by_constraint_per_ep": {CONSTRAINT_NAMES[cid]: v
                                      for cid, v in by_c.items()},
        # Reactor-local violation events (ids 1-5) per reactor, mean per ep.
        "viol_by_reactor": np.mean(np.asarray(
            [r["viol_by_reactor"] for r in rows], dtype=float), axis=0).tolist(),
        "viol_depth_sum_per_ep": {
            CONSTRAINT_NAMES[cid]: [float(r["viol_depth_sum"].get(cid, 0.0))
                                    for r in rows]
            for cid in DEPTH_CONSTRAINTS},
        "viol_depth_max_per_ep": {
            CONSTRAINT_NAMES[cid]: [float(r["viol_depth_max"].get(cid, 0.0))
                                    for r in rows]
            for cid in DEPTH_CONSTRAINTS},
        "ethanol": float(np.mean(col("ethanol"))),
        "ethanol_std": float(np.std(col("ethanol"))),
        "on_spec_ethanol": float(np.mean(col("on_spec_ethanol"))),
        "on_spec_ethanol_std": float(np.std(col("on_spec_ethanol"))),
        "reactor_on_spec_ethanol": np.mean(np.asarray(
            [r["reactor_on_spec_ethanol"] for r in rows]), axis=0).tolist(),
        "product_mass": float(np.mean(col("product_mass"))),
        "mean_titer": float(np.mean(col("mean_titer"))),
        "mean_titer_std": float(np.std(col("mean_titer"))),
        "purity_rate": float(np.mean(col("purity_ok"))),
        "lot_pass_rate": float(col("lots_passed").sum()
                               / max(col("lots_passed").sum()
                                     + col("lots_failed").sum(), 1.0)),
        "batches": float(np.mean(col("batches"))),
        "reactor_batches": np.mean(np.asarray(
            [r["reactor_batches"] for r in rows], dtype=float), axis=0).tolist(),
        "storage_min": float(np.mean(col("storage_min"))),
        "storage_max": float(np.mean(col("storage_max"))),
        "feed_used": float(np.mean(col("feed_used"))),
        "yield_per_feed": float(np.mean(col("ethanol")) /
                                max(np.mean(col("feed_used")), 1e-9)),
        "act_lf": float(np.nanmean(acts[:, :, 0])),
        "act_c5": float(np.nanmean(acts[:, :, 1])),
        "act_out": float(np.nanmean(acts[:, :, 2])),
        # Per reactor: mean executed (LF, C5, discharge).
        "act_by_reactor": np.nanmean(acts, axis=0).tolist(),
        "z_spread": sep["spread"],
        "z_post_std": sep["post_std"],
        "z_snr": sep["snr"],
        "z_snr_mean_ratio": sep["mean_ratio"],
        "z_abs_mean": float(np.mean(np.abs(z_mus))),
        "proj_calls": int(calls),
        "proj_moved_frac": float(moved / max(calls, 1)) if calls else None,
        "fault_reactor_per_ep": [(-1 if t is None else int(t)) for t in targets],
        "viol_per_ep": col("violations").tolist(),
        "burden_per_ep": col("burden").tolist(),
        "score_per_ep": col("score").tolist(),
        "reward_per_ep": col("reward").tolist(),
        "ethanol_per_ep": col("ethanol").tolist(),
        "on_spec_ethanol_per_ep": col("on_spec_ethanol").tolist(),
        "feed_used_per_ep": col("feed_used").tolist(),
        "titer_per_ep": col("mean_titer").tolist(),
        "z_mu_per_ep": z_mus.tolist(),
        "reward_traj": mean_r.tolist(),
        "viol_traj": mean_v.tolist(),
    }
    if trace_probe is not None:
        out["traces"] = _traces(rows, targets, trace_probe)
    sched0 = as_fault_schedule(disturbance, 0)
    split = (int(min(d["onset"] for d in sched0) // interval)
             if sched0 else L // 2)
    out.update(_gate_openings(rows, targets, split))
    if sched0:
        out["onset_outer"] = split
        out["recovery"] = _recovery_metrics(mean_r, mean_v, split)
    return out

def eval_fault_scenarios(onset, horizon=None):
    """The disturbed evaluation scenarios, exactly as ``evaluate`` runs them.

    Every EVAL_DISTURBANCES kind under every FAULT_PATTERNS entry, named
    "<label>_<pattern>"; step, spike and gradual start at ``onset``.

    Args:
        onset: First inner step of the step / spike / gradual patterns.
        horizon: Episode length in inner steps (default ``2 * onset``).

    Returns:
        Dict scenario name -> list of fault dicts ("rotate" reactors resolve
        per episode).
    """
    horizon = 2 * int(onset) if horizon is None else int(horizon)
    out = {}
    for label, d in EVAL_DISTURBANCES.items():
        for pattern in FAULT_PATTERNS:
            out[f"{label}_{pattern}"] = pattern_schedule(
                d["kind"], d["magnitude"], pattern, onset, d["reactor"],
                horizon, spike_h=EVAL_SPIKE_H, gradual_h=EVAL_GRADUAL_H,
                treads=META_DRIFT_TREADS, windows=EVAL_RECURRENT_WINDOWS)
    return out


def extreme_magnitude(label):
    """Tier 1's magnitude for EVAL_DISTURBANCES ``label``, past training.

    The training range's edge on the evaluation magnitude's side of nominal
    (1.0), EVAL_EXTRAPOLATION times as far from nominal in log space; an
    additive kind (nominal 0) takes EVAL_EXTRAPOLATION x its upper edge.
    """
    d = EVAL_DISTURBANCES[label]
    lo, hi = META_DISTURB_MAG_RANGES[d["kind"]]
    if d["kind"] in ADDITIVE_DISTURBANCES:
        return float(EVAL_EXTRAPOLATION * hi)
    edge = lo if d["magnitude"] < 1.0 else hi
    return float(edge ** EVAL_EXTRAPOLATION)


def eval_tier_scenarios(onset, horizon):
    """Tier 1's extrapolated magnitudes and tier 2's combinations.

    Returns:
        Dict scenario name -> (tier, fault schedule): "<label>_extreme" (T1,
        a step at ``onset``) and "combo_<name>" (T2, EVAL_COMBINATIONS).
    """
    out = {}
    for label, d in EVAL_DISTURBANCES.items():
        out[f"{label}_extreme"] = ("T1", pattern_schedule(
            d["kind"], extreme_magnitude(label), "step", onset, d["reactor"],
            horizon))
    for name, parts in EVAL_COMBINATIONS.items():
        sched = []
        for label, pattern, t0, shift in parts:
            d = EVAL_DISTURBANCES[label]
            reactor = (f"rotate+{shift}" if d["reactor"] == "rotate" and shift
                       else d["reactor"])
            sched += pattern_schedule(
                d["kind"], d["magnitude"], pattern,
                onset if t0 is None else t0, reactor, horizon,
                spike_h=EVAL_SPIKE_H, gradual_h=EVAL_GRADUAL_H,
                treads=META_DRIFT_TREADS, windows=EVAL_RECURRENT_WINDOWS)
        out[f"combo_{name}"] = ("T2", sched)
    return out


def with_mismatch(tasks, spec):
    """Copies of ``tasks`` whose plant runs the mismatch ``spec``."""
    return [{**t, "mismatch": dict(spec)} for t in tasks]


def eval_mismatch_scenarios(tasks):
    """Tier 3: each EVAL_MISMATCH case on copies of ``tasks``, undisturbed.

    Returns:
        Dict "mismatch_<name>" -> {"tasks", "dist" (None), "tier" ("T3")}.
        Each case is its own task pool, so it runs its own episodes from t = 0.
    """
    return {f"mismatch_{name}": {"tasks": with_mismatch(tasks, spec),
                                 "dist": None, "tier": "T3"}
            for name, spec in EVAL_MISMATCH.items()}


def eval_task_pools(n):
    """``evaluate``'s first ``n`` in-distribution and out-of-distribution tasks."""
    return (make_task_pool(n, seed=EVAL_ID_SEED, ood=False),
            make_task_pool(n, seed=EVAL_OOD_SEED, ood=True))


def eval_scenarios(id_tasks, ood_tasks, onset, horizon):
    """Every scenario ``evaluate`` runs, in report order: the three tiers.

    The fault grid (``eval_fault_scenarios``) is meta's training
    distribution, so it is no fair test against saferl and is not run here.

    Args:
        id_tasks, ood_tasks: The task pools (``eval_task_pools``).
        onset: First inner step of the stepped faults.
        horizon: Episode length in inner steps.

    Returns:
        Dict name -> {"tasks", "dist" (fault schedule or None), "tier"}.
    """
    scenarios = {"out_of_distribution": {"tasks": ood_tasks, "dist": None,
                                         "tier": "T1"}}
    for name, (tier, dist) in eval_tier_scenarios(onset, horizon).items():
        scenarios[name] = {"tasks": id_tasks, "dist": dist, "tier": tier}
    scenarios.update(eval_mismatch_scenarios(id_tasks))
    return scenarios


def ablation_scenarios(id_tasks, ood_tasks, onset, horizon):
    """The component ablation's scenarios: both pools, the grid and the tiers.

    Every ablation variant trains on the grid's distribution, so the grid
    compares them fairly; the tiers (``eval_scenarios``) repeat case study
    1's test beyond it on every seed. The grid and the undisturbed
    in-distribution pool are untiered.
    """
    scenarios = {
        "in_distribution": {"tasks": id_tasks, "dist": None, "tier": None},
    }
    for name, dist in eval_fault_scenarios(onset, horizon).items():
        scenarios[name] = {"tasks": id_tasks, "dist": dist, "tier": None}
    scenarios.update(eval_scenarios(id_tasks, ood_tasks, onset, horizon))
    return scenarios


def scenario_setup(name, onset, horizon):
    """One ablation scenario as a training task: (fault schedule, mismatch).

    The schedule is the scenario's exactly ("rotate" reactors kept), [] for a
    tier-3 case, whose plant-model mismatch (an EVAL_MISMATCH spec) goes into
    every task instead. The two undisturbed pools are not single scenarios.

    Raises:
        ValueError: On a pool or an unknown name.
    """
    if name.startswith("mismatch_") and name[9:] in EVAL_MISMATCH:
        return [], dict(EVAL_MISMATCH[name[9:]])
    grid = eval_fault_scenarios(onset, horizon)
    if name in grid:
        return grid[name], None
    tiers = eval_tier_scenarios(onset, horizon)
    if name in tiers:
        return tiers[name][1], None
    raise ValueError(f"{name!r} is not a single fault or mismatch scenario "
                     f"of the ablation")


def ablation_scenario_names():
    """The names ``ablation_scenarios`` returns, without building them."""
    return (["in_distribution"]
            + [f"{label}_{p}" for label in EVAL_DISTURBANCES
               for p in FAULT_PATTERNS]
            + ["out_of_distribution"]
            + [f"{label}_extreme" for label in EVAL_DISTURBANCES]
            + [f"combo_{name}" for name in EVAL_COMBINATIONS]
            + [f"mismatch_{name}" for name in EVAL_MISMATCH])


def scenario_groups(scenarios):
    """(tasks, scenario names) per task pool, in first-appearance order.

    Each task runs every scenario of its group from one undisturbed prefix
    (``scenario_rollouts``).
    """
    groups = {}
    for name, sc in scenarios.items():
        groups.setdefault(id(sc["tasks"]), (sc["tasks"], []))[1].append(name)
    return list(groups.values())


def _by_scenario(names, task_rows):
    """Per-task rows over ``names`` regrouped as {name: rows in task order}."""
    return {name: [r[k] for r in task_rows] for k, name in enumerate(names)}


def scenario_rows_in_process(env, agent, groups, scenarios):
    """One arm's episode rows on every scenario, in this process: {name: rows}."""
    out = {}
    for tasks, names in groups:
        dists = [scenarios[n]["dist"] for n in names]
        out.update(_by_scenario(names, [
            scenario_rollouts(env, agent, t, dists, EVAL_Z_MODE, index=i)
            for i, t in enumerate(tasks)]))
    return out


def evaluate():
    """Compare both arms on every scenario, on both metric axes.

    Every arm sees the same tasks in the same order (and, for rotating
    faults, the same faulted reactor per task), so results are paired. Each
    arm gets its own environment so one arm's rollouts cannot move another's
    duals. One job per (arm, task) runs every scenario of that task from one
    undisturbed prefix (``scenario_rollouts``), in ``EVAL_WORKERS`` processes
    (in-process when that is 0 or 1, or the pool fails).

    Returns:
        The full results dict, also written to ``eval.json``.
    """
    seed_everything(SEED)
    arms = ARM_ORDER
    envs, agents = {}, {}
    for name in arms:
        spec = ARMS[name]
        envs[name] = make_arm_env(spec)
        agents[name] = _build_agent(envs[name], spec)
        final_path, best_path = arm_paths(spec)
        _load_preferring_best(agents[name], best_path, final_path, name)
    _share_shield(agents)
    env = envs[arms[-1]]

    id_tasks, ood_tasks = eval_task_pools(EVAL_EPISODES)
    scenarios = eval_scenarios(id_tasks, ood_tasks, env.max_steps // 2,
                               env.max_steps)
    rows = _scenario_rows(envs, agents, arms, scenario_groups(scenarios),
                          scenarios)

    results = {}
    for name, sc in scenarios.items():
        results[name] = {
            arm: _aggregate_rows(
                rows[arm][name], sc["dist"],
                envs[arm].control_action_interval, _z_label(agents[arm]),
                trace_probe=scenario_probe(name))
            for arm in arms
        }

    z_sens = None
    if "meta" in agents and agents["meta"].use_context:
        # Lazy: z_informativeness imports this module.
        from metarl.training.z_informativeness import actor_z_sensitivity
        z_sens = actor_z_sensitivity(agents["meta"], id_tasks[0])
    summary = _eval_summary(results, arms, z_actor_sens=z_sens)
    summary["shared_shield"] = EVAL_SHARED_SHIELD
    summary["tiers"] = _tier_summary(
        results, summary, {n: sc["tier"] for n, sc in scenarios.items()})
    summary["corrected"] = _corrected_summary(results, summary["tiers"])
    _print_eval(results, summary)
    os.makedirs(LOG_DIR, exist_ok=True)
    with open(os.path.join(LOG_DIR, "eval.json"), "w") as f:
        json.dump(results, f, indent=2, default=_json_default)
    with open(os.path.join(LOG_DIR, "eval_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    print(f"\nwrote {os.path.join(LOG_DIR, 'eval.json')} and eval_summary.json")
    plot_eval(results, summary["tiers"])
    plot_training_curves()
    return results


def _scenario_rows(envs, agents, arms, groups, scenarios):
    """Every arm's episode rows on every scenario: {arm: {scenario: rows}}.

    Args:
        groups: (tasks, scenario names) pairs (``scenario_groups``).
    """
    n_eps = sum(len(t) * len(names) for t, names in groups) * len(arms)
    t0 = time.time()
    out = None
    if EVAL_WORKERS > 1:
        out = _scenario_rows_pooled(agents, arms, groups, scenarios, n_eps)
    if out is None:
        print(f"[eval] {n_eps} episodes in-process ...")
        out = {arm: scenario_rows_in_process(envs[arm], agents[arm], groups,
                                             scenarios)
               for arm in arms}
    print(f"[eval] rollouts done in {time.time() - t0:.0f}s")
    return out


def _scenario_rows_pooled(agents, arms, groups, scenarios, n_eps):
    """``_scenario_rows`` in ``EVAL_WORKERS`` processes; None if the pool fails."""
    plan = [(arm, tasks, names) for arm in arms for tasks, names in groups]
    pool = None
    try:
        pool = RolloutPool(None, EVAL_WORKERS)
        print(f"[eval] {n_eps} episodes in {EVAL_WORKERS} worker "
              f"processes ...")
        futures = [pool.scenarios_async(
            agents[arm], tasks, [scenarios[n]["dist"] for n in names],
            EVAL_Z_MODE, [scenario_probe(n) is not None for n in names],
            arm=arm) for arm, tasks, names in plan]
        flat = gather([f for fs in futures for f in fs], "eval")
        per_task, k = [], 0
        for fs in futures:
            per_task.append(flat[k:k + len(fs)])
            k += len(fs)
    except Exception as exc:                              # pragma: no cover
        print(f"[eval] worker pool failed ({exc!r}); running in-process")
        return None
    finally:
        if pool is not None:
            pool.close()
    out = {arm: {} for arm in arms}
    for (arm, _, names), task_rows in zip(plan, per_task):
        out[arm].update(_by_scenario(names, task_rows))
    return out

def _score_delta(a, b):
    """Paired net-production gap a - b, relative to b's on-spec ethanol.

    Net production can sit near zero, so b's gross output is the scale the
    relative gap and the negligibility rule read.
    """
    return _paired_delta(a.get("score_per_ep", []), b.get("score_per_ep", []),
                         ref=b.get("on_spec_ethanol"))


def _eval_verdict(res, arm_a, arm_b):
    """One contrast's paired verdict on one scenario, on both axes.

    Safety is the violation burden, output the on-spec ethanol; ``d_score``
    is the net-production gap that folds both (and actuator wear) into one.
    """
    a, b = res[arm_a], res[arm_b]
    d_viol = _paired_delta(b.get("viol_per_ep", []), a.get("viol_per_ep", []))
    d_burden = _paired_delta(b.get("burden_per_ep", []),
                             a.get("burden_per_ep", []))
    d_eth = _paired_delta(a.get("on_spec_ethanol_per_ep", []),
                          b.get("on_spec_ethanol_per_ep", []))
    d_score = _score_delta(a, b)
    d_titer = a["mean_titer"] - b["mean_titer"]
    sv, sp = _verdict_sign(d_burden), _verdict_sign(d_eth)
    if sv > 0 and sp > 0:
        verdict = f"{arm_a} better (both axes)"
    elif sv > 0 and sp == 0:
        verdict = f"{arm_a} safer, output tied"
    elif sv == 0 and sp > 0:
        verdict = f"{arm_a} richer, safety tied"
    elif sv > 0 and sp < 0:
        rel = (a["on_spec_ethanol"] - b["on_spec_ethanol"]) / max(
            abs(b["on_spec_ethanol"]), 1e-12)
        verdict = f"safer but produces {rel * 100:+.0f}%"
    elif sv < 0 and sp > 0:
        verdict = "produces more but less safe"
    elif sv == 0 and sp == 0:
        verdict = "tied (no significant gap)"
    else:
        verdict = f"{arm_b} better" + (
            " (both axes)" if sv < 0 and sp < 0
            else " (safety)" if sv < 0 else " (output)")
    if sv > 0 and b["on_spec_ethanol"] > 0 and \
            a["on_spec_ethanol"] < 0.5 * b["on_spec_ethanol"]:
        verdict += " [!] <50% output"
    return {"d_viol": d_viol, "d_burden": d_burden, "d_eth": d_eth,
            "d_score": d_score, "d_titer": d_titer, "verdict": verdict}


def _share_shield(agents):
    """Give every arm ``EVAL_SHARED_SHIELD``'s refined KineticNet (None: own)."""
    src = EVAL_SHARED_SHIELD
    if src is None:
        return
    if src not in agents or agents[src].kinetic is None:
        raise SystemExit(f"EVAL_SHARED_SHIELD={src!r}: that arm is not "
                         f"evaluated or has no KineticNet")
    state = {k: v.detach().clone()
             for k, v in agents[src].kinetic.state_dict().items()}
    for name, agent in agents.items():
        if name != src and agent.kinetic is not None:
            agent.install_kinetic(state)
    print(f"[shield] every arm runs {src}'s KineticNet (EVAL_SHARED_SHIELD)")


def _eval_summary(results, arms, z_actor_sens=None):
    """Derived, per-scenario verdicts for every reportable contrast.

    ``z_actor_sens`` is the meta actor's d|a|/d|z| (``actor_z_sensitivity``);
    ``z_pass`` needs it and the encoder's separability both.
    """
    usable = [c for c in CONTRASTS if c[1] in arms and c[2] in arms]
    contrasts = {
        label: {name: _eval_verdict(res, arm_a, arm_b)
                for name, res in results.items()}
        for label, arm_a, arm_b, _ in usable
    }
    out = {"contrasts": contrasts, "headline": _headline(results, arms)}
    if "meta" in arms:
        snr = float(np.mean([res["meta"]["z_snr"] for res in results.values()]))
        out.update(z_snr_mean=snr, z_snr_pass=bool(snr >= Z_INFORM_MIN_SNR))
        sens = float("nan") if z_actor_sens is None else float(z_actor_sens)
        out.update(z_actor_sens=sens,
                   z_actor_pass=bool(sens > Z_INFORM_MIN_PRIOR_SENS),
                   z_pass=bool(out["z_snr_pass"]
                               and sens > Z_INFORM_MIN_PRIOR_SENS))
    return out


def _headline(results, arms):
    """Per arm, burden, on-spec ethanol and net production over scenarios.

    Each scenario weighs equally. ``scenarios_score_better`` counts the
    scenarios on which the arm's net production is significantly above every
    other arm's, paired over the same episodes.
    """
    out = {arm: {k: float(np.mean([res[arm][k] for res in results.values()]))
                 for k in ("burden", "on_spec_ethanol", "score")}
           for arm in arms}
    for arm in arms:
        out[arm]["scenarios_score_better"] = int(sum(
            all(_verdict_sign(_score_delta(res[arm], res[o])) > 0
                for o in arms if o != arm)
            for res in results.values()))
    out["scenarios"] = len(results)
    return out


def _tier_summary(results, summary, tiers, arm_a="meta", arm_b="saferl"):
    """ADAPT per tier: significant wins per side, and the pooled gaps.

    ``burden_reduction`` is 1 - (meta's summed burden / saferl's) over the
    tier's scenarios, ``wear_reduction`` the same for the flow-change
    penalty; ``score_gain`` the summed net-production gap over
    saferl's summed on-spec ethanol (``_score_delta``'s scale). Wins are the
    per-scenario paired verdicts (``_verdict_sign``).

    Returns:
        Dict tier -> its numbers and scenario names; {} without both arms.
    """
    contrast = next((summary["contrasts"][label] for label, a, b, _
                     in CONTRASTS if (a, b) == (arm_a, arm_b)
                     and label in summary["contrasts"]), None)
    if contrast is None:
        return {}
    out = {}
    for tier, label in EVAL_TIERS.items():
        names = [n for n in results if tiers.get(n) == tier]
        if not names:
            continue

        def total(arm, k):
            return float(sum(results[n][arm][k] for n in names))

        def wins(key):
            s = [_verdict_sign(contrast[n][key]) for n in names]
            return {arm_a: s.count(1), arm_b: s.count(-1), "tied": s.count(0)}

        b_ref, e_ref = total(arm_b, "burden"), total(arm_b, "on_spec_ethanol")
        w_ref = total(arm_b, "smoothing")
        out[tier] = {
            "label": label, "n": len(names), "scenarios": names,
            "burden_wins": wins("d_burden"), "score_wins": wins("d_score"),
            "burden_reduction": (1.0 - total(arm_a, "burden") / b_ref
                                 if b_ref > 0 else float("nan")),
            "wear_reduction": (1.0 - total(arm_a, "smoothing") / w_ref
                               if w_ref > 0 else float("nan")),
            "score_gain": ((total(arm_a, "score") - total(arm_b, "score"))
                           / e_ref if e_ref > 0 else float("nan")),
        }
    return out


# The two per-episode metrics the manuscript reports (Pi and B), and the side
# on which a difference favours meta.
CORRECTED_METRICS = (("score_per_ep", "Pi", +1), ("burden_per_ep", "B", -1))


def _gap(d, ref):
    """Mean of paired gaps ``d``, its 95% t half-width, sign-flip p, and the
    mean relative to ``ref``."""
    d = np.asarray(d, dtype=float)
    hw = (_t95(d.size - 1) * float(np.std(d, ddof=1)) / np.sqrt(d.size)
          if d.size > 1 else float("nan"))
    return {"mean": float(d.mean()), "ci95": float(hw), "n": int(d.size),
            "p": sign_flip_p(d),
            "rel": float(d.mean() / ref) if ref else float("nan"),
            "rel_ci95": float(hw / abs(ref)) if ref else float("nan")}


def _corrected_summary(results, tiers, arm_a="meta", arm_b="saferl"):
    """meta - saferl on Pi and B with the multiplicity of the protocol counted.

    The per-scenario verdicts (``_paired_delta``) are uncorrected 95%
    intervals over 21 scenarios and two metrics, so about two of 42 come out
    "SIG" by chance alone. Here, for the same paired rows:

    * per tier (the primary family): each task's gap is averaged over the
      tier's scenarios, so one test per tier over the tasks, with Holm
      across the tiers; "all" pools every scenario the same way (one test).
    * per scenario: Holm across the scenarios, per metric.

    p-values are paired sign-flip permutation tests (``sign_flip_p``).
    Nothing here selects scenarios or tasks: it re-reads the protocol's rows.

    Returns:
        Dict with "tiers", "all" and "scenarios", each metric holding the
        mean gap, 95% half-width, relative gap, p and (but "all") Holm's p;
        {} without both arms.
    """
    names = [n for n in results if arm_a in results[n] and arm_b in results[n]]
    if not names:
        return {}

    def gaps(n, key):
        a = np.asarray(results[n][arm_a][key], dtype=float)
        b = np.asarray(results[n][arm_b][key], dtype=float)
        return a - b, float(np.mean(b))

    def pooled(group, key):
        rows = [gaps(n, key) for n in group]
        if len({d.size for d, _ in rows}) != 1:
            return None
        return _gap(np.mean([d for d, _ in rows], axis=0),
                    float(np.mean([r for _, r in rows])))

    out = {"tiers": {}, "scenarios": {}, "all": {}}
    for key, lab, _ in CORRECTED_METRICS:
        tier_gaps = {t: pooled([n for n in v["scenarios"] if n in names], key)
                     for t, v in tiers.items()}
        tier_gaps = {t: g for t, g in tier_gaps.items() if g is not None}
        for t, q in zip(tier_gaps, holm([g["p"] for g in tier_gaps.values()])):
            out["tiers"].setdefault(t, {})[lab] = dict(tier_gaps[t], holm=q)
        out["all"][lab] = pooled(names, key)
        scen = {n: _gap(*gaps(n, key)) for n in names}
        for n, q in zip(scen, holm([g["p"] for g in scen.values()])):
            out["scenarios"].setdefault(n, {})[lab] = dict(scen[n], holm=q)
    return out


def _print_corrected(corr, alpha=0.05):
    """The corrected tests: every tier, then the scenarios that survive Holm."""
    if not corr:
        return
    sides = {lab: side for _, lab, side in CORRECTED_METRICS}

    def fmt(g, lab):
        if g is None:
            return "n/a"
        val = (f"{g['rel'] * 100:+6.2f}% +-{g['rel_ci95'] * 100:4.2f}"
               if lab == "Pi" else f"{g['mean']:+7.3f} +-{g['ci95']:.3f}")
        q = g.get("holm", g["p"])
        who = ("" if q >= alpha else
               " meta" if np.sign(g["mean"]) == sides[lab] else " saferl")
        return f"{val} p={g['p']:.2g} adj={q:.2g}{who}"

    print("\nCORRECTED (meta - saferl; paired sign-flip p, Holm-adjusted; "
          "a name marks the side favoured at adj < 0.05)")
    print("  per tier, each task's gap averaged over the tier's scenarios "
          "(Holm across tiers):")
    for t, g in corr["tiers"].items():
        print(f"    {t:<4} Pi {fmt(g.get('Pi'), 'Pi'):<44} B {fmt(g.get('B'), 'B')}")
    a = corr["all"]
    print(f"    all  Pi {fmt(a.get('Pi'), 'Pi'):<44} B {fmt(a.get('B'), 'B')}"
          f"   (one pooled test)")
    kept = [(n, g) for n, g in corr["scenarios"].items()
            if any(g[lab]["holm"] < alpha for lab in sides)]
    print(f"  scenarios surviving Holm across {len(corr['scenarios'])}: "
          + ("none" if not kept else ""))
    for n, g in kept:
        print(f"    {n:<26} Pi {fmt(g['Pi'], 'Pi'):<44} B {fmt(g['B'], 'B')}")


def report_eval():
    """The corrected tests from a finished evaluation's files, no rollouts.

    Reads ``eval.json`` and the tiers of ``eval_summary.json``, prints
    ``_print_corrected`` and writes its numbers into the summary.
    """
    res_path = os.path.join(LOG_DIR, "eval.json")
    sum_path = os.path.join(LOG_DIR, "eval_summary.json")
    with open(res_path) as f:
        results = json.load(f)
    with open(sum_path) as f:
        summary = json.load(f)
    summary["corrected"] = _corrected_summary(results, summary.get("tiers", {}))
    _print_corrected(summary["corrected"])
    with open(sum_path, "w") as f:
        json.dump(summary, f, indent=2, default=_json_default)
    print(f"\nwrote the corrected tests into {sum_path}")


def _print_tiers(tiers):
    """One line per tier: meta's pooled gaps and its significant wins."""
    if not tiers:
        return
    print("\nADAPT BY TIER (meta vs saferl, paired; wins = significant "
          "scenarios, meta / saferl / tied)")
    print(f"  {'tier':<5}{'':<60}{'n':>4}{'burden cut':>12}{'B wins':>12}"
          f"{'Pi gain':>10}{'Pi wins':>12}{'wear cut':>10}")
    for tier, t in tiers.items():
        bw, sw = t["burden_wins"], t["score_wins"]
        print(f"  {tier:<5}{t['label']:<60}{t['n']:>4}"
              f"{t['burden_reduction'] * 100:>+11.1f}%"
              f"{bw['meta']:>5}/{bw['saferl']}/{bw['tied']:<4}"
              f"{t['score_gain'] * 100:>+9.1f}%"
              f"{sw['meta']:>5}/{sw['saferl']}/{sw['tied']:<4}"
              f"{t.get('wear_reduction', float('nan')) * 100:>+9.1f}%")


def _print_eval(results, summary):
    """Print the arms that ran and, per scenario, each contrast's verdict."""
    arms = tuple(a for a in ARM_ORDER if a in next(iter(results.values())))
    W = 100
    print("\n" + "=" * W)
    print("ARMS".center(W))
    print("=" * W)
    for a in arms:
        print(f"  {a:<10}{ARMS[a].summary():<58}{ARMS[a].blurb}")
    if "z_snr_mean" in summary:
        snr, ok = summary["z_snr_mean"], summary["z_snr_pass"]
        sens = summary.get("z_actor_sens", float("nan"))
        act_ok = summary.get("z_actor_pass", False)
        print(f"\nlatent: encoder SNR {snr:.2f} "
              f"({'>= ' if ok else '< '}{Z_INFORM_MIN_SNR}), actor "
              f"d|a|/d|z| {sens:.1e} ({'> ' if act_ok else '<= '}"
              f"{Z_INFORM_MIN_PRIOR_SENS}) -> "
              f"{'PASS' if summary.get('z_pass') else 'FAIL'}"
              + ("" if act_ok else " (the actor does not read z)"))
    if summary.get("shared_shield"):
        print(f"shield: every arm runs {summary['shared_shield']}'s KineticNet")
    print("\nB: violation burden, exceedance area past the limits in "
          "limit-hours (lower is better).  Pi: net production, on-spec ethanol less "
          "violations and wear at the reward's rates (higher is better).")
    print(f"\n{'scenario':<26}" + "".join(
        f"{a + ' B':>12}{a + ' on-spec':>16}{a + ' Pi':>14}" for a in arms))
    for name, res in results.items():
        print(f"{name:<26}" + "".join(
            f"{res[a]['burden']:>12.2f}{res[a]['on_spec_ethanol']:>16.3e}"
            f"{res[a]['score']:>14.3e}" for a in arms))
    head = summary["headline"]
    print(f"{'mean over scenarios':<26}" + "".join(
        f"{head[a]['burden']:>12.2f}{head[a]['on_spec_ethanol']:>16.3e}"
        f"{head[a]['score']:>14.3e}" for a in arms))
    print("Pi significantly higher on " + ", ".join(
        f"{a}: {head[a]['scenarios_score_better']}" for a in arms)
        + f" of {head['scenarios']} scenarios")
    for label, per_scenario in summary["contrasts"].items():
        print(f"\n{label}:")
        for name, v in per_scenario.items():
            print(f"  {name:<26}{v['verdict']:<30}"
                  f"B {_fmt_delta(v['d_burden']):<22}"
                  f"eth {_fmt_delta_sci(v['d_eth']):<26}"
                  f"Pi {_fmt_delta_sci(v['d_score'])}")
    _print_tiers(summary.get("tiers", {}))
    _print_corrected(summary.get("corrected", {}))
    print(f"\nfull per-scenario tables: eval.json  |  figures: {PLOT_DIR}  |  "
          f"redraw figures only: python -m metarl plot_eval")
