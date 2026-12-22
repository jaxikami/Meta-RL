"""Evaluation episodes, and both metric axes of one arm on one scenario."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import time

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.env.layout import ACTION_DIM_PER_REACTOR
from metarl.training.config import (EVAL_Z_MODE, EVAL_WORKERS,
                                    CONSTRAINT_NAMES, DEPTH_CONSTRAINTS)
from metarl.training.fault_config import DISTURB_PROBES
from metarl.training.tasks import as_fault_schedule
from metarl.training.rollouts import scenario_rollouts
from metarl.training.workers import RolloutPool, gather
from metarl.training.metrics import (latent_separability, gate_opening,
                                     gate_opening_in_stage, _finite_mean)
from metarl.training.plots import scenario_probe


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
