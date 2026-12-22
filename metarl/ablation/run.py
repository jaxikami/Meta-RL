"""One ablation run in its own process: training, evaluation and its record."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os
import time

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training import config as cfg
from metarl.training.arms import (arm_paths, _build_agent,
                                  _load_preferring_best, install_shared_shield)
from metarl.training.logs import _json_default
from metarl.training.train import train_with_sources
from metarl.ablation.configs import (ALL_CONFIGS, COMPONENTS, REFERENCE,
                                     _spec_of, config_label)


def _run_tag(tag, seed):
    """``PLANT_RUN_TAG`` of one seed's runs."""
    return f"{tag}/seed{seed}"


def _seed_log_dir(tag, seed):
    """``LOG_DIR`` of one seed's runs, as its processes compute it."""
    return os.path.join("results", "log", _run_tag(tag, seed))


def _record_path(log_dir, name):
    """One run's record: switches, training stats and evaluation."""
    return os.path.join(log_dir, f"ablation_{name}.json")


def _read_json(path):
    """Load a JSON file."""
    with open(path) as f:
        return json.load(f)


def _write_json(path, obj):
    """Write a JSON file atomically, so a reader never sees half of one."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=_json_default)
    os.replace(tmp, path)


# Per-scenario results kept in a record: the aggregates, plus the per-episode
# arrays the paired deltas need. Trajectories and traces are dropped.
EVAL_KEYS = ("violations", "violations_std", "violations_median",
             "violations_worst", "episodes_violated", "episodes",
             "feasible_rate", "viol_by_constraint", "viol_by_reactor",
             "ethanol", "on_spec_ethanol", "on_spec_ethanol_std",
             "reactor_on_spec_ethanol", "mean_titer", "purity_rate",
             "lot_pass_rate", "batches", "storage_min", "storage_max",
             "yield_per_feed", "z_snr", "proj_calls", "proj_moved_frac",
             "gate_pre", "gate_post", "fault_reactor_per_ep", "viol_per_ep",
             "on_spec_ethanol_per_ep", "burden", "burden_std",
             "burden_by_constraint", "burden_per_ep", "score", "score_std",
             "score_per_ep")


def _compact(res):
    """Keep EVAL_KEYS of one scenario's results and add the severities."""
    out = {k: res[k] for k in EVAL_KEYS if k in res}
    peaks = {c: 100.0 * max(v, default=0.0)
             for c, v in res["viol_depth_max_per_ep"].items()}
    out["peak_pct"] = peaks
    out["peak_violation_pct"] = max(peaks.values(), default=0.0)
    out["episodes_violated_pct"] = (100.0 * res["episodes_violated"]
                                    / max(res["episodes"], 1))
    return out


def evaluate_run(spec, n_episodes):
    """Evaluate one trained arm on every scenario ``evaluate`` runs.

    Args:
        spec: The arm's ``ArmSpec``; its checkpoint is read from POLICY_DIR.
        n_episodes: Tasks per scenario (the first of evaluate's pools).

    Returns:
        Dict scenario name -> compact results.
    """
    from metarl.training.tasks import seed_everything, make_arm_env
    from metarl.evaluation.scenarios import (eval_task_pools,
                                             ablation_scenarios,
                                             scenario_groups)
    from metarl.evaluation.rows import (_scenario_rows, _aggregate_rows,
                                        _z_label)
    seed_everything(cfg.SEED)
    env = make_arm_env(spec)
    agent = _build_agent(env, spec)
    final_path, best_path = arm_paths(spec)
    _load_preferring_best(agent, best_path, final_path, spec.name, strict=True)
    # The seed's saferl shield for every variant, as ``evaluate`` shares it
    # between the arms: with each run's own refined KineticNet, a variant's
    # delta would mix its actor with its shield.
    shared = install_shared_shield(agent, spec)
    if shared is not None:
        print(f"[shield] {spec.name} runs the KineticNet of {shared}")
    scenarios = ablation_scenarios(*eval_task_pools(n_episodes),
                                   env.max_steps // 2, env.max_steps)
    print(f"[eval] {spec.name}: {len(scenarios)} scenarios ...", flush=True)
    # In EVAL_WORKERS processes, as evaluate() runs (in-process if the pool
    # fails): in-process, 100 tasks took 1.1 h on the desktop (1.7 h for
    # no_mask), too long beside a training run in one cluster job.
    rows = _scenario_rows({spec.name: env}, {spec.name: agent}, [spec.name],
                          scenario_groups(scenarios), scenarios)[spec.name]
    return {name: _compact(_aggregate_rows(
                rows[name], sc["dist"], env.control_action_interval,
                _z_label(agent)))
            for name, sc in scenarios.items()}


def _new_record(name, spec, budget):
    """A run record without training stats or evaluation."""
    from metarl.agent.common import device
    variant = ALL_CONFIGS.get(name)
    return {"config": name,
            "label": config_label(name),
            "seed": cfg.SEED,
            "arm": spec.name,
            "arm_summary": spec.summary(),
            "components": ({c: getattr(variant, c) for c in COMPONENTS}
                           if variant is not None else None),
            "settings": {"budget": None if name == REFERENCE else budget,
                         "device": str(device)}}


def run_config(name, eval_episodes, budget, eval_only):
    """Train (unless eval-only) and evaluate one config for this process's seed.

    Args:
        name: Config name, or REFERENCE.
        eval_episodes: Tasks per evaluation scenario.
        budget: Fixed training iterations with early stopping off, or None
            for the study's protocol. Never applied to the reference.
        eval_only: Reload the trained checkpoint and replace the evaluation.
    """
    spec = _spec_of(name)
    path = _record_path(cfg.LOG_DIR, name)
    log_path = os.path.join(cfg.LOG_DIR, f"{spec.label.lower()}_log.json")
    if eval_only and os.path.exists(path):
        record = _read_json(path)
    elif eval_only:
        # A reference checkpoint copied into the seed's policy folder.
        record = _new_record(name, spec, budget)
        record["train"] = {"hours": None, "iterations": None,
                           "heldout_checks": None, "copied": True,
                           "log": log_path if os.path.exists(log_path)
                           else None}
    else:
        fixed = bool(budget) and name != REFERENCE
        record = _new_record(name, spec, budget)
        # No "train" section yet: a run interrupted from here retrains.
        _write_json(path, record)
        t0 = time.time()
        train_with_sources(spec, iterations=budget if fixed else None,
                           early_stop=not fixed)
        log = _read_json(log_path)
        record["train"] = {
            "hours": (time.time() - t0) / 3600.0,
            "iterations": int(log["iter"][-1]) if log["iter"] else 0,
            "heldout_checks": len(log["heldout_iter"]),
            "log": log_path}
        _write_json(path, record)
    t0 = time.time()
    record["eval"] = evaluate_run(spec, eval_episodes)
    record["settings"]["eval_episodes"] = int(eval_episodes)
    record["settings"]["eval_hours"] = (time.time() - t0) / 3600.0
    # Written last: an evaluation in the record marks the run complete.
    _write_json(path, record)
    print(f"[{name} seed {cfg.SEED}] "
          + ("re-evaluated" if eval_only
             else f"trained in {record['train']['hours']:.2f} h "
                  f"({record['train']['iterations']} iterations)") + ":")
    for sc, e in record["eval"].items():
        print(f"  {sc:<26}{e['burden']:>8.2f} B  "
              f"{e['episodes_violated_pct']:>6.1f}% eps violated  "
              f"{e['on_spec_ethanol']:>11.3e} on-spec eth  "
              f"{e['score']:>11.3e} Pi")
