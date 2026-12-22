"""Evaluation: both arms on every scenario, on both metric axes."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import (SEED, EVAL_EPISODES, EVAL_SHARED_SHIELD,
                                    LOG_DIR)
from metarl.training.arms import (ARMS, ARM_ORDER, arm_paths, _build_agent,
                                  _load_preferring_best)
from metarl.training.tasks import seed_everything, make_arm_env
from metarl.training.eval_report import _print_corrected, _print_eval
from metarl.training.eval_rows import _aggregate_rows, _scenario_rows, _z_label
from metarl.training.eval_stats import (_corrected_summary, _eval_summary,
                                        _tier_summary)
from metarl.training.scenarios import (eval_scenarios, eval_task_pools,
                                       scenario_groups)
from metarl.training.z_informativeness import actor_z_sensitivity
from metarl.training.logs import _json_default
from metarl.training.plots import (plot_eval, plot_training_curves,
                                   scenario_probe)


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
