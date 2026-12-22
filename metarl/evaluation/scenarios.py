"""The evaluation's task pools and scenarios."""

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.disturbances import (ADDITIVE_DISTURBANCES, EVAL_DISTURBANCES,
                                     FAULT_PATTERNS, EVAL_SPIKE_H,
                                     EVAL_GRADUAL_H, EVAL_RECURRENT_WINDOWS,
                                     pattern_schedule)
from metarl.training import fault_config as fault_cfg
from metarl.training.tasks import make_task_pool


# The evaluation's task pools (``eval_task_pools``).
EVAL_ID_SEED = 12345
EVAL_OOD_SEED = 99999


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
                treads=fault_cfg.META_DRIFT_TREADS, windows=EVAL_RECURRENT_WINDOWS)
    return out


def extreme_magnitude(label):
    """Tier 1's magnitude for EVAL_DISTURBANCES ``label``, past training.

    The training range's edge on the evaluation magnitude's side of nominal
    (1.0), EVAL_EXTRAPOLATION times as far from nominal in log space; an
    additive kind (nominal 0) takes EVAL_EXTRAPOLATION x its upper edge.
    """
    d = EVAL_DISTURBANCES[label]
    lo, hi = fault_cfg.META_DISTURB_MAG_RANGES[d["kind"]]
    if d["kind"] in ADDITIVE_DISTURBANCES:
        return float(fault_cfg.EVAL_EXTRAPOLATION * hi)
    edge = lo if d["magnitude"] < 1.0 else hi
    return float(edge ** fault_cfg.EVAL_EXTRAPOLATION)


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
    for name, parts in fault_cfg.EVAL_COMBINATIONS.items():
        sched = []
        for label, pattern, t0, shift in parts:
            d = EVAL_DISTURBANCES[label]
            reactor = (f"rotate+{shift}" if d["reactor"] == "rotate" and shift
                       else d["reactor"])
            sched += pattern_schedule(
                d["kind"], d["magnitude"], pattern,
                onset if t0 is None else t0, reactor, horizon,
                spike_h=EVAL_SPIKE_H, gradual_h=EVAL_GRADUAL_H,
                treads=fault_cfg.META_DRIFT_TREADS, windows=EVAL_RECURRENT_WINDOWS)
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
            for name, spec in fault_cfg.EVAL_MISMATCH.items()}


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
    """The component ablation's scenarios: both undisturbed pools and the grid.

    Every ablation variant trains on the grid's distribution, so it compares
    them fairly. Untiered.
    """
    scenarios = {
        "in_distribution": {"tasks": id_tasks, "dist": None, "tier": None},
        "out_of_distribution": {"tasks": ood_tasks, "dist": None,
                                "tier": None},
    }
    for name, dist in eval_fault_scenarios(onset, horizon).items():
        scenarios[name] = {"tasks": id_tasks, "dist": dist, "tier": None}
    return scenarios


def scenario_groups(scenarios):
    """(tasks, scenario names) per task pool, in first-appearance order.

    Each task runs every scenario of its group from one undisturbed prefix
    (``scenario_rollouts``).
    """
    groups = {}
    for name, sc in scenarios.items():
        groups.setdefault(id(sc["tasks"]), (sc["tasks"], []))[1].append(name)
    return list(groups.values())


def scenario_label(name):
    """A scenario's tick label."""
    return name.replace("disturb_", "D ").replace("_", " ")


def scenario_probe(name):
    """The DISTURB_PROBES key traced on scenario ``name``, or None.

    A kind's stepped scenario is traced: "<label>_extreme" in ``evaluate``
    (a step at EVAL_ONSET), "<label>_step" in the ablation's grid.
    """
    label, _, pattern = name.rpartition("_")
    return (label if pattern in ("step", "extreme") and label in fault_cfg.DISTURB_PROBES
            else None)
