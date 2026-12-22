"""Training logs and JSON output."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training import config as cfg


LOG_KEYS = ("iter", "avg_reward", "avg_violations", "critic_loss",
            "actor_loss", "kl", "aux_loss", "fault_cls_loss", "map_loss",
            "safety_loss", "alpha", "gate_loss", "gate_nominal", "gate_fault",
            "z_norm", "proj_noop_frac", "proj_mean_steps",
            "heldout_iter", "heldout_violations", "heldout_reward",
            "heldout_on_spec_ethanol", "heldout_purity_rate",
            "heldout_z_snr", "heldout_score",
            "heldout_undisturbed_violations", "heldout_undisturbed_reward",
            "heldout_undisturbed_on_spec_ethanol",
            "heldout_undisturbed_score",
            "heldout_disturbed_violations", "heldout_disturbed_reward",
            "heldout_disturbed_on_spec_ethanol", "heldout_disturbed_score",
            "heldout_viol_worst", "heldout_undisturbed_viol_worst",
            "heldout_disturbed_viol_worst",
            "heldout_gate_violations", "heldout_gate_viol_worst",
            "heldout_gate_viol_tail", "heldout_panel", "heldout_undisturbed_per_task",
            "heldout_gate_late",
            "heldout_score_smoothed", "heldout_gate_kinds",
            "heldout_confirmed", "es_stats")

# Update diagnostics logged every iteration, with the value logged when an
# update does not report one (None: always reported).
_UPDATE_STATS = (("critic_loss", None), ("actor_loss", None), ("kl", None),
                 ("aux_loss", None), ("fault_cls_loss", 0.0),
                 ("map_loss", 0.0), ("safety_loss", 0.0),
                 ("gate_loss", float("nan")), ("gate_nominal", float("nan")),
                 ("gate_fault", float("nan")), ("alpha", None),
                 ("z_norm", None))

# Held-out results logged at every check, as "heldout_<key>".
_HELDOUT_STATS = ("violations", "reward", "on_spec_ethanol", "score",
                  "purity_rate", "z_snr", "undisturbed_violations",
                  "undisturbed_reward", "undisturbed_on_spec_ethanol",
                  "undisturbed_score", "disturbed_violations",
                  "disturbed_reward", "disturbed_on_spec_ethanol",
                  "disturbed_score", "viol_worst",
                  "undisturbed_viol_worst", "disturbed_viol_worst",
                  "gate_violations", "gate_viol_worst", "gate_viol_tail")


def new_log(spec, exempt, src, ref_score):
    """An empty training log (``LOG_KEYS``) with the run's settings."""
    log = {k: [] for k in LOG_KEYS}
    log["arm"] = spec.name
    log["config"] = spec.summary()
    log["gate_skipped"] = sorted(exempt)
    if ref_score is not None:
        log["noregress_reference"] = {
            "source": src, "score": ref_score["score"],
            "undisturbed": {
                k: ref_score[f"undisturbed_{k}"]
                for k in ("violations", "on_spec_ethanol", "score",
                          "viol_per_task", "eth_per_task")},
            "panel": ref_score["panel"]}
    return log


def log_update(log, it, avg_r, avg_v, stats, pstats, gated):
    """Append one iteration's training diagnostics to ``log``."""
    log["iter"].append(it)
    log["avg_reward"].append(avg_r)
    log["avg_violations"].append(avg_v)
    for k, default in _UPDATE_STATS:
        v = stats[k] if default is None else stats.get(k, default)
        log[k].append(v if gated or k != "gate_loss" else float("nan"))
    for k in ("proj_noop_frac", "proj_mean_steps"):
        log[k].append(pstats[k])


def log_heldout(log, ho, it):
    """Append one held-out check's results to ``log``."""
    for k in _HELDOUT_STATS:
        log[f"heldout_{k}"].append(ho[k])
    log["heldout_undisturbed_per_task"].append(
        {"viol": ho["undisturbed_viol_per_task"],
         "eth": ho["undisturbed_eth_per_task"]})
    log["heldout_iter"].append(it)
    log["heldout_panel"].append(ho.get("panel", {}))
    log["heldout_gate_late"].append(
        {"undisturbed": ho["undisturbed_gate_late"],
         **{n: p["gate_late"] for n, p in ho.get("panel", {}).items()}})


def _write_log(log, label):
    """Write one arm's training log to LOG_DIR."""
    os.makedirs(cfg.LOG_DIR, exist_ok=True)
    with open(os.path.join(cfg.LOG_DIR, f"{label.lower()}_log.json"), "w") as f:
        json.dump(log, f, indent=2, default=_json_default)


def _json_default(o):
    """JSON encoder fallback for NumPy values."""
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, np.generic):
        return o.item()
    return str(o)
