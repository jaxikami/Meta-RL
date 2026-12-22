"""Paired verdicts, tier totals and the multiplicity-corrected tests."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import Z_INFORM_MIN_SNR, Z_INFORM_MIN_PRIOR_SENS
from metarl.training.fault_config import EVAL_TIERS
from metarl.training.arms import CONTRASTS
from metarl.training.metrics import (_paired_delta, _verdict_sign, _t95, holm,
                                     sign_flip_p)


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
