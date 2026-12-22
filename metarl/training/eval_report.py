"""The evaluation's printed report."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import (Z_INFORM_MIN_SNR, Z_INFORM_MIN_PRIOR_SENS,
                                    PLOT_DIR)
from metarl.training.arms import ARMS, ARM_ORDER
from metarl.training.eval_stats import CORRECTED_METRICS
from metarl.training.metrics import _fmt_delta, _fmt_delta_sci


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
