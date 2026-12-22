"""The ablation's table and figures, aggregated over seeds."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import csv
import glob
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import CONSTRAINT_NAMES, DEPTH_CONSTRAINTS
from metarl.training.metrics import _paired_delta, _verdict_sign
from metarl.ablation_plots import CURVE_KEYS, plot_curves, plot_final
from metarl.ablation_configs import ALL_CONFIGS, REFERENCE, config_label
from metarl.ablation_run import _read_json


DEPTH_NAMES = tuple(CONSTRAINT_NAMES[c] for c in DEPTH_CONSTRAINTS)
SCENARIO_METRICS = ("burden", "score", "violations", "episodes_violated_pct",
                    "on_spec_ethanol", "mean_titer", "lot_pass_rate",
                    "peak_violation_pct")

# Paired axes against full: per-episode key, and whether higher is better.
# A higher-is-better delta reads as % of full's on-spec ethanol (net
# production can sit near zero), a lower-is-better one in its own units.
PAIRED_AXES = {"viol": ("viol_per_ep", False),
               "eth": ("on_spec_ethanol_per_ep", True),
               "burden": ("burden_per_ep", False),
               "score": ("score_per_ep", True)}


def _delta_key(axis):
    """The summary field of one paired axis's mean delta against full."""
    return f"d_{axis}_vs_full" + ("_pct" if PAIRED_AXES[axis][1] else "")


TRAIN_METRICS = (("train_hours", "hours"), ("train_iterations", "iterations"))


def load_results(tag):
    """Every evaluated run under the tag, by config in canonical order.

    Returns:
        Dict config name -> list of records sorted by seed (the reference
        last).
    """
    grouped = {}
    pattern = os.path.join("results", "log", tag, "seed*", "ablation_*.json")
    for path in glob.glob(pattern):
        rec = _read_json(path)
        if "eval" in rec:
            grouped.setdefault(rec["config"], []).append(rec)
    order = [n for n in ALL_CONFIGS if n in grouped]
    order += [REFERENCE] if REFERENCE in grouped else []
    return {n: sorted(grouped[n], key=lambda r: r["seed"]) for n in order}


def _load_curves(results):
    """Held-out checks of each config's runs, from their training logs.

    Returns:
        Dict config -> list (one per seed) of dicts with 'iter' and the
        CURVE_KEYS arrays.
    """
    curves = {}
    for name, runs in results.items():
        if name == REFERENCE:
            continue
        for run in runs:
            path = run["train"].get("log")
            if not path or not os.path.exists(path):
                continue
            lg = _read_json(path)
            curves.setdefault(name, []).append(
                {"iter": np.asarray(lg["heldout_iter"], dtype=float),
                 **{k: np.asarray(lg[k], dtype=float) for k, _, _ in CURVE_KEYS}})
    return curves


def _aggregate(vals):
    """(mean, std over seeds) of the available values; None when missing."""
    vals = [float(v) for v in vals if v is not None and np.isfinite(v)]
    return (float(np.mean(vals)) if vals else None,
            float(np.std(vals, ddof=1)) if len(vals) > 1 else None)


def _paired_vs_full(runs, full_by_seed, scenario):
    """Per-seed paired deltas of a config against full on one scenario.

    Returns:
        Dict: per PAIRED_AXES axis, the mean (over seeds) delta variant - full
        (``_delta_key``), and how many seeds were paired and significantly
        worse or better. An axis a record predates is skipped.
    """
    deltas = {axis: [] for axis in PAIRED_AXES}
    counts = {f"seeds_{axis}_{k}": 0 for axis in PAIRED_AXES
              for k in ("paired", "worse", "better")}
    for run in runs:
        ref = full_by_seed.get(run["seed"])
        if ref is None or scenario not in ref["eval"]:
            continue
        a, b = run["eval"][scenario], ref["eval"][scenario]
        for axis, (key, higher) in PAIRED_AXES.items():
            if key not in a or key not in b:
                continue
            d = _paired_delta(a[key], b[key],
                              ref=b["on_spec_ethanol"] if higher else None)
            if not d["paired"]:
                continue
            deltas[axis].append((100.0 * d["rel"] if np.isfinite(d["rel"])
                                 else None) if higher else d["mean"])
            sign = _verdict_sign(d) * (1 if higher else -1)
            counts[f"seeds_{axis}_paired"] += 1
            counts[f"seeds_{axis}_worse"] += sign < 0
            counts[f"seeds_{axis}_better"] += sign > 0
    return {"paired_seeds": counts["seeds_viol_paired"],
            **{_delta_key(axis): _aggregate(v)[0] for axis, v in deltas.items()},
            **counts}


def summary_rows(results):
    """One row per (config, scenario): means, stds and deltas against full."""
    full_by_seed = {r["seed"]: r for r in results.get("full", [])}
    rows = []
    for name, runs in results.items():
        for sc in runs[0]["eval"]:
            evals = [r["eval"][sc] for r in runs if sc in r["eval"]]
            row = {"config": name, "label": config_label(name),
                   "scenario": sc, "seeds": len(evals)}
            for key in SCENARIO_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = _aggregate(
                    [e.get(key) for e in evals])
            for c in DEPTH_NAMES:
                row[f"{c}_peak_pct_mean"], row[f"{c}_peak_pct_std"] = (
                    _aggregate([e["peak_pct"].get(c) for e in evals]))
            for key, field in TRAIN_METRICS:
                row[f"{key}_mean"], row[f"{key}_std"] = _aggregate(
                    [r["train"].get(field) for r in runs])
            if name == "full":
                row.update(paired_seeds=0,
                           **{_delta_key(axis): None for axis in PAIRED_AXES})
            else:
                row.update(_paired_vs_full(runs, full_by_seed, sc))
            rows.append(row)
    full = {r["scenario"]: r for r in rows if r["config"] == "full"}
    for row in rows:
        ref = full.get(row["scenario"])
        row["eth_vs_full_pct"] = (
            100.0 * (row["on_spec_ethanol_mean"] / ref["on_spec_ethanol_mean"]
                     - 1.0)
            if ref and ref["on_spec_ethanol_mean"]
            and row["on_spec_ethanol_mean"] is not None else None)
    return rows


def _fmt(mean, std, spec):
    """Format 'mean +- std' for the console; '-' when unavailable."""
    if mean is None:
        return "-"
    if std is None:
        return format(mean, spec)
    return f"{format(mean, spec)} +- {format(std, spec)}"


def _fmt_seeds(row, axis):
    """'worse/better/paired' seed counts on one axis, '-' for full."""
    n = row.get(f"seeds_{axis}_paired") or 0
    if not n:
        return "-"
    return f"{row[f'seeds_{axis}_worse']}/{row[f'seeds_{axis}_better']}/{n}"


def summarize(tag):
    """Aggregate every evaluated run under the tag; write the table and plots."""
    results = load_results(tag)
    if not results:
        print(f"No evaluated runs under "
              f"{os.path.join('results', 'log', tag, 'seed*')}.")
        return
    rows = summary_rows(results)
    log_dir = os.path.join("results", "log", tag)
    plot_dir = os.path.join("results", "plot", tag)
    os.makedirs(log_dir, exist_ok=True)
    fields = (["config", "label", "scenario", "seeds", "eth_vs_full_pct",
               "paired_seeds"]
              + [f for axis in PAIRED_AXES
                 for f in (_delta_key(axis), f"seeds_{axis}_worse",
                           f"seeds_{axis}_better")]
              + [f"{key}_{stat}" for key in SCENARIO_METRICS
                 + tuple(f"{c}_peak_pct" for c in DEPTH_NAMES)
                 + tuple(k for k, _ in TRAIN_METRICS)
                 for stat in ("mean", "std")])
    csv_path = os.path.join(log_dir, "summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    W = 146
    print(f"\n{'=' * W}\n  ABLATION SUMMARY: mean +- std over seeds; deltas "
          f"vs Full are paired per task within a seed (seeds worse/better/"
          f"paired, by the evaluation's SIG rule)\n{'=' * W}")
    for sc in dict.fromkeys(r["scenario"] for r in rows):
        print(f"\n  {sc}")
        print(f"  {'Config':<34}{'Seeds':>5}{'Burden B':>16}{'Viol eps %':>14}"
              f"{'On-spec eth (kg)':>24}{'vs Full':>9}{'Pi (kg)':>24}"
              f"{'dB':>9}{'w/b/n':>8}{'dPi %':>9}{'w/b/n':>8}{'Iters':>12}")
        for row in (r for r in rows if r["scenario"] == sc):
            d_b, d_s = row["d_burden_vs_full"], row["d_score_vs_full_pct"]
            vs = row["eth_vs_full_pct"]
            print(f"  {row['label']:<34}{row['seeds']:>5}"
                  f"{_fmt(row['burden_mean'], row['burden_std'], '.2f'):>16}"
                  f"{_fmt(row['episodes_violated_pct_mean'], row['episodes_violated_pct_std'], '.1f'):>14}"
                  f"{_fmt(row['on_spec_ethanol_mean'], row['on_spec_ethanol_std'], '.3e'):>24}"
                  f"{'-' if vs is None else f'{vs:+.1f}%':>9}"
                  f"{_fmt(row['score_mean'], row['score_std'], '.3e'):>24}"
                  f"{'-' if d_b is None else f'{d_b:+.2f}':>9}"
                  f"{_fmt_seeds(row, 'burden'):>8}"
                  f"{'-' if d_s is None else f'{d_s:+.1f}':>9}"
                  f"{_fmt_seeds(row, 'score'):>8}"
                  f"{_fmt(row['train_iterations_mean'], row['train_iterations_std'], '.0f'):>12}")
    print(f"{'=' * W}\n")

    plot_curves(_load_curves(results),
                os.path.join(plot_dir, "ablation_curves.png"), config_label)
    plot_final(rows, os.path.join(plot_dir, "ablation_final.png"))
    print(f"wrote {csv_path} and ablation_curves.png, ablation_final.png in "
          f"{plot_dir}")
