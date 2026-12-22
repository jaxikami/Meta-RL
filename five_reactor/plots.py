"""Figures of the five-reactor sub-study (under its results/plot/).

    training_curves_<arm>.png   one arm's training reward and violations;
                                held-out score and the decoded draw's error
    change_response.png         Pi, burden B and the post-change feed and
                                discharge against m (the sweep): meta5 with z
                                inferred and frozen, and meta5u, the training
                                support shaded and the densities of the
                                parameter-uncertainty and structural-error
                                draws
    change_inference.png        each arm's decoded draw against the true m in
                                both evaluation cases, and the decoding error
                                against hours since onset
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
import five_reactor  # noqa: F401  (selects the layout before metarl loads)
from metarl.training.plots import (PLOT_SURFACE, _moving_average, _pyplot,
                                   _savefig, _style_ax)
from metarl.training import config as cfg
from five_reactor.config import (ARM, ARM_UNAWARE, CHANGE_MEAN,
                                 CHANGE_TRAIN_SD, SUPPORT_SD)

ADAPTIVE = "#2a78d6"
UNAWARE = "#2a9d5c"
# The two evaluation cases (evaluate.SCENARIOS[1:]): name, colour, label.
CASES = (("parameter", "#2a78d6", "parameter uncertainty"),
         ("structural", "#d6532a", "structural model error"))
FROZEN = "#b4b3ad"
SUPPORT = "#e9eef8"
ARM_LABELS = {ARM: f"{ARM} (trained with the change)",
              ARM_UNAWARE: f"{ARM_UNAWARE} (trained without it)"}


def _load(name):
    path = os.path.join(cfg.LOG_DIR, name)
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def _shade_support(ax):
    lo = CHANGE_MEAN - SUPPORT_SD * CHANGE_TRAIN_SD
    hi = CHANGE_MEAN + SUPPORT_SD * CHANGE_TRAIN_SD
    ax.axvspan(lo, hi, color=SUPPORT, zorder=0,
               label=f"meta5's training support (±{SUPPORT_SD:g} SD)")
    ax.axvline(1.0, color="#999", lw=0.8, ls=":")


def plot_training(arm=ARM):
    """training_curves_<arm>.png from one arm's training log."""
    log = _load(f"{arm}_log.json")
    plt = _pyplot("training curves")
    if log is None or plt is None or not log["iter"]:
        return
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    fig.patch.set_facecolor(PLOT_SURFACE)
    w = 25
    panels = (
        (log["iter"], _moving_average(log["avg_reward"], w), "training reward"),
        (log["iter"], _moving_average(log["avg_violations"], w),
         "training violation events"),
        (log["heldout_iter"], log["heldout_score"], "held-out score (ethanol)"),
        (log["heldout_iter"], log["heldout_m_mae"],
         "held-out |decoded m - m| at episode end"),
    )
    col = ADAPTIVE if arm == ARM else UNAWARE
    for ax, (x, y, title) in zip(axes, panels):
        _style_ax(ax)
        ax.plot(x, y, color=col, lw=1.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("iteration")
    if log.get("selected_iter"):
        for ax in axes[2:]:
            ax.axvline(log["selected_iter"], color="#d6532a", lw=1, ls="--")
    fig.suptitle(ARM_LABELS.get(arm, arm), fontsize=11)
    fig.tight_layout()
    _savefig(fig, f"training_curves_{arm}")


def _curve(ax, xs, sweep, k, scale, col, marker, label, block=None):
    get = (lambda x: sweep[x][block][k]) if block else (lambda x: sweep[x][k])
    a = np.array([get(x)["mean"] for x in sweep]) / scale
    ci = np.array([get(x)["ci95"] for x in sweep]) / scale
    ax.plot(xs, a, color=col, lw=2, marker=marker, ms=3.5, label=label)
    ax.fill_between(xs, a - ci, a + ci, color=col, alpha=0.15)


def plot_eval():
    """change_response.png and change_inference.png from the evaluation."""
    summary, ev = _load("eval_summary.json"), _load("eval.json")
    plt = _pyplot("evaluation figures")
    if summary is None or plt is None:
        return
    arms = summary["arms"]
    first = arms[ARM] if ARM in arms else next(iter(arms.values()))
    xs = np.array([float(x) for x in first["sweep"]])
    fig, axes = plt.subplots(1, 4, figsize=(21, 4.8))
    fig.patch.set_facecolor(PLOT_SURFACE)
    panels = (("score", 1e7, "net production Π (×1e7, higher is better)"),
              ("burden", 1.0, "violation burden B (lower is better)"),
              ("post_feed", 1.0, "mean LF feed after the change"),
              ("post_discharge", 1.0, "mean discharge after the change"))
    for ax, (k, scale, title) in zip(axes, panels):
        _style_ax(ax)
        _shade_support(ax)
        if ARM in arms:
            sweep = arms[ARM]["sweep"]
            _curve(ax, xs, sweep, k, scale, ADAPTIVE, "o",
                   f"{ARM_LABELS[ARM]}, z inferred")
            if k in sweep[next(iter(sweep))].get("frozen", {}):
                _curve(ax, xs, sweep, k, scale, FROZEN, "s",
                       f"{ARM}, z frozen at onset", block="frozen")
        if ARM_UNAWARE in arms:
            _curve(ax, xs, arms[ARM_UNAWARE]["sweep"], k, scale, UNAWARE, "^",
                   ARM_LABELS[ARM_UNAWARE])
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("downstream draw after the change, m (× nominal)")
    if ev is not None:
        tw = axes[0].twinx()
        for j, (_, col, _lab) in enumerate(CASES, start=1):
            tw.hist([d[j] for d in ev["draws"]], bins=20, color=col,
                    alpha=0.18, zorder=0)
        tw.set_yticks([])
        tw.set_ylabel("evaluation draws", fontsize=8)
    axes[0].legend(fontsize=8, loc="lower left")
    fig.suptitle("Both arms against the change's magnitude (paired sweep on "
                 "every evaluation task, 95% CIs)", fontsize=11)
    fig.tight_layout()
    _savefig(fig, "change_response")

    if ev is None:
        return
    names = [b[0] for b in ev["branches"]]
    frozen = [b[2] for b in ev["branches"]]
    fig, (ax_s, ax_t) = plt.subplots(1, 2, figsize=(12, 4.8))
    fig.patch.set_facecolor(PLOT_SURFACE)
    _style_ax(ax_s)
    _shade_support(ax_s)
    _style_ax(ax_t)
    lo, hi = np.inf, -np.inf
    hours = first["decode_after_h"]
    xt = np.arange(len(hours))
    for arm, rows in ev["rows"].items():
        mk, ls = ("o", "-") if arm == ARM else ("^", "--")
        for case, col, lab in CASES:
            k = next(j for j, (n, f) in enumerate(zip(names, frozen))
                     if n == case and not f)
            m = np.array([r[k]["m"] for r in rows])
            dec = np.array([r[k]["decoded"][-1] for r in rows])
            ax_s.scatter(m, dec, s=14, color=col, marker=mk,
                         alpha=1.0 if arm == ARM else 0.5,
                         label=f"{arm}: {lab}")
            lo, hi = min(lo, m.min(), dec.min()), max(hi, m.max(), dec.max())
            y = [d["mean"] for d in arms[arm][case]["decode_mae"]]
            ax_t.plot(xt, y, color=col, marker=mk, ls=ls, lw=2,
                      label=f"{arm}: {lab}")
    ax_s.plot((lo - 0.05, hi + 0.05), (lo - 0.05, hi + 0.05), color="#666", lw=0.8)
    ax_s.set_xlabel("true m")
    ax_s.set_ylabel("aux head's decoded m at episode end")
    ax_s.set_title("inference of the change", fontsize=10)
    ax_s.legend(fontsize=7)
    ax_t.set_xticks(xt, [f"+{h} h" if h != "end" else "end" for h in hours])
    ax_t.set_ylabel("mean |decoded m - m|")
    ax_t.set_title("decoding error after the onset", fontsize=10)
    ax_t.legend(fontsize=7)
    fig.tight_layout()
    _savefig(fig, "change_inference")


def plot_all():
    for arm in (ARM, ARM_UNAWARE):
        plot_training(arm)
    plot_eval()
