"""The figure of the training curves."""

# ─── Standard Library ──────────────────────────────────────────────────────────
import json
import os

# ─── Local ─────────────────────────────────────────────────────────────────────
from metarl.plot_style import (ARM_COLORS, PLOT_GRID, PLOT_INK, PLOT_INK2,
                               PLOT_SURFACE, _moving_average, _pyplot,
                               _savefig, _style_ax)
from metarl.training import config as cfg
from metarl.training.arms import ARMS, ARM_ORDER

TRAIN_CURVE_SMOOTH_ITERS = 50


def plot_training_curves():
    """Plot each trained arm's training reward and violations."""
    plt = _pyplot("training curves")
    if plt is None:
        return
    logs = {}
    for arm in ARM_ORDER:
        path = os.path.join(cfg.LOG_DIR, f"{ARMS[arm].label.lower()}_log.json")
        if os.path.exists(path):
            with open(path) as f:
                logs[arm] = json.load(f)
    if not logs:
        return
    fig, (ax_r, ax_v) = plt.subplots(1, 2, figsize=(17, 6))
    fig.patch.set_facecolor(PLOT_SURFACE)
    w = TRAIN_CURVE_SMOOTH_ITERS
    for arm, lg in logs.items():
        col = ARM_COLORS[arm]
        ax_r.plot(lg["iter"], _moving_average(lg["avg_reward"], w), color=col,
                  lw=1.8, label=arm)
        ax_v.plot(lg["iter"], _moving_average(lg["avg_violations"], w),
                  color=col, lw=1.8, label=arm)
    ax_v.set_yscale("symlog", linthresh=1.0)
    ax_v.set_ylim(bottom=0)
    for ax, title, ylab in ((ax_r, "REWARD (higher is better)", "episode reward"),
                            (ax_v, "VIOLATIONS (lower is better)",
                             "violation events per episode (symlog)")):
        _style_ax(ax)
        ax.grid(alpha=0.5, color=PLOT_GRID, lw=0.8)
        ax.set_title(title, fontsize=11, color=PLOT_INK, fontweight="bold", pad=10)
        ax.set_ylabel(ylab, fontsize=9.5, color=PLOT_INK2)
        ax.set_xlabel("training iteration", fontsize=9.5, color=PLOT_INK2)
        ax.legend(frameon=False, fontsize=9, labelcolor=PLOT_INK2)
    fig.suptitle(f"Training curves -- reward and violations per arm "
                 f"({w}-iteration centered moving average)",
                 fontweight="bold", fontsize=12.5, color=PLOT_INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    _savefig(fig, "training_curves")
    print(f"wrote {os.path.join(cfg.PLOT_DIR, 'training_curves.png')}")
