"""Colours and helpers every figure shares."""

# ─── Standard Library ──────────────────────────────────────────────────────────
import os

# ─── Third-Party ───────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ─────────────────────────────────────────────────────────────────────
from metarl.training import config as cfg

ARM_COLORS = {"saferl": "#1baf7a", "meta": "#2a78d6"}
PLOT_INK, PLOT_INK2, PLOT_GRID = "#0b0b0b", "#52514e", "#d8d7d2"
PLOT_SURFACE = "#fcfcfb"
PLOT_NEUTRAL = "#b4b3ad"


def _pyplot(what=""):
    """matplotlib.pyplot on the Agg backend, or None if unavailable."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception as exc:                             # pragma: no cover
        print(f"[plot] {what + ' ' if what else ''}skipped: {exc}")
        return None


def _savefig(fig, stem):
    """Write ``fig`` to PLOT_DIR/<stem>.png and close it."""
    import matplotlib.pyplot as plt
    os.makedirs(cfg.PLOT_DIR, exist_ok=True)
    fig.savefig(os.path.join(cfg.PLOT_DIR, f"{stem}.png"), dpi=150)
    plt.close(fig)


def _style_ax(ax):
    """Shared axis styling."""
    ax.set_facecolor(PLOT_SURFACE)
    ax.grid(axis="y", alpha=0.5, color=PLOT_GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_INK2, labelsize=9)


def _ink_on(fill):
    """Ink or white, whichever reads on a bar of colour ``fill``."""
    from matplotlib.colors import to_rgb
    r, g, b = to_rgb(fill)
    return "#ffffff" if 0.2126 * r + 0.7152 * g + 0.0722 * b < 0.45 else PLOT_INK


def _moving_average(y, window):
    """Centered moving average that shrinks at the edges and skips NaNs."""
    y = np.asarray(y, dtype=float)
    # np.convolve(mode="same") returns max(len(y), window) samples, so a log
    # shorter than the window (an early-stopped run) must clamp it.
    window = min(int(window), y.size)
    if window <= 1 or y.size == 0:
        return y
    ok = np.isfinite(y)
    k = np.ones(window)
    num = np.convolve(np.where(ok, y, 0.0), k, mode="same")
    den = np.convolve(ok.astype(float), k, mode="same")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / den, np.nan)
