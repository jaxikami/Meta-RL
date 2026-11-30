"""The known change: its magnitude distributions and its fault schedule."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from five_reactor.config import (CHANGE_KIND, CHANGE_ONSET_FRAC, CHANGE_MEAN,
                                 CHANGE_TRAIN_SD, CHANGE_TRAIN_CLIP,
                                 CHANGE_EVAL_SD_SCALE, CHANGE_STRUCT_OFFSET,
                                 SUPPORT_SD)


def change_onset(horizon=600):
    """Inner step at which the change acts (hour 300 of 600)."""
    return int(round(CHANGE_ONSET_FRAC * horizon))


def sample_magnitude(rng):
    """One training magnitude m ~ N(CHANGE_MEAN, CHANGE_TRAIN_SD), clipped."""
    return float(np.clip(rng.normal(CHANGE_MEAN, CHANGE_TRAIN_SD),
                         *CHANGE_TRAIN_CLIP))


def sample_eval_magnitudes(rng):
    """One task's (parameter-uncertainty, structural-error) magnitudes.

    Both share one standard-normal draw, cut at 3 SD like training's. The
    parameter case scales the training SD by c ~ U(CHANGE_EVAL_SD_SCALE);
    the structural case keeps the training SD and adds CHANGE_STRUCT_OFFSET.
    """
    eps = float(np.clip(rng.standard_normal(), -3.0, 3.0))
    c = float(rng.uniform(*CHANGE_EVAL_SD_SCALE))
    return (CHANGE_MEAN + c * CHANGE_TRAIN_SD * eps,
            CHANGE_MEAN + CHANGE_TRAIN_SD * eps + CHANGE_STRUCT_OFFSET)


def change_schedule(magnitude, horizon=600):
    """The change as a fault schedule: a step of ``magnitude`` at the onset."""
    return [(CHANGE_KIND, change_onset(horizon), float(magnitude), None, None)]


def in_support(magnitude):
    """Whether ``magnitude`` lies within SUPPORT_SD training SDs of the mean."""
    return abs(float(magnitude) - CHANGE_MEAN) <= SUPPORT_SD * CHANGE_TRAIN_SD + 1e-12
