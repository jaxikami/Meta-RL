"""Settings of the five-reactor sub-study (everything else is metarl's)."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
import five_reactor  # noqa: F401  (selects the layout before metarl loads)
from metarl.training.config import EVAL_EPISODES, LOG_DIR, PLOT_DIR  # noqa: F401

ARM = "meta5"

# ─── The known change ─────────────────────────────────────────────────────────
# The tank's downstream draw (1.5 t/h at m = 1) steps to m x nominal at the
# episode's midpoint. Kind and onset are known; m is not. The draw is the
# change the observation shows soonest: the storage level is a channel and the
# agent knows its own discharges, so m is in the level's slope within a few
# steps. The right answer to it is a schedule (start batches sooner and feed
# harder for a larger draw, hold finished batches for a smaller one), which
# the APN's storage heads cannot supply: they only clip discharge.
CHANGE_KIND = "downstream_rate"
CHANGE_ONSET_FRAC = 0.5
CHANGE_MEAN = 1.30
# Training (known to the agent): m ~ N(1.30, 0.08), cut at 3 SD.
CHANGE_TRAIN_SD = 0.08
CHANGE_TRAIN_CLIP = (CHANGE_MEAN - 3 * CHANGE_TRAIN_SD,
                     CHANGE_MEAN + 3 * CHANGE_TRAIN_SD)
# Evaluation has two cases, drawn from one standard normal per task so they
# differ only in the offset:
#   parameter uncertainty   m ~ N(1.30, n x 0.08), n ~ U(0.7, 1.3) per task:
#                           the spread the agent was told is off by up to 30%.
#   structural model error  the same draw + DELTA: the draw's mean itself is
#                           wrong, which no spread in the training model allows.
# DELTA = +0.30 (3.75 training SDs) puts the mean at 1.60, where calibration
# shows the schedule tuned at 1.30 losing ~90% of its post-change production
# (README, headroom table) while the plant can still serve the draw.
CHANGE_EVAL_SD_SCALE = (0.7, 1.3)
CHANGE_STRUCT_OFFSET = 0.30
# A magnitude within SUPPORT_SD training SDs of the mean is "in support".
SUPPORT_SD = 2.0

# ─── Training and selection ───────────────────────────────────────────────────
# Weight of the downstream-draw entry in the aux regression of the task
# descriptor (every other entry 1). Unweighted, it is one of 31 targets, and
# within training its spread after the change is (0.08 / 0.20)^2 = 0.16 in
# standardised units: knowing m was worth ~0.5% of the aux loss over knowing
# only that the change had acted. The Rorqual run's decoded-draw error stayed
# at 0.09-0.10 on the held-out m = 1.15 / 1.30 / 1.45, which a constant 1.30
# scores (0.10). 30 makes that spread count about as much as all the other
# entries together. A first guess, not tuned.
AUX_DRAW_WEIGHT = float(os.environ.get("PLANT_FIVE_AUX_DRAW_WEIGHT", 30.0))
# Held-out magnitudes, inside the training distribution (mean, +-1.9 SD), so
# selection never sees the evaluation's tails.
HELDOUT_MAGNITUDES = (1.15, 1.30, 1.45)
# The three-reactor gate (3 mean / 12 worst-episode events) scaled by 5/3.
SELECT_MAX_VIOL = 5.0
SELECT_MAX_WORST_VIOL = 20.0
EARLY_STOP_PATIENCE = int(os.environ.get("PLANT_EARLY_STOP_PATIENCE", 50))

# ─── Evaluation ───────────────────────────────────────────────────────────────
EVAL_ID_SEED = 12345
# Per-episode magnitude draws, independent of the task draws.
EVAL_CHANGE_SEED = 4242
# A sweep over m on every evaluation task, from the same pre-change prefix.
EVAL_SWEEP = tuple(np.round(np.arange(0.6, 2.01, 0.1), 2))
