"""Every setting of the main study, grouped by what it controls.

The faults are in ``fault_config``. ``PLANT_*`` environment variables override
some settings (README). Why a value was chosen, with the measurements behind
it, is in ``docs/design_notes.md``.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.layout import (LOT_TITER_PRIV_CHANNELS, ETHANOL_CHANNELS,
                               GLUCOSE_CHANNELS, CELL_CHANNELS,
                               FURFURAL_CHANNELS)
from metarl.env.pomdp import POMDP_MODE

SEED = int(os.environ.get("PLANT_SEED", 0))

# ─── Output folders ───────────────────────────────────────────────────────────
RUN_TAG = os.environ.get("PLANT_RUN_TAG", "")
# five_reactor/ sets this to keep its outputs in its own folder.
OUTPUT_ROOT = os.environ.get("PLANT_OUTPUT_ROOT", "")
POLICY_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "policy", RUN_TAG))
LOG_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "results", "log", RUN_TAG))
PLOT_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "results", "plot", RUN_TAG))

# ─── Training loop ────────────────────────────────────────────────────────────
META_ITERATIONS = int(os.environ.get("PLANT_META_ITERS", 4000))
COLLECT_EPISODES_PER_ITER = 3
# meta collects more episodes and trains its encoder less often, so that the
# encoder does not memorise the stored episodes.
META_COLLECT_EPISODES_PER_ITER = 9
META_ENCODER_UPDATE_EVERY = 3
UPDATES_PER_ITER = 25
# The replay buffer is split into this many parts; one update draws
# META_BATCH parts and BATCH_SIZE transitions from each.
N_TRAIN_TASKS = 12
META_BATCH = 4
BATCH_SIZE = 512
MIN_BUFFER = 256
WARMUP_EPISODES_PER_TASK = 3
# Steps the encoder looks back in training. Must exceed an episode (120).
CONTEXT_SIZE = 128
# Run training episodes in the worker processes while the GPU updates.
COLLECT_IN_WORKERS = os.environ.get("PLANT_COLLECT_WORKERS", "1") != "0"

# ─── Reward and constraint prices ─────────────────────────────────────────────
NORMALIZE_REWARDS = True
REWARD_SCALE = 1.0
RESET_LAMBDAS_PER_EPISODE = True
# Highest price (Lagrange multiplier) of a constraint. At the plant's own cap
# of 2.0, training on faults collapsed.
LAGRANGE_MAX = float(os.environ.get("PLANT_LAGRANGE_MAX", 0.5))

# ─── Shield (metarl/apn) ──────────────────────────────────────────────────────
# Weights of the shield's two terms in the actor's loss.
APN_PENALTY_WEIGHT = 0.01
APN_SAFETY_GRAD_WEIGHT = 1.0
# KineticNet is refreshed every APN_REFINE_EVERY x APN_REFINE_EPISODES
# training episodes.
APN_REFINE_EVERY = 5
APN_REFINE_EPISODES = 10
# Adjust the safety margins during an episode.
APN_ADAPTATION = True
# Processes that label KineticNet's training data (0: one per CPU).
APN_DATA_WORKERS = int(os.environ.get("PLANT_APN_WORKERS", 0))

# ─── Networks (the same for every arm; a change invalidates checkpoints) ──────
USE_FILM = True
NET_ACTOR_HIDDEN = 256
NET_CRITIC_HIDDEN = 1024
NET_CRITIC_TOKEN_HIDDEN = 256
NET_MIXER_LAYERS = 2            # attention between reactors in the critics
NET_MIXER_HEADS = 4
NET_HISTORY_HIDDEN = 256        # GRU over each reactor's past
NET_HISTORY_LAYERS = 2
NET_HISTORY_ATTN_DIM = 64
NET_HISTORY_ATTN_HEADS = 4
NET_HISTORY_SKIP = 128
NET_DEPTH = 3
NET_LAYER_NORM = True
NET_RESIDUAL = True
NET_OBS_NORM = True
NET_ENCODER_LAYER_NORM = True
NET_ENCODER_HIDDEN = 128
NET_HEAD_HIDDEN = 128
NET_WEIGHT_DECAY = 1e-2

# ─── Learning z ───────────────────────────────────────────────────────────────
META_ENCODER_LR = 5e-4
# Weight of the penalty that keeps z compact, reached after KL_ANNEAL_ITERS.
META_KL_LAMBDA = 0.05
KL_ANNEAL_ITERS = 150
# z must predict the true plant parameters (AUX_WEIGHT), the hidden states
# below and the fault kind (META_FAULT_CLS_WEIGHT). These targets exist only
# in simulation.
AUX_WEIGHT = 10.0
AUX_SAMPLE_FRAC = 0.1
# (channel of the privileged state, centre, scale): each lot's mean titer.
META_AUX_STATE_TARGETS = tuple((c, 0.35, 0.2) for c in LOT_TITER_PRIV_CHANNELS)
META_FAULT_CLS_WEIGHT = 1.0
# The critics' loss does not train the encoder.
META_CRITIC_DETACH_Z = True

# ─── Adaptation gate ──────────────────────────────────────────────────────────
GATE_LOSS_WEIGHT = 1.0
GATE_SHARPNESS = 4.0
GATE_INIT_BIAS = -4.0           # starts almost shut
# In training the gate is held open, so meta's actor practises at every step.
META_TRAIN_GATE_OPEN = True
# Open the gate only for fault kinds where meta beat saferl on the last
# held-out checks.
META_GATE_BY_KIND = True

# ─── meta's actor ─────────────────────────────────────────────────────────────
ALPHA_MIN = 0.15                # least exploration (SAC temperature)
META_EXPLORE_NOISE_BETA = 1.0   # exploration noise that varies slowly (pink)
# Iterations before the actor starts to learn.
META_ACTOR_WARMUP_ITERS = 300
# Train only the actor's response to z (its FiLM weights), so that meta
# equals saferl at z = 0.
META_Z_ONLY_ADAPT = True
# The actor reads the mean of z, not a random sample.
META_ACTOR_Z_MEAN = True
# Weight of a step without a fault in the actor's loss (with a fault: 1).
META_ACTOR_NOMINAL_WEIGHT = 0.25
# Pull of the FiLM weights toward zero, i.e. toward saferl.
META_FILM_DECAY = 1.0

# ─── Evolution strategies for the FiLM weights (es.py) ────────────────────────
# After the warm-up, learn the FiLM weights from paired simulations.
META_ACTOR_ES = True
META_ES_ITERS = 400
META_ES_SUBSPACE = 256          # random directions searched
META_ES_SIGMA = 0.3             # size of a trial change
META_ES_LR = 0.05
META_ES_DECAY = 0.5
META_ES_SCENARIOS = 12          # faults tried per iteration
META_ES_PAIRS = 4               # pairs of trial changes per fault
META_ES_NOMINAL_KEEP = 0.3      # share of the fault-free draws kept

# ─── Held-out checks ──────────────────────────────────────────────────────────
HELDOUT_EVAL_EVERY = 10
HELDOUT_WARMUP_EVAL_EVERY = 50
HELDOUT_EVAL_TASKS = 14
HELDOUT_TASK_SEED = 777
# Plus the tasks most likely to overflow, picked from this many draws.
HELDOUT_CORNER_TASKS = 2
HELDOUT_CORNER_SEED = 31337
HELDOUT_CORNER_CANDIDATES = 512
HELDOUT_Z_MODE = "mean"
# One worker process per task.
HELDOUT_WORKERS = int(os.environ.get(
    "PLANT_HELDOUT_WORKERS",
    min(HELDOUT_EVAL_TASKS + HELDOUT_CORNER_TASKS, os.cpu_count() or 2)))
# (fault, size, reactor). Sizes differ from the final test's. "rotate": task k
# has the fault on reactor k % N_REACTORS.
HELDOUT_DISTURBANCES = (
    ("leak", 0.008, "rotate"),
    ("feed_gain", 1.40, "rotate"),
    ("feed_conc", 0.55, None),
    ("disturb_kinetics_decay", 0.17, "rotate"),
    ("toxin_spike", 5.0, "rotate"),
    ("cell_viability", 0.55, "rotate"),
    ("contamination", 0.0012, "rotate"),
    ("downstream_rate", 0.60, None),
    ("turnaround_delay", 3.5, None),
    ("storage_capacity", 0.88, None),
    ("cooling_capacity", 0.82, None),
)
HELDOUT_DISTURB_WEIGHT = 0.5    # share of the faulted checks in the score

# ─── Choosing the best checkpoint ─────────────────────────────────────────────
# Most violation events per episode, on average and in the worst
# SELECT_TAIL_FRAC of the episodes.
SELECT_MAX_VIOL = 3.0
SELECT_MAX_TAIL_VIOL = 10.0
SELECT_TAIL_FRAC = 0.2
SELECT_VIOL_WEIGHT = 1.0
# Checks are ranked by the average score of the last few.
SELECT_SMOOTH_CHECKS = 5
# Faults whose checks must pass the limits on their own: the ones the online
# measurements show.
GATE_FAULT_KINDS = ("leak", "feed_gain", "downstream_rate")

# ─── Early stopping (patience counts held-out checks) ─────────────────────────
EARLY_STOP_ENABLED = True
EARLY_STOP_MIN_ITERS = 20
EARLY_STOP_PATIENCE = int(os.environ.get("PLANT_EARLY_STOP_PATIENCE", 50))
EARLY_STOP_MIN_REL_DELTA = 1e-3
EARLY_STOP_REL_FLOOR = 1.0
# A plateau cannot stop a run earlier than this: iterations after the actor's
# warm-up for a warm-started arm, total iterations for one from scratch.
META_MIN_ACTOR_ITERS = int(os.environ.get("PLANT_META_MIN_ACTOR_ITERS", 1000))
SCRATCH_MIN_ITERS = int(os.environ.get(
    "PLANT_SCRATCH_MIN_ITERS", META_ACTOR_WARMUP_ITERS + META_MIN_ACTOR_ITERS))
# A collapse stops a run at any time.
EARLY_STOP_DIVERGE_FACTOR = 5.0
EARLY_STOP_DIVERGE_VIOL_FLOOR = 15.0
EARLY_STOP_DIVERGE_REL_DROP = 0.5
EARLY_STOP_DIVERGE_PATIENCE = 12
EARLY_STOP_DIVERGE_MIN_CHECKS = 15
# Hours after which a run saves and stops (0: no limit).
TIME_BUDGET_H = float(os.environ.get("PLANT_TIME_BUDGET_H", 0))

# ─── Final evaluation ─────────────────────────────────────────────────────────
EVAL_EPISODES = int(os.environ.get("PLANT_EVAL_EPISODES", 100))
EVAL_WORKERS = int(os.environ.get("PLANT_EVAL_WORKERS", os.cpu_count() or 1))
EVAL_Z_MODE = "mean"
EVAL_CHECKPOINT = os.environ.get("PLANT_EVAL_CHECKPOINT", "best")
if EVAL_CHECKPOINT not in ("best", "final"):
    raise ValueError(f"PLANT_EVAL_CHECKPOINT must be 'best' or 'final', "
                     f"got {EVAL_CHECKPOINT!r}")
# Every arm is tested through this arm's shield, so that the comparison
# measures the agents and not their shields ("none": each arm its own).
EVAL_SHARED_SHIELD = os.environ.get("PLANT_EVAL_SHARED_SHIELD", "saferl")
EVAL_SHARED_SHIELD = None if EVAL_SHARED_SHIELD == "none" else EVAL_SHARED_SHIELD

# Constraint ids of metarl/env/safe.py.
CONSTRAINT_NAMES = {
    1: "overflow",
    2: "underflow",
    3: "storage_overflow",
    4: "storage_underflow",
    5: "instability",
    6: "mass_balance",
    7: "harvest_titer",
    8: "product_purity",
    9: "heat_load",
}
# The ones that measure how far past the limit the plant is.
DEPTH_CONSTRAINTS = (1, 2, 3, 4, 7, 8, 9)

# ─── z test (z_informativeness.py): the least values that pass ────────────────
Z_INFORM_MIN_SNR = 1.0
Z_INFORM_MIN_ACTION_DELTA = 1e-3
Z_INFORM_MIN_PRIOR_SENS = 1e-2
Z_INFORM_MIN_METRIC_SPREAD = 0.05
Z_INFORM_EPISODES = 12
Z_INFORM_PROBE_STATES = 24
# Faults that cost saferl something, so there is something to win back.
Z_INFORM_DISTURBANCES = (
    ("leak", 0.010, "rotate"),
    ("disturb_kinetics_decay", 0.20, "rotate"),
    ("toxin_spike", 6.50, "rotate"),
    ("feed_conc", 0.40, None),
    ("storage_capacity", 0.90, None),
    ("cooling_capacity", 0.80, None),
)

# ─── Partly hidden plant (PLANT_POMDP=1): everything that differs ─────────────
# saferl never saw missing or late readings, so here meta's whole actor learns
# from the critics, and the encoder is larger. z itself is also wider
# (LATENT_DIM in metarl/agent/common.py).
if POMDP_MODE:
    NET_ENCODER_HIDDEN = 256
    NET_HEAD_HIDDEN = 256
    META_KL_LAMBDA = 0.02
    AUX_WEIGHT = 15.0
    # z must also predict the concentrations the sensors hide or delay.
    META_AUX_STATE_TARGETS += (
        tuple((c, 0.35, 0.25) for c in ETHANOL_CHANNELS)
        + tuple((c, 0.25, 0.25) for c in GLUCOSE_CHANNELS)
        + tuple((c, 0.30, 0.20) for c in CELL_CHANNELS)
        + tuple((c, 0.10, 0.20) for c in FURFURAL_CHANNELS))
    META_ACTOR_NOMINAL_WEIGHT = 0.15
    META_Z_ONLY_ADAPT = False
    META_GATE_BY_KIND = False
    META_ACTOR_ES = False
