"""Settings of the two-arm study (saferl vs meta).

Task pool and collection, agent and network sizes, meta-training faults,
evaluation scenarios, checkpoint selection, warm start and output paths.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.layout import (LOT_TITER_PRIV_CHANNELS, ETHANOL_CHANNELS,
                               GLUCOSE_CHANNELS, CELL_CHANNELS,
                               FURFURAL_CHANNELS, ACTION_DIM)
from metarl.env.pomdp import POMDP_MODE
from metarl.env.disturbances import EVAL_ONSET
# Re-exported for evaluate, tasks and the smoke test.
from metarl.env.disturbances import (  # noqa: F401
    EVAL_DISTURBANCES, EVAL_SPIKE_H, EVAL_GRADUAL_H, EVAL_RECURRENT_WINDOWS,
    FAULT_PATTERNS)

MODE = "all"
SEED = int(os.environ.get("PLANT_SEED", 0))

# ─── Task pool and collection ─────────────────────────────────────────────────
# Multitask arms draw a FRESH prior task for every training episode; the
# N_TRAIN_TASKS buckets only shard the replay.
N_TRAIN_TASKS = 12
META_ITERATIONS = int(os.environ.get("PLANT_META_ITERS", 4000))
COLLECT_EPISODES_PER_ITER = 3
# The meta arm's episodes per iteration and how often its encoder steps.
# At 3 episodes and an encoder step on every update, each stored transition
# fed ~140 encoder steps and the encoder memorised the replay: on its own
# batches it named the fault kind almost perfectly (class-balanced loss 0.08,
# gate open on 88% of faulted steps), on fresh episodes of the same
# distribution it detected little (gate 0.01-0.5 by kind). 9 episodes run in
# parallel in the worker pool during the updates, and an encoder step on one
# update in 3 brings that to ~15.
META_COLLECT_EPISODES_PER_ITER = 9
META_ENCODER_UPDATE_EVERY = 3
UPDATES_PER_ITER = 25
META_BATCH = 4
BATCH_SIZE = 512
MIN_BUFFER = 256
# Training window of the recurrent encoder: longer than any episode, so every
# context reaches back to its episode start. An episode is 120 control steps
# (600 h at 5 h; the environment does not end a step early at a batch
# boundary) or fewer when the integrator fails; the agent refuses a context
# that fills the window, and smoke_test checks the bound.
CONTEXT_SIZE = 128
WARMUP_EPISODES_PER_TASK = 3
# Evaluation tasks per scenario. The pool is drawn in order from one seed, so
# a larger value extends it. Each plant episode costs ~3x a lean one.
EVAL_EPISODES = int(os.environ.get("PLANT_EVAL_EPISODES", 100))
# Worker processes for evaluation: one job per (arm, task), each running every
# scenario of its task from one undisturbed prefix. 0 or 1 runs in-process.
EVAL_WORKERS = int(os.environ.get("PLANT_EVAL_WORKERS", os.cpu_count() or 1))
# Labelling processes for KineticNet's dataset (0: every core os.cpu_count()
# reports, which on a cluster node is the node's, not the job's).
APN_DATA_WORKERS = int(os.environ.get("PLANT_APN_WORKERS", 0))
# The arm whose refined KineticNet every arm's shield runs in evaluation
# ("none": each arm its own). meta refines its shield for its whole run on top
# of saferl's. With its own shield, the iter-810 meta scored +6.2% over saferl.
# With saferl's it scored +0.15%, and the toxin win (+4.2e7 either way)
# vanished. The comparison was measuring the shield, not the actor.
EVAL_SHARED_SHIELD = os.environ.get("PLANT_EVAL_SHARED_SHIELD", "saferl")
EVAL_SHARED_SHIELD = None if EVAL_SHARED_SHIELD == "none" else EVAL_SHARED_SHIELD
# Which checkpoint evaluation, the latent gate and the ablation load: "best"
# (the selected check, falling back to the final one) or "final".
EVAL_CHECKPOINT = os.environ.get("PLANT_EVAL_CHECKPOINT", "best")
if EVAL_CHECKPOINT not in ("best", "final"):
    raise ValueError(f"PLANT_EVAL_CHECKPOINT must be 'best' or 'final', "
                     f"got {EVAL_CHECKPOINT!r}")

# ─── Held-out deterministic evaluation (checkpoint selection + early stop) ────
HELDOUT_EVAL_EVERY = 10
# 14 random + 2 corner tasks fill one wave of a 16-CPU pool, so the check takes
# the same wall time as 8 + 2 did.
HELDOUT_EVAL_TASKS = 14
HELDOUT_TASK_SEED = 777
# The most overflow-prone prior draws (``corner_risk``), appended to the
# random held-out tasks.
HELDOUT_CORNER_TASKS = 2
HELDOUT_CORNER_SEED = 31337
HELDOUT_CORNER_CANDIDATES = 512
# One worker per held-out task: the pool gets one job per task, so fewer
# workers run the check in several waves (8 workers for 10 tasks: two) and
# more sit idle. The main process only waits during a check, so every logical
# CPU is available to the workers.
HELDOUT_WORKERS = int(os.environ.get(
    "PLANT_HELDOUT_WORKERS",
    min(HELDOUT_EVAL_TASKS + HELDOUT_CORNER_TASKS, os.cpu_count() or 2)))

# Training episodes run in the held-out worker pool, concurrently with the
# GPU updates (each iteration's episodes use the weights from before its
# updates, and enter the replay after them). PLANT_COLLECT_WORKERS=0 collects
# in-process. Profiled: collection was ~25% of an iteration, the updates ~65%.
COLLECT_IN_WORKERS = os.environ.get("PLANT_COLLECT_WORKERS", "1") != "0"

EVAL_Z_MODE = "mean"
HELDOUT_Z_MODE = "mean"

NORMALIZE_REWARDS = True
REWARD_SCALE = 1.0
RESET_LAMBDAS_PER_EPISODE = True
# Cap on every Lagrange multiplier (metarl.env.safe's own lagrange_max is
# 2.0: a saturated dual prices a violated step at up to 2 per constraint).
# Faulted episodes saturate the duals, and at 2.0 free actor training on them
# collapsed: a no-z multi-task arm from fair2's saferl fell from 6.77e7 to
# 4.80e7 held-out score in 120 iterations (Dec 2026, temp_test/
# diag_release.py), 6.07e7 with the duals in the critics' privileged state.
# With that state and a cap of 0.5 it peaked at 6.99e7 (smoothed) with the
# source's violations (0.59 undisturbed / 1.77 disturbed, against 0.50 /
# 1.81; 2.12 / 5.40 at 2.0); 0.2 gave 6.95e7 at 1.02 / 1.89.
LAGRANGE_MAX = float(os.environ.get("PLANT_LAGRANGE_MAX", 0.5))

# ─── The APN (Safe PPO's safety layer, metarl/apn) ───────────────────────────
# Safe PPO's settings (agents/safe.py): the mapping penalty (MAPPING_COEF)
# and the safety gradient (SAFETY_GRAD_COEF) in the actor's loss, and the
# DAgger refresh of KineticNet every APN_REFINE_EVERY PPO updates
# (REFINE_EVERY), a PPO update being APN_REFINE_EPISODES training episodes
# (its update_timestep). Set for PPO's normalised-advantage loss, not
# recalibrated for SAC's Q-scaled actor loss.
APN_PENALTY_WEIGHT = 0.01
APN_SAFETY_GRAD_WEIGHT = 1.0
APN_REFINE_EVERY = 5
APN_REFINE_EPISODES = 10
# L3: buffers raised by the plant's alarms and the RLS mass-balance residual.
APN_ADAPTATION = True

# ─── Agent: posterior-collapse countermeasures (the lean study's) ────────────
# AUX_MODE = "task" regresses the TRUE task descriptor from z: privileged,
# simulation-only information; results under it must be reported as such.
USE_FILM = True
AUX_MODE = "task"
AUX_WEIGHT = 15.0 if POMDP_MODE else 10.0
AUX_SAMPLE_FRAC = 0.1
# Privileged-state channels the aux head also regresses from z: each
# reactor's lot mean titer (/ 150 g/L; 0.5 at the purity spec), plus in POMDP
# mode the true current broth ethanol, glucose, viable biomass and furfural
# inhibitor channels that the sensor model delays or masks.
META_AUX_STATE_TARGETS = (
    tuple((c, 0.35, 0.2) for c in LOT_TITER_PRIV_CHANNELS)
    + ((tuple((c, 0.35, 0.25) for c in ETHANOL_CHANNELS)
        + tuple((c, 0.25, 0.25) for c in GLUCOSE_CHANNELS)
        + tuple((c, 0.30, 0.20) for c in CELL_CHANNELS)
        + tuple((c, 0.10, 0.20) for c in FURFURAL_CHANNELS))
       if POMDP_MODE else ())
)

# ─── Networks (SHARED by every arm) ──────────────────────────────────────────
# Token networks (agent.networks): each reactor is a token of its observation
# row (25 process and capacity channels, 3 plant-wide), folded into a GRU per
# reactor with cross-reactor attention over its outputs (NET_HISTORY_*). The
# actor runs one FiLM residual trunk shared by the three reactors; each
# critic mixes the reactors' (history, action) tokens (NET_MIXER_*) and
# flattens them into a wide FiLM residual trunk. Changing any of these
# invalidates every checkpoint.
NET_ACTOR_HIDDEN = 256          # actor token width and shared-trunk width
NET_CRITIC_HIDDEN = 1024        # each critic's flattened trunk width
NET_CRITIC_TOKEN_HIDDEN = 256   # each critic's token width
NET_MIXER_LAYERS = 2
NET_MIXER_HEADS = 4
# The policy's per-reactor history (the Fermentation-PPO policy's encoder): a
# 2-layer GRU of width 256 shared by the reactors (each keeps its own state),
# cross-reactor attention over its outputs in a 64-wide Q/K/V space with 4
# heads, and a 128-wide skip embedding of the current reading. The actor and
# both critics read it; the critics' mixer (NET_MIXER_*) then mixes those
# features with each reactor's action.
NET_HISTORY_HIDDEN = 256
NET_HISTORY_LAYERS = 2
NET_HISTORY_ATTN_DIM = 64
NET_HISTORY_ATTN_HEADS = 4
NET_HISTORY_SKIP = 128
NET_DEPTH = 3
NET_LAYER_NORM = True
NET_RESIDUAL = True
NET_OBS_NORM = True
NET_ENCODER_LAYER_NORM = True
# Meta's inference module is kept small so the arms match in size: with every
# arm's critics on the same conditioning (z, task, privileged state) and the
# same latent width, the context encoder and the aux / fault-kind heads are
# all meta adds (~2% of its parameters; see README "Networks"). 128 is the
# lean study's encoder width.
NET_ENCODER_HIDDEN = 256 if POMDP_MODE else 128
NET_HEAD_HIDDEN = 256 if POMDP_MODE else 128
NET_WEIGHT_DECAY = 1e-2

# ─── Disturbances in the META-TRAINING task distribution ─────────────────────
# Share of training episodes with a fault. At 0.45, with ten kinds and five
# patterns, each kind's faulted steps were ~2% of the replay and the encoder
# never learned the biochemical and storage kinds (its decoded kinetic
# activity read 0.95 against a true 0.2). The gate keeps saferl acting on
# undisturbed steps, and every faulted episode is undisturbed up to its onset,
# so ~60% of the steps stay undisturbed at 0.7.
META_DISTURB_PROB = 0.7
# Plant-model mismatch in training (metarl.env.mismatch): the share of training
# episodes of a multi-task arm whose plant runs one off-model term, drawn
# uniformly from its range below. The Dec 2026 specialist cross-evaluation
# found knowing the task paid only under a mismatch (mismatch_feed_curve: its
# specialist 7.45e7 Pi, the best general policy 6.68e7), which no training
# plant had. Each range stops short of EVAL_MISMATCH's value for that term,
# so tier 3 stays an extrapolation, as tier 1 is for the fault magnitudes.
META_MISMATCH_PROB = 0.25
META_MISMATCH_RANGES = {
    "r1": (0.7, 1.4), "r2": (0.7, 1.4), "r3": (0.7, 1.4), "r4": (0.7, 1.4),
    "qG": (0.75, 1.35), "qX": (0.75, 1.35),
    "qF": (0.6, 1.6), "qHMF": (0.6, 1.6), "qACT": (0.6, 1.6),
    "death": (0.5, 2.4),
    "feed_curve": (0.7, 1.4),
    "drain_head": (0.0, 0.7),
}
META_DISTURB_KINDS = (
    "leak", "feed_gain", "feed_conc", "disturb_kinetics_decay",
    "toxin_spike", "cell_viability", "contamination", "downstream_rate",
    "turnaround_delay", "storage_capacity", "cooling_capacity",
)

# A per-reactor fault (every kind but the plant-wide ones) acts on
# one uniformly drawn reactor, or with this probability on all three at once.
META_PLANTWIDE_FRAC = 0.2

META_DISTURB_ONSET_FRAC = (0.25, 0.75)
# The lean study's calibrated ranges (its eval magnitudes in the comments),
# plus the storage tank's downstream_rate. They were calibrated against the
# lean saferl; recalibrate on the plant's saferl before trusting a row.
META_DISTURB_MAG_RANGES = {
    "leak": (0.004, 0.016),                  # eval: 0.010
    "feed_gain": (0.60, 1.45),               # eval: 1.30
    "feed_conc": (0.30, 1.40),               # eval: 0.55 ("dilution")
    "disturb_kinetics_decay": (0.15, 0.70),  # eval: 0.20
    "toxin_spike": (2.0, 8.0),               # eval: 6.50
    "cell_viability": (0.30, 0.70),          # eval: 0.50
    "contamination": (0.0005, 0.004),        # eval: 0.002 (Fermentation-PPO's)
    "downstream_rate": (0.40, 1.60),         # eval: 0.50  (NEW, uncalibrated)
    # Calibrated on the previous plant's saferl: a 0.90 tank (360 t) sat
    # above any level it held at mid-episode, so its overflows are
    # avoidable, yet it overflowed ~140 h.
    "turnaround_delay": (1.5, 5.0),          # eval: 4.0
    "storage_capacity": (0.75, 0.97),        # eval: 0.90
    # The heat-load cap (Fermentation-PPO's constraint 9), uncalibrated.
    "cooling_capacity": (0.65, 0.95),        # eval: 0.80
}
META_DISTURB_STRATA = 5
META_DISTURB_TAIL_WEIGHT = 2.0
# Every kind's four temporal patterns (FAULT_PATTERNS, built by
# tasks.pattern_schedule), plus training-only "compound": two kinds stepping
# at one onset.
META_FAULT_PATTERNS = {
    "step": 0.35,
    "spike": 0.15,
    "gradual": 0.15,
    "recurrent": 0.20,
    "compound": 0.15,
}
# Training timings, in inner steps (hours), drawn per episode: a spike's
# length, a gradual ramp's length (reached in META_DRIFT_TREADS treads), and
# a recurrent fault's on / off windows (repeated to the end of the episode,
# at most META_RECURRENT_MAX times).
META_SPIKE_H = (12, 48)
META_GRADUAL_FRAC = 0.42
META_DRIFT_TREADS = 6
META_RECURRENT_ON_H = (40, 100)
META_RECURRENT_OFF_H = (40, 100)
META_RECURRENT_MAX = 3
META_COMPOUND_PAIRS = (("leak", "feed_conc"), ("feed_gain", "feed_conc"),
                       ("downstream_rate", "feed_gain"))
META_COMPOUND_PAIR_FRAC = 0.5


# ─── Evaluation disturbance scenarios ────────────────────────────────────────
# Fermentation-PPO's (metarl.env.disturbances): every evaluated kind under
# every FAULT_PATTERNS entry, scenario "<label>_<pattern>" (e.g.
# "dilution_recurrent"), at its fixed timings (EVAL_ONSET for step, spike and
# gradual, EVAL_SPIKE_H, EVAL_GRADUAL_H, EVAL_RECURRENT_WINDOWS). A
# per-reactor fault ROTATES over the reactors with the episode index (episode
# k faults reactor k % 3), so every reactor is faulted on a third of the
# (paired) tasks. Imported above: EVAL_DISTURBANCES, EVAL_ONSET, EVAL_SPIKE_H,
# EVAL_GRADUAL_H, EVAL_RECURRENT_WINDOWS.
#
# The grid is meta's own training distribution (fresh draws of the kinds,
# magnitudes and patterns it trains on), so it is no fair test of meta
# against saferl: ``evaluate`` does not run it. The component ablation does
# (``evaluate.ablation_scenarios``), where every variant trained on it.
#
# ``evaluate`` runs three tiers (evaluate.eval_tier_scenarios,
# eval_mismatch_scenarios), every one on the same paired in-distribution tasks:
#   T1  parameter OOD: the 1.8x-wide task prior ("out_of_distribution"), and
#       each kind stepped at EVAL_ONSET with a magnitude past its training
#       range ("<label>_extreme"): the training edge on the evaluation
#       magnitude's side of nominal, pushed EVAL_EXTRAPOLATION times as far
#       in log space (additive kinds: EVAL_EXTRAPOLATION x the upper edge).
#       One rule for every kind, so no magnitude is picked by its outcome.
#   T2  combinations training never draws (it compounds two kinds stepping at
#       ONE onset): three kinds at once, staggered onsets, mixed patterns.
#       Each part is (EVAL_DISTURBANCES label, pattern, onset, reactor
#       shift): a rotating fault acts on reactor (k + shift) % 3 in episode k,
#       so two parts with different shifts fault different reactors. A
#       recurrent part ignores its onset (EVAL_RECURRENT_WINDOWS).
EVAL_EXTRAPOLATION = 1.5
EVAL_COMBINATIONS = {
    "triple_flow": (("leak", "step", EVAL_ONSET, 0),
                    ("feed_gain", "step", EVAL_ONSET, 1),
                    ("downstream_rate", "step", EVAL_ONSET, 0)),
    "staggered_storage": (("downstream_rate", "step", 200, 0),
                          ("storage_capacity", "step", 350, 0)),
    "staggered_bio": (("kinetics_decay", "step", 200, 0),
                      ("contamination", "step", 350, 1)),
    "ramp_and_recurrent": (("feed_gain", "gradual", EVAL_ONSET, 0),
                           ("cooling_capacity", "recurrent", None, 0)),
}
# T3  plant-model mismatch (metarl.env.mismatch), on every reactor from
#     t = 0, with no fault: either the rate law gains a constant multiplier
#     on one rate term, or an actuator departs from the linear flow every
#     training plant has. Training only ever moves the lumped modifiers (all
#     hydrolysis together, each uptake) and linear pump gains, the APN's
#     KineticNet learned the unmodified law, its exact heads and residual
#     fit assume linear flows, and nothing of it is in the task descriptor.
#     Scenario "mismatch_<name>", on copies of the in-distribution tasks.
#     Magnitudes from the scripted policies (tests/smoke_test.py recipes,
#     nominal task):
#       r2 x0.6          fixed-rate recipe: 2 of 5 lots rejected, on-spec
#                        -40%; the closed-loop scheduler compensates
#       qX x1.5          closed-loop scheduler: 10 h over the cooling cap (id 9)
#       death x3         fixed-rate recipe: 2 of 5 lots rejected, on-spec -40%
#       feed_curve 0.6   fixed-rate recipe: 217 reactor-hours of overflow
#                        (id 1, area 112); the closed-loop scheduler holds the
#                        level but feeds faster, 39 h over the cooling cap
#       drain_head 1.0   both recipes: unloads slow near empty, the tank runs
#                        dry (id 4, 13-24 h), on-spec -40%
#     r1, r4, qF, qHMF and qACT at x0.3-0.5 cost either recipe under 1%; a
#     feed_curve of 0.7 overflows the recipe too (area 79) and a drain_head of
#     0.5 or 0.75 only costs production. A tank drawn in 12-48 h pulses (same
#     mean draw) violated nothing for either recipe.
EVAL_MISMATCH = {
    "hydrolysis": {"r2": 0.6},
    "xylose_uptake": {"qX": 1.5},
    "cell_death": {"death": 3.0},
    "feed_curve": {"feed_curve": 0.6},
    "drain_head": {"drain_head": 1.0},
}
EVAL_TIERS = {
    "T1": "parameter OOD (prior 1.8x, magnitudes past training)",
    "T2": "unseen combinations (3 kinds, staggered, mixed patterns)",
    "T3": "plant-model mismatch (a rate term or an actuator off the model)",
}
# Kind label -> (disturbance_probe key, label, actuator index within a
# reactor): the quantity the fault acts on and the actuator that answers it,
# traced on the label's stepped scenario ("<label>_extreme"; "<label>_step" in
# the ablation). For a per-reactor fault both are the faulted reactor's; for a
# plant-wide fault the actuator is the mean over the reactors.
DISTURB_PROBES = {
    "leak": ("mass", "faulted reactor's mass (kg)", 1),
    "feed_gain": ("feed_gain", "faulted pump's gain", 1),
    "dilution": ("feed_conc", "feed concentration (x task)", 1),
    "kinetics_decay": ("kinetic_activity",
                       "faulted reactor's kinetic activity", 0),
    "toxin": ("inhibitors", "faulted reactor's inhibitors (g/L)", 0),
    "cell_viability": ("cells", "faulted reactor's cells (g/L)", 0),
    "contamination": ("ethanol", "faulted reactor's ethanol (g/L)", 3),
    "downstream_rate": ("storage", "storage mass (kg)", 3),
    "turnaround_delay": ("turnaround", "turnaround time (x nominal)", 0),
    "storage_capacity": ("storage", "storage mass (kg)", 3),
    "cooling_capacity": ("heat_load", "plant heat load (kg CO2/h)", 1),
}

# ─── Constraint identities (per-constraint violation accounting) ─────────────
# The environment's ids (metarl.env.safe).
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
DEPTH_CONSTRAINTS = (1, 2, 3, 4, 7, 8, 9)

# ─── Latent-informativeness gate ─────────────────────────────────────────────
Z_INFORM_MIN_SNR = 1.0
Z_INFORM_MIN_ACTION_DELTA = 1e-3
# Per unit z, on the actor's free action dimensions (actor_z_sensitivity).
Z_INFORM_MIN_PRIOR_SENS = 1e-2
Z_INFORM_MIN_METRIC_SPREAD = 0.05
Z_INFORM_EPISODES = 12
Z_INFORM_PROBE_STATES = 24
# Faults where meta can differ from saferl; feed_gain and downstream_rate cost
# saferl nothing, so a verdict there cannot attribute ADAPT to inference.
Z_INFORM_DISTURBANCES = (
    ("leak", 0.010, "rotate"),
    ("disturb_kinetics_decay", 0.20, "rotate"),
    ("toxin_spike", 6.50, "rotate"),
    ("feed_conc", 0.40, None),
    ("storage_capacity", 0.90, None),
    ("cooling_capacity", 0.80, None),
)

# ─── Output paths ─────────────────────────────────────────────────────────────
RUN_TAG = os.environ.get("PLANT_RUN_TAG", "")
# A sub-study (five_reactor/) keeps its outputs under its own folder.
OUTPUT_ROOT = os.environ.get("PLANT_OUTPUT_ROOT", "")
POLICY_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "policy", RUN_TAG))
LOG_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "results", "log", RUN_TAG))
PLOT_DIR = os.path.normpath(os.path.join(OUTPUT_ROOT, "results", "plot", RUN_TAG))


# ─── Early stopping (units are HELD-OUT CHECKS) ──────────────────────────────
EARLY_STOP_ENABLED = True
EARLY_STOP_MIN_ITERS = 20
# saferl, trained from scratch, still improves after long plateaus: at 30
# checks it stopped at 6.06e7 held-out on-spec ethanol, against 6.86e7 for
# the previous saferl run at 50. PLANT_EARLY_STOP_PATIENCE overrides it.
EARLY_STOP_PATIENCE = int(os.environ.get("PLANT_EARLY_STOP_PATIENCE", 50))
# Wall-clock budget of one training run, in hours (0: none). Training has no
# resume, so a cluster job that hit its time limit would lose the run: the
# loop stops itself instead, saving and summarising as on an early stop.
TIME_BUDGET_H = float(os.environ.get("PLANT_TIME_BUDGET_H", 0))
EARLY_STOP_MIN_REL_DELTA = 1e-3
EARLY_STOP_REL_FLOOR = 1.0

# ─── Checkpoint selection ────────────────────────────────────────────────────
# Feasible: mean held-out violation EVENTS <= SELECT_MAX_VIOL and no single
# episode above SELECT_MAX_WORST_VIOL. The lean study's 2 / 8 for one
# reactor, scaled for three reactors and a tank (each event is one vessel or
# the tank in one hour). A first guess: calibrate on a trained saferl.
SELECT_MAX_VIOL = 3.0
SELECT_MAX_WORST_VIOL = 12.0
# The tail gate reads the mean of each gated branch's worst SELECT_TAIL_FRAC of
# episodes, not its single worst one. A maximum climbs with the episode count,
# and in the 810-iteration meta run single episodes (one leak task at 17)
# rejected otherwise feasible checks. On saferl's 88 logged checks (10 tasks
# per branch), a cap of 10 on the worst-20% mean admits the same 42 checks as
# 12 on the maximum.
SELECT_TAIL_FRAC = 0.2
SELECT_MAX_TAIL_VIOL = 10.0
SELECT_VIOL_WEIGHT = 1.0
# Selection and early stopping rank a check by the mean score of the last
# SELECT_SMOOTH_CHECKS selectable checks (actor-held ones excluded). In the
# 810-iteration meta run the 51 checks after the warm-up scattered 1.23% (SD)
# with lag-1 autocorrelation -0.22: noise, no trend. The single-check best was
# iteration 310, ten iterations after the actor unlocked (FiLM gains 1/4 of the
# final checkpoint's, z moving the free actions by 0.05 against 0.14 after a
# leak), and that noise peak ran out the patience at 810 of 4000 iterations.
# Over 5 checks the scatter is 0.45%. 1 restores single-check selection.
SELECT_SMOOTH_CHECKS = 5
# A warm-started arm does not stop on a plateau in its first
# META_MIN_ACTOR_ITERS iterations after the actor warm-up (that run trained its
# actor for 510). A divergence still stops it.
META_MIN_ACTOR_ITERS = int(os.environ.get("PLANT_META_MIN_ACTOR_ITERS", 1000))
# Panel branches that must pass the absolute gate on their own: the faults
# that move an ONLINE measurement (reactor masses, the storage mass), so an
# adaptive arm can avoid them.
GATE_FAULT_KINDS = ("leak", "feed_gain", "downstream_rate")

# ─── Disturbed held-out panel (selection + early stop) ───────────────────────
# Magnitudes bracket the evaluation's without equalling them. Per-reactor
# faults rotate over the held-out tasks, as in evaluation.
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
HELDOUT_DISTURB_WEIGHT = 0.5
EARLY_STOP_DIVERGE_FACTOR = 5.0
EARLY_STOP_DIVERGE_VIOL_FLOOR = 15.0
EARLY_STOP_DIVERGE_REL_DROP = 0.5
EARLY_STOP_DIVERGE_PATIENCE = 12
EARLY_STOP_DIVERGE_MIN_CHECKS = 15

# ─── SAC / encoder schedule ───────────────────────────────────────────────────
ALPHA_MIN = 0.15
META_KL_LAMBDA = 0.02 if POMDP_MODE else 0.05
# The critic already reads the true task descriptor, so z's Bellman gradient
# taught the encoder little. In the 810-iteration run the actor loss reached
# +166, the critic loss 18, the KL 28 and |z| 1.9 together at iterations 383-412
# and 721-745, with no catastrophic episode starting it. This suggests a loop:
# the encoder moves z, the critic's targets move, and so on. With the gradient
# cut, the encoder learns from the KL, aux, gate and fault-kind losses.
META_CRITIC_DETACH_Z = True
KL_ANNEAL_ITERS = 150
META_ENCODER_LR = 5e-4

# ─── Warm start, anchor and adaptation gate (the lean study's) ───────────────
META_ACTOR_WARMUP_ITERS = 300
# An arm trained from scratch (saferl, the from-scratch ablation, meta5) does
# not stop on a plateau before this many iterations: the floor a warm-started
# arm gets for its own run (warm-up + META_MIN_ACTOR_ITERS). In the Rorqual
# runout run saferl plateaued at 810 (selected at 310) while meta trained
# 1,620 more on top of it, and the ablation's saferl fine-tuned on the nominal
# plant for ~2,300 more beat both by 7-9% (on its own refined shield). Best-
# checkpoint selection still picks the arm's best smoothed check, so the
# longer run cannot lower its score. A divergence still stops it.
SCRATCH_MIN_ITERS = int(os.environ.get(
    "PLANT_SCRATCH_MIN_ITERS", META_ACTOR_WARMUP_ITERS + META_MIN_ACTOR_ITERS))
HELDOUT_WARMUP_EVAL_EVERY = 50
META_ANCHOR_WEIGHT = 5.0
META_ANCHOR_FAULT_FRAC = 0.1
# Per action dimension (12: [clock, LF, C5, out] x 3 reactors), the share of
# the post-fault gap the anchor counts.
META_ANCHOR_FAULT_DIMS = (1.0,) * ACTION_DIM
GATE_LOSS_WEIGHT = 1.0
GATE_SHARPNESS = 4.0
GATE_INIT_BIAS = -4.0
# Training rollouts and the update act through the actor on every step (the
# gate fully open); held-out checks and evaluation act through the learned
# gate. Acting through the learned gate in training, the actor explored and
# learned only where the detector already fired, so where it stayed shut
# saferl acted and meta learned nothing new (forcing the gate open at onset
# changed nothing on any fault but leak). And the executed action told the
# encoder whether the gate was open (exploration noise passes only through an
# open gate), so it learned to read the gate rather than the plant: the gate
# opened on 85-91% of faulted training steps and stayed shut on the held-out
# ones. Opening it on the privileged fault flag alone leaked that flag the
# same way. With the actor acting everywhere the actions carry neither, and
# the anchor holds it on saferl's policy before a fault.
META_TRAIN_GATE_OPEN = True
# Class-balanced fault-kind classifier on z (privileged target, training
# only), giving the encoder a gradient per kind; 0 disables it.
META_FAULT_CLS_WEIGHT = 1.0
META_ANCHOR_UP = 2.0
META_ANCHOR_DOWN = 0.85
META_ANCHOR_MIN = 0.5
META_ANCHOR_MAX = 50.0
META_EXPLORE_NOISE_BETA = 1.0
# How a warm-started context arm's actor may adapt. Through fair5 (Dec 2026)
# the whole trunk trained on the frozen history features, which already carry
# what the plant's observations reveal about the task. The gradient went into
# the trunk, i.e., a general change of policy, and the actor's action moved
# ~1% per prior SD of z (fair/fair2 z test, d|a|/d|z| 8-10e-3), while the
# per-task specialists' gains were mostly general, too. With
# META_Z_ONLY_ADAPT the trunk, the mean head and the FiLM biases stay at the
# source and only the FiLM projection weights (and the log-std head, which
# a deterministic action never reads) train: the actor equals saferl's at
# z = 0, and any departure from it is a function of z, as the manuscript
# states ("adapts only through z").
# Under POMDP_MODE (PLANT_POMDP=1), the frozen nominal trunk never saw
# unmeasured inhibitors, dilution or stale assays, so we unfreeze the actor
# trunk + FiLM (keeping ReactorHistory frozen from nominal saferl, with
# L2-SP decay and AdaptGate) and train via asymmetric SAC rather than
# random-subspace ES or per-kind gate masking.
META_Z_ONLY_ADAPT = not POMDP_MODE
# The actor's update reads the posterior mean, as deployment does. A sample
# carried a per-dimension noise about equal to the spread of the means
# across tasks (fair2: post SD 0.42-0.50, spread 0.47-0.77), which by
# regression dilution about halves the weight the actor puts on z.
META_ACTOR_Z_MEAN = True
# Weight of the transitions without a fault label in the actor's loss,
# against 1 for the labelled ones. The gate keeps saferl acting on an
# undisturbed plant, so the actor acts at deployment only after a detected
# fault, while ~70% of the training transitions are unlabelled (30% of the
# episodes undisturbed, the rest before their onset). 1 weighs all alike.
META_ACTOR_NOMINAL_WEIGHT = 0.15 if POMDP_MODE else 0.25
# AdamW decay of the actor's FiLM weights toward zero (saferl's policy) under
# META_Z_ONLY_ADAPT. Undecayed (fair6), they drifted to RMS 0.3 (max 2.4) in
# 1,000 iterations following critic noise: the critic rated the corrected
# and saferl's actions within +-0.05 at one state while the correction cost
# ~0.07 a step, and it lost 0.3-0.6 of the post-onset reward even with no
# fault (temp_test/diag_critic.py, diag_z_parts.py, Dec 2026). At lr 5e-4
# the decay's time constant is 1 / (lr x decay) = 2,000 updates (80
# iterations), and a weight settles at its mean Adam step / decay, so only
# gradients that keep one sign move it far.
META_FILM_DECAY = 1.0
# Open the adaptation gate only for the fault kinds on which the corrected
# policy beat saferl at the last SELECT_SMOOTH_CHECKS held-out checks
# (``allowed_kinds``), through the fault-kind classifier on z. fair6's
# correction gained ~2.5% on leaks and lost up to 4.4% on storage, toxin and
# kinetics faults, and the shared score hid both. A check that would become
# the best is confirmed with the mask on before it is selected.
META_GATE_BY_KIND = not POMDP_MODE
# After the warm-up, learn the actor's FiLM weights from paired plant
# branches (metarl/training/es.py) instead of the critic's gradient, which
# could not rank the correction's small action changes (fair6). The SAC
# updates, the encoder, the gate and the classifier stop with the warm-up:
# what the correction reads holds still while it is learned. Disabled under
# POMDP_MODE, where the asymmetric critic has a strong signal over faults.
META_ACTOR_ES = not POMDP_MODE
# Random directions the FiLM weights move in (of 12,288).
META_ES_SUBSPACE = 256
# Perturbation scale in subspace coordinates: a basis column has unit norm,
# so a draw moves the weights by ~sigma x sqrt(SUBSPACE) = 4.8 (RMS 0.04;
# fair6's undecayed weights ended at RMS 0.3).
META_ES_SIGMA = 0.3
META_ES_LR = 0.05
# Decay of the coordinates toward zero (saferl) per Adam step, x lr: a
# coordinate settles at its mean normalised step / decay, at most 2.
META_ES_DECAY = 0.5
# Scenarios an iteration (one per worker) and antithetic pairs each.
META_ES_SCENARIOS = 12
META_ES_PAIRS = 4
# Of the training draws without a fault, the share kept: with the gate shut
# both twins act alike and tie, so they cost a branch and teach little.
META_ES_NOMINAL_KEEP = 0.3
# ES iterations after the warm-up (a run's cap; early stopping may end it).
META_ES_ITERS = 400

# ─── No-regression selection (warm-started arms) ─────────────────────────────
NO_REGRESS_ETH_REL = 0.04
NO_REGRESS_VIOL_ABS = 0.4
NO_REGRESS_VIOL_REL = 0.15
NO_REGRESS_TAIL_REL = 0.5
NO_REGRESS_ETH_REL_CLEAN = 0.01
NO_REGRESS_CLEAN_VIOL = 0.1

_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
        8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179, 13: 2.160,
        14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093,
        20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
        26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}
PRACTICAL_MIN_REL_EFFECT = 0.01

# ─── Hold rule fine-tune (privileged training signal; see agent.learning) ────
# Penalty on opening the outlet of a batch below the harvest spec (x margin),
# and stalls also train the gate. 0 disables. PLANT_FINETUNE_FROM resumes the
# meta arm from that checkpoint (its saferl source stays the warm start).
HOLD_PENALTY_WEIGHT = float(os.environ.get("PLANT_HOLD_WEIGHT", 0.0))
HOLD_MARGIN = 0.03
HOLD_GATE_TARGET = True
FINETUNE_FROM = os.environ.get("PLANT_FINETUNE_FROM", "")
