"""The study's faults: what ``meta`` trains on and what both arms are tested on.

Each fault is explained in ``docs/plant.md``, the test tiers in
``docs/experiments.md``.
"""

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.disturbances import EVAL_ONSET

# ─── Training ─────────────────────────────────────────────────────────────────
# Share of meta's training episodes with a fault.
META_DISTURB_PROB = 0.7
META_DISTURB_KINDS = (
    "leak", "feed_gain", "feed_conc", "disturb_kinetics_decay",
    "toxin_spike", "cell_viability", "contamination", "downstream_rate",
    "turnaround_delay", "storage_capacity", "cooling_capacity",
)
# Sizes: a multiple of the normal value, or a share per hour for leak and
# contamination.
META_DISTURB_MAG_RANGES = {
    "leak": (0.004, 0.016),
    "feed_gain": (0.60, 1.45),
    "feed_conc": (0.30, 1.40),
    "disturb_kinetics_decay": (0.15, 0.70),
    "toxin_spike": (2.0, 8.0),
    "cell_viability": (0.30, 0.70),
    "contamination": (0.0005, 0.004),
    "downstream_rate": (0.40, 1.60),
    "turnaround_delay": (1.5, 5.0),
    "storage_capacity": (0.75, 0.97),
    "cooling_capacity": (0.65, 0.95),
}
# Sizes are drawn from equal slices of the range in turn; the two end slices
# come up this many times as often.
META_DISTURB_STRATA = 5
META_DISTURB_TAIL_WEIGHT = 2.0
# Chance that a one-reactor fault hits every reactor instead.
META_PLANTWIDE_FRAC = 0.2
# When a fault starts, as a share of the episode.
META_DISTURB_ONSET_FRAC = (0.25, 0.75)

# How a fault develops, and how often. "compound" is two faults at once.
META_FAULT_PATTERNS = {
    "step": 0.35,
    "spike": 0.15,
    "gradual": 0.15,
    "recurrent": 0.20,
    "compound": 0.15,
}
META_SPIKE_H = (12, 48)          # length of a spike, hours
META_GRADUAL_FRAC = 0.42         # length of a build-up, share of the episode
META_DRIFT_TREADS = 6            # steps in a build-up
META_RECURRENT_ON_H = (40, 100)  # hours on, then off, then on again
META_RECURRENT_OFF_H = (40, 100)
META_RECURRENT_MAX = 3
META_COMPOUND_PAIRS = (("leak", "feed_conc"), ("feed_gain", "feed_conc"),
                       ("downstream_rate", "feed_gain"))
META_COMPOUND_PAIR_FRAC = 0.5

# Share of training episodes whose plant differs from the model in one term
# (metarl/env/mismatch.py). The ranges stop short of EVAL_MISMATCH.
META_MISMATCH_PROB = 0.25
META_MISMATCH_RANGES = {
    "r1": (0.7, 1.4), "r2": (0.7, 1.4), "r3": (0.7, 1.4), "r4": (0.7, 1.4),
    "qG": (0.75, 1.35), "qX": (0.75, 1.35),
    "qF": (0.6, 1.6), "qHMF": (0.6, 1.6), "qACT": (0.6, 1.6),
    "death": (0.5, 2.4),
    "feed_curve": (0.7, 1.4),
    "drain_head": (0.0, 0.7),
}

# ─── Final test ───────────────────────────────────────────────────────────────
EVAL_TIERS = {
    "T1": "parameter OOD (prior 1.8x, magnitudes past training)",
    "T2": "unseen combinations (3 kinds, staggered, mixed patterns)",
    "T3": "plant-model mismatch (a rate term or an actuator off the model)",
}
# T1: each fault's size is this many times as far from normal as the edge of
# its training range (on a log scale).
EVAL_EXTRAPOLATION = 1.5
# T2: (fault label, pattern, start hour, reactor shift). In task k the fault
# hits reactor (k + shift) % N_REACTORS.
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
# T3: one term of the plant's model is wrong from the start, with no fault.
EVAL_MISMATCH = {
    "hydrolysis": {"r2": 0.6},           # one reaction runs at 60 %
    "xylose_uptake": {"qX": 1.5},        # the yeast eats xylose 50 % faster
    "cell_death": {"death": 3.0},        # the yeast dies 3x as fast
    "feed_curve": {"feed_curve": 0.6},   # half-open feed valves let more through
    "drain_head": {"drain_head": 1.0},   # a reactor drains slower as it empties
}
# What the disturbance-response traces show per fault: (measured quantity,
# its label, the reactor action that answers it).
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
