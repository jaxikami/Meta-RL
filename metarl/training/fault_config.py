"""The study's faults: what meta trains on and what the evaluation runs."""

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.disturbances import EVAL_ONSET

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
