# Design notes

Why settings have the values they have, with the measurements behind them. You
do not need this page to use the code; read it before changing a setting.
Settings are in `metarl/training/config.py` unless a file is named.

Run names (`fair2`, `fair7`, ...) are the run tags of full training runs on
the clusters in November and December 2026. "Score" is the held-out score:
ethanol within specification minus the price of the violations.

## Training `saferl`

**Two stages.** Trained from random weights, `saferl` peaked at iteration 290
and collapsed at about 1,000. Continuing from its best checkpoint improved it
by 5.1, 2.1 and 0.0 % on three seeds without a collapse.

**The second stage sees only the nominal plant.** Trained on `meta`'s faults
instead (`fair3`), it became cautious within 20 iterations (ethanol 7.07e7 to
6.17e7) and never beat its first stage.

**No anchor.** Until December 2026 both agents were pulled toward the policy
they started from. A run without that pull beat the anchored `saferl` by 6.7 %
on the plant without faults, so earlier comparisons used an under-trained
baseline.

**`SCRATCH_MIN_ITERS`, `EARLY_STOP_PATIENCE = 50`.** `saferl` keeps improving
after long plateaus. With a patience of 30 checks it stopped at 6.06e7,
against 6.86e7 with 50. The minimum gives it as many iterations as `meta`
gets on top of it.

**`LAGRANGE_MAX = 0.5`.** The plant's own cap is 2.0. Faults push the prices
to the cap, and at 2.0 free training on faults collapsed: the score fell from
6.77e7 to 4.80e7 in 120 iterations. With a cap of 0.5, and the prices shown to
the critics, it rose to 6.99e7 at the starting violation level. A cap of 0.2
gave 6.95e7 with more violations.

## Teaching `meta` to recognise faults

**`META_COLLECT_EPISODES_PER_ITER = 9`, `META_ENCODER_UPDATE_EVERY = 3`.**
With 3 episodes and an encoder step on every update, each stored step was
reused about 140 times and the encoder memorised it. The gate opened on 88 %
of the faulted training steps but only on 1–50 % in fresh episodes. These
values bring the reuse down to about 15.

**`META_DISTURB_PROB = 0.7`** (`fault_config.py`). At 0.45 each fault kind
filled about 2 % of the training data and several were never learned.

**`META_FAULT_CLS_WEIGHT = 1`.** A classifier for the fault kind gives the
encoder a signal for each kind, including rare ones.

**The gate is fully open in training.** When `meta` trained through the
learned gate, it practised only where the gate already opened. The encoder
also learned to detect the gate itself, because exploration noise appears
only when it is open.

**The critics do not train the encoder.** They already read the true plant
parameters, so their gradient taught `z` little, and the encoder and critics
drove each other into spikes (critic loss 18, `z` near 1.9).

**`MISMATCH_LABEL`** (`metarl/env/fault_tracking.py`). Only clear model errors
count as faults. When every small one did, the gate opened to 0.3–0.4 on
healthy plants.

**`META_MISMATCH_PROB = 0.25`** (`fault_config.py`). Policies specialised on
one task beat the best general policy only under a model error, so training
includes some. The ranges stop short of the test values, so T3 remains a test
beyond training.

## Training `meta`'s actor

**Only the response to `z` is trained (default mode).** When the whole actor
could change, it changed its general behaviour and hardly used `z`: the action
moved about 1 % when `z` moved by one standard deviation. Training only the
FiLM weights keeps `meta` equal to `saferl` at `z = 0`.

**The actor reads the mean of `z`.** A random sample carries noise as large as
the real differences between plants, which roughly halves the weight the actor
gives to `z`.

**`META_ACTOR_NOMINAL_WEIGHT = 0.25`.** `saferl` acts while nothing is wrong,
yet about 70 % of the training steps are fault-free, so they count less.

**`META_FILM_DECAY = 1`.** Without decay (`fair6`) the FiLM weights drifted to
an RMS of 0.3 on critic noise and lost 0.3–0.6 of the reward after a fault.

**Evolution strategies (`META_ACTOR_ES`).** The critics could not rank the
small action changes the correction makes: they rated both actions within
±0.05. Running the same fault with two slightly different actors measures the
difference directly. The rest of the agent is frozen meanwhile, so what the
actor reads does not move.

**`META_ES_SIGMA = 0.3`.** One draw moves the weights by about 0.04 RMS.

**`META_GATE_BY_KIND`.** In `fair6` the correction gained about 2.5 % on leaks
and lost up to 4.4 % on tank, toxin and kinetics faults. The gate now opens
only for kinds where `meta` beat `saferl`.

**`PLANT_POMDP=1` trains the whole actor.** `saferl` never saw delayed or
missing readings, so its fixed layers cannot use them.

## Choosing a checkpoint

**`SELECT_SMOOTH_CHECKS = 5`.** One check scatters by 1.2 % with no trend. The
single best check of one run was a lucky peak ten iterations after the actor
started learning, and it ended the training at 810 of 4,000 iterations. Over
five checks the scatter is 0.45 %.

**`META_MIN_ACTOR_ITERS = 1000`.** For the same reason, a plateau cannot stop
an agent this early.

**`SELECT_TAIL_FRAC = 0.2`, `SELECT_MAX_TAIL_VIOL = 10`.** The limit applies to
the worst 20 % of the episodes, not the single worst, which rises with the
number of episodes. On 88 logged checks this accepts the same 42 as a limit of
12 on the single worst.

**`SELECT_MAX_VIOL = 3`** is a first guess. Check it against a trained
`saferl`.

## Tests and faults

**`EVAL_MISMATCH`** (`fault_config.py`). Chosen with scripted recipes, so that
each error costs something: 40 % of the good ethanol (`hydrolysis`,
`cell_death`, `drain_head`), 10 h above the cooling capacity
(`xylose_uptake`), or many hours of overflow (`feed_curve`). Errors in the
other rate terms cost less than 1 %.

**The training ranges of the faults** were set on an earlier version of the
plant, and those of `downstream_rate` and `cooling_capacity` were never
calibrated. Check them against a trained `saferl` before relying on one fault.

**`CAP_OFFSET_MAX = 0.475`** (`metarl/agent/shield.py`). With the original
limits the shield could follow a tank down to 80 % of its size, but the tests
go to 65 %, where it kept discharging into a full tank.

**`AUX_DRAW_WEIGHT = 30`** (`five_reactor/config.py`). With a weight of 1 the
draw was decoded no better than by always guessing the mean (error 0.10).

## Evaluation

**`EVAL_SHARED_SHIELD = "saferl"`.** `meta` used to keep refining its own
shield. With it, `meta` scored 6.2 % above `saferl`; with `saferl`'s shield,
0.15 %. The comparison was measuring the shield, not the agent.

**Only the three tiers count.** Ordinary faults are what `meta` trained on, so
they are not a fair test against `saferl`. The ablation does use them, because
all its variants trained on them.

**`SELECT_FAULT_KINDS`.** The violation limits apply on
their own to leaks, pump errors and draw changes, because the plant's online
readings show those, so an adaptive agent can avoid the violations.

**The gate needs faults in training.** Without them `no_multitask` never
opened it and matched `saferl` digit for digit.

## The plant

**The raw-material penalty does nothing.** Its formula
(`_operating_penalties` in `metarl/env/plant_flows.py`) compares the feedstock
left with itself, so it adds up to about 1e-14 per episode, where it was meant
to add about 20 when all feedstock is used. Fermentation-PPO has the same
code. It is kept because every result was trained with it. Fixing it changes
the reward, so every agent would have to be trained again.

**The plant comes from Fermentation-PPO** so that both projects can be
compared. `plant.py` and `safe.py` are arranged differently here; the smoke
test runs both plants side by side and compares every number.

## Networks

**`history_hidden = 256`** (`NET` in `metarl/agent/common.py`) is the Fermentation-PPO policy's size, so the
two projects compare methods rather than network sizes. A test with 64 to 384
units predicted the lot quality and the heat load equally well.

**`encoder_hidden = 128`** (`NET`)**.** Kept small so `saferl` and `meta` stay within
2 % of each other in size.

## The five-reactor plant

Five vessels of the original size share the original tank and cooling loop, so
the shield's constants stay valid. A first design with five smaller vessels
was dropped: the fixed charge diluted every lot to about 74 g/L, below the
75 g/L specification.

## What the full runs found

- **`runout` to `fair6`:** `meta` tied `saferl`. Several causes were found and
  fixed one after the other; the sections above list them.
- **`fair7`** (one seed): the first run in which training kept a `meta`
  checkpoint over `saferl`. The solid gain is about 1 % on `leak_extreme`. The
  pooled gain of 1 % comes almost entirely from `mismatch_drain_head`, where
  both agents fail badly, so do not quote it alone.
- **Next:** the same comparison on the partly hidden plant
  (`PLANT_POMDP=1`, run tag `pomdp1`).
