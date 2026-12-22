# The plant

What is simulated, what the agent sees and does, and what can go wrong. Terms
are explained in the [README](../README.md#words-you-will-meet).

The equations come from the sister project Fermentation-PPO
(`metarl/env/kinetics.py`, `disturbances.py`, `plant.py`, `safe.py`), so both
projects are compared on the same plant. `metarl/env/adapter.py` puts it
behind the interface the agent uses.

## Equipment

| unit | size |
|---|---|
| three reactors | 220 t each, feed pumps at 1×, 4× and 0.5× the base rate |
| feedstock, shared | 2,000 t of LF and 600 t of C5 |
| storage tank, shared | 400 t, must stay above 5 t, starts at 350 t |
| downstream draw | 1.5 t/h leaves the tank |
| cooling loop, shared | removes the heat of at most 540 kg CO₂/h |

Each reactor repeats one recipe: charge, co-feed, ferment, unload, clean. One
batch takes 262 h at normal speed. An episode is 600 h, and the agent acts
every 5 h, so an episode has 120 steps.

**Why it is hard.** The three reactors share the tank and the cooling loop.
The tank can take only about 4.5 batches per episode, while three
uncoordinated reactors would make about 7. It also runs dry after about 230 h
if nothing arrives. So batches have to be staggered, and feeding fast in one
reactor leaves less cooling for the others.

Scripted policies on the plant without faults show the range (one violation
event is one hour past one limit):

| scripted policy | violations | ethanol within specification |
|---|---|---|
| do nothing | 370 h of empty tank | 0 |
| all reactors in step | 161 h of full tank | not measured |
| staggered, fixed feed rates | none | 6.68e7 |

## What the agent does

Twelve numbers between −1 and 1, four per reactor: recipe speed (0.5 to 2×),
LF feed, C5 feed and discharge.

## What the agent sees

84 numbers, 28 per reactor:

| channels | content |
|---|---|
| 0–14 | concentrations |
| 15 | mass in the reactor |
| 16–20 | recipe stage |
| 21 | stage time left |
| 22–24 | equipment sizes |
| 25–27 | tank level, LF left, C5 left (the same for every reactor) |

It does **not** see pump errors, leaks, a reduced tank or cooling capacity,
or the heat load. Those it has to work out from what happens.

### Partly hidden plant (`PLANT_POMDP=1`)

By default concentrations are exact. With `PLANT_POMDP=1` the agent reads what
a real plant would measure (`metarl/env/pomdp.py`):

| reading | what the agent gets |
|---|---|
| reactor mass, tank level, feedstock left, off-gas CO₂ | every step, with noise |
| stage, stage time left, equipment sizes | exact |
| glucose, xylose, biomass, ethanol | a noisy lab sample every 20 h, 10 h late |
| every other concentration | never measured (reads 0) |

Checkpoints from one mode do not load in the other. This mode also trains
`meta` differently: see [method.md](method.md#two-ways-to-train-meta).

## Limits

| id | limit | counted per |
|---|---|---|
| 1 | reactor too full | reactor |
| 2 | reactor empty | reactor |
| 3 | tank too full | plant |
| 4 | tank below 5 t | plant |
| 5 | simulation became unstable (ends the episode) | plant |
| 6 | mass balance does not close | plant |
| 7 | product below 65 g/L while discharging | reactor |
| 8 | finished lot below 75 g/L | lot |
| 9 | heat above the cooling capacity | plant |

## Reward

The sum over the reactors of:

| term | value |
|---|---|
| production | `+0.5` per 1e7 of ethanol harvested, taken back if the lot is rejected |
| raw material | `−10 ×` the fraction of feedstock used |
| violations | the constraint's current price × how far past the limit |
| near a limit | small penalties before a limit is reached |
| smoothness | `0.005 ×` the squared change of the flow commands |

Exact formulas are in `metarl/env/safe.py`.

## What varies between episodes

Every training episode of `meta` draws new plant parameters:

| parameter | range | scope |
|---|---|---|
| feed solids, glucose/xylose split | 0.8–1.2 | whole plant |
| pump gain (real flow / commanded flow) | 0.85–1.15 | each reactor |
| leak | 0–0.15 % of the mass per hour | each reactor |

`saferl` trains only on the nominal plant: every factor at 1 and no leak.

## Faults

A fault starts in mid-episode. The agent is not told.

| fault | what happens | size in training |
|---|---|---|
| `leak` | extra mass is lost | 0.4–1.6 % per hour |
| `feed_gain` | a pump delivers too much or too little | 0.60–1.45× |
| `feed_conc` | the feed is weaker or stronger | 0.30–1.40× |
| `disturb_kinetics_decay` | reactions slow down | 0.15–0.70× |
| `toxin_spike` | inhibitors in the feed | 2–8× |
| `cell_viability` | part of the yeast dies | 0.30–0.70× |
| `contamination` | ethanol is eaten by other microbes | 0.05–0.4 % per hour |
| `downstream_rate` | the draw from the tank changes | 0.40–1.60× |
| `turnaround_delay` | cleaning takes longer | 1.5–5× |
| `storage_capacity` | the tank holds less | 0.75–0.97× |
| `cooling_capacity` | less cooling | 0.65–0.95× |

Each fault can appear as a `step` (stays on), a `spike` (12–48 h), `gradual`
(builds up) or `recurrent` (on and off). Some training episodes combine two
faults, and 25 % run a plant whose chemistry or valves differ slightly from
the model (`metarl/env/mismatch.py`). 70 % of `meta`'s training episodes have
a fault.

The ranges are in `metarl/training/fault_config.py`.
