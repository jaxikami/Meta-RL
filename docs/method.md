# The method

How the two agents work and how they are trained. Terms are explained in the
[README](../README.md#words-you-will-meet); the reasons behind particular
numbers are in [design_notes.md](design_notes.md).

## The two agents

| | `saferl` | `meta` |
|---|---|---|
| trained on | the nominal plant only | a new plant every episode, usually with a fault |
| guesses what is wrong (latent `z`) | no | yes |
| starts from | random weights, in two stages | `saferl`'s trained policy |
| safety layers | all three (below) | all three (below) |

The study's result is `ADAPT = meta − saferl`, measured on the same tasks.

`saferl` trains in two stages: `saferl_scratch` starts from random weights,
and `saferl` continues from its best checkpoint. `python -m metarl
train_saferl` runs both.

## How `meta` acts

1. **Encoder.** A recurrent network reads everything seen so far this episode
   and outputs `z`, eight numbers (16 on the partly hidden plant) that
   summarise what kind of plant this is.
2. **Gate.** A small detector reads `z` and outputs `g`, between 0 (nothing is
   wrong) and 1 (a fault is acting).
3. **Action.** `a = saferl(s) + g · (actor(s, z) − saferl(s))`. While the gate
   is shut, `meta` acts exactly as `saferl`. When it opens, `meta`'s own actor
   takes over.

`z` enters the actor through FiLM: it scales and shifts the actor's hidden
layers. Those weights start at zero, so an untrained `meta` equals `saferl`.

## Three safety layers

1. **Lagrange multipliers** (in the reward). Each constraint has a price that
   rises while it is violated. Prices reset every episode and are capped at
   `LAGRANGE_MAX`.
2. **Stage mask** (on the action). Valves that make no sense in the current
   recipe stage are locked, for example the discharge valve while feeding.
3. **Shield, or APN** (on the action). An action projection network predicts
   how close the action comes to each limit and moves it by the smallest
   amount that keeps it safe.

The order is mask, then shield, then actor: the mask always wins.

### The shield in detail

`metarl/apn/` holds the shield and `metarl/agent/shield.py` connects it to the
agent. It has seven heads, one per limit:

| head | limit | how it is computed | can move |
|---|---|---|---|
| `overflow`, `underflow` | reactor mass | exact mass balance | feeds, discharge |
| `storage_over` | tank full | exact mass balance | discharge |
| `titer_drain` | product too dilute to discharge | exact | discharge |
| `storage_runout` | tank empty within 20 h | learned | clock, discharge |
| `purity` | lot below specification | learned | clock, feeds |
| `heat` | cooling capacity | learned | clock, feeds |

- **Learned heads** use KineticNet, a small network trained on simulated plant
  data and saved as `policy/apn_kinetic.pth`. Training an agent creates it if
  it is missing. Without it, only the exact heads run.
- **Refresh.** While `saferl` trains, KineticNet is fine-tuned on the states
  the policy visits. `meta` uses `saferl`'s version, held fixed, so the two
  are compared through the same shield.
- **Within an episode**, the shield also widens a limit's safety margin after
  an alarm and corrects its mass balance for leaks and pump errors. This
  resets every episode.
- **In training**, the actor's loss has two extra terms: one pushes unsafe
  actions back inside the limits, the other pulls the actor toward the
  projected action.

`python -m metarl.apn.validate` checks the shield against the real plant.

## Networks

Both agents use the same networks. Sizes are in `metarl/agent/common.py`
(`NET`).

| part | file in `metarl/agent/` | what it does |
|---|---|---|
| history | `history.py` | a GRU per reactor (shared weights) with attention between reactors |
| actor | `actor.py`, `trunk.py` | one network applied to each reactor, giving its four actions |
| critics | `critic.py` | two networks estimating the value of all actions together |
| encoder, gate, helper heads | `inference.py` | `z`, the gate `g`, and training-only heads |

The critics also read facts the agent never sees when it acts: the true plant
parameters and the full state. This is allowed because critics are used only
in training.

| parameters | `saferl` | `meta` |
|---|---|---|
| history | 0.87M | 0.87M, frozen |
| actor | 0.25M | 0.25M |
| critics | 9.5M | 9.5M |
| encoder, gate, helper heads | none | 0.18M |

## Training

One iteration (`metarl/training/train.py`):

1. Run a few episodes and store them in the replay buffer.
2. Update the networks 25 times (soft actor-critic, SAC).
3. Every 10 iterations, run a **held-out check**: fixed tasks not used for
   training, with and without faults.

**Learning `z`.** The encoder is trained to predict the true plant parameters
and the fault kind from `z`. These targets exist only in simulation.

**Choosing the checkpoint.** A check is accepted only if its violations are
within `SELECT_MAX_VIOL` and `SELECT_MAX_TAIL_VIOL`. Among accepted checks,
the best average score over the last five wins and is saved as
`<arm>_best.pth`. If an agent never beats the one it started from, it falls
back to that agent's weights.

**Stopping.** Training ends when the held-out score stops improving, when it
collapses, or when its time budget runs out.

### Two ways to train `meta`

For the first 300 iterations only the encoder, gate and critics learn; the
actor stays equal to `saferl`. What happens next depends on the mode:

| | default | `PLANT_POMDP=1` |
|---|---|---|
| what the actor may change | only its response to `z` | the whole actor |
| learns from | paired simulations: the same fault with two slightly different actors (evolution strategies, `es.py`) | the critics (SAC) |
| gate opens for | only fault kinds where `meta` beat `saferl` on held-out checks | any detected fault |

All settings that differ are listed together at the end of
`metarl/training/config.py`, and the network sizes in `NET`.
