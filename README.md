# Meta-RL for an uncertain bioethanol plant

This project trains controllers for a simulated plant that turns biomass into
ethanol. Three reactors share one storage tank and one cooling system. The
controllers must make as much good product as possible without overfilling
tanks, running them dry or overheating the plant, even when equipment fails.

**The question:** a normal controller learns one behaviour for the healthy
plant. Can a controller that *works out what is wrong while it runs* do
better when something breaks?

Two controllers are compared:

- **`saferl`** learns on the healthy plant only.
- **`meta`** starts from `saferl` and learns on many different, often faulty
  plants. It watches the plant, summarises what it thinks is happening in a
  few numbers called `z`, and adjusts its actions when it detects a fault.

The result is the difference between them, called `ADAPT`.

## Words you will meet

| word | meaning |
|---|---|
| episode | one simulated run of the plant: 600 hours, 120 decisions |
| fault, disturbance | something that breaks during an episode, such as a leak |
| arm | one of the controllers being compared (`saferl`, `meta`, ...) |
| `z` | `meta`'s short summary of what kind of plant it is running |
| encoder | the network that computes `z` |
| gate | the switch in `meta`: shut, `saferl` acts; open, `meta` acts |
| shield, APN | the safety layer that corrects an unsafe action before it reaches the plant |
| KineticNet | the small network the shield uses to predict quality and heat |
| Lagrange multiplier, dual | the price of breaking a limit, which rises while it is broken |
| actor, critic | the network that chooses actions; the networks that rate them (training only) |
| warm start | beginning training from another arm's weights |
| held-out check | a regular test during training, on tasks not used for training |
| tier (T1, T2, T3) | a group of final test scenarios |
| *B*, *Π* | how much limits were broken; production minus the cost of that |
| run tag | the name of a run, used as its output folder |
| CERL | the paper's name for `saferl` (constraint-enforcing RL) |

## Set up

You need Python 3.12.

```powershell
pip install -r requirements.txt
```

A GPU helps training, but nothing else needs one. Git does not carry these
files, so ask for them or do without:

| file | without it |
|---|---|
| `policy/apn_kinetic.pth` (KineticNet) | created before the first training |
| trained agents in `policy/<tag>/` | train them yourself |
| the Fermentation-PPO project next to this folder | one smoke check is skipped |

## Run it

Run every command from this folder. First check that everything works (about a
minute; it ends with `ALL SMOKE CHECKS PASSED`):

```powershell
python tests/smoke_test.py
```

To see every step of the study once, run a tiny version. Training and testing
take about five minutes, and the z test at the end about ten more. The agents
have learned nothing yet:

```powershell
$env:PLANT_META_ITERS=2; $env:PLANT_EVAL_EPISODES=2; $env:PLANT_RUN_TAG="trial"; python -m metarl all
```

The real study trains `saferl`, then `meta`, and compares them. This takes
hours on a GPU, so it normally runs on a [cluster](cluster/README.md). Open a
new terminal first, so that the settings above are gone:

```powershell
python -m metarl all
```

Or one step at a time:

| command | what it does |
|---|---|
| `python -m metarl train_saferl` | train `saferl` |
| `python -m metarl train_meta` | train `meta` (trains `saferl` first if missing) |
| `python -m metarl evaluate` | test both and draw the figures |
| `python -m metarl z_informativeness` | test whether `meta` really uses `z` |
| `python -m metarl plot_trajectories` | draw what both did in single episodes |
| `python -m metarl.ablation` | remove parts of `meta` one at a time |
| `python -m five_reactor all` | the second study, on five reactors |

Results go to `policy/<tag>/` (trained agents), `results/log/<tag>/` (numbers)
and `results/plot/<tag>/` (figures). Set the run's name and seed first:

```powershell
$env:PLANT_RUN_TAG = "myrun"; $env:PLANT_SEED = 1
```

<details>
<summary>All environment variables</summary>

| variable | effect (default) |
|---|---|
| `PLANT_RUN_TAG` | output folder name (none) |
| `PLANT_SEED` | random seed (0) |
| `PLANT_POMDP` | `1`: the agent sees only realistic measurements (0) |
| `PLANT_META_ITERS` | most training iterations (4000) |
| `PLANT_EVAL_EPISODES` | test tasks per scenario (100) |
| `PLANT_EVAL_CHECKPOINT` | `best` or `final` checkpoint to test (`best`) |
| `PLANT_EVAL_SHARED_SHIELD` | whose shield every arm is tested with; `none`: its own (`saferl`) |
| `PLANT_TRAJ_PICK` | which task `plot_trajectories` draws: `median`, `best`, `worst` (`median`) |
| `PLANT_EARLY_STOP_PATIENCE` | checks without improvement before stopping (50) |
| `PLANT_META_MIN_ACTOR_ITERS` | iterations a warm-started arm gets before it may stop (1000) |
| `PLANT_SCRATCH_MIN_ITERS` | the same for an arm trained from scratch (1300) |
| `PLANT_TIME_BUDGET_H` | hours before training saves and stops; 0: no limit (0) |
| `PLANT_LAGRANGE_MAX` | highest constraint price (0.5) |
| `PLANT_HELDOUT_WORKERS`, `PLANT_EVAL_WORKERS`, `PLANT_APN_WORKERS` | parallel processes; 0 or 1 runs in one process for the first two (from the CPU count) |
| `PLANT_COLLECT_WORKERS` | `0`: run training episodes in the main process (1) |
| `PLANT_DEVICE` | force a device, such as `cpu` (GPU if there is one) |
| `PLANT_GPU_MEM_GB` | limit on GPU memory; 0: none (0) |
| `PLANT_VERBOSE_PBAR` | `1`: more numbers in the progress bar (0) |
| `FERMENTATION_PPO_ROOT` | where Fermentation-PPO is (`../Fermentation-PPO`) |

</details>

## Find your way in the code

| folder | content |
|---|---|
| `metarl/env/` | the simulated plant, its faults and what the agent observes |
| `metarl/apn/` | the shield |
| `metarl/agent/` | the agent: networks, choosing actions, learning |
| `metarl/training/` | all settings and the training loop |
| `metarl/evaluation/` | the final test, its statistics and figures |
| `metarl/ablation/` | the test with parts of `meta` switched off |
| `five_reactor/` | the second study |
| `tests/` | the smoke test: quick checks of every part |
| `cluster/` | job scripts for long runs |
| `docs/` | explanations |

Each folder's `__init__.py` lists its files in a sentence each.

Read in this order:

1. [docs/plant.md](docs/plant.md): what is being controlled.
2. [docs/method.md](docs/method.md): how the two agents work.
3. `metarl/training/arms.py`: the arms in code.
4. `metarl/training/train.py`: the training loop (`TrainingRun`).
5. `metarl/agent/learning.py`: one learning step.
6. [docs/experiments.md](docs/experiments.md): what is tested and where the
   results go.

[docs/design_notes.md](docs/design_notes.md) explains why settings have their
values. The settings are in `metarl/training/config.py`, the faults in
`fault_config.py` next to it, and the network sizes in
`metarl/agent/common.py` (`NET`).

## Before you change something

- Run `python tests/smoke_test.py` after every change, and
  `python five_reactor/smoke_test.py` after changing `metarl/`.
- Changing a network size, the observation or the reward makes existing
  checkpoints useless.
- Do not update the code on a cluster while jobs are running there.
