# Five reactors: is it worth knowing that a change is coming?

A separate study on a larger plant. In every episode, at hour 300, the draw
from the storage tank jumps to `m` times its normal rate. Everyone may know
*that* this happens and roughly how large it is, but not the exact `m`.

> What is it worth to know this in advance? Does it still help when the real
> change is larger or more variable than expected?

Terms are explained in the [main README](../README.md#words-you-will-meet).

## The two arms

Both are `meta` agents trained from scratch, without `saferl`:

- **`meta5` knows the change.** Every training episode contains it, with `m`
  drawn from the expected range.
- **`meta5u` does not.** It trains and is selected on a plant that never
  changes.

## The plant

Five reactors of 220 t (feed pumps 1×, 4×, 0.5×, 1×, 0.5×) share the original
tank, feedstock and cooling loop. These cannot keep five reactors busy, so
some must wait, and how many can run depends on the draw. Observation: 140
numbers; action: 20. Everything else is as in the main study.

The change was chosen because the agent can detect it from the tank level, and
because the shield alone cannot handle it: a larger draw needs more reactors
running.

## The change

| | size `m` | used for |
|---|---|---|
| expected range | normal, mean 1.30, SD 0.08 | training `meta5` |
| `parameter` test | mean 1.30, SD 20–30 % larger | a range that is too narrow |
| `structural` test | mean 1.60, SD 0.08 | an expectation that is wrong |

All are cut at 3 SD. The settings are in `config.py`.

`python -m five_reactor calibrate` runs scripted recipes to see how much there
is to gain by adapting. The gain (in net production *Π*) is small below the
expected mean and large above it:

| `m` | recipe adapted to `m` | recipe for 1.30 |
|---|---|---|
| 0.60 | 1.32e7 | 1.32e7 |
| 1.00 | 1.57e7 | 1.55e7 |
| 1.30 | 1.99e7 | 1.99e7 |
| 1.45 | 2.25e7 | 1.98e7 |
| 1.60 | 2.44e7 | 0.19e7 |
| 2.00 | 2.63e7 | −34.6e7 |

## Evaluation

Each of 100 tasks runs once to hour 300 and continues from there in several
branches: no change, the training range, both tests, and a sweep of `m` from
0.6 to 2.0. Two comparisons are reported, both on the same tasks:

- **`KNOW = meta5 − meta5u`**: what knowing the change in advance is worth.
- **`INFER = adaptive − frozen`**: what working out `m` during the episode is
  worth. In the frozen run, `z` stays as it was at hour 300.

## Run it

From the repository root:

```powershell
python five_reactor/smoke_test.py
```

```powershell
python -m five_reactor all
```

`all` trains both arms, evaluates them and draws the figures. The single modes
are `calibrate`, `train [meta5|meta5u]`, `evaluate` and `plot`. Outputs go to
`five_reactor/policy/` and `five_reactor/results/`; the main study's
environment variables apply.

| file | content |
|---|---|
| `config.py`, `change.py` | the change: its sizes and how it is applied |
| `arms.py` | the two arms |
| `calibrate.py` | the scripted recipes |
| `train.py`, `evaluate.py`, `plots.py` | training, evaluation, figures |
| `smoke_test.py` | quick check of all of it |

Import `five_reactor` before `metarl`: it selects the five-reactor plant.
