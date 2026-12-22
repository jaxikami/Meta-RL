# The experiments

What is tested, how to run it and where the results go. The two main numbers,
violation burden *B* and net production *Π*, are defined in
[evaluation_metrics.md](evaluation_metrics.md).

## 1. Main study: `saferl` against `meta`

```powershell
python -m metarl evaluate
```

Both agents run the same 100 tasks in 21 scenarios. The scenarios fall into
three tiers, each asking for something `meta` did not see in training:

| tier | new to `meta` | scenarios |
|---|---|---|
| T1 | sizes beyond training | `out_of_distribution` (plant parameters spread 1.8 times wider) and `<fault>_extreme` for each of the 11 faults |
| T2 | combinations | `combo_*`: three faults at once, or staggered |
| T3 | a wrong plant model | `mismatch_*`: one reaction rate or valve behaves differently from the start, with no fault |

A fault on one reactor rotates over the reactors from task to task, the same
way for both agents. To save time, each task's undisturbed part is simulated
once and every fault continues from a saved copy.

Outputs, in `results/log/<tag>/` and `results/plot/<tag>/`:

| file | content |
|---|---|
| `eval_summary.json` | the verdicts: per tier, with corrected significance tests |
| `eval.json` | every scenario's numbers |
| `compare_tiers.png` | gain in Π and cut in B per tier |
| `compare_tier_burden_pie.png` | which constraints make up the violations |
| `compare_adapt.png` | the gap in each scenario |

**Trajectories.** `python -m metarl plot_trajectories [scenario ...]` replays
one task per scenario and draws the reactor schedule, tank level and heat
load. `PLANT_TRAJ_PICK` chooses the task: `median` (default), `best` or
`worst`.

## 2. z test: does `z` matter?

```powershell
python -m metarl z_informativeness
```

A better score does not prove that `meta` uses `z`. This test checks that `z`
differs between plants, that the actor's actions change with `z`, and that
giving `meta` the wrong `z` makes it worse. The result is in
`z_informativeness.json`.

## 3. Ablation: which parts of `meta` matter?

```powershell
python -m metarl.ablation
```

This trains `meta` again with one part removed, over three seeds:

| variant | removed |
|---|---|
| `no_z` | the encoder, `z` and the gate |
| `no_multitask` | training on varied plants and faults |
| `no_lagrangian` | the rising constraint prices (fixed penalties instead) |
| `no_mask` | the stage mask |
| `no_apn` | the shield |
| `no_warmstart` | starting from `saferl` |

`--dry-run` lists the runs, `--summarize-only` redraws the results, and
`--help` shows the rest. The full set is 24 trainings, so run it on a cluster.
Without faults in training the gate never opens, so `no_multitask` acts
exactly as `saferl`. To see what `z` adds, compare `no_z` with
`no_z_multitask`.

## 4. Five-reactor study

A separate question on a larger plant: what is it worth to know in advance
that a change is coming? See
[five_reactor/README.md](../five_reactor/README.md).
