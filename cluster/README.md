# Every run behind the manuscript, on Rorqual

**The `fair2` rerun (2026-12-03).** On Narval, the `fair` saferl peaked at
iteration 290 and collapsed at ~1,000, so meta started from, and was compared
against, an early and unstable CERL agent. saferl now trains in two stages
(`saferl_scratch`, then `saferl` from its best checkpoint with the warm
start's stabilizers; see `metarl/training/arms.py`), so every agent that
depends on it is retrained under the new tags `fair2` and `ablation_fair2`.
The five-reactor arms retrain too, so meta5 and meta5u come from the same
code. Rollout workers are now held to one thread of every pool, which
Narval's 15-35x slower evaluations pointed to, and the evaluations print
their progress.

**The `fair` rerun (after 2026-11-29).** The `runout` run exposed code faults
that changed what it measured: meta trained and was selected on its own
refined shield (the evaluation swaps in saferl's), the five-reactor workers
never ran, its decoded draw was read from an untrained head, its latent was
given no reason to encode the draw, divergence stopping read one noisy
check, and saferl could stop at 810 iterations while meta trained 1,620 more.
Every agent is retrained. The outputs go to the new tags `fair` and
`ablation_fair`, so the `runout` and `ablation` outputs stay for comparison
and the ablation does not skip runs on their old records.

The APN gained a learned storage run-out head, so every trained agent is
stale. Step 1 starts by deleting everything trained before it
(`remove_stale.py`):
- a KineticNet without the drain head and a dataset without the discharge
  profile (step 1 then retrains them);
- every agent checkpoint whose embedded KineticNet has no drain head, under
  `policy/` and `five_reactor/policy/`;
- every log and result under `results/` and `five_reactor/results/` written
  before the new KineticNet (2026-11-28 21:00 EST). The ablation skips a run
  whose record holds an evaluation, so a stale record left in place would be
  reported as new.

Deletion is permanent. The checks read each file's content where they can,
so re-running step 1 after the retrain leaves the new outputs alone. To see
what would be deleted first, run `python cluster/remove_stale.py --dry-run`.

The local stale outputs are already deleted. `policy/apn_kinetic.pth` and
`policy/apn_kinetic_data.npz` are already the new KineticNet, so step 1 keeps
them.

These jobs produce every result the manuscript reports:

| manuscript | steps | output |
|---|---|---|
| APN heads, accuracy and certificates (architecture, Table of heads) | 1 | step 1's log in `slurm_logs/`, `am_plot/am_validation.png` |
| Case study 1: CERL vs meta-RL on T1a, T1b, T2, T3 | 2, 3, 4 | `results/log/fair2/eval_summary.json` (its `corrected` tests), `results/plot/fair2/` |
| Case study 1: detection (gate, decoded parameters, latent z) | 5 | `results/log/fair2/z_informativeness.json` |
| Case study 1: schedule (Gantt) and control charts of both agents on one task per scenario | 13 | `results/plot/fair2/trajectories_{median,best}/` |
| Case study 2: choice of the structural error ΔC (scripted recipes) | 6 | `five_reactor/results/log/fair2/calibration.json` |
| Case study 2: meta-RL trained with vs without the known change (and adaptive vs frozen z), both test cases | 7, 8 | `five_reactor/results/` |
| Component ablation: z x multi-task factorial (the introduction's TODO) | 9, 10, 12 | `results/log/ablation_fair2/summary.csv`, `results/plot/ablation_fair2/` |
| Layer ablation: meta without the Lagrangian, the stage mask, the APN or the warm start (contribution 1) | 9, 11, 12 | the same summary, rows `no_lagrangian`, `no_mask`, `no_apn`, `no_warmstart` |
| Headroom test: meta with the true task in z's place (`oracle`), and ungated without the post-fault anchor (`oracle_free`), each against its seed's saferl on the grid and tiers T1–T3 | 9, 10, 14, 15 | `results/log/ablation_fair2/summary_vs_saferl.csv`, step 15's log (per-tier table) |
| Per-task headroom test: saferl with no anchor trained on one scenario (`spec_<scenario>`), against its seed's saferl on that scenario | 9, 16, 17 | `results/log/ablation_fair2/summary_vs_saferl.csv`, step 17's log |
| Cross-evaluation of the specialists: how much of each one's gain is knowing its task, not a better policy | 16, 18 | `results/log/ablation_fair2/cross_vs_saferl.csv`, step 18's log |

**The headroom test (2026-12-05).** In `fair2` meta tied saferl and its
actor ignored z, so steps 14–15 ask whether knowing the task is worth anything
here at all. They reuse the ablation's saferl and full runs: on an ablation
whose steps 9 and 10 are done, `bash cluster/submit_oracle.sh` submits just
them. The ablation's evaluation now also runs case study 1's tiers (66
scenarios, from 46), so step 15 first re-evaluates each seed's saferl and full
from their checkpoints. The descriptor holds no structural model error, so the
oracle knows nothing more than meta under T3. If `oracle_free` cannot beat
saferl on T1 and T2, no design of z can, and the claim has to change.

**The per-task headroom test (2026-12-08).** The Dec 7 oracle rerun did not
beat saferl, but the oracle trains under meta's protocol (warm start, anchor,
no-regression selection), which holds it near saferl, so steps 16–17 measure
the headroom directly. Each `spec_<scenario>` is saferl, warm-started with no
anchor, trained on one evaluation scenario only and selected on held-out
tasks under it. It knows its task from t = 0, so it bounds what any task
information is worth there. On an ablation whose step 9 is done,
`bash cluster/submit_specialist.sh` submits them (18 runs, ~2 h each). If the
specialists gain about 1% or less, the scenarios have no headroom and need
redesigning. If they gain several percent, meta's training is what holds z back.

**Cross-evaluation (2026-12-09).** The specialists gained 6–33% over saferl on
4 of 6 scenarios, but they also beat saferl's undisturbed score, so part of
that gain is a better policy rather than knowledge of the task. Step 18
(`sbatch cluster/18_specialist_cross.sbatch`, CPU, once step 16 is done)
re-evaluates each specialist on the undisturbed pool and on every
specialist's scenario. On each scenario, the specialist's lead over the best
other specialist is what knowing the task is worth, the most z could gain.

Both ablation designs run over seeds 0–2 and share each seed's `saferl` and
`full`. Together they are the full leave-one-out (`full` minus each of z,
multi-task, Lagrangian, mask, APN and warm start) plus `no_z_multitask`. They
also repeat meta vs saferl on three seeds (`full` against each seed's
`saferl`), the seed check the single-seed case study 1 lacks.

Each job's time and memory come from what it used on Rorqual (November 2026,
`sacct`): the largest run of its kind, so steps 2 and 9 share saferl's
numbers and steps 3, 10 and 11 meta's, rounded to 0.5 GB and (for jobs over
an hour) 0.5 h. That leaves 9–23% headroom; the 1 GB floor gives the two
smallest jobs more. The time limits are now sized from Narval (December
2026), which ran 2 to 9 times slower than Rorqual (below); on Rorqual the
jobs finish far inside them. Memory is unchanged. Every job stays under 32 h
and 14 GB. Training jobs get one H100 but cap their GPU
memory at 14 GiB (15.0 GB) with `PLANT_GPU_MEM_GB`; training measured
~1.6 GB. Training has no resume, so each training job sets
`PLANT_TIME_BUDGET_H` just under its time limit: a run that has not stopped
early by then stops itself, saving its checkpoints and log first, before
Slurm would kill it. Shared settings are in `env.sh` and `ablation.sh`.

The limits fit the runs seen so far. A change that makes training run longer
(the five-reactor arm, which diverged at iteration 550, once fixed) needs its
time limit and budget raised together: `grep "time budget" slurm_logs/*.out`
shows a run the budget stopped.

## 1. Get the code onto Rorqual

The repository lives at `/lustre09/project/6001231/zxiu/Meta-RL`. Push from
your PC first, then pull there (from a login node: compute nodes have no
internet):

```powershell
git -C "C:\Work Env\Research Related\Meta-RL" push origin main
```

```bash
cd /lustre09/project/6001231/zxiu/Meta-RL && git pull
```

Never pull while jobs are running: their worker processes re-import the code
when they start. `policy/` is gitignored, so KineticNet does not come with the
pull; step 1 retrains it when it is missing or stale.

The smoke test compares the ported files with `../Fermentation-PPO` when that
checkout exists. An out-of-date checkout fails the comparison and stops step 1,
so either keep it pulled or leave it out (the check is then skipped).

## 2. Run the steps in order

Run them from the repository root. Step 0 runs once, on the login node (it
builds `~/venvs/metarl`; skip it if that already exists):

```bash
bash cluster/00_setup_env.sh
```

```bash
export SBATCH_ACCOUNT=def-laricard
```

Submit with the account's base name: Slurm adds `_cpu` or `_gpu` itself.
Submit everything at once, chained by dependencies, with
`bash cluster/submit_all.sh` (`ABLATION=0` leaves out steps 9–12, `LAYERS=0`
only step 11). Or submit each step once the steps it needs have finished, for
example `sbatch cluster/01_kineticnet_validate_smoke.sbatch`, after
`mkdir -p slurm_logs` once: every job writes its log there, and Slurm does not
create the folder (a job without it fails with no log).

| step | script | runs | needs | resources, limit |
|---|---|---|---|---|
| 0 | `00_setup_env.sh` | builds `~/venvs/metarl` (login node) | — | — |
| 1 | `01_kineticnet_validate_smoke.sbatch` | stale outputs deleted (`remove_stale.py`), KineticNet check (retrained only if missing or stale), `metarl.apn.validate`, both smoke tests | 0 | 16 CPU, 2.5 GB, 45 min |
| 2 | `02_train_saferl.sbatch` | `python -m metarl train_saferl` (stage 1 `saferl_scratch`, then stage 2 `saferl` from its best) | 1 | H100, 16 CPU, 10 GB, 11 h |
| 3 | `03_train_meta.sbatch` | `python -m metarl train_meta` (warm start from step 2) | 2 | H100, 16 CPU, 12 GB, 30 h |
| 4 | `04_evaluate.sbatch` | `python -m metarl evaluate` | 3 | 16 CPU, 11 GB, 10 h |
| 5 | `05_z_informativeness.sbatch` | `python -m metarl z_informativeness` | 3 | 16 CPU, 1 GB, 40 min |
| 6 | `06_five_reactor_calibrate.sbatch` | `python -m five_reactor calibrate` | 1 | 16 CPU, 1 GB, 30 min |
| 7 | `07_five_reactor_train.sbatch` | array 0–1: `python -m five_reactor train meta5`, `... train meta5u` | 1 | H100, 16 CPU, 14 GB, 30 h each |
| 8 | `08_five_reactor_evaluate.sbatch` | `python -m five_reactor evaluate` (both arms, paired), then `plot` | 7 | 16 CPU, 9.5 GB, 10 h |
| 9 | `09_ablation_saferl.sbatch` | array 0–2: each seed's saferl (both stages, trained, evaluated) | 1 | H100, 16 CPU, 10 GB, 14 h each |
| 10 | `10_ablation_factorial.sbatch` | array 0–11: `full`, `no_z`, `no_multitask`, `no_z_multitask` x seeds 0–2 | 9 | H100, 16 CPU, 12 GB, 32 h each |
| 11 | `11_ablation_layers.sbatch` | array 0–11: `no_lagrangian`, `no_mask`, `no_apn`, `no_warmstart` x seeds 0–2 | 9 | H100, 16 CPU, 12 GB, 32 h each |
| 12 | `12_ablation_summary.sbatch` | `python -m metarl.ablation --summarize-only` (both designs) | 10, 11 | 2 CPU, 1 GB, 10 min |
| 13 | `13_trajectories.sbatch` | `python -m metarl plot_trajectories`, median and best task | 4 | 4 CPU, 1.5 GB, 30 min |

Step 13 draws the three scenarios where meta-RL gains most on average, on
their median-gain task (a typical episode) and their best one; to draw
others, name them: `sbatch cluster/13_trajectories.sbatch leak_extreme`.
After a finished run it can be submitted on its own.

Steps 6, 7 and 9 need only step 1, so they can run alongside steps 2–5, and
steps 10 and 11 can run side by side. An ablation run whose record already
holds an evaluation is skipped, so a resubmitted array redoes only the runs
that failed. The designs' configs are `FACTORIAL_CONFIGS` and
`LAYER_CONFIGS` in `ablation.sh`.

Measured on Rorqual (one H100, 16 cores), the run of November 2026:
- saferl: 56 min (810 iterations); the ablation's seeds took 54–76 min.
- meta: 2 h 52 (1,620 iterations); the warm-started ablation variants took
  1 h 13 – 3 h 03, evaluation included.
- The five-reactor arm (then only meta5): 4 h 41, until it diverged at
  iteration 550.
- Evaluation 5 min, the latent test 9 min, the calibration 1.5 min.

The whole run took about 60 GPU-hours (36 jobs), most of it the ablation's
24 runs.

Measured on Narval (one A100, 16 cores, older CPUs), the run of December 2026:
- saferl: 7–10 s per iteration, 2.9 h for 1,300 iterations; an ablation
  seed's evaluation took another 1.4 h.
- meta: 23 s per iteration in the warm-up and 57 s after it (the held-out
  checks then run every 10 iterations), so ~19 h for 1,300 iterations. The
  6.45 h budget stopped it at 576.
- The five-reactor arms: meta5 21–26 s per iteration (diverged at 860),
  meta5u 44–51 s (stopped by its budget at 1,010).
- The evaluation, the calibration and the five-reactor evaluation ran past
  Rorqual's limits; the latent test took 13 min.

At those speeds the full ablation takes about 700 GPU-hours.

## 3. Check each job

- Each log in `slurm_logs/` ends with `step N done`, and Slurm's
  `seff <jobid>` reports its peak memory (MaxRSS). To see every last line:
  `for f in slurm_logs/*.out; do echo "$f: $(tail -1 "$f")"; done`.
- `grep -l "time budget" slurm_logs/*.out` lists runs the budget stopped. Such a run is saved
  and usable, but it ended early, and its log records `stop_reason`. For meta
  and the warm-started ablation variants, check that the last held-out check
  is past iteration 1,300.
- Step 1 prints `APN VALIDATION: SOME CHECKS FAILED` if any APN check fails.
  Locally, every check passed with this KineticNet.
- If a job runs out of memory, lower its `workers N` line (about 0.65 GB per
  worker).

## 4. Copy the results back

Outputs carry the run tag `fair2` (set `PLANT_RUN_TAG` before submitting to
change it) and `ablation_fair2` (`ABL_TAG`):

- `policy/fair2/` and `policy/ablation_fair2/seed*/`: checkpoints.
- `results/log/{fair2,ablation_fair2}/` and `results/plot/{fair2,ablation_fair2}/`: logs,
  evaluations and figures.
- `five_reactor/policy/fair2/` and `five_reactor/results/`: the five-reactor
  study.
- `am_plot/am_validation.png`: the APN validation figure.
- `slurm_logs/`: the job logs (step 1's holds the APN validation numbers).

From PowerShell on your PC (`policy/` is 1–2 GB; the manuscript needs only the
rest):

```powershell
scp -r zxiu@rorqual.alliancecan.ca:/lustre09/project/6001231/zxiu/Meta-RL/results zxiu@rorqual.alliancecan.ca:/lustre09/project/6001231/zxiu/Meta-RL/am_plot zxiu@rorqual.alliancecan.ca:/lustre09/project/6001231/zxiu/Meta-RL/slurm_logs "C:\Work Env\Research Related\Meta-RL\"
```

```powershell
scp -r zxiu@rorqual.alliancecan.ca:/lustre09/project/6001231/zxiu/Meta-RL/five_reactor/results "C:\Work Env\Research Related\Meta-RL\five_reactor\"
```

Memory requests are written in M, as the GiB size plus 64 M (`--mem=12352M`
for 12 GiB). A request in G, or in M that is an exact multiple of 1024,
makes `sbatch` print a "likely submitted as 12.0G" note.
