# Every run behind the manuscript, on Rorqual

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
what would be deleted first, run `python slurm_code/remove_stale.py --dry-run`.

The local stale outputs are already deleted. `policy/apn_kinetic.pth` and
`policy/apn_kinetic_data.npz` are already the new KineticNet, so step 1 keeps
them.

These jobs produce every result the manuscript reports:

| manuscript | steps | output |
|---|---|---|
| APN heads, accuracy and certificates (architecture, Table of heads) | 1 | step 1's `.out`, `am_plot/am_validation.png` |
| Case study 1: CERL vs meta-RL on T1a, T1b, T2, T3 | 2, 3, 4 | `results/log/runout/eval_summary.json`, `results/plot/runout/` |
| Case study 1: detection (gate, decoded parameters, latent z) | 5 | `results/log/runout/z_informativeness.json` |
| Case study 2: choice of the structural error ΔC (scripted recipes) | 6 | `five_reactor/results/log/runout/calibration.json` |
| Case study 2: adaptive vs frozen z, both test cases | 7, 8 | `five_reactor/results/` |
| Component ablation (z x multi-task, 3 seeds; the introduction's TODO) | 9, 10, 11 | `results/log/ablation/summary.csv`, `results/plot/ablation/` |

The ablation also repeats meta vs saferl on seeds 0–2 (`full` against each
seed's `saferl`), the seed check the single-seed case study 1 lacks.

Every job asks for at most 16 GB of RAM and stops within 10 h. Training jobs
get one H100 but cap their GPU memory at 14 GiB (15.0 GB) with
`PLANT_GPU_MEM_GB`; training measured ~1.6 GB. Training has no resume, so each
training run also stops itself after 8.75 h (`PLANT_TIME_BUDGET_H`; 8.0 h in
the ablation, whose jobs then evaluate), saving its checkpoints and log first,
inside the 9.5–9.75 h Slurm limit. Shared settings are in `env.sh` and
`ablation.sh`.

## 1. Copy the code to Rorqual

Compute nodes have no internet, and `policy/` is gitignored. From the repository
root on Windows, in PowerShell:

```powershell
tar -czf ..\metarl_rorqual.tar.gz --exclude=.git --exclude=results --exclude=am_plot --exclude=manuscript --exclude=__pycache__ .
```

```powershell
scp ..\metarl_rorqual.tar.gz <user>@rorqual.alliancecan.ca:scratch/
```

Then on Rorqual:

```bash
mkdir -p ~/scratch/Meta-RL && tar xzf ~/scratch/metarl_rorqual.tar.gz -C ~/scratch/Meta-RL && cd ~/scratch/Meta-RL
```

## 2. Run the steps in order

Run them from the repository root. Step 0 runs once, on the login node:

```bash
bash slurm_code/00_setup_env.sh
```

```bash
export SBATCH_ACCOUNT=def-<your PI>
```

Then submit each step once the steps it needs have finished, for example
`sbatch slurm_code/01_kineticnet_validate_smoke.sbatch`. Or submit everything
at once, chained by dependencies, with `bash slurm_code/submit_all.sh`
(`ABLATION=0` leaves out steps 9–11).

| step | script | runs | needs | resources, limit |
|---|---|---|---|---|
| 0 | `00_setup_env.sh` | builds `~/venvs/metarl` (login node) | — | — |
| 1 | `01_kineticnet_validate_smoke.sbatch` | stale outputs deleted (`remove_stale.py`), KineticNet check (retrained only if missing or stale), `metarl.apn.validate`, both smoke tests | 0 | 16 CPU, 16 GB, 3 h |
| 2 | `02_train_saferl.sbatch` | `python -m metarl train_saferl` | 1 | H100, 16 CPU, 16 GB, 9.5 h |
| 3 | `03_train_meta.sbatch` | `python -m metarl train_meta` (warm start from step 2) | 2 | H100, 16 CPU, 16 GB, 9.5 h |
| 4 | `04_evaluate.sbatch` | `python -m metarl evaluate` | 3 | 16 CPU, 16 GB, 9.5 h |
| 5 | `05_z_informativeness.sbatch` | `python -m metarl z_informativeness` | 3 | 16 CPU, 16 GB, 4 h |
| 6 | `06_five_reactor_calibrate.sbatch` | `python -m five_reactor calibrate` | 1 | 16 CPU, 16 GB, 6 h |
| 7 | `07_five_reactor_train.sbatch` | `python -m five_reactor train` | 1 | H100, 16 CPU, 16 GB, 9.5 h |
| 8 | `08_five_reactor_evaluate.sbatch` | `python -m five_reactor evaluate`, then `plot` | 7 | 16 CPU, 16 GB, 9.5 h |
| 9 | `09_ablation_saferl.sbatch` | array 0–2: each seed's saferl (trained, evaluated) | 1 | H100, 16 CPU, 16 GB, 9.75 h each |
| 10 | `10_ablation_variants.sbatch` | array 0–11: `full`, `no_z`, `no_multitask`, `no_z_multitask` x seeds 0–2 | 9 | H100, 16 CPU, 16 GB, 9.75 h each |
| 11 | `11_ablation_summary.sbatch` | `python -m metarl.ablation --summarize-only` | 10 | 2 CPU, 8 GB, 1 h |

Steps 6, 7 and 9 need only step 1, so they can run alongside steps 2–5. An
ablation run whose record already holds an evaluation is skipped, so a
resubmitted array redoes only the runs that failed. For the full
leave-one-out design instead of the factorial, edit `CONFIGS` in
`ablation.sh` and step 10's `--array` (its comment says how).

Expected times are scaled from a 16-core desktop, so Rorqual's may differ:
- saferl: about 5.5 s per iteration, and it stopped at 750 iterations last
  time, so a little over 1 h.
- meta: about 17–20 s per iteration. It now trains at least 1,300 iterations
  (a 300-iteration warm-up, then 1,000 before it may stop on a plateau), so
  about 6–7 h.
- The five-reactor arm took about 8 h at the parent study's budget, so it is
  the run most likely to reach the 8.75 h budget.
- Evaluation is about 4,200 branched episodes, under an hour.

In all, 18 GPU jobs: at most about 175 GPU-hours if every one ran to its
limit, more likely about 120. Most of it is the ablation.

## 3. Check each job

- Each `.out` file ends with `step N done`, and Slurm's `seff <jobid>`
  reports its peak memory (MaxRSS).
- `grep "time budget" *.out` lists runs the budget stopped. Such a run is saved
  and usable, but it ended early, and its log records `stop_reason`. For meta
  and the warm-started ablation variants, check that the last held-out check
  is past iteration 1,300.
- Step 1 prints `APN VALIDATION: SOME CHECKS FAILED` if any APN check fails.
  Locally, every check passed with this KineticNet.
- If a job runs out of memory, lower its `workers N` line (about 0.65 GB per
  worker).

## 4. Copy the results back

Outputs carry the run tag `runout` (set `PLANT_RUN_TAG` before submitting to
change it) and `ablation`:

- `policy/runout/` and `policy/ablation/seed*/`: checkpoints.
- `results/log/{runout,ablation}/` and `results/plot/{runout,ablation}/`: logs,
  evaluations and figures.
- `five_reactor/policy/runout/` and `five_reactor/results/`: the five-reactor
  study.
- `am_plot/am_validation.png`: the APN validation figure.

`$SCRATCH` is purged over time, so copy these back soon after the jobs end.
