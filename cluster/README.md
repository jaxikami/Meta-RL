# Running on a cluster

Job scripts for the long runs, written for Slurm on the Alliance clusters
(Rorqual, Narval). Each numbered script is one step. In the commands below,
replace `<user>`, `<account>` and `<path>` with your own.

## 1. Set up once

On the cluster's login node, clone the repository, then from its folder:

```bash
bash cluster/00_setup_env.sh
```

This builds the Python environment in `~/venvs/metarl`. Keep its torch
version: a newer one weakens the shield.

## 2. Submit

```bash
export SBATCH_ACCOUNT=<account> PLANT_RUN_TAG=myrun
```

Then choose one:

| command | what runs |
|---|---|
| `bash cluster/submit_main.sh` | main study: steps 2–5 and 13 (auto-runs step 1 if KineticNet is missing) |
| `bash cluster/submit_all.sh` | everything (steps 1–13), each waiting on its dependencies |
| `ABLATION=0 bash cluster/submit_all.sh` | everything except the ablation (steps 9–12) |
| `LAYERS=0 bash cluster/submit_all.sh` | everything except step 11 |
| `FIVE=0 bash cluster/submit_all.sh` | everything except five-reactor (steps 6–8) |
| `mkdir -p slurm_logs; sbatch cluster/04_evaluate.sbatch` | one step |

Optional environment variables:
- `PLANT_POMDP=1`: run the partly hidden biorefinery POMDP (use its own `PLANT_RUN_TAG`).
- `GPU=a100:1`: override `--gpus` on GPU jobs (needed on Narval; Rorqual uses the default `h100:1`).
- `SMOKE=1` / `TRAJ=0`: on `submit_main.sh`, force step 1 first or skip step 13.
- `ABL_TAG`: ablation folder prefix (defaults to `ablation_$PLANT_RUN_TAG`).

Use the account's base name; Slurm adds `_cpu` or `_gpu`.

**Do not run `git pull` while jobs are queued or running.** They load the code
when they start, so they would mix two versions.

| step | what it does | needs | limit |
|---|---|---|---|
| 1 | make KineticNet if missing, check the shield, run both smoke tests | – | 6 GB, 45 min |
| 2 | train `saferl` (both stages) | 1 | GPU, 11 h |
| 3 | train `meta` | 2 | GPU, 30 h |
| 4 | evaluate both | 3 | 10 h |
| 5 | z test (`metarl/evaluation/z_test.py`) | 3 | 40 min |
| 6 | five reactors: scripted reference | 1 | 30 min |
| 7 | five reactors: train both arms | 1 | GPU, 30 h each |
| 8 | five reactors: evaluate | 7 | 10 h |
| 9 | ablation: `saferl` for 3 seeds | 1 | GPU, 14 h each |
| 10 | ablation: `full`, `no_z`, `no_multitask`, `no_z_multitask` | 9 | GPU, 12 runs, 32 h each |
| 11 | ablation: `no_lagrangian`, `no_mask`, `no_apn`, `no_warmstart` | 9 | GPU, 12 runs, 32 h each |
| 12 | ablation: summary and figures | 10, 11 | 10 min |
| 13 | schedule and control charts (`metarl/evaluation/trajectories.py`) | 4 | 30 min |

The limits fit Narval, which is 2 to 9 times slower than Rorqual. On Rorqual,
`saferl` took about 1 h and `meta` about 3 h.

Training cannot resume. Each training job therefore saves and stops shortly
before its time limit (`PLANT_TIME_BUDGET_H`). If you raise one, raise both.
Finished ablation runs are skipped when a step is submitted again.

## 3. Check

```bash
for f in slurm_logs/*.out; do echo "$f: $(tail -1 "$f")"; done
```

- Every log should end with `step N done`.
- `grep -l "time budget" slurm_logs/*.out` lists trainings that ran out of
  time. They are usable but ended early.
- Step 1 prints `SOME CHECKS FAILED` if the shield check fails.
- Out of memory: lower the `workers N` line in that script (about 0.65 GB per
  worker).

## 4. Copy the results back

From PowerShell on your PC, in the repository folder:

```powershell
scp -r <user>@rorqual.alliancecan.ca:<path>/Meta-RL/results .
```

```powershell
scp -r <user>@rorqual.alliancecan.ca:<path>/Meta-RL/five_reactor/results five_reactor/
```

Trained agents are in `policy/<tag>/` (1–2 GB), job logs in `slurm_logs/` and
the shield's check in `am_plot/`.
