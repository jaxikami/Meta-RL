#!/bin/bash
# Step 7 (GPU): train meta5, the five-reactor sub-study's arm (from scratch,
# known mid-episode change). Needs step 1 only, so it can run alongside 2-6.
# Writes five_reactor/policy/<tag>/.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 4:41 and 5.19 GB (that run diverged at iteration 550; a longer one may need more).
#SBATCH --job-name=metarl-07-five-train
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=6G
#SBATCH --time=05:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=5.3
# Five reactors make each replay row ~5/3 as large (a full buffer ~3 GB), so
# fewer workers than the three-reactor jobs.
workers 10
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m five_reactor train
echo "step 7 done"
