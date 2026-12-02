#!/bin/bash
# Step 2 (GPU): train saferl from scratch. Needs step 1. Writes
# policy/<tag>/saferl{,_best}.pth and results/log/<tag>/saferl_log.json.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: saferl runs (steps 2 and 9) measured at most 1:16 and 8.28 GB,
# at 810-1,050 iterations. SCRATCH_MIN_ITERS now holds them to at least 1,300
# (~1.5 h at the measured 4.1 s/iteration), so 3 h.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) ran saferl at 7-10 s/iteration: 1,300
# iterations took 2.9 h, so 8 h leaves room for ~2,500.
#SBATCH --job-name=metarl-02-saferl
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10304M
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=7.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m metarl train_saferl
echo "step 2 done: policy/$PLANT_RUN_TAG/saferl.pth"
