#!/bin/bash
# Step 3 (GPU): train meta, warm-started from step 2's saferl in the same
# policy/<tag>/. Writes policy/<tag>/meta{,_best}.pth.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: warm-started meta runs (steps 3 and 10) measured at most 3:03 and 10.11 GB;
# 4.5 h leaves room for a run that no longer plateaus on its own shield.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) ran meta at 23 s/iteration in the warm-up
# and 57 s after it (the held-out checks then run every 10 iterations): 1,300
# iterations take ~19 h, Rorqual's 1,620 ~24 h, so 30 h. The 6.45 h budget
# stopped the first Narval run at 576.
#SBATCH --job-name=metarl-03-meta
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=30:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
# Training stops itself here, inside the time limit, with its evaluation
# (if any) still to run.
export PLANT_TIME_BUDGET_H=29.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }
for f in saferl.pth saferl_best.pth; do
    [ -f "policy/$PLANT_RUN_TAG/$f" ] || { echo "missing policy/$PLANT_RUN_TAG/$f: run step 2 first"; exit 1; }
done

python -m metarl train_meta
echo "step 3 done: policy/$PLANT_RUN_TAG/meta.pth"
