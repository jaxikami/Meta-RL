#!/bin/bash
# Step 2 (GPU): train saferl in two stages (saferl_scratch -> saferl;
# metarl/training/arms.py). Reuses saferl_scratch if already trained.
# Writes policy/<tag>/saferl{_scratch,}{,_best}.pth and results/log/<tag>/.
# Sized for Narval (7-10 s/iter, both stages ~5-7 h -> 11 h); Rorqual takes ~1.5 h.
#SBATCH --job-name=metarl-02-saferl
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=10304M
#SBATCH --time=11:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
export PLANT_TIME_BUDGET_H=10.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

python -m metarl train_saferl
echo "step 2 done: policy/$PLANT_RUN_TAG/saferl.pth"
