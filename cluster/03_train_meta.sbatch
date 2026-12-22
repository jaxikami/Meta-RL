#!/bin/bash
# Step 3 (GPU): train meta, warm-started from step 2's saferl under policy/<tag>/.
# Writes policy/<tag>/meta{,_best}.pth and results/log/<tag>/meta_log.json.
# Sized for Narval (~19-24 h for 1,300-1,620 iters -> 30 h); Rorqual takes ~3-4.5 h.
#SBATCH --job-name=metarl-03-meta
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=30:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
export PLANT_TIME_BUDGET_H=29.8
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }
need_checkpoint "$PLANT_RUN_TAG" saferl "run step 2 first"

python -m metarl train_meta
echo "step 3 done: policy/$PLANT_RUN_TAG/meta.pth"
