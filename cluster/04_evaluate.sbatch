#!/bin/bash
# Step 4 (CPU): evaluate saferl vs meta on tiers T1-T3 with the shared shield
# (metarl/evaluation/evaluate.py). Writes results/log/<tag>/eval*.json and
# results/plot/<tag>/.
# Sized for Narval (up to 10 h); Rorqual takes ~5 min.
#SBATCH --job-name=metarl-04-evaluate
#SBATCH --cpus-per-task=16
#SBATCH --mem=11328M
#SBATCH --time=10:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner
need_checkpoint "$PLANT_RUN_TAG" saferl "run step 2 first"
need_checkpoint "$PLANT_RUN_TAG" meta "run step 3 first"

python -m metarl evaluate
echo "step 4 done: results/log/$PLANT_RUN_TAG/eval_summary.json"
