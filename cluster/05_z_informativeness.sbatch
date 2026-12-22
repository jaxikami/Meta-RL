#!/bin/bash
# Step 5 (CPU): latent-informativeness test (metarl/evaluation/z_test.py).
# Writes results/log/<tag>/z_informativeness.json.
# Sized for Narval (~13 min -> 40 min); Rorqual takes ~9 min.
#SBATCH --job-name=metarl-05-z-test
#SBATCH --cpus-per-task=16
#SBATCH --mem=1088M
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner
need_checkpoint "$PLANT_RUN_TAG" meta "run step 3 first"

python -m metarl z_informativeness
echo "step 5 done: results/log/$PLANT_RUN_TAG/z_informativeness.json"
