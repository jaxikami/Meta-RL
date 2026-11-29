#!/bin/bash
# Step 5 (CPU): the latent-informativeness test (does meta's z change what it
# does?). Needs step 3. Writes results/log/<tag>/z_informativeness.json.
#SBATCH --job-name=metarl-05-z-test
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source slurm_code/env.sh
workers 14
banner

python -m metarl z_informativeness
echo "step 5 done: results/log/$PLANT_RUN_TAG/z_informativeness.json"
