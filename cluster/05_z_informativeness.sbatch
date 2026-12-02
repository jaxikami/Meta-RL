#!/bin/bash
# Step 5 (CPU): the latent-informativeness test (does meta's z change what it
# does?). Needs step 3. Writes results/log/<tag>/z_informativeness.json.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 8:35 and 0.85 GB.
# Narval (Dec 2026: A100, older CPUs than Rorqual's) measured 12:44, so 40 min.
#SBATCH --job-name=metarl-05-z-test
#SBATCH --cpus-per-task=16
#SBATCH --mem=1088M
#SBATCH --time=00:40:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
workers 14
banner

python -m metarl z_informativeness
echo "step 5 done: results/log/$PLANT_RUN_TAG/z_informativeness.json"
