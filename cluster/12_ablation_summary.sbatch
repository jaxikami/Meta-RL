#!/bin/bash
# Step 12 (CPU, minutes): aggregate ablation runs over seeds and draw figures
# (metarl/ablation/summary.py, figures.py). Needs steps 10 and 11.
# Writes results/log/$ABL_TAG/summary.csv and results/plot/$ABL_TAG/.
#SBATCH --job-name=metarl-12-abl-summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=1088M
#SBATCH --time=00:10:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
source cluster/ablation.sh
banner

python -m metarl.ablation --tag "$ABL_TAG" --summarize-only
echo "step 12 done: results/log/$ABL_TAG/summary.csv"
