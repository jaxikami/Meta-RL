#!/bin/bash
# Step 11 (CPU, minutes): aggregate the ablation over seeds (paired deltas
# against full) and draw its figures. Needs step 10. Writes
# results/log/ablation/summary.csv and results/plot/ablation/.
#SBATCH --job-name=metarl-11-abl-summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=%x-%j.out
source slurm_code/env.sh
source slurm_code/ablation.sh
banner

python -m metarl.ablation --tag "$ABL_TAG" --summarize-only
echo "step 11 done: results/log/$ABL_TAG/summary.csv"
