#!/bin/bash
# Step 12 (CPU, minutes): aggregate both ablation designs over seeds (paired deltas
# against full) and draw their figures. Needs steps 10 and 11. Writes
# results/log/$ABL_TAG/summary.csv and results/plot/$ABL_TAG/.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 0:18 and 0.71 GB (one minute is Slurm's floor).
# Narval (Dec 2026: A100, older CPUs than Rorqual's): 10 min.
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
