#!/bin/bash
# Step 18 (CPU): split the specialists' gain (step 16). Re-evaluates every
# specialist from its checkpoint on the undisturbed pool and every
# specialist's scenario (metarl.ablation.CROSS_SCENARIOS, 7 x 100 tasks),
# then prints the matrix of paired gains over saferl and how much of each
# specialist's own gain comes from knowing the task:
# results/log/$ABL_TAG/cross_vs_saferl.csv and the tables in this log.
# 18 evaluations of 7 scenarios each, about a tenth of step 15's 66 per run.
#SBATCH --job-name=metarl-18-specialist-cross
#SBATCH --cpus-per-task=16
#SBATCH --mem=11328M
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
source cluster/ablation.sh
workers 14
banner

python -m metarl.ablation --tag "$ABL_TAG" --cross-eval
echo "step 18 done: results/log/$ABL_TAG/cross_vs_saferl.csv"
