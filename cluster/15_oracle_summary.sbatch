#!/bin/bash
# Step 15 (CPU): read the headroom test. Re-evaluates each seed's saferl and
# full on the tiers they predate (from their checkpoints, ~10 min each), then
# pairs every config against saferl per task within a seed:
# results/log/$ABL_TAG/summary_vs_saferl.csv and a per-tier table in the log.
# Needs steps 9, 10 (full) and 14. Memory as step 4 (an evaluation in the
# worker pool).
#SBATCH --job-name=metarl-15-oracle-summary
#SBATCH --cpus-per-task=16
#SBATCH --mem=11328M
#SBATCH --time=03:00:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
source cluster/ablation.sh
workers 14
banner

python -m metarl.ablation --tag "$ABL_TAG" --configs full "${ORACLE_CONFIGS[@]}" --baseline saferl
echo "step 15 done: results/log/$ABL_TAG/summary_vs_saferl.csv"
