#!/bin/bash
# Step 17 (CPU): read the per-task headroom test. Pairs every specialist (and
# whatever else is evaluated under $ABL_TAG) against its seed's saferl per task:
# results/log/$ABL_TAG/summary_vs_saferl.csv and the per-scenario tables in the
# log. Aggregates records only (saferl was evaluated on every scenario in steps
# 9 and 15), so it needs no worker pool.
#SBATCH --job-name=metarl-17-specialist-summary
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
source cluster/ablation.sh
banner

python -m metarl.ablation --tag "$ABL_TAG" --baseline saferl --summarize-only
echo "step 17 done: results/log/$ABL_TAG/summary_vs_saferl.csv"
