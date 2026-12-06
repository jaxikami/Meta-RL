#!/bin/bash
# Step 14 (GPU, array over config x seed): the headroom test. Trains and
# evaluates ORACLE_CONFIGS (ablation.sh): meta with the plant's true task
# descriptor in z's place, in meta's design (oracle) and ungated without the
# post-fault anchor (oracle_free), 2 configs x 3 seeds. Each warm-starts from
# its seed's saferl (step 9). Narval (Dec 2026): each run plateaued at the
# 1,300-iteration floor in 1.9-2.1 h (no encoder to train), so 8 h, with
# training stopped at 6.5 h, leaves room for its evaluation (66 scenarios).
#SBATCH --job-name=metarl-14-oracle
#SBATCH --array=0-5
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=08:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# still to run.
export PLANT_TIME_BUDGET_H=6.5
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run ORACLE_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 14 done: $config seed $seed"
