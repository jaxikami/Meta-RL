#!/bin/bash
# Step 16 (GPU, array over scenario x seed): the per-task headroom test.
# Trains and evaluates SPECIALIST_CONFIGS (ablation.sh): saferl, warm-started
# from its seed's saferl (step 9) with no anchor, trained on one evaluation
# scenario only and evaluated there, 6 scenarios x 3 seeds. A specialist knows
# its task from t = 0, so if it cannot beat saferl on its scenario, no design
# of z can. Sized from step 14 (no encoder, 1,300-iteration floor in ~2 h on
# Narval); a held-out check and the evaluation cover one scenario, not 12 / 66.
#SBATCH --job-name=metarl-16-specialist
#SBATCH --array=0-17
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=12352M
#SBATCH --time=05:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
source cluster/ablation.sh
# Training stops itself here, inside the time limit, with its evaluation
# still to run.
export PLANT_TIME_BUDGET_H=4.5
workers 12
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

pick_run SPECIALIST_CONFIGS
need_saferl "$seed"
ablation_run "$config" "$seed"
echo "step 16 done: $config seed $seed"
