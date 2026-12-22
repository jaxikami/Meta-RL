#!/bin/bash
# Step 7 (GPU, array over both arms): train five_reactor's meta5 (task 0) and
# meta5u (task 1) from scratch. Writes five_reactor/policy/<tag>/.
# Five reactors enlarge the replay (~3 GB), so 10 workers inside 14 GB.
#SBATCH --job-name=metarl-07-five-train
#SBATCH --array=0-1
#SBATCH --gpus=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=14400M
#SBATCH --time=30:00:00
#SBATCH --output=slurm_logs/%x-%A_%a.out
source cluster/env.sh
export PLANT_TIME_BUDGET_H=29.8
workers 10
banner
kinetic_current || { echo "no current KineticNet: run step 1 first"; exit 1; }

ARMS=(meta5 meta5u)
ARM=${ARMS[${SLURM_ARRAY_TASK_ID:-0}]}
python -m five_reactor train "$ARM"
echo "step 7 done: $ARM"
