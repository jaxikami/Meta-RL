#!/bin/bash
# Step 13 (CPU, minutes): schedule (Gantt) and control charts of saferl vs meta
# on single evaluation tasks (metarl/evaluation/trajectories.py). Needs step 4.
# Pass scenario names to draw specific ones, e.g.:
#   sbatch cluster/13_trajectories.sbatch leak_extreme combo_staggered_storage
# Writes results/plot/<tag>/trajectories_{median,best}/ and
# results/log/<tag>/trajectories_{median,best}.json.
#SBATCH --job-name=metarl-13-trajectories
#SBATCH --cpus-per-task=4
#SBATCH --mem=1536M
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
banner
[ -f "results/log/$PLANT_RUN_TAG/eval.json" ] || { echo "no eval.json: run step 4 first"; exit 1; }
need_checkpoint "$PLANT_RUN_TAG" saferl "run step 2 first"
need_checkpoint "$PLANT_RUN_TAG" meta "run step 3 first"

for pick in median best; do
    PLANT_TRAJ_PICK="$pick" python -m metarl plot_trajectories "$@"
    mkdir -p "results/plot/$PLANT_RUN_TAG/trajectories_$pick"
    mv results/plot/"$PLANT_RUN_TAG"/trajectory_*.png "results/plot/$PLANT_RUN_TAG/trajectories_$pick/"
done
echo "step 13 done: results/plot/$PLANT_RUN_TAG/trajectories_{median,best}/"
