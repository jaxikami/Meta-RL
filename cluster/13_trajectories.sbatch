#!/bin/bash
# Step 13 (CPU, minutes): the schedule (Gantt) and control charts of CERL and
# meta-RL on one evaluation task per scenario (metarl/evaluation/trajectories.py).
# Needs step 4 (eval.json and the checkpoints). By default it draws the three
# scenarios with the largest mean paired gain, on their median-gain task
# (a typical episode) and on their best one; name scenarios to draw others:
#   sbatch cluster/13_trajectories.sbatch leak_extreme combo_staggered_storage
# Writes results/plot/<tag>/trajectory_<scenario>.png (the last pick run
# overwrites the figure, so each pick runs into its own folder) and
# results/log/<tag>/trajectories_<pick>.json.
# Sized from Rorqual (Nov 2026), rounded to 0.5 GB / 0.5 h: measured 0:43 and 1.38 GB.
# Narval (Dec 2026: A100, older CPUs than Rorqual's): 30 min.
#SBATCH --job-name=metarl-13-trajectories
#SBATCH --cpus-per-task=4
# 1.5 GB, in MB: Slurm takes whole numbers.
#SBATCH --mem=1536M
#SBATCH --time=00:30:00
#SBATCH --output=slurm_logs/%x-%j.out
source cluster/env.sh
banner
[ -f "results/log/$PLANT_RUN_TAG/eval.json" ] || { echo "no eval.json: run step 4 first"; exit 1; }

for pick in median best; do
    PLANT_TRAJ_PICK="$pick" python -m metarl plot_trajectories "$@"
    mkdir -p "results/plot/$PLANT_RUN_TAG/trajectories_$pick"
    mv results/plot/"$PLANT_RUN_TAG"/trajectory_*.png "results/plot/$PLANT_RUN_TAG/trajectories_$pick/"
done
echo "step 13 done: results/plot/$PLANT_RUN_TAG/trajectories_{median,best}/"
