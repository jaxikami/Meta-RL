#!/bin/bash
# Submit the main study:
#   [1 ->] 2 (saferl) -> 3 (meta) -> 4 (evaluate) [-> 13 (trajectories)]
#                                 -> 5 (z_informativeness)
#
# Run from the repository root:
#   export SBATCH_ACCOUNT=def-yourpi PLANT_RUN_TAG=myrun
#   bash cluster/submit_main.sh
#
# Optional environment variables:
#   PLANT_POMDP=1   train and evaluate on the biorefinery POMDP (default: 0)
#   GPU=a100:1      override --gpus on GPU jobs (e.g. Narval; default: h100:1)
#   SMOKE=1         run step 1 (KineticNet + smoke tests) first; auto-enabled
#                   when policy/apn_kinetic.pth is missing
#   TRAJ=0          skip step 13 (trajectory charts)
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
mkdir -p slurm_logs

TAG="${PLANT_RUN_TAG:-main}"
export PLANT_RUN_TAG="$TAG"
export PLANT_POMDP="${PLANT_POMDP:-0}"

sub() { sbatch --parsable --export=ALL "$@"; }
sub_gpu() {
    if [ -n "${GPU:-}" ]; then
        sub --gpus="$GPU" "$@"
    else
        sub "$@"
    fi
}

dep1=()
j1="skipped"
if [ "${SMOKE:-0}" != "0" ] || [ ! -f policy/apn_kinetic.pth ]; then
    j1=$(sub cluster/01_kineticnet_validate_smoke.sbatch)
    dep1=(--dependency=afterok:"$j1")
fi

j2=$(sub_gpu "${dep1[@]}" cluster/02_train_saferl.sbatch)
j3=$(sub_gpu --dependency=afterok:"$j2" cluster/03_train_meta.sbatch)
j4=$(sub --dependency=afterok:"$j3" cluster/04_evaluate.sbatch)
j5=$(sub --dependency=afterok:"$j3" cluster/05_z_informativeness.sbatch)

j13="skipped"
if [ "${TRAJ:-1}" != "0" ]; then
    j13=$(sub --dependency=afterok:"$j4" cluster/13_trajectories.sbatch)
fi

echo "submitted: 1=$j1 2=$j2 3=$j3 4=$j4 5=$j5 13=$j13 (tag=$TAG pomdp=$PLANT_POMDP gpu=${GPU:-default})"
echo "watch: squeue -u $USER"
