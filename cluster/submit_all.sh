#!/bin/bash
# Submit steps 1-13 at once, each waiting for the steps it needs:
#   1 -> 2 -> 3 -> 4 -> 13;   3 -> 5
#   1 -> 6;   1 -> 7 -> 8
#   1 -> 9 (3 seeds) -> 10 (factorial, 12 runs) and 11 (layers, 12 runs) -> 12
#
# Run from the repository root, after step 0:
#   export SBATCH_ACCOUNT=def-yourpi PLANT_RUN_TAG=myrun
#   bash cluster/submit_all.sh
#
# Optional environment variables:
#   PLANT_POMDP=1   train and evaluate on the biorefinery POMDP (default: 0)
#   GPU=a100:1      override --gpus on GPU jobs (e.g. Narval; default: h100:1)
#   ABLATION=0      skip steps 9-12
#   LAYERS=0        skip step 11 (keep factorial only)
#   FIVE=0          skip steps 6-8 (five-reactor sub-study)
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
mkdir -p slurm_logs

TAG="${PLANT_RUN_TAG:-main}"
export PLANT_RUN_TAG="$TAG"
export PLANT_POMDP="${PLANT_POMDP:-0}"
export ABL_TAG="${ABL_TAG:-ablation_$TAG}"

sub() { sbatch --parsable --export=ALL "$@"; }
sub_gpu() {
    if [ -n "${GPU:-}" ]; then
        sub --gpus="$GPU" "$@"
    else
        sub "$@"
    fi
}

j1=$(sub cluster/01_kineticnet_validate_smoke.sbatch)
j2=$(sub_gpu --dependency=afterok:"$j1" cluster/02_train_saferl.sbatch)
j3=$(sub_gpu --dependency=afterok:"$j2" cluster/03_train_meta.sbatch)
j4=$(sub --dependency=afterok:"$j3" cluster/04_evaluate.sbatch)
j5=$(sub --dependency=afterok:"$j3" cluster/05_z_informativeness.sbatch)
j13=$(sub --dependency=afterok:"$j4" cluster/13_trajectories.sbatch)

j6="skipped"; j7="skipped"; j8="skipped"
if [ "${FIVE:-1}" != "0" ]; then
    j6=$(sub --dependency=afterok:"$j1" cluster/06_five_reactor_calibrate.sbatch)
    j7=$(sub_gpu --dependency=afterok:"$j1" cluster/07_five_reactor_train.sbatch)
    j8=$(sub --dependency=afterok:"$j7" cluster/08_five_reactor_evaluate.sbatch)
fi
echo "submitted: 1=$j1 2=$j2 3=$j3 4=$j4 5=$j5 13=$j13 6=$j6 7=$j7 8=$j8 (tag=$TAG pomdp=$PLANT_POMDP gpu=${GPU:-default})"

if [ "${ABLATION:-1}" != "0" ]; then
    j9=$(sub_gpu --dependency=afterok:"$j1" cluster/09_ablation_saferl.sbatch)
    j10=$(sub_gpu --dependency=afterok:"$j9" cluster/10_ablation_factorial.sbatch)
    after="$j10"
    j11="skipped"
    if [ "${LAYERS:-1}" != "0" ]; then
        j11=$(sub_gpu --dependency=afterok:"$j9" cluster/11_ablation_layers.sbatch)
        after="$j10:$j11"
    fi
    j12=$(sub --dependency=afterok:"$after" cluster/12_ablation_summary.sbatch)
    echo "submitted: 9=$j9 10=$j10 11=$j11 12=$j12 (abl_tag=$ABL_TAG)"
fi
echo "watch: squeue -u $USER"
