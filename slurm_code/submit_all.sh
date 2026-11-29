#!/bin/bash
# Submit steps 1-13 at once, each waiting for the steps it needs:
#   1 -> 2 -> 3 -> 4 -> 13;   3 -> 5
#   1 -> 6;   1 -> 7 -> 8
#   1 -> 9 (3 seeds) -> 10 (factorial, 12 runs) and 11 (layers, 12 runs) -> 12
# From the repository root, after step 0:  bash slurm_code/submit_all.sh
# To skip the whole ablation (9-12):       ABLATION=0 bash slurm_code/submit_all.sh
# To skip only the layer ablation (11):    LAYERS=0 bash slurm_code/submit_all.sh
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
# Every job logs to slurm_logs/; Slurm does not create it, and a job whose log
# folder is missing fails without a log.
mkdir -p slurm_logs
sub() { sbatch --parsable "$@"; }

j1=$(sub slurm_code/01_kineticnet_validate_smoke.sbatch)
j2=$(sub --dependency=afterok:"$j1" slurm_code/02_train_saferl.sbatch)
j3=$(sub --dependency=afterok:"$j2" slurm_code/03_train_meta.sbatch)
j4=$(sub --dependency=afterok:"$j3" slurm_code/04_evaluate.sbatch)
j5=$(sub --dependency=afterok:"$j3" slurm_code/05_z_informativeness.sbatch)
j13=$(sub --dependency=afterok:"$j4" slurm_code/13_trajectories.sbatch)
j6=$(sub --dependency=afterok:"$j1" slurm_code/06_five_reactor_calibrate.sbatch)
j7=$(sub --dependency=afterok:"$j1" slurm_code/07_five_reactor_train.sbatch)
j8=$(sub --dependency=afterok:"$j7" slurm_code/08_five_reactor_evaluate.sbatch)
echo "submitted: 1=$j1 2=$j2 3=$j3 4=$j4 5=$j5 13=$j13 6=$j6 7=$j7 8=$j8"
if [ "${ABLATION:-1}" != "0" ]; then
    j9=$(sub --dependency=afterok:"$j1" slurm_code/09_ablation_saferl.sbatch)
    j10=$(sub --dependency=afterok:"$j9" slurm_code/10_ablation_factorial.sbatch)
    after="$j10"
    if [ "${LAYERS:-1}" != "0" ]; then
        j11=$(sub --dependency=afterok:"$j9" slurm_code/11_ablation_layers.sbatch)
        after="$j10:$j11"
    fi
    j12=$(sub --dependency=afterok:"$after" slurm_code/12_ablation_summary.sbatch)
    echo "submitted: 9=$j9 10=$j10 11=${j11:-skipped} 12=$j12"
fi
echo "watch: squeue -u $USER"
