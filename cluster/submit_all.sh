#!/bin/bash
# Submit steps 1-13 at once, each waiting for the steps it needs:
#   1 -> 2 -> 3 -> 4 -> 13;   3 -> 5
#   1 -> 6;   1 -> 7 -> 8
#   1 -> 9 (3 seeds) -> 10 (factorial, 12 runs) and 11 (layers, 12 runs) -> 12
#   9 -> 14 (oracle headroom test, 6 runs); 10 and 14 -> 15
# From the repository root, after step 0:  bash cluster/submit_all.sh
# To skip the whole ablation (9-12):       ABLATION=0 bash cluster/submit_all.sh
# To skip only the layer ablation (11):    LAYERS=0 bash cluster/submit_all.sh
# To skip only the headroom test (14-15):  ORACLE=0 bash cluster/submit_all.sh
# The headroom test alone, on an ablation whose steps 9 and 10 already ran:
#                                          bash cluster/submit_oracle.sh
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
# Every job logs to slurm_logs/; Slurm does not create it, and a job whose log
# folder is missing fails without a log.
mkdir -p slurm_logs
sub() { sbatch --parsable "$@"; }

j1=$(sub cluster/01_kineticnet_validate_smoke.sbatch)
j2=$(sub --dependency=afterok:"$j1" cluster/02_train_saferl.sbatch)
j3=$(sub --dependency=afterok:"$j2" cluster/03_train_meta.sbatch)
j4=$(sub --dependency=afterok:"$j3" cluster/04_evaluate.sbatch)
j5=$(sub --dependency=afterok:"$j3" cluster/05_z_informativeness.sbatch)
j13=$(sub --dependency=afterok:"$j4" cluster/13_trajectories.sbatch)
j6=$(sub --dependency=afterok:"$j1" cluster/06_five_reactor_calibrate.sbatch)
j7=$(sub --dependency=afterok:"$j1" cluster/07_five_reactor_train.sbatch)
j8=$(sub --dependency=afterok:"$j7" cluster/08_five_reactor_evaluate.sbatch)
echo "submitted: 1=$j1 2=$j2 3=$j3 4=$j4 5=$j5 13=$j13 6=$j6 7=$j7 8=$j8"
if [ "${ABLATION:-1}" != "0" ]; then
    j9=$(sub --dependency=afterok:"$j1" cluster/09_ablation_saferl.sbatch)
    j10=$(sub --dependency=afterok:"$j9" cluster/10_ablation_factorial.sbatch)
    after="$j10"
    if [ "${LAYERS:-1}" != "0" ]; then
        j11=$(sub --dependency=afterok:"$j9" cluster/11_ablation_layers.sbatch)
        after="$j10:$j11"
    fi
    j12=$(sub --dependency=afterok:"$after" cluster/12_ablation_summary.sbatch)
    echo "submitted: 9=$j9 10=$j10 11=${j11:-skipped} 12=$j12"
    if [ "${ORACLE:-1}" != "0" ]; then
        j14=$(sub --dependency=afterok:"$j9" cluster/14_oracle.sbatch)
        j15=$(sub --dependency=afterok:"$j10:$j14" cluster/15_oracle_summary.sbatch)
        echo "submitted: 14=$j14 15=$j15"
    fi
fi
echo "watch: squeue -u $USER"
