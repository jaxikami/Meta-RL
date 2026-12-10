#!/bin/bash
# Submit case study 1 alone (steps 2 -> 3 -> 4 and 3 -> 5) on a repository
# whose KineticNet (step 1) is current: saferl's two stages, meta, the
# evaluation and the latent test, under $PLANT_RUN_TAG (env.sh: fair3).
# From the repository root:  bash cluster/submit_main.sh
set -euo pipefail
: "${SBATCH_ACCOUNT:?first: export SBATCH_ACCOUNT=def-yourpi}"
cd "$(dirname "$0")/.."
mkdir -p slurm_logs
sub() { sbatch --parsable "$@"; }
j2=$(sub cluster/02_train_saferl.sbatch)
j3=$(sub --dependency=afterok:"$j2" cluster/03_train_meta.sbatch)
j4=$(sub --dependency=afterok:"$j3" cluster/04_evaluate.sbatch)
j5=$(sub --dependency=afterok:"$j3" cluster/05_z_informativeness.sbatch)
echo "submitted: 2=$j2 3=$j3 4=$j4 5=$j5 (tag ${PLANT_RUN_TAG:-fair3})"
echo "watch: squeue -u $USER"
