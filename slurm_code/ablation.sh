#!/bin/bash
# Sourced by the ablation jobs (steps 9-11): the design and one run per array
# task. The manuscript's design is the z x multi-task factorial, which splits
# ADAPT = meta - saferl into inference and the disturbed training distribution
# (metarl/ablation.py). For the full leave-one-out instead, set
#   CONFIGS=(full no_z no_multitask no_lagrangian no_mask no_apn no_warmstart)
# and step 10's --array to 0-20.
CONFIGS=(full no_z no_multitask no_z_multitask)
SEEDS=(0 1 2)
ABL_TAG=ablation

# Every run trains and then evaluates in the same job, so training gets less
# than the other jobs' 8.75 h to leave room for the evaluation.
export PLANT_TIME_BUDGET_H=8.0

# Train and evaluate one (config, seed); skipped when its record already
# holds an evaluation, so a resubmitted array redoes only what is missing.
ablation_run() {
    local config="$1" seed="$2"
    export PLANT_SEED="$seed"
    export PLANT_RUN_TAG="$ABL_TAG/seed$seed"
    local record="results/log/$PLANT_RUN_TAG/ablation_$config.json"
    if [ -f "$record" ] && python -c "import json, sys; sys.exit(0 if 'eval' in json.load(open('$record')) else 1)"; then
        echo "$config seed $seed already complete ($record): skipping"
        return 0
    fi
    echo "ablation: $config, seed $seed -> policy/$PLANT_RUN_TAG/"
    python -m metarl.ablation --_run "$config"
}
