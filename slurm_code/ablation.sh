#!/bin/bash
# Sourced by the ablation jobs (steps 9-12): the designs and one run per array
# task (metarl/ablation.py). Two designs share each seed's saferl and the
# full variant:
#   FACTORIAL_CONFIGS  z x multi-task: splits ADAPT = meta - saferl into
#                      inference and the disturbed training distribution.
#   LAYER_CONFIGS      the rest of the leave-one-out: each CERL layer (the
#                      Lagrangian, the stage mask, the APN) and the warm start
#                      removed from meta in turn. With full, no_z and
#                      no_multitask from the factorial, the full leave-one-out.
FACTORIAL_CONFIGS=(full no_z no_multitask no_z_multitask)
LAYER_CONFIGS=(no_lagrangian no_mask no_apn no_warmstart)
SEEDS=(0 1 2)
ABL_TAG=ablation

# Every run trains and then evaluates in the same job: 46 scenarios x 100
# tasks in the worker pool, 38-60 s per task on one desktop core, so minutes
# on 12 workers. Training gets 8.5 h to leave room for it inside 9.75 h.
export PLANT_TIME_BUDGET_H=8.5

# Array task i of a design: config CONFIGS[i / 3] with seed SEEDS[i % 3].
# Sets $config and $seed. Usage: pick_run FACTORIAL_CONFIGS
pick_run() {
    local -n configs="$1"
    local i="$SLURM_ARRAY_TASK_ID" n="${#SEEDS[@]}"
    config="${configs[$((i / n))]}"
    seed="${SEEDS[$((i % n))]}"
}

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

# A warm-started variant needs its seed's saferl from step 9.
need_saferl() {
    local f
    for f in saferl.pth saferl_best.pth; do
        [ -f "policy/$ABL_TAG/seed$1/$f" ] || { echo "missing policy/$ABL_TAG/seed$1/$f: run step 9 first"; exit 1; }
    done
}
