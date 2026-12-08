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
#   ORACLE_CONFIGS     the headroom test (steps 14-15): the true task in z's
#                      place, in meta's design and ungated without the
#                      post-fault anchor, read against each seed's saferl.
#   SPECIALIST_CONFIGS the per-task headroom test (steps 16-17): saferl with
#                      no anchor, trained on one evaluation scenario and
#                      evaluated there (metarl.ablation.SPECIALIST_SCENARIOS).
FACTORIAL_CONFIGS=(full no_z no_multitask no_z_multitask)
LAYER_CONFIGS=(no_lagrangian no_mask no_apn no_warmstart)
ORACLE_CONFIGS=(oracle oracle_free)
SPECIALIST_CONFIGS=(spec_leak_step spec_storage_capacity_step
                    spec_feed_gain_extreme spec_combo_staggered_bio
                    spec_mismatch_feed_curve spec_mismatch_drain_head)
SEEDS=(0 1 2)
ABL_TAG="${ABL_TAG:-ablation_fair2}"

# Every run trains and then evaluates in the same job (46 scenarios x 100
# tasks in the worker pool, a few minutes): steps 9-11 set their training
# budget below their time limit to leave room for it.

# Array task i of a design: config CONFIGS[i / 3] with seed SEEDS[i % 3].
# Sets $config and $seed. Usage: pick_run FACTORIAL_CONFIGS
pick_run() {
    local -n configs="$1"
    local i="$SLURM_ARRAY_TASK_ID" n="${#SEEDS[@]}"
    config="${configs[$((i / n))]}"
    seed="${SEEDS[$((i % n))]}"
}

# Train and evaluate one (config, seed). A run whose record holds an
# evaluation of every scenario is skipped, and a trained run missing some (a
# record from before the tiers joined the ablation) is only re-evaluated, so
# a resubmitted array redoes only what is missing.
ablation_run() {
    local config="$1" seed="$2" status
    export PLANT_SEED="$seed"
    export PLANT_RUN_TAG="$ABL_TAG/seed$seed"
    status=$(python -m metarl.ablation --_status "$config" --tag "$ABL_TAG" --seeds "$seed" | tail -1)
    case "$status" in
        done) echo "$config seed $seed already complete: skipping"; return 0 ;;
        eval) echo "ablation: $config, seed $seed: re-evaluating its checkpoint"
              python -m metarl.ablation --_run "$config" --_eval-only ;;
        train) echo "ablation: $config, seed $seed -> policy/$PLANT_RUN_TAG/"
               python -m metarl.ablation --_run "$config" ;;
        *) echo "ablation: unexpected status '$status' for $config seed $seed"; return 1 ;;
    esac
}

# A warm-started variant needs its seed's saferl from step 9.
need_saferl() {
    local f
    for f in saferl.pth saferl_best.pth; do
        [ -f "policy/$ABL_TAG/seed$1/$f" ] || { echo "missing policy/$ABL_TAG/seed$1/$f: run step 9 first"; exit 1; }
    done
}
