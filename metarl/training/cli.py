"""The commands behind ``python -m metarl <mode>``, run from the repository root.

    train_saferl       train saferl in its two stages (saferl_scratch, saferl)
    train_saferl_scratch   the first stage alone
    train_meta         train meta, first training saferl if it is missing
    train_apn          make the shield's training data and train KineticNet
    evaluate           test both arms on every scenario
    z_informativeness  test whether meta's actions really depend on z
    plot_curves        redraw the training curves from the logs
    plot_eval          redraw the evaluation figures from eval.json
    report_eval        redo the significance tests from eval.json
    plot_trajectories  draw single episodes of both arms [scenario ...]
    all                train saferl, train meta, evaluate, z_informativeness
                       (the default)

The README lists the environment variables that change a run.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import (MIN_HARVEST_TITER, MIN_PRODUCT_TITER,
                               MAX_HEAT_LOAD, N_REACTORS, S_MAX, S_MIN)
from metarl.env.pomdp import POMDP_MODE
from metarl.apn.constants import KINETIC_PATH
from metarl.agent.common import LATENT_DIM
from metarl.training.config import SEED, USE_FILM, POLICY_DIR, LOG_DIR
from metarl.training.arms import ARMS, ARM_ORDER
from metarl.training.train import train_with_sources
from metarl.training.evaluate import evaluate
from metarl.training.plots import plot_eval, plot_training_curves
from metarl.training.z_informativeness import z_informativeness


def main(argv):
    """Dispatch to the requested mode; returns the process exit code."""
    mode = argv[1] if len(argv) > 1 else "all"
    print(f"plant saferl-vs-meta study ({N_REACTORS} reactors + central storage)   "
          f"mode={mode}   seed={SEED}   policy_dir={POLICY_DIR}   "
          f"log_dir={LOG_DIR}")
    print(f"latent_dim={LATENT_DIM}  film={USE_FILM}  aux=task  "
          f"pomdp={'on' if POMDP_MODE else 'off'}  "
          f"specs: harvest {MIN_HARVEST_TITER:.0f} / purity "
          f"{MIN_PRODUCT_TITER:.0f} g/L; storage {S_MIN:.0f}..{S_MAX:.0f} kg; "
          f"heat load <= {MAX_HEAT_LOAD:.0f} kg CO2/h")
    print("arms: " + " | ".join(f"{a} ({ARMS[a].summary()})"
                                for a in ARM_ORDER))
    print(f"APN learned heads: {KINETIC_PATH}")

    # Every arm, the compared ones and the stages they start from
    # (saferl_scratch); each trains any missing source first.
    known = {f"train_{a}": a for a in ARMS if not a.startswith("abl_")}
    if mode in known:
        train_with_sources(known[mode])
    elif mode == "train_apn":
        from metarl.training.arms import _train_kinetic
        _train_kinetic()
    elif mode == "evaluate":
        evaluate()
    elif mode == "z_informativeness":
        z_informativeness()
    elif mode == "plot_curves":
        plot_training_curves()
    elif mode == "plot_eval":
        with open(os.path.join(LOG_DIR, "eval.json")) as f:
            results = json.load(f)
        tiers = {}
        summary_path = os.path.join(LOG_DIR, "eval_summary.json")
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                tiers = json.load(f).get("tiers", {})
        plot_eval(results, tiers)
    elif mode == "report_eval":
        from metarl.training.evaluate import report_eval
        report_eval()
    elif mode == "plot_trajectories":
        from metarl.training.trajectories import plot_trajectories
        plot_trajectories(argv[2:] or None)
    elif mode == "all":
        for a in ARM_ORDER:
            train_with_sources(a)
        evaluate()
        z_informativeness()
    else:
        print(f"unknown mode {mode!r}; expected one of "
              f"{', '.join(sorted(known))}, train_apn, evaluate, "
              f"z_informativeness, plot_curves, plot_eval, report_eval, "
              f"plot_trajectories, all")
        return 2
    return 0
