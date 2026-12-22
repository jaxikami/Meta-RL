"""Ablation study of the meta arm's components.

Trains and evaluates variants of the ``meta`` arm in which individual
components are switched off, to measure what each one contributes to
production and constraint satisfaction. It is the Safe PPO study's design
(``Fermentation-PPO/ablation.py``) on this study's arms: every variant is an
``ArmSpec`` that differs from ``ARMS["meta"]`` only in the switches below, and
is trained, selected and evaluated by the study's own code.

Components (all on in ``full``, which is ``ARMS["meta"]``):
    z           Latent task inference: the GRU posterior, FiLM conditioning,
                the aux head, the privileged critics and the adaptation gate.
                Ablated by ``use_context=False``: a context-free SAC agent on
                the same disturbed task stream, warm-started from saferl,
                acting without a gate.
    multitask   The disturbed training distribution: a fresh prior task every
                episode and mid-episode faults. Ablated by
                ``multitask=False``: meta's machinery trained on the nominal
                task only, acting without a gate (its detector would never
                see a fault, so saferl would act everywhere). Its held-out
                selection runs the undisturbed checks only, as saferl's does.
    lagrangian  Adaptive dual multipliers. Ablated by ``lagrangian=False``:
                Fermentation-PPO's no-Lagrangian case study, the duals frozen
                at 0 and fixed per-violation penalties instead. The soft walls
                and barriers are kept.
    mask        Structural stage mask. Ablated by ``action_mask=False``. Safe
                PPO's environment keeps only its batch-boundary interlock (no
                discharge outside unload), so the rest of the unmasked action
                reaches the shield and the plant: the variant can feed during
                ferment or unload, or race a cleanup's clock. The shield was
                trained on stage-masked flows and meets off-distribution
                actions here.
    apn         Safe PPO's multi-head APN. Ablated by ``apn=False``: no
                projection, L3 adaptation, safety gradient, mapping penalty or
                KineticNet refresh. Selection still compares
                against saferl as it runs, APN included.
    warmstart   Starting from saferl's trained policy. Ablated by
                ``warm_start=None``: trained from scratch, which also removes
                everything the warm start carries: the weight decay
                toward saferl, the actor warm-up, the adaptation gate (saferl is
                its base) and the fallback to saferl.

What the switches cannot separate:
    The adaptation gate is on exactly when z, the warm start and the
    multi-task distribution all are (``arm_gated``), so it has no switch of
    its own; ``no_z``, ``no_multitask`` and ``no_warmstart`` all remove it. ``ADAPT = meta - saferl`` bundles the
    disturbed distribution and inference; ``--design factorial --components
    z multitask`` splits it: full, no_z, no_multitask and no_z_multitask
    (saferl trained on again on the nominal task, which
    is how saferl's own second stage trains, so it should add little), each
    read against the saferl reference row.

Protocol:
    Seed k runs under the run tag ``<tag>/seed<k>`` (``PLANT_SEED``,
    ``PLANT_RUN_TAG``): checkpoints in ``policy/<tag>/seed<k>/``, logs in
    ``results/log/<tag>/seed<k>/``. The seed's saferl, the warm-start source
    and the reference row, trains there first with the study's protocol, in
    its two stages (saferl_scratch, then saferl), unless it is already there
    (copy ``saferl{,_best}.pth`` in to reuse one, or
    ``saferl_scratch{,_best}.pth`` to train only stage 2). Each variant then
    trains with ``metarl.training.train._train`` unchanged: the same collection, updates,
    held-out checks, feasibility gate, fallback to the source (warm-started
    variants) and early stopping as meta, so variants can stop after
    different numbers of iterations; summary.csv reports them. ``--budget N``
    instead runs every variant for exactly N iterations with early stopping
    off (selection unchanged), comparing them at equal sample counts as the
    PPO study does; saferl keeps the study's protocol either way.

    Every variant and the seed's saferl are evaluated on ``evaluate``'s
    undisturbed pools and fault grid (the first ``--eval-episodes`` tasks of
    its pools, every scenario of a task branched from one undisturbed
    prefix), so within a seed every result is paired per task.
    The figures read the violation burden B and the net production Pi
    (``metarl.training.metrics``; docs/evaluation_metrics.md); the CSV also
    keeps violation events and each depth constraint's worst exceedance (% of
    its limit). Each delta against full is paired within a seed; a seed
    counts as "worse" or "better" only when its paired 95% interval excludes
    zero and the gap is not negligible (the evaluation's SIG rule).

    Every (config, seed) run is its own process, because the study reads its
    seed and output folders at import. Its held-out workers import
    ``metarl.ablation_configs`` when they spawn (``ARM_MODULES``), which
    registers the variants in ``ARMS`` before they build an agent.

Cost:
    Every variant is a meta-sized training run: leave-one-out over three
    seeds is 21 of them plus three saferl runs. ``--workers`` runs several
    at once and splits the held-out workers and CPU threads between them.

Outputs:
    results/log/<tag>/seed<k>/ablation_<config>.json   switches, training
                                                       stats and evaluation
    results/log/<tag>/seed<k>/abl_<config>_log.json    training log (the
                                                       study's format)
    policy/<tag>/seed<k>/abl_<config>[_best].pth       checkpoints
    results/log/<tag>/summary.csv          per (config, scenario): mean and
                                           std over seeds, paired deltas vs full
    results/plot/<tag>/ablation_curves.png     held-out learning curves vs full
    results/plot/<tag>/ablation_final.png      violation burden and net
                                               production per scenario,
                                               against full

A run whose record holds an evaluation is skipped, so re-running the same
command resumes the study. A trained run without one (or evaluated with a
different ``--eval-episodes``) is evaluated from its checkpoint without
retraining; a run interrupted in training restarts from scratch.

Usage (from the repository root):
    python -m metarl.ablation                          # leave-one-out, seeds 0-2
    python -m metarl.ablation --configs full no_z --seeds 0 1 2 3 4
    python -m metarl.ablation --design factorial --components z multitask
    python -m metarl.ablation --budget 1500            # equal iterations
    python -m metarl.ablation --workers 2              # two runs at a time
    python -m metarl.ablation --dry-run                # list the runs only
    python -m metarl.ablation --summarize-only         # re-aggregate, re-plot
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import EVAL_EPISODES, META_ACTOR_WARMUP_ITERS
from metarl.ablation_configs import (ALL_CONFIGS, COMPONENTS, LOO_CONFIGS,
                                     REFERENCE, factorial_configs)
from metarl.ablation_run import (_read_json, _record_path, _run_tag,
                                 _seed_log_dir, run_config)
from metarl.ablation_summary import summarize

# ─── Study Defaults ───────────────────────────────────────────────────────────
DEFAULT_TAG = "ablation"
DEFAULT_SEEDS = [0, 1, 2]


# ─── Scheduling (driver) ──────────────────────────────────────────────────────

def _status(tag, name, seed, settings, force):
    """What a run needs: "train", "eval" or "done".

    A reference with no record but a checkpoint in the seed's policy folder
    was copied there, and is evaluated as it is.
    """
    path = _record_path(_seed_log_dir(tag, seed), name)
    if force:
        return "train"
    if not os.path.exists(path):
        policy_dir = os.path.join("policy", _run_tag(tag, seed))
        copied = name == REFERENCE and any(
            os.path.exists(os.path.join(policy_dir, f))
            for f in ("saferl_best.pth", "saferl.pth"))
        return "eval" if copied else "train"
    rec = _read_json(path)
    if "train" not in rec:
        return "train"
    if (name != REFERENCE
            and rec["settings"].get("budget") != settings["budget"]):
        print(f"  [note] {name} seed {seed} was trained with budget "
              f"{rec['settings'].get('budget')}, not {settings['budget']}; "
              f"kept (--force retrains it)")
    if ("eval" not in rec
            or rec["settings"].get("eval_episodes") != settings["eval_episodes"]):
        return "eval"
    return "done"


def _launch(job, settings):
    """Run one job in a fresh process for its seed; returns the exit code."""
    name, seed, action = job
    tag = settings["tag"]
    env = dict(os.environ, PLANT_SEED=str(seed),
               PLANT_RUN_TAG=_run_tag(tag, seed))
    workers = settings["workers"]
    if workers > 1:
        # Split the held-out workers and the CPU threads between the runs.
        cpus = os.cpu_count() or 2
        env.setdefault("PLANT_HELDOUT_WORKERS",
                       str(max(1, (cpus // 2) // workers)))
        env.setdefault("OMP_NUM_THREADS", str(max(1, cpus // workers)))
    cmd = [sys.executable, "-m", "metarl.ablation", "--_run", name,
           "--eval-episodes", str(settings["eval_episodes"])]
    if settings["budget"]:
        cmd += ["--budget", str(settings["budget"])]
    if action == "eval":
        cmd.append("--_eval-only")
    if workers <= 1:
        return subprocess.run(cmd, env=env).returncode
    log_dir = _seed_log_dir(tag, seed)
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, f"ablation_{name}.out"), "w") as out:
        return subprocess.run(cmd, env=env, stdout=out,
                              stderr=subprocess.STDOUT).returncode


def run_jobs(jobs, settings):
    """Execute jobs, reporting each failure without stopping the others.

    Returns:
        Set of (name, seed) that failed.
    """
    failed = set()

    def report(job, rc):
        name, seed, action = job
        if rc == 0:
            print(f"[{name} seed {seed}] {action} done", flush=True)
            return
        failed.add((name, seed))
        where = ""
        if settings["workers"] > 1:
            out = os.path.join(_seed_log_dir(settings["tag"], seed),
                               f"ablation_{name}.out")
            where = f"; output in {out}"
        print(f"[{name} seed {seed}] FAILED (exit {rc}){where}", flush=True)

    if settings["workers"] <= 1:
        for job in jobs:
            try:
                report(job, _launch(job, settings))
            except Exception:
                failed.add(job[:2])
                print(f"[{job[0]} seed {job[1]}] FAILED\n"
                      f"{traceback.format_exc()}", flush=True)
        return failed
    with ThreadPoolExecutor(max_workers=settings["workers"]) as pool:
        futures = {pool.submit(_launch, job, settings): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            try:
                report(job, future.result())
            except Exception:
                failed.add(job[:2])
                print(f"[{job[0]} seed {job[1]}] FAILED\n"
                      f"{traceback.format_exc()}", flush=True)
    return failed


# ─── Entry Point ──────────────────────────────────────────────────────────────

def _parse_args(argv):
    """Parse command-line options."""
    parser = argparse.ArgumentParser(
        prog="python -m metarl.ablation",
        description="Ablation study of the meta arm (latent z, multi-task "
                    "training, Lagrangian, stage mask, APN, warm start).",
        epilog="configs: full, no_<component>[_<component>...] (components "
               "in the order " + ", ".join(COMPONENTS) + "), none; "
               "leave-one-out runs " + ", ".join(LOO_CONFIGS),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--design", choices=("loo", "factorial"), default="loo",
                        help="loo: full plus one run per removed component; "
                             "factorial: every combination of --components")
    parser.add_argument("--components", nargs="+", choices=COMPONENTS,
                        default=list(COMPONENTS),
                        help="the factorial design's axes (the rest stay on)")
    parser.add_argument("--configs", nargs="+", choices=list(ALL_CONFIGS),
                        metavar="NAME",
                        help="run only these configs instead of the --design set")
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS,
                        help="each config is trained once per seed")
    parser.add_argument("--eval-episodes", type=int, default=EVAL_EPISODES,
                        help="evaluation tasks per scenario")
    parser.add_argument("--budget", type=int, default=None,
                        help="train every variant for exactly this many "
                             "iterations with early stopping off; omitted, "
                             "the study's protocol")
    parser.add_argument("--tag", default=DEFAULT_TAG,
                        help="run-tag prefix: seed k runs under <tag>/seed<k>")
    parser.add_argument("--workers", type=int, default=1,
                        help="runs at a time (each in its own process)")
    parser.add_argument("--force", action="store_true",
                        help="retrain runs that already have results")
    parser.add_argument("--dry-run", action="store_true",
                        help="list what would run, then stop")
    parser.add_argument("--summarize-only", action="store_true",
                        help="skip training; aggregate existing runs and re-plot")
    parser.add_argument("--_run", help=argparse.SUPPRESS)
    parser.add_argument("--_eval-only", action="store_true",
                        help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.budget is not None and args.budget <= META_ACTOR_WARMUP_ITERS:
        parser.error(f"--budget must exceed META_ACTOR_WARMUP_ITERS "
                     f"({META_ACTOR_WARMUP_ITERS}): a warm-started actor is "
                     f"held that long before it trains")
    return args


def main(argv=None):
    """Run the requested ablation runs, then summarize everything on disk."""
    args = _parse_args(argv)
    if args._run:
        run_config(args._run, args.eval_episodes, args.budget, args._eval_only)
        return 0
    if not args.summarize_only:
        names = args.configs or (LOO_CONFIGS if args.design == "loo"
                                 else factorial_configs(args.components))
        settings = {"tag": args.tag, "eval_episodes": args.eval_episodes,
                    "budget": args.budget, "workers": max(1, args.workers)}
        status = {(n, s): _status(args.tag, n, s, settings, args.force)
                  for n in [REFERENCE] + names for s in args.seeds}
        todo = {k: v for k, v in status.items() if v != "done"}
        n_train = sum(v == "train" for v in todo.values())
        print(f"--- Ablation: {len(names)} configs x {len(args.seeds)} seeds "
              f"(+ {REFERENCE} per seed) = {len(status)} runs, {n_train} to "
              f"train, {len(todo) - n_train} to evaluate "
              f"({len(status) - len(todo)} already complete) ---")
        print(f"  configs: {', '.join(names)}")
        print("  training: " + (f"{args.budget} iterations per variant, early "
                                 f"stopping off" if args.budget else
                                 "the study's protocol (early stopping on)")
              + f"; evaluation: {args.eval_episodes} tasks per scenario")
        print(f"  outputs: policy/{args.tag}/seed<k>/, "
              f"results/log/{args.tag}/, results/plot/{args.tag}/  |  "
              f"runs at a time: {settings['workers']}")
        for (n, s), v in todo.items():
            print(f"    {v:<6}{n} seed {s}")
        if args.dry_run:
            return 0
        failed = run_jobs([(n, s, v) for (n, s), v in todo.items()
                           if n == REFERENCE], settings)
        jobs = []
        for (n, s), v in todo.items():
            if n == REFERENCE:
                continue
            if (REFERENCE, s) in failed and ALL_CONFIGS[n].warmstart:
                print(f"[{n} seed {s}] skipped: {REFERENCE} seed {s} failed "
                      f"and this variant warm-starts from it")
                continue
            jobs.append((n, s, v))
        run_jobs(jobs, settings)
    summarize(args.tag)
    return 0


if __name__ == "__main__":
    sys.exit(main())
