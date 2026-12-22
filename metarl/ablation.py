"""Ablation: which parts of ``meta`` matter? (``python -m metarl.ablation``)

Trains and tests variants of ``meta`` with one or more parts switched off.
Each variant is an ``ArmSpec`` that differs from ``ARMS["meta"]`` in one
switch per part (``ablation_configs.py``), and it is trained and tested by the
same code as the main study.

Parts, and what goes with each when it is removed:
    z           the encoder, the gate and everything trained on z
    multitask   training on varied plants and faults (the nominal plant
                instead); without faults the gate has nothing to learn, so it
                goes too
    lagrangian  the rising constraint prices (fixed penalties instead)
    mask        the stage mask; the shield then meets actions it was not
                trained on
    apn         the shield and its terms in the actor's loss
    warmstart   starting from saferl: also the gate, the pull toward saferl
                and falling back to it

``--design factorial --components z multitask`` runs full, no_z, no_multitask
and no_z_multitask, which splits ADAPT = meta - saferl into the effect of
training on faults and the effect of z.

How a run works:
    * Seed k uses the run tag ``<tag>/seed<k>``. Its saferl trains there
      first and is both the starting point of the variants and the reference
      row. Copy ``saferl{,_best}.pth`` into ``policy/<tag>/seed<k>/`` to reuse
      a trained one.
    * Each variant trains as ``meta`` does, early stopping included.
      ``--budget N`` instead gives every variant exactly N iterations.
    * All are tested on the same tasks, on every fault and pattern. A seed
      counts as better or worse than ``full`` only if its paired 95 %
      interval excludes zero.
    * Every (variant, seed) runs in its own process, because the seed and the
      output folders are read when Python starts.

Results: ``results/log/<tag>/summary.csv`` and the figures in
``results/plot/<tag>/``.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import os
import subprocess
import sys
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training import config as cfg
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
    parser.add_argument("--eval-episodes", type=int, default=cfg.EVAL_EPISODES,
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
    if args.budget is not None and args.budget <= cfg.META_ACTOR_WARMUP_ITERS:
        parser.error(f"--budget must exceed META_ACTOR_WARMUP_ITERS "
                     f"({cfg.META_ACTOR_WARMUP_ITERS}): a warm-started actor is "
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
