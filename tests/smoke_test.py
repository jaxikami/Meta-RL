"""Fast CPU smoke test for the three-reactor meta-RL pipeline.

Exercises every code path -- shapes, wiring, constraints, storage, faults,
token networks, the GRU posterior, warm start, adaptation gate, shield,
branched and worker rollouts -- without real training, and asserts the design
properties that must not silently regress:

  * the environment IS Fermentation-PPO's: the ported modules equal its
    ``envs/`` sources but for their import lines, and Safe PPO's environment
    steps bit-identically to the original under every fault kind (skipped when ../Fermentation-PPO is absent);
  * the observation layout: each token is its reactor's observation row; the
    NumPy and Torch stage masks agree, and equal the environment's per row;
  * pump gains and leaks are drawn per reactor; the nominal task leaves the
    plant exactly as Fermentation-PPO builds it;
  * a fixed-rate staggered recipe runs the nominal plant cleanly, scores
    positive and outranks doing nothing (which runs the tank dry);
  * mass is conserved exactly under leaks, storage draw and recharges;
  * storage overflow (3) and underflow (4) fire, and the downstream_rate
    fault changes the tank's draw;
  * each batch is its own lot: a fault that rejects one reactor's lots leaves
    the other reactors' released lots counted, and the reward keeps exactly
    the value of the released product;
  * a fault scheduled on one reactor changes only that reactor; plant-wide
    kinds refuse a reactor; the training-only fault flag latches;
  * the per-reactor violation events add up to the environment's counts;
  * every fault kind hurts a scripted policy on at least one axis;
  * the mismatched rate law equals kinetics.py at theta = 1, a term's
    multiplier moves only the species that term feeds, nominal flow terms
    leave the plant's flows alone and a mismatched actuator delivers its
    characteristic, a mismatched task
    leaves no trace on the next one, and every tier-3 case hurts a scripted
    policy on at least one axis;
  * the longest episode fits the recurrent encoder's training window;
  * evaluation and held-out magnitudes lie strictly inside the meta-training
    ranges;
  * the online GRU posterior equals the training posterior; a warm-started
    agent acts exactly as its saferl source for every z; behind a shut
    adaptation gate it executes the source, behind an open one its actor;
  * the APN is Fermentation-PPO's (its ported modules equal ``safety/``):
    the projection never moves a stage-locked dimension and repairs a short
    exact head, L3 raises a buffer on an alarm and resets each episode, and
    the update trains the actor through the safety gradient;
  * branched held-out rollouts equal from-scratch ones, and worker-process
    rollouts match in-process ones.

The checks live in ``tests/checks_*.py``, one module per area, and each module
runs in its own process, a few at a time. Every check starts from the same
random state, so it does not depend on the checks before it.

Run from the repository root:
    python tests/smoke_test.py           # prints "ALL SMOKE CHECKS PASSED"
    python tests/smoke_test.py shield    # one or more areas only
"""

import importlib
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AREAS = ("env_faults", "adaptation", "rollouts", "training", "shield",
         "env_plant", "agent")
# Processes at a time, with the CPUs shared between them.
PARALLEL = max(1, min(len(AREAS), (os.cpu_count() or 1) // 3))


def run_area(area):
    """Run one area's checks in this process."""
    if _ROOT not in sys.path:
        sys.path.insert(0, _ROOT)
    import numpy as np
    import torch
    for check in importlib.import_module(f"tests.checks_{area}").CHECKS:
        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        check()


def _spawn(area):
    """Run one area in a child process; returns (area, exit code, output, s)."""
    t0 = time.time()
    threads = str(max(1, (os.cpu_count() or 1) // PARALLEL))
    env = {"OMP_NUM_THREADS": threads, "PLANT_DEVICE": "cpu", **os.environ,
           "PYTHONIOENCODING": "utf-8"}
    p = subprocess.run([sys.executable, os.path.abspath(__file__), "--area", area],
                       cwd=_ROOT, env=env, stdout=subprocess.PIPE,
                       stderr=subprocess.STDOUT, encoding="utf-8")
    return area, p.returncode, p.stdout, time.time() - t0


def main(argv):
    """Run the requested areas (default: all); returns the exit code."""
    if argv[:1] == ["--area"]:
        run_area(argv[1])
        return 0
    unknown = sorted(set(argv) - set(AREAS))
    if unknown:
        print(f"unknown area {unknown[0]!r}; expected {', '.join(AREAS)}")
        return 2
    t0 = time.time()
    print("=" * 70 + "\nPLANT SMOKE TEST\n" + "=" * 70)
    failed = []
    with ThreadPoolExecutor(PARALLEL) as pool:
        for area, code, out, secs in pool.map(_spawn, argv or AREAS):
            print(f"[{area}] {secs:.0f}s\n{out.rstrip()}", flush=True)
            if code:
                failed.append(area)
    if failed:
        print(f"\nFAILED: {', '.join(failed)} ({time.time() - t0:.0f}s)")
        return 1
    done = "ALL SMOKE CHECKS PASSED" if not argv else "SELECTED CHECKS PASSED"
    print(f"\n{done} ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
