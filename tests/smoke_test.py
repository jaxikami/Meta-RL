"""Quick check of every part of the project, on the CPU, without real training.

    python tests/smoke_test.py           # ends with "ALL SMOKE CHECKS PASSED"
    python tests/smoke_test.py shield    # only some areas

Each area is a file ``tests/checks_<area>.py``:

    env_plant   the plant: same numbers as Fermentation-PPO, observation,
                masks, mass balance, storage, lots, reward
    env_faults  every fault does what it should, and only that
    agent       network shapes, memory, and training equal to acting
    adaptation  starting meta from saferl, the gate, z, evolution strategies
    shield      the shield repairs unsafe actions; the partly hidden plant
    rollouts    branched and parallel episodes equal plain ones
    training    arms, checkpoint selection, the final test's scenarios

The areas run in parallel processes. Every check starts from the same random
state, so none depends on another.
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
