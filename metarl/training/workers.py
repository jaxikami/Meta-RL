"""Worker processes for rollouts: held-out checks, training episodes, evaluation.

Each worker builds an environment and agent per arm once, receives the
current rollout weights with every job, and runs the same code as the
in-process path (the duals reset every episode, so no environment carries
state across episodes).
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import importlib
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.arms import ARM_MODULES, ARMS, get_arm, _build_agent
from metarl.training.tasks import make_arm_env
from metarl.training.rollouts import (scenario_rollouts, branched_rollouts,
                                      collect_episode_record)
from metarl.training.es import es_scenario

# Per-episode trajectories only a traced evaluation scenario reads; dropped
# from the others before they cross the process boundary.
TRACE_FIELDS = ("act_traj", "probe_traj", "storage_traj")

_WORKER_AGENTS = {}


# Thread-pool sizes a spawned worker's libraries read when they load. The
# workers run in parallel, one per core, so each gets one thread of every
# pool, not only torch's intra-op one: on Narval (Dec 2026) workers that
# inherited the jobs' OMP_NUM_THREADS=4 evaluated 15-35x slower than on
# Rorqual (saferl's 4,600 episodes on 12 workers: 4,746-9,853 s against
# 278-338 s), while training slowed only 2x.
_WORKER_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                       "MKL_NUM_THREADS", "FLEXIBLAS_NUM_THREADS",
                       "BLIS_NUM_THREADS", "NUMBA_NUM_THREADS")


def _rollout_worker_init(arm_modules=()):
    """Worker setup: one thread of every pool each, since the workers run in
    parallel, and the modules that register arms outside metarl
    (``ARM_MODULES``)."""
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:                                  # pragma: no cover
        pass                                    # already started: keep it
    for name in arm_modules:
        importlib.import_module(name)


def _worker_agent(arm, weights):
    """This worker's environment and agent for ``arm``, with ``weights`` installed."""
    if arm not in _WORKER_AGENTS:
        env = make_arm_env(ARMS[arm])
        _WORKER_AGENTS[arm] = (env, _build_agent(env, arm, quiet=True))
    env, agent = _WORKER_AGENTS[arm]
    agent.load_rollout_weights(weights)
    return env, agent


def _collect_job(job):
    """Run one stochastic training episode inside a worker process."""
    arm, weights, task_id, task, schedule, seed = job
    env, agent = _worker_agent(arm, weights)
    return collect_episode_record(env, agent, task_id, task, schedule, seed)


def _rollout_job(job):
    """Run ``branched_rollouts`` for one task inside a worker process."""
    arm, weights, task, faults, onset, z_mode, index = job
    env, agent = _worker_agent(arm, weights)
    return branched_rollouts(env, agent, task, faults, onset, z_mode,
                             index=index)


def _scenario_job(job):
    """Run ``scenario_rollouts`` for one task inside a worker process."""
    arm, weights, task, schedules, z_mode, index, traced = job
    env, agent = _worker_agent(arm, weights)
    rows = scenario_rollouts(env, agent, task, schedules, z_mode, index=index)
    return [r if keep else {k: v for k, v in r.items() if k not in TRACE_FIELDS}
            for r, keep in zip(rows, traced)]


def _es_job(job):
    """Run one ES scenario's antithetic pairs inside a worker process."""
    (arm, weights, task, schedule, theta0, u, sigma, seeds, basis_seed, m,
     index) = job
    env, agent = _worker_agent(arm, weights)
    return es_scenario(env, agent, task, schedule, theta0, u, sigma, seeds,
                       basis_seed, m, index)


class RolloutPool:
    """Worker processes running rollouts: held-out checks and evaluation (one
    task per job) and stochastic training episodes (one episode per job).

    CPU-only (``PLANT_DEVICE=cpu`` is set for the pool's lifetime). ``arm``
    is the default for every call; evaluation passes each arm explicitly.
    """

    def __init__(self, arm, workers):
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        self.arm = None if arm is None else get_arm(arm).name
        # The workers spawn on demand and copy os.environ when they do, so
        # these hold for the pool's lifetime. The main process's libraries
        # have read theirs already.
        self._prev_env = {k: os.environ.get(k)
                          for k in ("PLANT_DEVICE",) + _WORKER_THREAD_VARS}
        os.environ["PLANT_DEVICE"] = "cpu"
        os.environ.update({k: "1" for k in _WORKER_THREAD_VARS})
        self._ex = ProcessPoolExecutor(
            max_workers=int(workers), mp_context=mp.get_context("spawn"),
            initializer=_rollout_worker_init,
            initargs=(tuple(ARM_MODULES),))

    def _arm(self, arm):
        name = self.arm if arm is None else get_arm(arm).name
        if name is None:
            raise ValueError("this pool has no default arm: pass one")
        return name

    def run(self, agent, tasks, faults, onset, z_mode, arm=None):
        """Run ``branched_rollouts`` for every task with ``agent``'s weights."""
        weights = agent.rollout_weights()
        jobs = [(self._arm(arm), weights, t, tuple(faults),
                 onset, z_mode, i) for i, t in enumerate(tasks)]
        return list(self._ex.map(_rollout_job, jobs))

    def scenarios_async(self, agent, tasks, schedules, z_mode, traced=None,
                        arm=None):
        """Start ``scenario_rollouts`` of every task with ``agent``'s weights.

        Args:
            schedules: Fault schedules, the same for every task.
            traced: Optional booleans, one per schedule: keep that row's
                ``TRACE_FIELDS``. Default: keep every row's.

        Returns:
            Futures of per-task row lists, in task order.
        """
        weights = agent.rollout_weights()
        traced = (True,) * len(schedules) if traced is None else tuple(traced)
        return [self._ex.submit(_scenario_job,
                                (self._arm(arm), weights, t, list(schedules),
                                 z_mode, i, traced))
                for i, t in enumerate(tasks)]

    def collect_async(self, agent, jobs, arm=None):
        """Start training episodes with ``agent``'s current weights.

        Args:
            agent: The training agent (its weights are copied now).
            jobs: (task_id, task, schedule, seed) tuples.

        Returns:
            Futures of ``collect_episode_record`` results, in job order.
        """
        weights = agent.rollout_weights()
        return [self._ex.submit(_collect_job,
                                (self._arm(arm), weights) + tuple(j))
                for j in jobs]

    def es_async(self, agent, es, jobs, arm=None):
        """Start ES scenarios (``FilmES.jobs``) with ``agent``'s weights.

        Returns:
            Futures of [pairs, 2] score arrays, in job order.
        """
        weights = agent.rollout_weights()
        return [self._ex.submit(_es_job, (
            self._arm(arm), weights, task, sched, es.theta0, es.u, es.sigma,
            seeds, es.basis_seed, es.m, i)) for task, sched, i, seeds in jobs]

    def close(self):
        """Shut the workers down and restore PLANT_DEVICE and the thread
        variables."""
        self._ex.shutdown(wait=True)
        for k, v in self._prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def gather(futures, label, n_lines=10):
    """The results of ``futures`` in order, printing progress about
    ``n_lines`` times as they complete (elapsed time and an estimate of what
    is left), so a slow evaluation shows its pace in a job log."""
    import time
    from concurrent.futures import as_completed
    n, t0, step = len(futures), time.time(), max(1, len(futures) // n_lines)
    for k, _ in enumerate(as_completed(futures), 1):
        if k % step == 0 and k < n:
            dt = time.time() - t0
            print(f"[{label}] {k}/{n} jobs in {dt:.0f}s, "
                  f"~{dt * (n - k) / k:.0f}s left", flush=True)
    return [f.result() for f in futures]
