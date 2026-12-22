"""Training episodes: drawn here, run in the worker pool or in-process."""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import (SEED, UPDATES_PER_ITER, BATCH_SIZE,
                                    MIN_BUFFER, CONTEXT_SIZE, HELDOUT_WORKERS,
                                    COLLECT_IN_WORKERS)
from metarl.training.fault_config import META_FAULT_PATTERNS
from metarl.training.tasks import draw_mismatch, maybe_schedule_disturbance
from metarl.training.rollouts import collect_rollout, ingest_episode_record
from metarl.training.workers import RolloutPool


class Collector:
    """One arm's training episodes: drawn here, run in a worker pool (during
    the updates) or in-process, added to the replay.

    Jobs are drawn in the in-process order (task first, then the fault), so
    the path that runs an episode does not change what is drawn. A pool that
    fails is dropped and the episodes run in-process.
    """

    def __init__(self, env, agent, replay, spec, draw_task, strat, rng, pool):
        self.env, self.agent, self.replay = env, agent, replay
        self.multitask = spec.multitask
        self.patterns = META_FAULT_PATTERNS if spec.multitask else None
        # A multi-task arm's plant runs a mismatch in META_MISMATCH_PROB of
        # its episodes, drawn from its own stream so the faults' stay as they
        # were.
        self.mismatch_rng = (np.random.default_rng(SEED + 5)
                             if self.multitask else None)
        self.draw_task, self.strat, self.rng = draw_task, strat, rng
        self.job_rng = np.random.default_rng(SEED + 3)
        self.pool = pool

    def draw(self, tid):
        """One episode's (task id, task, fault schedule, seed)."""
        task = self.draw_task(tid)
        if self.mismatch_rng is not None:
            mismatch = draw_mismatch(self.mismatch_rng)
            if mismatch:
                task = {**task, "mismatch": mismatch}
        d = (maybe_schedule_disturbance(self.env, rng=self.rng, task_id=tid,
                                        strat=self.strat,
                                        patterns=self.patterns)
             if self.multitask else None)
        self.env.clear_disturbances()
        return (tid, task, [] if d is None else list(d["schedule"]),
                int(self.job_rng.integers(2 ** 31)))

    def start(self, tids):
        """Start one episode per task id; returns (jobs, futures or None)."""
        jobs = [self.draw(t) for t in tids]
        if self.pool is not None:
            try:
                return jobs, self.pool.collect_async(self.agent, jobs)
            except Exception as exc:                      # pragma: no cover
                print(f"\n[collect] worker pool failed ({exc!r}); "
                      f"collecting in-process")
                self.pool = None
        return jobs, None

    def finish(self, started):
        """Add ``start``'s episodes to the replay; (reward, viol) each."""
        jobs, futures = started
        out = []
        for k, (tid, task, sched, _) in enumerate(jobs):
            res = None
            if futures is not None:
                try:
                    res = ingest_episode_record(self.agent, self.replay,
                                                futures[k].result())
                except Exception as exc:                  # pragma: no cover
                    print(f"\n[collect] worker episode failed ({exc!r}); "
                          f"collecting in-process")
                    self.pool = None
            if res is None:
                res = collect_rollout(self.env, self.agent, self.replay, tid,
                                      task, schedule=sched)
            out.append(res[:2])
        return out


def open_workers(spec):
    """The held-out (and collection) worker pool, or None to run in-process."""
    if HELDOUT_WORKERS <= 1:
        return None
    try:
        workers = RolloutPool(spec, HELDOUT_WORKERS)
    except Exception as exc:                              # pragma: no cover
        print(f"  held-out checks: worker pool unavailable ({exc!r}); "
              f"running in-process")
        return None
    print(f"  held-out checks: {HELDOUT_WORKERS} worker processes"
          + ("; training episodes collected there too, during the "
             "updates" if COLLECT_IN_WORKERS else ""))
    return workers


class Workers:
    """The run's rollout pool, given up for good once a call through it fails."""

    def __init__(self, pool, collector):
        self.pool = pool
        self.collector = collector

    def call(self, label, pooled, local):
        """``pooled(pool)`` while the pool works, else ``local()``."""
        if self.pool is not None:
            try:
                return pooled(self.pool)
            except Exception as exc:
                print(f"\n[{label}] worker pool failed ({exc!r}); "
                      f"continuing in-process")
                self.close()
                self.collector.pool = None
        return local()

    def close(self):
        """Shut the pool down, if it is still open."""
        if self.pool is not None:
            self.pool.close()
            self.pool = None


def run_updates(agent, replay, meta_batch, train_actor=True):
    """One iteration's updates; returns the last one's diagnostics."""
    stats = None
    for u in range(UPDATES_PER_ITER):
        stats = agent.update(
            replay, meta_batch=meta_batch, batch_size=BATCH_SIZE,
            context_size=CONTEXT_SIZE, min_buffer=MIN_BUFFER,
            want_stats=(u == UPDATES_PER_ITER - 1), train_actor=train_actor)
    return stats


def collect_and_update(collector, tids, update):
    """One iteration: an episode per task id, and ``update()``.

    In the worker pool the episodes run with the weights from before the
    updates, concurrently with them, and enter the replay after them; without
    it they run and enter first.

    Returns:
        Tuple ((reward, violations) per episode, ``update``'s result).
    """
    started = collector.start(tids)
    in_process = started[1] is None
    episodes = collector.finish(started) if in_process else None
    stats = update()
    if not in_process:
        episodes = collector.finish(started)
    return episodes, stats
