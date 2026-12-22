"""The training loop. Start reading at ``_train``, then ``TrainingRun``."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import nominal_task, sample_task
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.training import config as cfg
from metarl.training.arms import arm_paths, get_arm, _build_agent, warm_sources
from metarl.training.early_stopping import time_budget_stop
from metarl.training.tasks import (seed_everything, make_arm_env,
                                   make_task_pool, corner_risk,
                                   make_corner_tasks, MagnitudeStratifier)
from metarl.training.collect import (Collector, Workers, collect_and_update,
                                     open_workers, run_updates)
from metarl.training.es import es_step, start_es
from metarl.training.logs import _write_log, log_update, new_log
from metarl.training.selection import HeldoutChecks, early_stopper
from metarl.training.train_report import postfix, print_header, print_summary
from metarl.training.warm_start import (exempt_checks, source_score,
                                        training_shield, warm_start)
from metarl.training.curves import plot_training_curves


def train_with_sources(arm, iterations=None, early_stop=True):
    """Train ``arm``, first training any warm-start source it lacks.

    ``iterations`` and ``early_stop`` (``_train``) apply to every arm trained
    here, sources included.

    For ``saferl`` that is ``saferl_scratch``, for ``meta`` both. A source that
    already has a checkpoint is not trained again.

    Returns:
        The trained agent.
    """
    for src in reversed(warm_sources(arm)):
        final_path, best_path = arm_paths(src)
        if not (os.path.exists(best_path) or os.path.exists(final_path)):
            print(f"[{get_arm(arm).label}] {src} is not trained yet "
                  f"({best_path}): training it first")
            _train(src, iterations, early_stop)
    return _train(arm, iterations, early_stop)


def _train(arm, iterations=None, early_stop=True):
    """Train one arm; everything that sets it apart is in its ``ArmSpec``.

    Args:
        arm: The arm's key or ``ArmSpec``.
        iterations: Iterations to train for at most (None: META_ITERATIONS).
        early_stop: Whether a plateau or a divergence ends the run early.

    Returns:
        The trained agent.
    """
    run = TrainingRun(get_arm(arm), early_stop)
    n_iters = cfg.META_ITERATIONS if iterations is None else int(iterations)
    pbar = _trange(1, n_iters + 1)
    show = getattr(pbar, "set_postfix", lambda *a, **kw: None)
    for it in pbar:
        if run.es_on and it > run.actor_warmup:
            fields = run.es_iteration(it)
            stop = run.check(it)
        else:
            stats = run.sac_iteration(it)
            stop = run.check(it)
            fields = run.record(it, stats) if stats is not None else {}
        show(**fields)
        if it % 100 == 0:
            run.save()
        if stop:
            print(f"\n[early stop] {stop}")
            run.log["stop_reason"] = stop
            break
    run.finish()
    return run.agent


class TrainingRun:
    """One arm's training: its plant, agent, stored episodes and checks.

    Each iteration collects episodes and updates the networks
    (``sac_iteration``), or, for ``meta`` after its warm-up, compares paired
    simulations (``es_iteration``). ``check`` then runs a held-out check when
    one is due, keeps the best checkpoint and says whether to stop.
    """

    def __init__(self, spec, early_stop=True):
        self.spec = spec
        self.n_collect = (cfg.META_COLLECT_EPISODES_PER_ITER if spec.multitask
                          else cfg.COLLECT_EPISODES_PER_ITER)
        seed_everything(cfg.SEED)
        self.env = make_arm_env(spec)
        self.agent = _build_agent(self.env, spec, train_apn_if_missing=True)
        self.replay = MultiTaskReplayBuffer(self.env.stateDim, self.env.actionDim)
        # An arm trained on many plants draws a new one for every episode; its
        # replay buffer is split into N_TRAIN_TASKS parts.
        self.n_parts = cfg.N_TRAIN_TASKS if spec.multitask else 1
        self.task_rng = np.random.default_rng(cfg.SEED + 2)

        heldout = _heldout_tasks()
        print_header(spec, self.env, self.agent, self.n_parts, self.n_collect)
        src, self.actor_warmup = warm_start(spec, self.agent, self.n_collect)
        training_shield(spec, self.agent)
        self.ref_score = (source_score(spec, self.env, src, heldout)
                          if spec.warm_start else None)
        self.exempt = exempt_checks(spec, self.ref_score)
        self.log = new_log(spec, self.exempt, src, self.ref_score)

        pool = open_workers(spec)
        self.collector = Collector(
            self.env, self.agent, self.replay, spec, self._draw_task,
            MagnitudeStratifier(), np.random.default_rng(cfg.SEED + 1),
            pool if cfg.COLLECT_IN_WORKERS else None)
        self.workers = Workers(pool, self.collector)
        self.collector.finish(self.collector.start(
            [part for part in range(self.n_parts)
             for _ in range(cfg.WARMUP_EPISODES_PER_TASK)]))
        self.rewards, self.violations = [], []

        self.stopper = early_stopper() if early_stop else None
        self.checks = HeldoutChecks(spec, self.env, self.agent, heldout,
                                    self.ref_score, self.exempt, self.workers,
                                    self.log)
        # A plateau cannot stop the run before this iteration.
        self.min_stop_it = (self.actor_warmup + cfg.META_MIN_ACTOR_ITERS
                            if spec.warm_start else cfg.SCRATCH_MIN_ITERS)
        # Whether meta's actor learns by evolution strategies after its
        # warm-up (es.py).
        self.es_on = (cfg.META_ACTOR_ES and cfg.META_Z_ONLY_ADAPT
                      and spec.use_context and bool(spec.warm_start))
        self.es, self.es_rng = None, np.random.default_rng(cfg.SEED + 12)

    def _draw_task(self, part):
        """The plant of one training episode."""
        return sample_task(self.task_rng) if self.spec.multitask else nominal_task()

    def sac_iteration(self, it):
        """Collect episodes and update the networks; returns the update's losses.

        During the warm-up the actor does not learn yet.
        """
        spec, agent = self.spec, self.agent
        if spec.use_context:
            agent.kl_lambda = cfg.META_KL_LAMBDA * min(1.0, it / cfg.KL_ANNEAL_ITERS)
        train_actor = it > self.actor_warmup and not self.es_on
        parts = [int(np.random.randint(self.n_parts)) for _ in range(self.n_collect)]
        episodes, stats = collect_and_update(
            self.collector, parts,
            lambda: run_updates(agent, self.replay,
                                cfg.META_BATCH if spec.multitask else 1,
                                train_actor=train_actor))
        self.rewards += [r for r, _ in episodes]
        self.violations += [v for _, v in episodes]
        return stats

    def es_iteration(self, it):
        """Improve meta's response to z by paired simulations.

        Returns:
            The progress bar's fields.
        """
        if self.es is None:
            self.es = start_es(self.agent, self.spec.label)
        stats = es_step(self.es, self.agent, self.env, self.collector,
                        self.n_parts, self.workers, self.es_rng)
        self.log["es_stats"].append([it, stats])
        return {"es_diff": f"{stats['es_abs_diff']:.2e}",
                "tied": f"{stats['es_tied']:.2f}",
                "u": f"{stats['es_u_norm']:.2f}",
                "hoS": f"{self.checks.last.get('score', float('nan')):.4e}"}

    def check(self, it):
        """Run a held-out check if one is due; returns why to stop, or ""."""
        held = it <= self.actor_warmup
        every = cfg.HELDOUT_WARMUP_EVAL_EVERY if held else cfg.HELDOUT_EVAL_EVERY
        if it == 1 or it == self.actor_warmup or it % every == 0:
            ho, score = self.checks.run(it, held)
            if self.stopper is not None and (it == 1 or not held):
                stop, reason = self.stopper.should_stop(
                    it, ho["reward"], ho["gate_violations"],
                    ho["gate_viol_tail"], score)
                too_early = (it < self.min_stop_it
                             and reason.startswith("plateaued"))
                if stop and not too_early:
                    return reason
        if self.es_on and it - self.actor_warmup >= cfg.META_ES_ITERS:
            return f"ES budget ({cfg.META_ES_ITERS} iterations)"
        return time_budget_stop()

    def record(self, it, stats):
        """Log a SAC iteration; returns the progress bar's fields."""
        reward = float(np.mean(self.rewards[-50:]))
        violations = float(np.mean(self.violations[-50:]))
        shield = self.agent.proj_stats() if self.spec.apn else {
            "proj_noop_frac": float("nan"), "proj_mean_steps": float("nan")}
        log_update(self.log, it, reward, violations, stats, shield,
                   self.agent.adapt_gate)
        return postfix(self.spec, self.agent, stats, shield, reward, violations,
                       self.checks.last, self.stopper)

    def save(self):
        """Write the current checkpoint and the log."""
        os.makedirs(cfg.POLICY_DIR, exist_ok=True)
        self.agent.save(arm_paths(self.spec)[0])
        _write_log(self.log, self.spec.label)

    def finish(self):
        """Close the workers, save, draw the curves and print the summary."""
        self.workers.close()
        self.save()
        plot_training_curves()
        print_summary(self.spec, self.agent, self.checks.best, self.ref_score,
                      self.exempt, self.log, self.checks.last)


def _heldout_tasks():
    """The held-out tasks: random ones, then the most overflow-prone draws."""
    corner = make_corner_tasks()
    if corner:
        print(f"  held-out pool: {cfg.HELDOUT_EVAL_TASKS} random + {len(corner)} "
              f"corner (risk " + ", ".join(f"{corner_risk(t):.2f}" for t in corner)
              + ")")
    return make_task_pool(cfg.HELDOUT_EVAL_TASKS, seed=cfg.HELDOUT_TASK_SEED) + corner
