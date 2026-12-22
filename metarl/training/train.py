"""Training one arm: collection, updates, held-out checks, selection."""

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
from metarl.training.config import (SEED, N_TRAIN_TASKS, META_ITERATIONS,
                                    COLLECT_EPISODES_PER_ITER,
                                    META_COLLECT_EPISODES_PER_ITER, META_BATCH,
                                    WARMUP_EPISODES_PER_TASK,
                                    HELDOUT_EVAL_EVERY, HELDOUT_EVAL_TASKS,
                                    HELDOUT_TASK_SEED, POLICY_DIR,
                                    META_KL_LAMBDA, KL_ANNEAL_ITERS,
                                    HELDOUT_WARMUP_EVAL_EVERY,
                                    COLLECT_IN_WORKERS, META_MIN_ACTOR_ITERS,
                                    SCRATCH_MIN_ITERS, META_Z_ONLY_ADAPT,
                                    META_ACTOR_ES, META_ES_ITERS)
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
from metarl.training.warm_start import (gate_skip_branches, source_score,
                                        training_shield, warm_start)
from metarl.training.plots import plot_training_curves


def train_with_sources(arm, iterations=None, early_stop=True):
    """Train ``arm``, first training any warm-start source it lacks.

    ``iterations`` and ``early_stop`` (``_train``) apply to every arm trained
    here, sources included.

    ``train_saferl`` thus runs both CERL stages, or only the second when
    ``saferl_scratch`` is already trained (copy an earlier from-scratch
    saferl's checkpoints in as ``saferl_scratch{,_best}.pth`` to reuse it).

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
    """Train one arm; every switch comes from its ``ArmSpec``.

    Args:
        arm: The arm's key or ``ArmSpec``.
        iterations: Iterations to train for at most (None: META_ITERATIONS).
        early_stop: Whether a plateau or a divergence ends the run early.

    Returns:
        The trained agent.
    """
    spec = get_arm(arm)
    label = spec.label
    n_iters = META_ITERATIONS if iterations is None else int(iterations)
    n_collect = (META_COLLECT_EPISODES_PER_ITER if spec.multitask
                 else COLLECT_EPISODES_PER_ITER)
    seed_everything(SEED)
    env = make_arm_env(spec)
    agent = _build_agent(env, spec, train_apn_if_missing=True)
    replay = MultiTaskReplayBuffer(env.stateDim, env.actionDim,
                                   priv_dim=agent.critic_privileged_dim)
    pool = (make_task_pool(N_TRAIN_TASKS, seed=0) if spec.multitask
            else [nominal_task()])
    task_rng = np.random.default_rng(SEED + 2)

    def draw_task(tid):
        """The task for one training episode stored in bucket ``tid``.

        Multitask arms draw a fresh prior task; the buckets only shard the
        replay.
        """
        return sample_task(task_rng) if spec.multitask else pool[tid]

    heldout = _heldout_tasks()
    print_header(spec, env, agent, len(pool), n_collect)
    src, actor_warmup = warm_start(spec, agent, n_collect)
    training_shield(spec, agent)
    ref_score = (source_score(spec, env, src, heldout)
                 if spec.warm_start else None)
    gate_skip = gate_skip_branches(spec, ref_score)
    log = new_log(spec, gate_skip, src, ref_score)

    rollout_pool = open_workers(spec)
    collector = Collector(env, agent, replay, spec, draw_task,
                          MagnitudeStratifier(), np.random.default_rng(SEED + 1),
                          rollout_pool if COLLECT_IN_WORKERS else None)
    workers = Workers(rollout_pool, collector)
    collector.finish(collector.start(
        [tid for tid in range(len(pool))
         for _ in range(WARMUP_EPISODES_PER_TASK)]))
    stopper = early_stopper() if early_stop else None
    checks = HeldoutChecks(spec, env, agent, heldout, ref_score, gate_skip,
                           workers, log)
    # The FiLM weights learn by ES after the warm-up (META_ACTOR_ES).
    es_on = (META_ACTOR_ES and spec.use_context and bool(spec.warm_start)
             and META_Z_ONLY_ADAPT)
    es, es_rng = None, np.random.default_rng(SEED + 12)
    min_stop_it = (actor_warmup + META_MIN_ACTOR_ITERS if spec.warm_start
                   else SCRATCH_MIN_ITERS)
    reward_hist, viol_hist = [], []
    final_path = arm_paths(spec)[0]

    def save_run():
        os.makedirs(POLICY_DIR, exist_ok=True)
        agent.save(final_path)
        _write_log(log, label)

    pbar = _trange(1, n_iters + 1)
    show = getattr(pbar, "set_postfix", lambda *a, **kw: None)
    for it in pbar:
        if spec.use_context:
            agent.kl_lambda = META_KL_LAMBDA * min(1.0, it / KL_ANNEAL_ITERS)
        held = it <= actor_warmup
        stats = None
        if es_on and not held:
            if es is None:
                es = start_es(agent, label)
            es_stats = es_step(es, agent, env, collector, len(pool), workers,
                               es_rng)
            log["es_stats"].append([it, es_stats])
            show(es_diff=f"{es_stats['es_abs_diff']:.2e}",
                 tied=f"{es_stats['es_tied']:.2f}",
                 u=f"{es_stats['es_u_norm']:.2f}",
                 hoS=f"{checks.last.get('score', float('nan')):.4e}")
        else:
            episodes, stats = collect_and_update(
                collector, [int(np.random.randint(len(pool)))
                            for _ in range(n_collect)],
                lambda: run_updates(agent, replay,
                                    META_BATCH if spec.multitask else 1,
                                    train_actor=not held and not es_on))
            reward_hist += [r for r, _ in episodes]
            viol_hist += [v for _, v in episodes]

        stop, reason = False, ""
        every = HELDOUT_WARMUP_EVAL_EVERY if held else HELDOUT_EVAL_EVERY
        if it == 1 or it == actor_warmup or it % every == 0:
            ho, score = checks.run(it, held)
            if stopper is not None and (it == 1 or not held):
                stop, reason = stopper.should_stop(
                    it, ho["reward"], ho["gate_violations"],
                    ho["gate_viol_tail"], score)
                if stop and it < min_stop_it and reason.startswith("plateaued"):
                    stop = False
        if not stop and es_on and it - actor_warmup >= META_ES_ITERS:
            stop, reason = True, f"ES budget ({META_ES_ITERS} iterations)"
        if not stop:
            reason = time_budget_stop()
            stop = bool(reason)

        if stats is not None:
            avg_r = float(np.mean(reward_hist[-50:]))
            avg_v = float(np.mean(viol_hist[-50:]))
            pstats = agent.proj_stats() if spec.apn else {
                "proj_noop_frac": float("nan"), "proj_mean_steps": float("nan")}
            log_update(log, it, avg_r, avg_v, stats, pstats, agent.adapt_gate)
            show(postfix(spec, agent, stats, pstats, avg_r, avg_v,
                         checks.last, stopper))
        if it % 100 == 0:
            save_run()
        if stop:
            print(f"\n[early stop] {reason}")
            log["stop_reason"] = reason
            break

    workers.close()
    save_run()
    plot_training_curves()
    print_summary(spec, agent, checks.best, ref_score, gate_skip, log,
                  checks.last)
    return agent


def _heldout_tasks():
    """The held-out tasks: random ones, then the most overflow-prone draws."""
    corner = make_corner_tasks()
    if corner:
        print(f"  held-out pool: {HELDOUT_EVAL_TASKS} random + {len(corner)} "
              f"corner (risk " + ", ".join(f"{corner_risk(t):.2f}" for t in corner)
              + ")")
    return make_task_pool(HELDOUT_EVAL_TASKS, seed=HELDOUT_TASK_SEED) + corner
