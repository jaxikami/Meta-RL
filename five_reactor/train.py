"""Training meta5 and meta5u: metarl's meta arm, from scratch.

metarl's loop (``metarl.training.train._train``) less everything the warm
start brings (actor warm-up, gate, reference score). The two
arms differ only in what training tells them:

    meta5    every training episode carries the known change, its magnitude
             drawn from the training distribution; the held-out checks branch
             each held-out task at the onset into HELDOUT_MAGNITUDES, all
             inside that distribution. The unchanged branch (m = 1) is
             logged, never selected on.
    meta5u   no training episode carries any change, and the held-out checks
             select on the unchanged plant (m = 1) alone, so nothing in
             training or selection reveals that a change can come.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os
from collections import deque

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
import five_reactor  # noqa: F401  (selects the layout before metarl loads)
from metarl.env.config import (CTX_DOWNSTREAM, TASK_CONTEXT_CENTER,
                               TASK_CONTEXT_SCALE, sample_task)
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.training.arms import _build_agent, arm_paths
from metarl.training.collect import (Collector, Workers, collect_and_update,
                                     open_workers, run_updates)
from metarl.training.selection import early_stopper
from metarl.training import config as cfg
from metarl.training.early_stopping import time_budget_stop
from metarl.training.heldout import _score_rows, violation_price
from metarl.training.logs import _write_log
from metarl.training.metrics import latent_separability
from metarl.training.rollouts import branched_rollouts
from metarl.training.tasks import (make_arm_env, make_corner_tasks,
                                   make_task_pool, seed_everything)
from metarl.training.train_report import print_header
from five_reactor.arms import SPECS
from five_reactor.change import change_onset, change_schedule, sample_magnitude
from five_reactor.config import (ARM, AUX_DRAW_WEIGHT, CHANGE_KIND,
                                 CHANGE_MEAN, KNOWS_CHANGE, CHANGE_TRAIN_SD,
                                 EARLY_STOP_PATIENCE, HELDOUT_MAGNITUDES,
                                 SELECT_MAX_VIOL, SELECT_MAX_WORST_VIOL)

# Update diagnostics logged every iteration (NaN when an update has none).
UPDATE_STATS = ("critic_loss", "actor_loss", "kl", "aux_loss",
                "fault_cls_loss", "map_loss", "safety_loss", "alpha", "z_norm")
HELDOUT_STATS = ("violations", "viol_worst", "reward", "on_spec_ethanol",
                 "score", "purity_rate", "z_snr", "m_mae",
                 "unchanged_violations", "unchanged_on_spec_ethanol")


def decode_magnitude(agent, z_mu):
    """The aux head's reading of the downstream draw (x nominal) from a posterior mean.

    The aux head regresses the standardised effective task descriptor, whose
    ``downstream_rate`` entry is the change's magnitude once it has acted.
    """
    if agent.aux is None:
        return float("nan")
    dev = next(agent.aux.parameters()).device
    z = torch.as_tensor(np.asarray(z_mu, dtype=np.float32), device=dev)
    with torch.no_grad():
        y = agent.aux(z.reshape(1, -1))[0, CTX_DOWNSTREAM].item()
    return float(y * TASK_CONTEXT_SCALE[CTX_DOWNSTREAM]
                 + TASK_CONTEXT_CENTER[CTX_DOWNSTREAM])


class _ChangeCollector(Collector):
    """metarl's collector, every episode carrying the known change
    (``knows_change``) or none at all."""

    knows_change = True

    def draw(self, tid):
        task = self.draw_task(tid)
        sched = []
        if self.knows_change:
            sched = change_schedule(sample_magnitude(self.rng),
                                    int(self.env.max_steps))
        return (tid, task, sched, int(self.job_rng.integers(2 ** 31)))


def heldout_magnitudes(arm):
    """The magnitudes an arm's held-out checks branch into and select on."""
    return HELDOUT_MAGNITUDES if KNOWS_CHANGE[arm] else (1.0,)


def heldout_check(env, agent, tasks, pool=None, magnitudes=HELDOUT_MAGNITUDES):
    """Held-out score over ``magnitudes``, each branched at the onset.

    Returns:
        Dict: the branch means of violations, reward, on-spec ethanol, score
        and purity; the worst episode on any branch; the posterior SNR
        across all branches; the decoded draw's mean absolute error after
        the change (``m_mae``); the unchanged branch's violations and
        on-spec ethanol (diagnostic only); and each branch's own numbers.
    """
    faults = tuple((CHANGE_KIND, m, None) for m in magnitudes)
    onset = change_onset(env.max_steps)
    if pool is not None:
        per_task = pool.run(agent, tasks, faults, onset)
    else:
        per_task = [branched_rollouts(env, agent, t, faults, onset, index=i)
                    for i, t in enumerate(tasks)]
    price = violation_price()
    branches = [[rows[k + 1] for rows in per_task]
                for k in range(len(faults))]
    scored = [_score_rows(b, price) for b in branches]
    pooled = [r for b in branches for r in b]
    sep = latent_separability([r["z_mu"] for r in pooled],
                              [r["z_sigma_sq"] for r in pooled])
    err = [abs(decode_magnitude(agent, r["z_mu"]) - m)
           for m, b in zip(magnitudes, branches) for r in b]
    unchanged = _score_rows([rows[0] for rows in per_task], price)
    out = {k: float(np.mean([s[k] for s in scored]))
           for k in ("violations", "reward", "on_spec_ethanol", "score",
                     "purity_rate")}
    out.update(viol_worst=float(max(s["viol_worst"] for s in scored)),
               z_snr=sep["snr"], m_mae=float(np.mean(err)),
               unchanged_violations=unchanged["violations"],
               unchanged_on_spec_ethanol=unchanged["on_spec_ethanol"],
               panel={f"m={m:g}": {k: s[k] for k in (
                   "violations", "viol_worst", "on_spec_ethanol", "score")}
                      for m, s in zip(magnitudes, scored)})
    return out


class HeldoutChecks:
    """A run's held-out checks: logged, and the best checkpoint saved.

    Checks are ranked by the average score of the last few
    (SELECT_SMOOTH_CHECKS). The best is the highest score among the feasible
    ones (violations within SELECT_MAX_*) or, before any was feasible, the
    fewest violations.
    """

    def __init__(self, spec, env, agent, workers, log):
        self.spec, self.env, self.agent = spec, env, agent
        self.workers, self.log = workers, log
        self.tasks = (make_task_pool(cfg.HELDOUT_EVAL_TASKS,
                                     seed=cfg.HELDOUT_TASK_SEED)
                      + make_corner_tasks())
        self.magnitudes = heldout_magnitudes(spec.name)
        self.stopper = early_stopper(SELECT_MAX_VIOL, SELECT_MAX_WORST_VIOL,
                                     EARLY_STOP_PATIENCE)
        self.recent = deque(maxlen=max(1, cfg.SELECT_SMOOTH_CHECKS))
        self.last = {"violations": float("nan"), "viol_worst": float("nan"),
                     "m_mae": float("nan")}
        self.feasible, self.score, self.viol, self.iteration = (
            False, -float("inf"), float("inf"), None)

    def run(self, it):
        """One check after iteration ``it``; returns why to stop, or ""."""
        def check(pool=None):
            return heldout_check(self.env, self.agent, self.tasks, pool,
                                 self.magnitudes)
        ho = self.last = self.workers.call("held-out", check, check)
        self.recent.append(ho["score"])
        score = float(np.mean(self.recent))
        self.log["heldout_iter"].append(it)
        self.log["heldout_panel"].append(ho["panel"])
        for k in HELDOUT_STATS:
            self.log[f"heldout_{k}"].append(ho[k])
        self.log["heldout_score_smoothed"].append(score)
        if self._is_best(ho, score, it):
            _save(self.agent, arm_paths(self.spec)[1])
        stop, reason = self.stopper.should_stop(
            it, ho["reward"], ho["violations"], ho["viol_worst"], score)
        too_early = it < cfg.SCRATCH_MIN_ITERS and reason.startswith("plateaued")
        return reason if stop and not too_early else ""

    def _is_best(self, ho, score, it):
        ok = (ho["violations"] <= SELECT_MAX_VIOL
              and ho["viol_worst"] <= SELECT_MAX_WORST_VIOL)
        better = ((ok and (not self.feasible or score > self.score))
                  or (not ok and not self.feasible
                      and ho["violations"] < self.viol))
        if better:
            self.feasible = self.feasible or ok
            self.score, self.viol, self.iteration = score, ho["violations"], it
        return better


def _save(agent, path):
    os.makedirs(cfg.POLICY_DIR, exist_ok=True)
    agent.save(path)


def _new_log(spec):
    log = {k: [] for k in ("iter", "avg_reward", "avg_violations",
                           *UPDATE_STATS, "heldout_iter", "heldout_panel",
                           "heldout_score_smoothed",
                           *(f"heldout_{k}" for k in HELDOUT_STATS))}
    log.update(arm=spec.name, config=spec.summary(),
               change={"kind": CHANGE_KIND, "mean": CHANGE_MEAN,
                       "train_sd": CHANGE_TRAIN_SD,
                       "in_training": KNOWS_CHANGE[spec.name],
                       "heldout": list(heldout_magnitudes(spec.name))})
    return log


def _print_setup(arm, env, agent):
    """The run's header."""
    print_header(SPECS[arm], env, agent, cfg.N_TRAIN_TASKS,
                 cfg.META_COLLECT_EPISODES_PER_ITER)
    if KNOWS_CHANGE[arm]:
        print(f"  known change: {CHANGE_KIND} x m at hour "
              f"{change_onset(env.max_steps)}, m ~ N({CHANGE_MEAN}, "
              f"{CHANGE_TRAIN_SD}) in training; held-out m = "
              f"{', '.join(f'{m:g}' for m in heldout_magnitudes(arm))}; "
              f"from scratch, no gate")
    else:
        print("  no change in training or held-out selection (m = 1); from "
              "scratch, no gate")
    if agent.aux_target_weights is not None:
        print(f"  aux: the downstream-draw entry weighted {AUX_DRAW_WEIGHT:g} "
              f"(the other entries 1)")


def train(iterations=None, arm=ARM):
    """Train one arm (meta5 or meta5u); returns the trained agent.

    Args:
        iterations: Override META_ITERATIONS (the smoke test runs a few).
        arm: ARM (knows the change) or ARM_UNAWARE (trained without it).
    """
    spec = SPECS[arm]
    n_iters = cfg.META_ITERATIONS if iterations is None else int(iterations)
    seed_everything(cfg.SEED)
    env = make_arm_env(spec)
    agent = _build_agent(env, spec, train_apn_if_missing=True)
    agent.enable_refiner(cfg.APN_REFINE_EVERY, cfg.APN_REFINE_EPISODES,
                         seed=cfg.SEED)
    if AUX_DRAW_WEIGHT != 1.0:
        agent.set_aux_target_weight(CTX_DOWNSTREAM, AUX_DRAW_WEIGHT)
    replay = MultiTaskReplayBuffer(env.stateDim, env.actionDim)
    task_rng = np.random.default_rng(cfg.SEED + 2)
    _print_setup(arm, env, agent)
    log = _new_log(spec)

    pool = open_workers(spec)
    collector = _ChangeCollector(env, agent, replay, spec,
                                 lambda tid: sample_task(task_rng), None,
                                 np.random.default_rng(cfg.SEED + 1),
                                 pool if cfg.COLLECT_IN_WORKERS else None)
    collector.knows_change = KNOWS_CHANGE[arm]
    workers = Workers(pool, collector)
    collector.finish(collector.start(
        [t for t in range(cfg.N_TRAIN_TASKS)
         for _ in range(cfg.WARMUP_EPISODES_PER_TASK)]))
    checks = HeldoutChecks(spec, env, agent, workers, log)
    rewards, violations = [], []

    pbar = _trange(1, n_iters + 1)
    show = getattr(pbar, "set_postfix", lambda *a, **kw: None)
    for it in pbar:
        agent.kl_lambda = cfg.META_KL_LAMBDA * min(1.0, it / cfg.KL_ANNEAL_ITERS)
        episodes, stats = collect_and_update(
            collector, [int(np.random.randint(cfg.N_TRAIN_TASKS))
                        for _ in range(cfg.META_COLLECT_EPISODES_PER_ITER)],
            lambda: run_updates(agent, replay, cfg.META_BATCH))
        rewards += [r for r, _ in episodes]
        violations += [v for _, v in episodes]
        avg_r = float(np.mean(rewards[-50:]))
        avg_v = float(np.mean(violations[-50:]))

        stop = ""
        if it == 1 or it % cfg.HELDOUT_EVAL_EVERY == 0:
            stop = checks.run(it)
        stop = stop or time_budget_stop()

        if stats is not None:
            log["iter"].append(it)
            log["avg_reward"].append(avg_r)
            log["avg_violations"].append(avg_v)
            for k in UPDATE_STATS:
                log[k].append(stats.get(k, float("nan")))
            show(Rwd=f"{avg_r:.1f}", Viol=f"{avg_v:.1f}",
                 hoV=f"{checks.last['violations']:.1f}",
                 hoW=f"{checks.last['viol_worst']:.0f}",
                 mErr=f"{checks.last['m_mae']:.3f}",
                 Pat=checks.stopper.patience_bar())
        if it % 100 == 0:
            _save(agent, arm_paths(spec)[0])
            _write_log(log, spec.label)
        if stop:
            print(f"\n[early stop] {stop}")
            log["stop_reason"] = stop
            break

    workers.close()
    _save(agent, arm_paths(spec)[0])
    log["selected_iter"] = checks.iteration
    log["selected_feasible"] = checks.feasible
    _write_log(log, spec.label)
    print(f"[{spec.label}] selected iter {checks.iteration} (held-out score "
          f"{checks.score:.4e}, {checks.viol:.2f} violations"
          + ("" if checks.feasible else "; NEVER FEASIBLE: selected on "
             "violations alone, calibrate SELECT_MAX_*") + ")")
    from five_reactor.plots import plot_training
    plot_training(arm)
    return agent
