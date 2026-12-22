"""The meta actor's z-correction learned from paired plant branches (ES).

The critic could not rank the small action changes the correction makes (at
one state it rated the corrected and saferl's actions within +-0.05, while
the correction cost ~0.07 a step), so an actor trained on its gradient
followed noise and lost 0.3-0.6 of the post-onset reward, even with no fault
(fair6, Dec 2026). This learns the same FiLM weights from the plant itself:
each scenario (a task and fault schedule drawn as training draws them) runs
once up to its first fault onset, is snapshotted, and continues from that
snapshot under antithetic pairs of perturbed corrections. Their score
difference (on-spec ethanol less the violation price, ``violation_price``)
is exact for that scenario: no critic, no bootstrapping, and the rollouts
act as deployment does (posterior mean, the learned gate, the shield).

The weights move in a fixed random subspace of ``META_ES_SUBSPACE``
directions (Li et al. 2018, intrinsic dimension): with a few dozen pairs an
iteration, evolution strategies (Salimans et al. 2017) on all 12,288 FiLM
weights would see ~0.4% of the gradient each step. The subspace coordinates
take Adam steps along the estimate and decay toward zero, saferl's policy.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.config import (META_ES_SUBSPACE, META_ES_SIGMA,
                                    META_ES_LR, META_ES_DECAY, META_ES_PAIRS,
                                    META_ES_SCENARIOS, META_ES_NOMINAL_KEEP,
                                    SEED)
from metarl.training.heldout import violation_price
from metarl.training.rollouts import (_start_episode, _advance,
                                      _episode_metrics, resume, snapshot)
from metarl.training.tasks import as_fault_schedule

_SUBSPACES = {}


def film_weights(actor):
    """The actor's FiLM projection weights, in a fixed order."""
    return [p for n, p in actor.named_parameters()
            if ".films." in f".{n}" and n.endswith(".proj.weight")]


def get_film(agent):
    """The actor's FiLM weights as one flat float32 array."""
    return torch.cat([p.detach().reshape(-1).cpu()
                      for p in film_weights(agent.actor)]).numpy()


def set_film(agent, flat):
    """Write a flat array into the actor's FiLM weights (rollouts follow)."""
    flat = torch.as_tensor(np.asarray(flat, dtype=np.float32))
    k = 0
    with torch.no_grad():
        for p in film_weights(agent.actor):
            n = p.numel()
            p.copy_(flat[k:k + n].reshape(p.shape).to(p.device))
            k += n
    if k != flat.numel():
        raise ValueError(f"{flat.numel()} values for {k} FiLM weights")
    agent._mark_rollout_stale()


def subspace(seed, dim, m):
    """A fixed random basis [dim, m], columns of unit norm on average.

    Drawn from ``seed`` alone, so every worker rebuilds the same one.
    """
    key = (int(seed), int(dim), int(m))
    if key not in _SUBSPACES:
        g = torch.Generator().manual_seed(int(seed))
        _SUBSPACES[key] = (torch.randn(dim, m, generator=g)
                           / np.sqrt(dim)).numpy()
    return _SUBSPACES[key]


def perturbations(seeds, m):
    """The standard-normal directions [len(seeds), m] the seeds stand for."""
    return np.stack([np.random.default_rng(int(s)).standard_normal(m)
                     for s in seeds]).astype(np.float32)


def branch_scores(env, agent, task, schedule, films, index=0, z_mode="mean"):
    """One scenario's score under several FiLM weight vectors.

    The episode runs undisturbed with the agent's own weights up to the
    schedule's first onset (or mid-episode with no fault) and is snapshotted;
    each vector then continues from the snapshot with the faults scheduled.

    Returns:
        List of scores (on-spec ethanol less the violation price), one per
        vector, in ethanol units.
    """
    sched = as_fault_schedule(schedule, index)
    first = (min(d["onset"] for d in sched) if sched
             else env.max_steps // 2)
    price = violation_price()
    base = get_film(agent)
    prev_mode = agent.z_mode
    try:
        agent.z_mode = z_mode
        ep = _start_episode(env, agent, task, None)
        _advance(env, agent, ep, stop_at=first)
        snap = snapshot(env, agent, ep)
        out = []
        for flat in films:
            set_film(agent, flat)
            b_env, b_ep = resume(agent, snap, sched)
            _advance(b_env, agent, b_ep)
            m = _episode_metrics(b_env, agent, b_ep)
            out.append(float(m["on_spec_ethanol"])
                       - price * float(m["violations"]))
        return out
    finally:
        set_film(agent, base)
        agent.z_mode = prev_mode


def pair_films(theta0, basis, u, sigma, seeds):
    """FiLM vectors of the antithetic pairs: theta0 + basis (u +- sigma eps)."""
    eps = perturbations(seeds, basis.shape[1])
    out = []
    for e in eps:
        out.append(theta0 + basis @ (u + sigma * e))
        out.append(theta0 + basis @ (u - sigma * e))
    return out


def es_scenario(env, agent, task, schedule, theta0, u, sigma, seeds,
                basis_seed, m, index=0):
    """One scenario's antithetic pair scores: array [len(seeds), 2]."""
    basis = subspace(basis_seed, theta0.size, m)
    s = branch_scores(env, agent, task, schedule,
                      pair_films(theta0, basis, u, sigma, seeds), index)
    return np.asarray(s, dtype=np.float64).reshape(-1, 2)


class FilmES:
    """Evolution strategies on the actor's FiLM weights in a random subspace.

    Attributes:
        theta0: The FiLM weights at the start (zeros after a warm start).
        u: Subspace coordinates; the weights are ``theta0 + basis @ u``.
    """

    def __init__(self, agent, m, sigma, lr, decay, pairs, scenarios, seed):
        self.theta0 = get_film(agent)
        self.m, self.sigma, self.lr, self.decay = int(m), float(sigma), \
            float(lr), float(decay)
        self.pairs, self.scenarios = int(pairs), int(scenarios)
        self.basis_seed = int(seed)
        self.basis = subspace(self.basis_seed, self.theta0.size, self.m)
        self.u = np.zeros(self.m, dtype=np.float32)
        self._m1 = np.zeros(self.m)
        self._m2 = np.zeros(self.m)
        self._t = 0
        self.rng = np.random.default_rng(seed + 1)

    def jobs(self, draws):
        """Per scenario (task, schedule, index, seeds) from (task, schedule)."""
        return [(task, sched, i,
                 self.rng.integers(2 ** 31, size=self.pairs).tolist())
                for i, (task, sched) in enumerate(draws)]

    def tell(self, jobs, results):
        """Take one Adam step from the scenarios' pair scores.

        Returns:
            Dict of diagnostics: mean |difference| of a pair (ethanol
            units), share of pairs that tied, the coordinates' norm.
        """
        seeds = [s for j in jobs for s in j[3]]
        d = np.concatenate([(r[:, 0] - r[:, 1]) / 2.0 for r in results])
        live = np.abs(d) > 1e-9
        stats = {"es_abs_diff": float(np.mean(np.abs(d))),
                 "es_tied": float(1.0 - live.mean())}
        if live.any():
            eps = perturbations(seeds, self.m)
            # Each scenario's own scale differs (faults and tasks do), so
            # the differences are standardized over the iteration.
            z = d / (np.std(d[live]) + 1e-12)
            g = (z[:, None] * eps).mean(0) / self.sigma
            self._t += 1
            self._m1 = 0.9 * self._m1 + 0.1 * g
            self._m2 = 0.999 * self._m2 + 0.001 * g * g
            mh = self._m1 / (1.0 - 0.9 ** self._t)
            vh = self._m2 / (1.0 - 0.999 ** self._t)
            self.u = (self.u + self.lr * mh / (np.sqrt(vh) + 1e-8)
                      - self.lr * self.decay * self.u).astype(np.float32)
        stats["es_u_norm"] = float(np.linalg.norm(self.u))
        return stats

    def install(self, agent):
        """Write the current weights into ``agent``'s actor."""
        set_film(agent, self.theta0 + self.basis @ self.u)

    def run_in_process(self, env, agent, jobs):
        """Every scenario's pair scores, here (no worker pool)."""
        return [es_scenario(env, agent, task, sched, self.theta0, self.u,
                            self.sigma, seeds, self.basis_seed, self.m, i)
                for task, sched, i, seeds in jobs]


def start_es(agent, label):
    """The study's ES on ``agent``'s FiLM weights (META_ES_*)."""
    print(f"\n[{label}] the actor's FiLM weights now learn from paired plant "
          f"branches: {META_ES_SCENARIOS} scenarios x {META_ES_PAIRS} pairs an "
          f"iteration, {META_ES_SUBSPACE} directions, sigma "
          f"{META_ES_SIGMA:g}; encoder, gate and critics held")
    return FilmES(agent, META_ES_SUBSPACE, META_ES_SIGMA, META_ES_LR,
                  META_ES_DECAY, META_ES_PAIRS, META_ES_SCENARIOS, SEED + 11)


def es_step(es, agent, env, collector, n_tasks, workers, rng):
    """One ES iteration: draw scenarios as training does, score the pairs, step.

    Undisturbed draws are kept with META_ES_NOMINAL_KEEP (their twins mostly
    tie behind a shut gate).
    """
    draws = []
    while len(draws) < es.scenarios:
        _, task, sched, _ = collector.draw(int(rng.integers(n_tasks)))
        if sched or rng.random() < META_ES_NOMINAL_KEEP:
            draws.append((task, sched))
    jobs = es.jobs(draws)
    results = workers.call(
        "es", lambda pool: [f.result() for f in pool.es_async(agent, es, jobs)],
        lambda: es.run_in_process(env, agent, jobs))
    stats = es.tell(jobs, results)
    es.install(agent)
    return stats
