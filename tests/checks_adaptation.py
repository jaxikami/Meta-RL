"""Warm start, adaptation gate and the z-only actor."""

import os
import tempfile

import numpy as np
import torch

from metarl.env.config import sample_task, TASK_CONTEXT_DIM
from metarl.env.layout import (STATE_DIM, ACTION_DIM, PRIVILEGED_STATE_DIM,
                               PRIV_DUALS, N_PRIV_DUALS)
from metarl.env.faults import DISTURBANCE_KIND_INDEX, N_DISTURBANCE_KINDS
from metarl.env.adapter import PlantFermentationEnv
from metarl.agent.common import device
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.agent.pearl import PEARLAgent
from metarl.training.config import META_ANCHOR_FAULT_DIMS
from metarl.training.rollouts import collect_rollout, rollout_deterministic
from metarl.training.heldout import (violation_price, allowed_kinds,
                                     masked_score)
from tests.helpers import CTX, _raises, _ctx_agent


def _saved_source(d, priv_dim=PRIVILEGED_STATE_DIM):
    """A 'trained' saferl-like source checkpoint with nonzero FiLM weights.

    Its critics read the task and privileged state like every arm's, so the
    warm start copies their FiLM weights except the latent's columns.
    """
    src = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False,
                     critic_task_context=True,
                     critic_privileged_dim=priv_dim)
    src.observe_obs(np.random.default_rng(0).random((64, STATE_DIM)))
    with torch.no_grad():
        for net in (src.actor, src.critic, src.critic_target):
            for name, prm in net.named_parameters():
                if ".films." in f".{name}":
                    prm.normal_(0.0, 0.1)
            for name, prm in net.named_parameters():
                if name.endswith("out.weight") or name.endswith("ff2.weight"):
                    prm.normal_(0.0, 0.05)
    path = os.path.join(d, "src.pth")
    src.save(path)
    return src, path


def check_warm_start_and_gate():
    """Warm start acts as the source for every z; the gate blends base / actor."""
    torch.manual_seed(3)
    env = PlantFermentationEnv(max_steps=60)
    with tempfile.TemporaryDirectory() as d:
        src, path = _saved_source(d)
        agent = _ctx_agent(adapt_gate=True)
        agent.warm_start_from(path, anchor_weight=1.0, decay_to_source=True,
                              anchor_fault_dims=META_ANCHOR_FAULT_DIMS)
        agent.freeze_obs_norm()
        assert agent.anchor_actor is agent.base_actor
        obs = torch.rand(16, STATE_DIM, device=device)
        act = torch.rand(16, ACTION_DIM, device=device) * 2 - 1
        z0 = torch.zeros(16, src._z_dim, device=device)
        priv = torch.rand(16, PRIVILEGED_STATE_DIM, device=device)
        ctx = torch.randn(16, TASK_CONTEXT_DIM, device=device)
        with torch.no_grad():
            f_src = src.actor.single_step_features(obs)
            f = agent.actor.single_step_features(obs)
            assert torch.allclose(f, f_src, atol=1e-6), "warm history differs"
            assert agent.history_frozen and not any(
                p.requires_grad for p in agent.actor.history.parameters())
            m_src, _ = src.actor(f_src, z0)
            q_src = src.critic(f_src, act, src._critic_cond(z0, ctx, priv))
            for _ in range(3):
                z = torch.randn(16, agent._z_dim, device=device) * 2
                m, _ = agent.actor(f, z)
                assert torch.allclose(m, m_src, atol=1e-5), "warm actor reads z"
                cond = agent._critic_cond(z, ctx, priv)
                for q, q_ref in zip(agent.critic(f, act, cond), q_src):
                    assert torch.allclose(q, q_ref, atol=1e-4), "warm critic differs"
            g = agent._gate_open(agent.gate, torch.randn(64, agent._z_dim) * 3)
            assert float(g.max()) < 1e-3, "the gate starts open"
        # An actor that reads z; shut gate -> source, open -> actor.
        with torch.no_grad():
            for f in agent.actor.trunk.films:
                f.proj.weight.normal_(0.0, 0.3)
        agent._mark_rollout_stale()
        o = env.reset()
        od = torch.as_tensor(o, dtype=torch.float32, device=device).unsqueeze(0)
        zf = np.full(agent._z_dim, 2.0, dtype=np.float32)
        agent.z_mode = "fixed"
        agent.set_fixed_z(zf)
        agent.clear_z()
        with torch.no_grad():
            fd = src.actor.single_step_features(od)
            base_a = torch.tanh(src.actor(
                fd, torch.zeros(1, src._z_dim))[0]).numpy()[0]
            actor_a = torch.tanh(agent.actor(
                fd, torch.as_tensor(zf).unsqueeze(0))[0]).numpy()[0]
        assert not np.allclose(base_a, actor_a, atol=1e-3)
        raw = {}
        snap = agent.posterior_state()
        for opening in (0.0, 0.25, 1.0):
            agent.set_posterior_state(snap)       # each from a fresh history
            agent.gate_override = opening
            raw[opening] = agent.select_action(o, deterministic=True)[1]
        agent.gate_override = None
        assert np.allclose(raw[0.0], base_a, atol=1e-5)
        assert np.allclose(raw[1.0], actor_a, atol=1e-5)
        assert np.allclose(raw[0.25], base_a + 0.25 * (actor_a - base_a), atol=1e-5)
        # Held actor, then the anchored and gated update.
        replay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM,
                                       priv_dim=PRIVILEGED_STATE_DIM)
        rng = np.random.default_rng(0)
        for _ in range(4):
            collect_rollout(env, agent, replay, 0, sample_task(rng),
                              disturb=True, rng=rng)
        a0 = [p.detach().clone() for p in agent.actor.parameters()]
        st = agent.update(replay, meta_batch=1, batch_size=16, context_size=CTX,
                          train_actor=False)
        assert all(torch.equal(p0, p) for p0, p in zip(a0, agent.actor.parameters()))
        st = agent.update(replay, meta_batch=1, batch_size=16, context_size=CTX)
        assert np.isfinite(st["actor_loss"]) and np.isfinite(st["gate_loss"])
        # Open training gate: a training rollout acts through the actor on
        # every step, faulted or not (the detector itself is still shut),
        # leaves no floor behind, and the update trains the fault-kind head;
        # a deterministic rollout acts through the learned gate.
        teach = _ctx_agent(adapt_gate=True, train_gate_open=True,
                           fault_cls_weight=1.0, encoder_update_every=3)
        teach.warm_start_from(path, anchor_weight=1.0)
        seen = []
        act_fn = teach.select_action

        def spy(state, deterministic=False):
            out = act_fn(state, deterministic=deterministic)
            seen.append((deterministic, env.fault_kind() > 0, teach.last_gate))
            return out

        teach.select_action = spy
        treplay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM,
                                        priv_dim=PRIVILEGED_STATE_DIM)
        for _ in range(2):
            collect_rollout(env, teach, treplay, 0, sample_task(rng),
                            schedule=[("leak", 20, 0.01, 0)])
        assert teach.gate_floor is None, "training gate floor left set"
        train_steps = [(f, g) for det, f, g in seen if not det]
        assert any(f for f, _ in train_steps) and any(not f for f, _ in train_steps)
        assert all(g == 1.0 for _, g in train_steps), "training gate not open"
        seen.clear()
        rollout_deterministic(env, teach, sample_task(rng),
                              disturbance=[("leak", 20, 0.01, 0)])
        assert seen and all(g < 1e-3 for _, _, g in seen), \
            "a deterministic rollout acted through the training gate"
        del teach.select_action
        # The encoder steps on every third update only.
        e0 = [p.detach().clone() for p in teach.encoder.parameters()]
        for _ in range(2):
            st = teach.update(treplay, meta_batch=1, batch_size=16,
                              context_size=CTX)
        assert all(torch.equal(p0, p)
                   for p0, p in zip(e0, teach.encoder.parameters())), \
            "the encoder stepped off its interval"
        st = teach.update(treplay, meta_batch=1, batch_size=16, context_size=CTX)
        assert not all(torch.equal(p0, p)
                       for p0, p in zip(e0, teach.encoder.parameters()))
        assert np.isfinite(st["actor_loss"]) and st["fault_cls_loss"] > 0.0
        tp = os.path.join(d, "open_gate.pth")
        teach.save(tp)
        t2 = _ctx_agent(adapt_gate=True, train_gate_open=True,
                        fault_cls_weight=1.0)
        t2.load(tp)
        for t_a, t_b in zip(teach.fault_head.state_dict().values(),
                            t2.fault_head.state_dict().values()):
            assert torch.equal(t_a.cpu(), t_b.cpu()), "fault head"
        # Checkpoints and rollout weights carry the base and the gate.
        p = os.path.join(d, "gated.pth")
        agent.save(p)
        other = _ctx_agent(adapt_gate=True)
        other.load(p)
        worker = _ctx_agent(adapt_gate=True)
        worker.load_rollout_weights(agent.rollout_weights())
        for ag in (other, worker):
            for net in ("actor", "base_actor", "gate"):
                for t_a, t_b in zip(getattr(agent, net).state_dict().values(),
                                    getattr(ag, net).state_dict().values()):
                    assert torch.equal(t_a.cpu(), t_b.cpu()), net
        # A different architecture is refused.
        small = PEARLAgent(STATE_DIM, ACTION_DIM, critic_hidden=64)
        with _raises(ValueError, "warm start across architectures accepted"):
            small.warm_start_from(path)
    print("  warm start and adaptation gate OK (source policy and critics for "
          "every z; shut gate = source, open = actor; held actor; training "
          "rollouts act through the actor, deterministic ones through the "
          "gate; fault-kind head; encoder step interval; gated checkpoints "
          "and rollout weights)")


def check_warm_start_without_duals():
    """A critic from before the duals were privileged warm-starts unchanged.

    Its FiLM weights are copied in front of zeros for the dual channels, so
    the warm critic gives the source's Q values whatever the duals read.
    """
    torch.manual_seed(5)
    old = PRIVILEGED_STATE_DIM - N_PRIV_DUALS
    with tempfile.TemporaryDirectory() as d:
        src, path = _saved_source(d, priv_dim=old)
        agent = _ctx_agent(adapt_gate=True)
        agent.warm_start_from(path, anchor_weight=0.0, decay_to_source=True,
                              anchor_fault_dims=META_ANCHOR_FAULT_DIMS)
        agent.freeze_obs_norm()
        obs = torch.rand(16, STATE_DIM, device=device)
        act = torch.rand(16, ACTION_DIM, device=device) * 2 - 1
        priv = torch.rand(16, PRIVILEGED_STATE_DIM, device=device)
        ctx = torch.randn(16, TASK_CONTEXT_DIM, device=device)
        with torch.no_grad():
            f = agent.actor.single_step_features(obs)
            q_src = src.critic(f, act, src._critic_cond(
                torch.zeros(16, src._z_dim, device=device), ctx,
                priv[:, :old]))
            for _ in range(3):
                priv[:, PRIV_DUALS:] = torch.rand(16, N_PRIV_DUALS) * 3
                cond = agent._critic_cond(
                    torch.randn(16, agent._z_dim, device=device), ctx, priv)
                for q, q_ref in zip(agent.critic(f, act, cond), q_src):
                    assert torch.allclose(q, q_ref, atol=1e-4), \
                        "a dual-less critic warm-starts differently"
    print("  warm start from a dual-less critic OK (duals' columns zero)")


def check_z_only_actor():
    """A z-only actor trains its FiLM weights and log-std head, nothing else.

    After an update its mean action still equals the source's at z = 0, and
    the update reads the posterior mean and down-weights unlabelled steps.
    """
    torch.manual_seed(7)
    env = PlantFermentationEnv(max_steps=60)
    with tempfile.TemporaryDirectory() as d:
        src, path = _saved_source(d)
        agent = _ctx_agent(adapt_gate=True, train_gate_open=True)
        agent.warm_start_from(path, anchor_weight=0.0, decay_to_source=True,
                              anchor_fault_dims=META_ANCHOR_FAULT_DIMS)
        agent.freeze_obs_norm()
        n_free = agent.restrict_actor_to_z()
        free = {n for n, p in agent.actor.named_parameters() if p.requires_grad}
        assert free and all(n.startswith("log_std_head.")
                            or (".films." in n and n.endswith(".weight"))
                            for n in free), sorted(free)
        assert n_free == sum(p.numel() for p in agent.actor.parameters()
                             if p.requires_grad)
        agent.actor_z_mean = True
        agent.actor_nominal_weight = 0.25
        replay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM,
                                       priv_dim=PRIVILEGED_STATE_DIM)
        rng = np.random.default_rng(1)
        for _ in range(4):
            collect_rollout(env, agent, replay, 0, sample_task(rng),
                            disturb=True, rng=rng)
        before = {n: p.detach().clone()
                  for n, p in agent.actor.named_parameters()}
        for _ in range(3):
            st = agent.update(replay, meta_batch=1, batch_size=16,
                              context_size=CTX)
        assert np.isfinite(st["actor_loss"])
        moved = {n for n, p in agent.actor.named_parameters()
                 if not torch.equal(before[n], p)}
        assert moved and moved <= free, sorted(moved - free)
        obs = torch.rand(16, STATE_DIM, device=device)
        z0 = torch.zeros(16, agent._z_dim, device=device)
        with torch.no_grad():
            f = agent.actor.single_step_features(obs)
            m, _ = agent.actor(f, z0)
            m_src, _ = src.actor(src.actor.single_step_features(obs), z0)
        assert torch.allclose(m, m_src, atol=1e-5), "z-only actor moved at z=0"
    print(f"  z-only actor OK ({n_free:,} trainable; source action at z = 0)")


def check_film_decay_and_kind_gate():
    """FiLM weights decay toward the source; the gate opens per fault kind.

    A zero-gradient step shrinks a FiLM weight by lr x decay. With no kind
    allowed the agent acts as the gate's base policy; with every kind
    allowed, as without the mask. The mask survives a checkpoint and the
    rollout payload, and the selection helpers replace exactly the
    disallowed branches by the reference's.
    """
    torch.manual_seed(11)
    env = PlantFermentationEnv(max_steps=60)
    with tempfile.TemporaryDirectory() as d:
        _, path = _saved_source(d)
        agent = _ctx_agent(adapt_gate=True, fault_cls_weight=1.0)
        agent.warm_start_from(path, anchor_weight=0.0, decay_to_source=True,
                              anchor_fault_dims=META_ANCHOR_FAULT_DIMS)
        agent.freeze_obs_norm()
        agent.restrict_actor_to_z(film_decay=1.0)
        film = [p for n, p in agent.actor.named_parameters()
                if ".films." in n and n.endswith(".weight")]
        lr = agent.actor_opt.param_groups[0]["lr"]
        with torch.no_grad():
            for p in film:
                p.fill_(0.5)
        agent.actor_opt.zero_grad()
        for p in agent.actor.parameters():
            if p.requires_grad:
                p.grad = torch.zeros_like(p)
        agent.actor_opt.step()
        agent._decay_toward_source()
        assert all(torch.allclose(p, torch.full_like(p, 0.5 * (1.0 - lr)))
                   for p in film), "FiLM weights did not decay toward zero"

        task = sample_task(np.random.default_rng(2))

        def acts(allow):
            agent.set_gate_kinds(allow)
            m = rollout_deterministic(env, agent, task)
            return m["act_traj"], m["gate_traj"]
        free = acts(None)
        again = acts(None)
        every = acts(np.ones(N_DISTURBANCE_KINDS + 1))
        assert np.allclose(free[0], again[0]), "rollout not reproducible"
        assert (np.allclose(free[0], every[0], atol=1e-6)
                and np.allclose(free[1], every[1], atol=1e-6)), \
            "an all-kinds mask changed the actions"
        shut = acts(np.zeros(N_DISTURBANCE_KINDS + 1))
        assert np.all(shut[1] == 0.0), "a no-kinds mask left the gate open"
        mask = np.zeros(N_DISTURBANCE_KINDS + 1)
        mask[DISTURBANCE_KIND_INDEX["leak"]] = 1.0
        agent.set_gate_kinds(mask)
        p2 = os.path.join(d, "kinds.pth")
        agent.save(p2)
        back = _ctx_agent(adapt_gate=True, fault_cls_weight=1.0)
        back.load(p2)
        assert np.array_equal(back.gate_kind_allow, mask)
        other = _ctx_agent(adapt_gate=True, fault_cls_weight=1.0)
        other.load_rollout_weights(agent.rollout_weights())
        assert np.array_equal(other.gate_kind_allow, mask)
        agent.set_gate_kinds(None)
        other.load_rollout_weights(agent.rollout_weights())
        assert other.gate_kind_allow is None

    ref = {"panel": {"leak@0.008": {"score": 10.0},
                     "toxin_spike@5": {"score": 10.0}}}
    checks = [{"score": 0.0, "undisturbed_score": 20.0,
               "panel": {"leak@0.008": {"score": 12.0},
                         "toxin_spike@5": {"score": 7.0}}},
              {"score": 0.0, "undisturbed_score": 20.0,
               "panel": {"leak@0.008": {"score": 11.0},
                         "toxin_spike@5": {"score": 11.0}}}]
    allow = allowed_kinds([c["panel"] for c in checks], ref)
    assert allow[DISTURBANCE_KIND_INDEX["leak"]] == 1.0
    assert allow[DISTURBANCE_KIND_INDEX["toxin_spike"]] == 0.0   # mean 9 < 10
    assert allow.sum() == 1.0
    from metarl.training.config import HELDOUT_DISTURB_WEIGHT as w
    s = masked_score(checks[0], ref, allow)
    assert abs(s - ((1 - w) * 20.0 + w * (12.0 + 10.0) / 2)) < 1e-9
    print("  FiLM decay toward saferl and per-kind gate OK")


def check_film_es():
    """ES branches reproduce the deployed episode and step uphill.

    A branch with the agent's own FiLM weights scores exactly what a
    from-scratch deterministic episode scores; a pair of distinct weights
    scores differently; and on synthetic pair scores that follow a known
    direction, one step moves the coordinates along it.
    """
    from metarl.training.es import (FilmES, branch_scores, get_film,
                                    perturbations)
    torch.manual_seed(5)
    env = PlantFermentationEnv(max_steps=60)
    with tempfile.TemporaryDirectory() as d:
        _, path = _saved_source(d)
        agent = _ctx_agent(adapt_gate=True, fault_cls_weight=1.0)
        agent.warm_start_from(path, anchor_weight=0.0, decay_to_source=True,
                              anchor_fault_dims=META_ANCHOR_FAULT_DIMS)
        agent.freeze_obs_norm()
        agent.gate_override = 1.0
        task = sample_task(np.random.default_rng(4))
        sched = [("leak", 30, 0.02, 0, None)]
        theta = get_film(agent)
        rng = np.random.default_rng(0)
        bent = theta + 0.5 * rng.standard_normal(theta.size).astype(np.float32)
        s_own, s_own2, s_bent = branch_scores(env, agent, task, sched,
                                              [theta, theta, bent])
        m = rollout_deterministic(env, agent, task, disturbance=sched)
        ref = m["on_spec_ethanol"] - violation_price() * m["violations"]
        assert abs(s_own - ref) <= 1e-6 * max(1.0, abs(ref)), (s_own, ref)
        assert s_own == s_own2
        assert s_bent != s_own, "a perturbed correction changed nothing"
        assert np.array_equal(get_film(agent), theta), "branches leaked weights"

        es = FilmES(agent, m=16, sigma=0.1, lr=0.05, decay=0.0, pairs=8,
                    scenarios=4, seed=3)
        jobs = es.jobs([(task, sched)] * 4)
        w = np.random.default_rng(9).standard_normal(16)
        results = []
        for job in jobs:
            eps = perturbations(job[3], 16)
            results.append(np.stack([eps @ w, -(eps @ w)], 1))
        es.tell(jobs, results)
        assert float(es.u @ w) > 0.0, "ES stepped against the gradient"
    print("  FiLM ES OK (branch = deployed episode; steps uphill)")


CHECKS = (check_warm_start_and_gate,
          check_warm_start_without_duals,
          check_z_only_actor,
          check_film_decay_and_kind_gate,
          check_film_es,)
