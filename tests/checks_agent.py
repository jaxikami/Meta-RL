"""The agent's networks, history windows and context encoder."""


import numpy as np
import torch

from metarl.env.config import (N_REACTORS, nominal_task, sample_task,
                               TASK_CONTEXT_DIM, R_MASS)
from metarl.env.layout import (STATE_DIM, ACTION_DIM, PRIVILEGED_STATE_DIM,
                               DEFAULT_MASKED_ACTION, stage_mask_np,
                               reactor_channel)
from metarl.env.adapter import PlantFermentationEnv
from metarl.agent.common import device, LATENT_DIM
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.agent.pearl import PEARLAgent
from metarl.training.fault_config import META_FAULT_PATTERNS
from metarl.training.rollouts import collect_rollout
from metarl.env.fault_tracking import N_ALARMS
from tests.helpers import _raises, _ctx_agent


def check_agent_shapes_and_modes():
    """Action shapes, stage mask, z modes, token mixing and update paths."""
    env = PlantFermentationEnv(max_steps=40)
    agent = _ctx_agent()
    obs = env.reset()
    a, raw = agent.select_action(obs, deterministic=True)
    assert a.shape == (ACTION_DIM,) and raw.shape == (ACTION_DIM,)
    m = stage_mask_np(obs)
    assert np.allclose(a[m == 0], DEFAULT_MASKED_ACTION[m == 0], atol=1e-6)
    for mode in ("zero", "mean", "sample", "fixed"):
        agent.z_mode = mode
        agent.clear_z()
        agent.update_context(obs, a, 0.1, obs)
        assert agent.z.shape == (LATENT_DIM,)
        if mode == "zero":
            assert torch.all(agent.z == 0)
    agent.z_mode = "mean"
    # At init the cross-reactor attention is the identity, so a reactor's
    # action reads its own history only; once it has weight, the others'.
    x = torch.rand(4, STATE_DIM, device=device)
    y = x.clone()
    y[:, reactor_channel(2, R_MASS)] += 0.5
    zz = torch.zeros(4, LATENT_DIM, device=device)
    act = lambda o: agent.actor(agent.actor.single_step_features(o), zz)[0]  # noqa: E731
    with torch.no_grad():
        d0 = (act(x) - act(y)).abs()
        assert d0[:, :8].max() < 1e-6 and d0[:, 8:].max() > 0
        agent.actor.history.attn.out_proj.weight.normal_(0.0, 0.2)
        d1 = (act(x) - act(y)).abs()
        assert d1[:, :8].max() > 1e-6, "the attention does not couple reactors"
        # The policy is recurrent: the same reading after another history
        # is another action.
        h = agent.actor.initial_state(4, device)
        f_a, _ = agent.actor.history_step(x, agent.actor.history_step(y, h)[1])
        f_b, _ = agent.actor.history_step(x, agent.actor.history_step(x, h)[1])
        assert (agent.actor(f_a, zz)[0] - agent.actor(f_b, zz)[0]).abs().max() > 1e-6
    print("  agent shapes OK (12 actions, mask applied, four z modes; "
          "reactors couple through attention over their histories; the "
          "policy reads its history)")


def check_history_windows():
    """Training-window history features equal the online ones, across episodes."""
    torch.manual_seed(1)
    env = PlantFermentationEnv(max_steps=60)
    agent = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False)
    with torch.no_grad():
        agent.actor.history.attn.out_proj.weight.normal_(0.0, 0.2)
    agent._mark_rollout_stale()
    replay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM)
    online, online_next = [], []
    for _ in range(3):
        obs = env.reset()
        agent.clear_z()
        h = agent.actor.initial_state(1, device)
        done = False
        while not done:
            a, _ = agent.select_action(obs, deterministic=False)
            nxt, r, done, _ = env.step(a)
            replay.add(0, obs, a, r, nxt, done)
            with torch.no_grad():
                f, h = agent.actor.history_step(
                    torch.as_tensor(obs, dtype=torch.float32,
                                    device=device).unsqueeze(0), h)
                f2, _ = agent.actor.history_step(
                    torch.as_tensor(nxt, dtype=torch.float32,
                                    device=device).unsqueeze(0), h)
            online.append(f[0].cpu())
            online_next.append(f2[0].cpu())
            obs = nxt
    n = replay.size(0)
    L = 8
    starts = np.arange(0, n - L + 1, 3)
    batch, rows, lo, hi = replay.sample_windows(0, None, 20, chunk_len=L,
                                                starts=starts)
    o, o2 = batch[0].float(), batch[3].float()
    with torch.no_grad():
        f, f2 = agent._history_features(rows, lo, hi, o, o2)
    idx = (starts[:, None] + np.arange(L)[None, :]).reshape(-1)
    want = torch.stack([online[i] for i in idx])
    want2 = torch.stack([online_next[i] for i in idx])
    assert torch.allclose(f.cpu(), want, atol=1e-4), "history window != online"
    assert torch.allclose(f2.cpu(), want2, atol=1e-4), "next-state history != online"
    print("  history windows OK (training features = online GRU + attention "
          "at every step, next state included, across episode boundaries)")


def check_recurrent_encoder():
    """The training posterior equals the online GRU state across episodes."""
    env = PlantFermentationEnv(max_steps=60)
    window = 20
    agent = PEARLAgent(STATE_DIM, ACTION_DIM)
    agent.z_mode = "mean"
    replay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM)
    online = []
    for _ in range(3):
        obs = env.reset()
        agent.clear_z()
        done = False
        while not done:
            a = np.random.uniform(-1, 1, ACTION_DIM)
            online.append(agent.z_mu.clone())
            nobs, r, done, _ = env.step(a)
            # Random alarms, so the check covers their path into the GRU.
            al = (np.random.rand(N_ALARMS) < 0.3).astype(np.float32)
            replay.add(0, obs, a, r, nobs, done, alarms=al)
            agent.update_context(obs, a, r, nobs, al)
            obs = nobs
    n = replay.size(0)
    steps = replay._tasks[0].episode_steps(np.arange(n))
    assert steps.max() + 1 < window
    _, rows, lo, hi = replay.sample_windows(0, n, window, chunk_len=n, starts=[0])
    with torch.no_grad():
        mu, sig = agent._window_posterior(rows, lo, hi)
    want = torch.stack(online).to(mu.device)
    assert torch.allclose(mu, want, atol=1e-4), (mu - want).abs().max()
    starts = torch.as_tensor(np.flatnonzero(steps == 0), device=mu.device)
    assert torch.all(mu[starts] == 0) and torch.all(sig[starts] == 1)
    assert not torch.allclose(mu, torch.zeros_like(mu)), "the GRU is inert"
    _, rows_s, lo_s, hi_s = replay.sample_windows(0, n, 4, chunk_len=n, starts=[0])
    with _raises(ValueError, "a window shorter than an episode was accepted"):
        agent._window_posterior(rows_s, lo_s, hi_s)
    # Meta-arm training: privileged replay, task-aware critics, titer targets.
    tagent = _ctx_agent()
    assert tagent.aux.net[-1].out_features == TASK_CONTEXT_DIM + N_REACTORS
    preplay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM,
                                    priv_dim=PRIVILEGED_STATE_DIM)
    rng = np.random.default_rng(4)
    for _ in range(3):
        collect_rollout(env, tagent, preplay, 0, sample_task(rng),
                          disturb=True, rng=rng, patterns=META_FAULT_PATTERNS)
    stats = tagent.update(preplay, meta_batch=1, batch_size=16, context_size=window)
    for k in ("critic_loss", "actor_loss", "kl", "aux_loss"):
        assert np.isfinite(stats[k]), (k, stats[k])
    # With every other encoder loss weighted 0, only the Bellman gradient
    # through z can move the encoder: critic_detach_z must cut it. The
    # critics read z through a zero-initialised projection, so the first
    # update has no z gradient and the check needs a few.
    for detach in (False, True):
        dagent = _ctx_agent(kl_lambda=0.0, aux_weight=0.0,
                            critic_detach_z=detach)
        e0 = [p.detach().clone() for p in dagent.encoder.parameters()]
        for _ in range(3):
            dagent.update(preplay, meta_batch=1, batch_size=16,
                          context_size=window)
        moved = not all(torch.equal(p0, p) for p0, p in
                        zip(e0, dagent.encoder.parameters()))
        assert moved != detach, f"critic_detach_z={detach}: encoder moved={moved}"
    # A context-free arm (saferl) stores no privileged state and still updates.
    sagent = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False)
    sreplay = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM)
    collect_rollout(env, sagent, sreplay, 0, nominal_task())
    sstats = sagent.update(sreplay, meta_batch=1, batch_size=8, min_buffer=8)
    assert np.isfinite(sstats["critic_loss"]), sstats
    print("  recurrent encoder OK (training posterior = online GRU state; "
          "short windows refused; meta-arm update finite)")


CHECKS = (check_agent_shapes_and_modes,
          check_history_windows,
          check_recurrent_encoder,)
