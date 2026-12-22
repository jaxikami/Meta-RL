"""The APN shield and the POMDP sensor model."""

import os
import tempfile

import numpy as np
import torch

from metarl.env.config import (N_REACTORS, nominal_task, sample_task,
                               TASK_CONTEXT_DIM, S_MAX, REACTOR_OBS_DIM)
from metarl.env.layout import (STATE_DIM, ACTION_DIM, PRIVILEGED_STATE_DIM,
                               DEFAULT_MASKED_ACTION, apply_stage_mask_np)
from metarl.env.adapter import PlantFermentationEnv
from metarl.agent.common import device
from metarl.agent.replay import MultiTaskReplayBuffer
from metarl.agent.pearl import PEARLAgent
from metarl.training.tasks import resolve_reactor
from metarl.training.rollouts import (collect_rollout, rollout_deterministic,
                                      branched_rollouts)
from tests.helpers import CTX, _pol_open_loop


def check_shield():
    """Safe PPO's APN: exact heads, projection, L3 and the actor's terms."""
    from metarl.apn.apn import HEADS, MultiHeadAPN, stage_mask
    from metarl.env.config import MAX_HEAT_LOAD
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    # Plant states from a random-action episode, with random actions.
    env = PlantFermentationEnv()
    obs = [env.reset()]
    done = False
    while not done:
        o, _, done, _ = env.step(rng.uniform(-1.0, 1.0, ACTION_DIM))
        obs.append(o)
    s = torch.as_tensor(np.stack(obs), dtype=torch.float32).reshape(
        -1, N_REACTORS, REACTOR_OBS_DIM)
    a = torch.as_tensor(rng.uniform(-1.0, 1.0, (len(s), N_REACTORS, 4)),
                        dtype=torch.float32)
    mask = stage_mask(s)
    assert torch.equal(mask.reshape(len(s), -1),
                       PlantFermentationEnv.get_action_mask(s.reshape(len(s), -1)))
    a = a * mask + torch.as_tensor(DEFAULT_MASKED_ACTION, dtype=torch.float32
                                   ).reshape(N_REACTORS, 4) * (1 - mask)
    # An untrained KineticNet: the learned heads are live, if arbitrary.
    for apn in (MultiHeadAPN(use_kinetic=False), MultiHeadAPN()):
        proj, stats = apn.project(s, a)
        assert float(((proj - a).abs() * (1 - mask)).max()) == 0.0, \
            "the projection moved a stage-locked dimension"
        assert not stats["noop"]
    exact = MultiHeadAPN(use_kinetic=False)
    assert {h.name for h in exact.heads} == {h.name for h in HEADS if h.exact}
    # A nearly full tank with a reactor draining hard: the storage-overflow
    # head is short, and the projection closes the valve until it is not
    # (one hold: +25 t drained, -7.5 t drawn, against the 95% wall).
    env.reset()
    env.S_mass = 0.94 * S_MAX
    env.current_stage[0] = 3
    env.M[0] = 150000.0
    st = torch.as_tensor(env.get_state_norm()[None], dtype=torch.float32)
    drain = torch.as_tensor(DEFAULT_MASKED_ACTION, dtype=torch.float32
                            ).reshape(1, N_REACTORS, 4).clone()
    drain[0, 0, 3] = 1.0
    before = float(exact.head_margins(st, drain)["storage_over"][0])
    fixed, _ = exact.project(st, drain)
    after = float(exact.head_margins(st, fixed)["storage_over"][0])
    assert before < 0.0 <= after and float(fixed[0, 0, 3]) < 1.0
    # The agent: L3 raises a buffer on an alarm and resets each episode, and
    # an update trains the actor through the safety gradient and mapping
    # penalty.
    agent = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False,
                       apn=MultiHeadAPN().to(device))
    env = PlantFermentationEnv(max_steps=30)
    o = env.reset()
    agent.clear_z()
    rep = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM)
    ep_obs, ep_act = [], []
    done = False
    while not done:
        act, _ = agent.select_action(o, deterministic=False)
        o2, r, done, info = env.step(act)
        agent.observe_step(o2, info)
        rep.add(0, o, act, r, o2, done, np.zeros(TASK_CONTEXT_DIM))
        ep_obs.append(o)
        ep_act.append(act)
        o = o2
    calls = agent.proj_counts()[0]
    assert calls == env.time_step_count // env.control_action_interval
    agent.observe_step(o, {"violation_counts": {3: 1},
                           "storage_overflow_violation": 0.1})
    assert agent._shield_backoff.offsets()[3] > 0.0
    assert agent._shield_backoff.floor[3] > 0.0
    # A tank cut to 65% (T1's storage_capacity_extreme), alarming at 80%: L3
    # locates the cap past AdaptiveBackoff's own 0.15 ceiling (0.80 S_MAX).
    agent._shield_backoff.calibrate({"violation_counts": {3: 1},
                                     "storage_overflow_violation": 0.80 / 0.65 - 1.0},
                                    0.80, 0.79)
    assert np.isclose(agent._shield_backoff.offsets()[3], 0.95 * 0.35)
    # Likewise a cooling loop cut to 52% (T1's cooling_capacity_extreme), past
    # the 0.25 ceiling (0.70 MAX_HEAT_LOAD); a storage alarm at the located
    # cap keeps the buffer at the floor.
    agent._shield_backoff.calibrate({"violation_counts": {9: 1},
                                     "heat_load_violation": 0.70 / 0.52 - 1.0,
                                     "heat_load_peak": 0.70 * MAX_HEAT_LOAD},
                                    0.5, 0.5)
    assert np.isclose(agent._shield_backoff.offsets()[9], 0.95 * 0.48)
    agent._shield_backoff.update({3: 1})
    assert np.isclose(agent._shield_backoff.offsets()[3], 0.95 * 0.35)
    agent.clear_z()
    assert agent._shield_backoff.offsets()[3] == 0.0 and agent._shield_last is None
    stats = agent.update(rep, batch_size=8, context_size=CTX, min_buffer=1)
    assert np.isfinite(stats["safety_loss"]) and np.isfinite(stats["map_loss"])
    assert stats["safety_loss"] > 0.0
    # The KineticNet refresh on the policy's own states, and the refined
    # weights reaching a worker's agent and a checkpoint.
    from metarl.apn.refiner import APNRefiner
    agent.enable_refiner(every=1, episodes_per_step=1)
    agent.refiner = APNRefiner(agent.kinetic, device, every=1, n_label=12,
                               steps=2, data_path="")
    w0 = [p.detach().clone() for p in agent.kinetic.parameters()]
    assert agent.observe_episode(np.stack(ep_obs), np.stack(ep_act))
    assert any(not torch.equal(a_, b_) for a_, b_ in
               zip(w0, agent.kinetic.parameters())), "the refresh moved nothing"
    worker = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False,
                        apn=MultiHeadAPN().to(device))
    worker.load_rollout_weights(agent.rollout_weights())
    with tempfile.TemporaryDirectory() as d:
        agent.save(os.path.join(d, "a.pth"))
        loaded = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=False,
                            apn=MultiHeadAPN().to(device))
        loaded.load(os.path.join(d, "a.pth"))
    for other in (worker, loaded):
        assert all(torch.equal(a_, b_) for a_, b_ in zip(
            agent.kinetic.parameters(), other._apn_r.kinetic.parameters()))
    print(f"  APN OK (Safe PPO's heads; the projection never moves a locked "
          f"dimension and repairs storage overflow {before:+.3f} -> "
          f"{after:+.3f}; L3 buffers alarm and reset; KineticNet refreshed "
          f"and carried to workers and checkpoints; safety gradient "
          f"{stats['safety_loss']:.4f}, mapping penalty "
          f"{stats['map_loss']:.4f})")


def check_pomdp():
    """Biorefinery POMDP sensor model, nominal soft-sensor and branched parity."""
    from metarl.apn.apn import MultiHeadAPN
    from metarl.env.pomdp import (POMDP_UNMEASURED_CHANNELS, POMDP_AGE_CHANNEL,
                                  POMDP_CER_CHANNEL, ASSAY_DELAY)
    env = PlantFermentationEnv(max_steps=120, pomdp=True)
    env.reset_lambdas_per_episode = True
    env.set_task(nominal_task())
    env.sensor_seed = 42
    o0 = env.reset()
    assert np.array_equal(o0, env.observe()), "observe() must be idempotent"
    rows0 = o0.reshape(N_REACTORS, REACTOR_OBS_DIM)
    assert np.all(rows0[:, list(POMDP_UNMEASURED_CHANNELS)] == 0.0)
    assert np.all(rows0[:, POMDP_AGE_CHANNEL] == 0.0)
    # privileged_state carries the exact underlying MDP observation, not the
    # masked/noisy POMDP observation.
    priv0 = env.privileged_state()
    assert np.allclose(priv0[:STATE_DIM], env.get_state_norm().reshape(-1))
    # Step forward and verify unmeasured channels stay zero while CER > 0 and
    # assay age climbs before the delayed assay arrives.
    ages_seen = []
    cer_max = 0.0
    for step in range(1, 10):
        o, _, done, _ = env.step(apply_stage_mask_np(o0, _pol_open_loop(o0)))
        r = o.reshape(N_REACTORS, REACTOR_OBS_DIM)
        assert np.all(r[:, list(POMDP_UNMEASURED_CHANNELS)] == 0.0)
        ages_seen.append(float(r[0, POMDP_AGE_CHANNEL]))
        cer_max = max(cer_max, float(r[:, POMDP_CER_CHANNEL].max()))
        o0 = o
        if done:
            break
    assert cer_max > 0.01, f"expected positive online CER, got {cer_max}"
    assert max(ages_seen) > 0.0 and any(a == 0.0 for a in ages_seen[ASSAY_DELAY:])
    # Agent with NominalSoftSensor + APN: binary backoff only (no exact-depth
    # cap calibration), valid training update and refiner, bit-identical
    # branched vs from-scratch rollouts.
    agent = PEARLAgent(STATE_DIM, ACTION_DIM, use_context=True,
                       apn=MultiHeadAPN().to(device),
                       critic_task_context=True,
                       critic_privileged_dim=PRIVILEGED_STATE_DIM,
                       pomdp=True)
    rep = MultiTaskReplayBuffer(STATE_DIM, ACTION_DIM,
                                priv_dim=PRIVILEGED_STATE_DIM)
    env.sensor_seed = None
    collect_rollout(env, agent, rep, 0, nominal_task())
    assert agent._last_apn_obs is not None and agent._last_apn_obs.shape == (STATE_DIM,)
    # NominalSoftSensor populates non-zero internal chemistry for the APN.
    est_rows = agent._last_apn_obs.reshape(N_REACTORS, REACTOR_OBS_DIM)
    assert float(est_rows[:, :15].sum()) > 0.1
    # POMDP observe_step backs off on binary alarm without exact-depth floor.
    agent.observe_step(o0, {"violation_counts": {3: 1},
                            "storage_overflow_violation": 0.25})
    assert agent._shield_backoff.offsets()[3] > 0.0
    assert agent._shield_backoff.floor[3] == 0.0
    st = agent.update(rep, meta_batch=1, batch_size=8, context_size=CTX,
                      min_buffer=1)
    assert np.isfinite(st["actor_loss"]) and np.isfinite(st["safety_loss"])
    # Branched rollouts match from-scratch deterministic rollouts bit-for-bit.
    task = sample_task(np.random.default_rng(7))
    faults = (("leak", 0.01, "rotate"), ("toxin_spike", 6.5, "rotate"))
    onset = 60
    rows = branched_rollouts(env, agent, task, faults, onset, index=2)
    for k, f in enumerate(faults):
        sched = [{"kind": f[0], "onset": onset, "magnitude": f[1],
                  "reactor": resolve_reactor(f[0], f[2], 2)}]
        scratch = rollout_deterministic(env, agent, task, disturbance=sched,
                                        index=2)
        for key in ("reward", "violations", "on_spec_ethanol", "score"):
            assert scratch[key] == rows[k + 1][key], (f, key, scratch[key],
                                                      rows[k + 1][key])
    print("  POMDP OK (10 species masked, noisy CER & levels, delayed assays; "
          "NominalSoftSensor + binary L3 + exact priv critic; branched = "
          "from-scratch bit-for-bit)")


CHECKS = (check_shield,
          check_pomdp,)
