"""The ported plant: parity, layout, tasks, mass, storage, lots, privileged state."""

import ast
import os

import numpy as np
import torch

from metarl.env.config import (N_REACTORS, nominal_task, sample_task,
                               standardize_context, TASK_CONTEXT_DIM,
                               C_C5_BASE, C_LF_BASE, S_MAX, S_OUT_RATE,
                               S_INITIAL, CTX_DOWNSTREAM, REACTOR_OBS_DIM,
                               PRODUCT_MASS_SCALE, TITER_SCALE,
                               PROD_REWARD_PER_ETH, VIOLATION_SPIKE)
from metarl.env.kinetics import integrate_rk4
from metarl.env.layout import (STATE_DIM, ACTION_DIM, PRIVILEGED_STATE_DIM,
                               PRIV_TIME, PRIV_DUALS, N_PRIV_DUALS,
                               PRIV_LOT_MASS, PRIV_LOT_TITER,
                               DEFAULT_MASKED_ACTION, TIME_ACTION_DIMS,
                               stage_mask_np, apply_stage_mask_np)
from metarl.env.faults import DISTURBANCE_KIND_INDEX
from metarl.env.plant import FermentationPlant
from metarl.env.plant_flows import DISCHARGE_CUTOFF
from metarl.env.adapter import PlantFermentationEnv
from metarl.agent.history import token_index
from metarl.training import config as cfg
from metarl.training.tasks import make_env, apply_fault_schedule
from metarl.training.heldout import violation_price
from tests.helpers import (CTX, T1, SAME_CODE, _ROOT,
                           PPO_ROOT, _clock, _pol_idle, _pol_deliberate,
                           _pol_open_loop, _pol_full_throttle, _run,
                           _ppo_modules)


class _DrainProbe(PlantFermentationEnv):
    """Records the titer of every drained reactor at every inner step."""

    def _step_internal(self, action, is_first=True):
        out = super()._step_internal(action, is_first)
        a = out[3]["actual_a_reshaped"]
        drained = (a[:, 3] > 0.0) & (self._pre_M > 50.0)
        self.drained_titers.extend(self._pre_titer[drained].tolist())
        return out

    def reset(self):
        self.drained_titers = []
        return super().reset()


def _code(path):
    """A module's code without comments, docstrings, imports and package names."""
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        node.body = [n for n in body
                     if not isinstance(n, (ast.Import, ast.ImportFrom))
                     and not (isinstance(n, ast.Expr)
                              and isinstance(n.value, ast.Constant)
                              and isinstance(n.value.value, str))]
    text = ast.dump(tree)
    for ours, theirs in (("metarl.apn.", "safety."), ("metarl/apn/", "safety/")):
        text = text.replace(ours, theirs)       # in printed messages
    return text


def check_parity_with_fermentation_ppo():
    """The plant and the shield still behave as Fermentation-PPO's.

    Files taken over as they are must have the same code (comments may
    differ). plant.py and safe.py are arranged differently here, so both
    plants run side by side under every evaluation fault.
    """
    ppo = _ppo_modules()
    if ppo is None:
        print(f"  parity with Fermentation-PPO SKIPPED (no checkout at {PPO_ROOT})")
        return
    for ours, theirs in SAME_CODE.items():
        assert _code(os.path.join(_ROOT, "metarl", ours)) == _code(
            os.path.join(PPO_ROOT, theirs)), (
            f"the code of metarl/{ours} differs from Fermentation-PPO's {theirs}")
    import metarl.env.config as env_config
    ref = ppo["config"]
    for name in dir(ref):
        if name.startswith("_") or name in ("np",):
            continue
        va, vb = getattr(ref, name), getattr(env_config, name)
        if callable(va):
            va, vb = va(), vb()
        if isinstance(va, dict):
            assert va.keys() == vb.keys() and all(
                np.array_equal(va[k], vb[k]) for k in va), name
        else:
            assert np.array_equal(np.asarray(va), np.asarray(vb)), name
    hw = ref.get_main_reactor_config()
    worst = 0
    for ref_cls, cls in ((ppo["safe"].FermentationEnv, PlantFermentationEnv),):
        for label in ppo["disturbances"].EVAL_DISTURBANCES:
            pattern = ("step", "recurrent")[len(label) % 2]
            ref_env = ref_cls(n_reactors=3, Mmax=hw['Mmax'],
                              max_flow_LF=hw['max_flow_LF'],
                              max_flow_C5=hw['max_flow_C5'])
            env = cls()
            sched = ppo["disturbances"].eval_schedule(label, pattern, index=1)
            ppo["disturbances"].apply_schedule(ref_env, sched)
            apply_fault_schedule(env, sched)
            env.set_task(nominal_task())
            assert np.array_equal(ref_env.reset().reshape(-1), env.reset())
            rng = np.random.default_rng(len(label))
            done = False
            while not done:
                a = rng.uniform(-1.0, 1.0, ACTION_DIM)
                s1, r1, d1, i1 = ref_env.step(a.copy())
                obs, r, done, info = env.step(a.copy())
                assert d1 == done and np.array_equal(s1.reshape(-1), obs), label
                assert np.sum(r1) == r, (label, np.sum(r1), r)
                assert i1["violation_counts"] == info["violation_counts"], label
                assert i1["violation_events"] == info["violation_events"], label
                local = sum(v for k, v in info["violation_counts"].items()
                            if k in (1, 2, 7, 8))
                worst = max(worst, abs(local - int(
                    info["reactor_violation_events"].sum())))
    assert worst <= 1, worst   # 8: one plant-wide event when nothing shipped
    print(f"  parity with Fermentation-PPO OK ({len(SAME_CODE)} modules have "
          f"the same code; the environment steps "
          f"bit-identically under all {len(ppo['disturbances'].EVAL_DISTURBANCES)}"
          f" evaluation faults; per-reactor events add up)")


def check_layout_and_masks():
    """Observation layout, token index and stage masks."""
    assert STATE_DIM == 84 and ACTION_DIM == 12
    assert REACTOR_OBS_DIM == PlantFermentationEnv().get_state_norm().shape[1]
    tok = token_index().numpy()
    assert tok.shape == (N_REACTORS, REACTOR_OBS_DIM)
    for i in range(N_REACTORS):
        assert list(tok[i]) == list(range(i * REACTOR_OBS_DIM,
                                          (i + 1) * REACTOR_OBS_DIM))
    env = PlantFermentationEnv(max_steps=400)
    env.set_task(nominal_task())
    obs = env.reset()
    seen = set()
    done = False
    while not done:
        m_np = stage_mask_np(obs)
        m_t = PlantFermentationEnv.get_action_mask(
            torch.as_tensor(obs, dtype=torch.float32)).numpy()
        m_row = FermentationPlant.get_action_mask(torch.as_tensor(
            env.get_state_norm(), dtype=torch.float32)).numpy().reshape(-1)
        assert np.allclose(m_np, m_t) and np.allclose(m_t, m_row), (m_np, m_t)
        assert np.array_equal(obs, env.get_state_norm().reshape(-1))
        seen.update(env.current_stage.tolist())
        obs, _, done, _ = env.step(apply_stage_mask_np(obs, _pol_deliberate(obs)))
    assert {0, 1, 2, 3} <= seen, seen
    assert np.allclose(DEFAULT_MASKED_ACTION[list(TIME_ACTION_DIMS)], np.tanh(T1))
    print(f"  layout and masks OK (obs {STATE_DIM} = {N_REACTORS} rows of "
          f"{REACTOR_OBS_DIM}, tokens {tok.shape}, stages seen {sorted(seen)})")


def check_task_sampling():
    """Per-reactor gains / leaks, context layout, the nominal plant untouched."""
    nom = nominal_task()
    assert nom["context"].shape == (TASK_CONTEXT_DIM,)
    rng = np.random.default_rng(0)
    gains = []
    for _ in range(400):
        t = sample_task(rng)
        assert t["flow"]["feed_gain"].shape == (N_REACTORS,)
        gains.append(t["flow"]["feed_gain"])
        assert np.all(np.isfinite(t["context"]))
    gains = np.asarray(gains)
    corr = np.corrcoef(gains.T)
    assert np.all(np.abs(corr[np.triu_indices(N_REACTORS, 1)]) < 0.2), corr
    for _ in range(200):
        t = sample_task(rng, ood=True)
        assert np.all(t["flow"]["leak_frac"] >= 0.0)
    z = standardize_context(nom["context"])
    assert z.shape == (TASK_CONTEXT_DIM,) and np.all(np.abs(z) < 5)
    # The nominal task is the plant as built: base feeds, unit gains, no leak.
    env = PlantFermentationEnv()
    env.set_task(sample_task(rng))
    env.reset()
    assert not np.array_equal(env.C_LF, np.tile(C_LF_BASE, (N_REACTORS, 1)))
    env.set_task(nominal_task())
    env.reset()
    assert np.array_equal(env.C_LF, np.tile(C_LF_BASE, (N_REACTORS, 1)))
    assert np.array_equal(env.C_C5, np.tile(C_C5_BASE, (N_REACTORS, 1)))
    assert np.array_equal(env.feed_gain, np.ones(N_REACTORS))
    assert np.array_equal(env._task_leak, np.zeros(N_REACTORS))
    assert np.array_equal(env.get_effective_context(), nom["context"])
    print("  task sampling OK (gains independent per reactor; OOD leaks "
          "non-negative; the nominal task is the plant as built)")


def check_kinetic_rows():
    """A different kinetic row per reactor reaches only that reactor."""
    env = PlantFermentationEnv()
    tiled = np.ascontiguousarray(env.params)
    c = np.full((N_REACTORS, 15), 5.0)
    m = np.full(N_REACTORS, 1e5)
    z3 = np.zeros(N_REACTORS)
    slow = tiled.copy()
    slow[1, 0:3] *= 0.2
    a = integrate_rk4(c, m, z3, z3, np.zeros((N_REACTORS, 15)), tiled, 120.0, 30)[0]
    b = integrate_rk4(c, m, z3, z3, np.zeros((N_REACTORS, 15)), slow, 120.0, 30)[0]
    assert np.array_equal(a[[0, 2]], b[[0, 2]]) and not np.allclose(a[1], b[1])
    print("  kinetic rows OK (per-reactor parameter rows act on their reactor only)")


def check_mass_conservation():
    """Mass is conserved exactly under leaks, storage draw and recharges."""
    worst = 0.0
    cases = [(), (("leak", 100, 0.05, 1),), (("leak", 50, 1.0, None),),
             (("leak", 200, 0.25, 2), ("downstream_rate", 100, 1.6)),
             (("downstream_rate", 10, 0.2),)]
    for env in (PlantFermentationEnv(),):
        for faults in cases:
            task = sample_task(np.random.default_rng(len(faults)))
            _, counts, info, _ = _run(env, _pol_full_throttle, task=task,
                                      faults=faults)
            assert info["mass_balance_ok"], (faults, info["mass_balance_error"])
            assert 6 not in counts
            assert np.all(env.M >= env.DRY_FLOOR - 1e-9)
            assert env.S_mass >= 0.0
            worst = max(worst, abs(info["mass_balance_error"]))
    print(f"  mass conservation OK (worst residual {worst:.2e} kg over leaks, "
          f"task leaks, tank draw and recharges)")


def check_storage():
    """The tank drains at S_OUT_RATE, and downstream_rate scales the draw."""
    env = PlantFermentationEnv()
    env.set_task(nominal_task())
    env.clear_disturbances()
    obs = env.reset()
    s0 = env.S_mass
    for _ in range(4):
        obs, _, _, info = env.step(apply_stage_mask_np(obs, _pol_idle(obs)))
    assert np.isclose(s0 - env.S_mass, 20 * S_OUT_RATE * 3600.0), (s0, env.S_mass)
    env.clear_disturbances()
    env.schedule_disturbance("downstream_rate", 0, 0.5)
    obs = env.reset()
    for _ in range(4):
        obs, _, _, _ = env.step(apply_stage_mask_np(obs, _pol_idle(obs)))
    assert np.isclose(S_INITIAL - env.S_mass, 10 * S_OUT_RATE * 3600.0)
    assert env.fault_kind() == DISTURBANCE_KIND_INDEX["downstream_rate"]
    assert np.isclose(env.get_effective_context()[CTX_DOWNSTREAM], 0.5)
    # Overflow at the wall: a full tank and an open valve in unload.
    env.clear_disturbances()
    obs = env.reset()
    env.S_mass = S_MAX - 1000.0
    env.current_stage[0] = 3
    env.M[0] = 150000.0
    env.C[0, 10] = 90.0
    _, _, _, info = env._step_internal(np.tile([T1, -1, -1, 1.0], N_REACTORS))
    assert 3 in info["violation_counts"], info["violation_counts"]
    print("  storage OK (draw at S_OUT_RATE, halved by downstream_rate 0.5; "
          "overflow fires at the wall)")


def check_lots_per_reactor():
    """A fault that rejects one reactor's lots leaves the others' counted."""
    env = PlantFermentationEnv()
    _, counts, info, ex = _run(env, _pol_open_loop,
                               faults=(("disturb_kinetics_decay", 5, 0.15, 2),))
    failed = info["reactor_lots_failed"]
    passed = info["reactor_lots_passed"]
    assert failed[2] >= 1 and failed[0] == 0 and failed[1] == 0, (passed, failed)
    assert info["reactor_on_spec_ethanol"][0] > 0 and info["reactor_on_spec_ethanol"][1] > 0
    assert np.isclose(np.sum(info["reactor_on_spec_ethanol"]), info["on_spec_ethanol"])
    assert counts.get(8, 0) == int(np.sum(failed))
    kept = ex["prod"] - ex["clawback"]
    want = PROD_REWARD_PER_ETH * info["on_spec_ethanol"]
    assert np.isclose(kept, want, rtol=1e-9), (kept, want)
    print(f"  lots per reactor OK (reactor 2 slowed: lots passed {passed.tolist()}"
          f", failed {failed.tolist()}; production reward kept = released "
          f"product exactly)")


def check_discharge_cutoff_and_batch_boundary():
    """A sub-cutoff command shuts the valve; a recharged vessel is never drained."""
    env = PlantFermentationEnv()
    env.set_task(nominal_task())
    env.clear_disturbances()
    env.reset()
    env.current_stage[0] = 3
    env.M[0] = 100000.0
    act = np.tile([T1, -1, -1, -1.0], N_REACTORS)
    act[3] = 2.0 * (0.5 * DISCHARGE_CUTOFF) - 1.0
    _, _, _, info = env._step_internal(act)
    assert info["actual_a_reshaped"][0, 3] == 0.0, "a sub-cutoff command drained"
    for clock in (0.9, 1.1, 2.0):
        env = _DrainProbe()
        pol = lambda o: np.tile([_clock(clock), 1.0, 1.0, 1.0], N_REACTORS)  # noqa: E731
        _run(env, pol)
        assert env.drained_titers and min(env.drained_titers) > 0.0, (
            f"clock {clock}x drained a recharged vessel")
    print("  discharge cutoff and batch boundary OK")


def check_episode_length_bound():
    """The longest episode fits the encoder's training window."""
    worst = 0
    for clock in (2.0, 1.7, 1.0):
        env = PlantFermentationEnv()
        pol = lambda o: np.tile([_clock(clock), 1.0, 1.0, 1.0], N_REACTORS)  # noqa: E731
        _, _, _, ex = _run(env, pol)
        worst = max(worst, ex["steps"])
    assert worst == env.max_steps // env.control_action_interval, worst
    assert worst < CTX, (worst, CTX)
    print(f"  episode length OK (longest {worst} control steps < window {CTX})")


def check_privileged_state_and_heat_load():
    """Privileged state, exact and reproducible observation, the heat load."""
    env = PlantFermentationEnv()
    env.set_task(sample_task(np.random.default_rng(1)))
    obs = env.reset()
    for _ in range(40):
        obs, _, _, _ = env.step(apply_stage_mask_np(obs, _pol_open_loop(obs)))
    assert np.array_equal(obs, env.get_state_norm().reshape(-1))
    p = env.privileged_state()
    assert p.shape == (PRIVILEGED_STATE_DIM,) and np.all(np.isfinite(p))
    assert np.allclose(p[:STATE_DIM], obs)
    assert np.allclose(p[PRIV_LOT_MASS:PRIV_LOT_MASS + N_REACTORS],
                       env.lot_mass / PRODUCT_MASS_SCALE)
    assert np.allclose(p[PRIV_LOT_TITER:PRIV_LOT_TITER + N_REACTORS],
                       env.lot_mean_titer / TITER_SCALE)
    assert np.any(env.lot_mass > 0.0), "no lot in progress: test is void"
    assert np.isclose(p[PRIV_TIME], env.time_step_count / env.max_steps)
    assert p.shape[0] - PRIV_DUALS == N_PRIV_DUALS
    env.heat_load_lambda = env.lagrange_max / 2.0
    env.product_purity_lambda[1] = env.lagrange_max
    p = env.privileged_state()
    assert p[PRIV_DUALS + 2] == 0.5, "heat-load dual (third plant-wide)"
    assert p[PRIV_DUALS + 3 + 3 * N_REACTORS + 1] == 1.0, "reactor 1's purity dual"

    def trace(faults=()):
        _, _, _, ex = _run(PlantFermentationEnv(), _pol_open_loop, faults=faults,
                           record=lambda e, i: (e.observe(), e.heat_load()))
        return (np.stack([o for o, _ in ex["rec"]]),
                np.stack([h for _, h in ex["rec"]]))

    o1, base = trace()
    o2, _ = trace()
    assert np.array_equal(o1, o2), "the plant is not deterministic"
    # A kinetics fault drops ITS reactor's heat load only.
    _, hit = trace((("disturb_kinetics_decay", 100, 0.5, 0),))
    k = 100 // 5 + 1
    assert np.array_equal(base[:k - 1], hit[:k - 1])
    assert hit[k, 0] < 0.9 * base[k, 0], (hit[k], base[k])
    assert np.allclose(hit[k, 1:], base[k, 1:])
    print("  privileged state and heat load OK (exact, reproducible "
          "observation; lot channels in the privileged state; a kinetics "
          f"fault drops only its reactor's heat load, to {hit[k, 0] / base[k, 0]:.0%})")


def check_constraint_ids_and_lagrangian():
    """The constraint names are the environment's ids; the Lagrangian switch."""
    assert set(cfg.CONSTRAINT_NAMES) == set(range(1, 10))
    assert cfg.CONSTRAINT_NAMES[3] == "storage_overflow" and cfg.CONSTRAINT_NAMES[9] == "heat_load"
    env = make_env(lagrangian=False)
    assert isinstance(env, PlantFermentationEnv) and env.fixed_violation_penalties
    assert not env.lagrange_updates_enabled and not env.use_lagrangian
    _, counts, _, _ = _run(env, _pol_full_throttle)
    assert counts and env.reactor_overflow_lambda.max() == 0.0
    env = make_env(lagrangian=True)
    assert env.use_lagrangian and env.reset_lambdas_per_episode
    _, _, _, _ = _run(env, _pol_full_throttle)
    assert env.reactor_overflow_lambda.max() > 0.0
    # The adapter zeroes the duals at every reset (the environment itself
    # carries them over).
    env.reset()
    assert env.reactor_overflow_lambda.max() == 0.0
    # The reward rates the selection prices a violation with are the
    # environment's.
    from metarl.env import plant_flows, safe
    assert safe.BASE_SPIKE == VIOLATION_SPIKE
    assert np.isclose(PROD_REWARD_PER_ETH,
                      plant_flows.PROD_REWARD_COEF / plant_flows.PROD_REWARD_SCALE)
    print("  constraint ids and Lagrangian switch OK (ids 1-9 are the "
          "environment's; lagrangian=False is the fixed-penalty case study; "
          "selection prices a violation "
          f"at {violation_price():.1e} ethanol, the environment's rate)")


CHECKS = (check_parity_with_fermentation_ppo,
          check_layout_and_masks,
          check_task_sampling,
          check_kinetic_rows,
          check_mass_conservation,
          check_storage,
          check_lots_per_reactor,
          check_discharge_cutoff_and_batch_boundary,
          check_episode_length_bound,
          check_privileged_state_and_heat_load,
          check_constraint_ids_and_lagrangian,)
