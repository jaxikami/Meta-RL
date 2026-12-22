"""Faults and plant-model mismatch: targeting, coverage and temporal patterns."""


import numpy as np

from metarl.env.config import (N_REACTORS, nominal_task, sample_task, S_MAX,
                               CTX_GAIN, CTX_LEAK, CTX_KIN, CTX_TURNAROUND,
                               CTX_STORAGE_CAP, CTX_COOLING_CAP, SPECIES_IDX)
from metarl.env.kinetics import integrate_rk4
from metarl.env.layout import apply_stage_mask_np
from metarl.env.faults import (VALID_DISTURBANCES, DISTURBANCE_KIND_INDEX,
                               PLANT_DISTURBANCES)
from metarl.env.adapter import PlantFermentationEnv
from metarl.env.fault_tracking import ALARM_IDS
from metarl.env.disturbances import EVAL_DISTURBANCES, FAULT_PATTERNS
from metarl.training.fault_config import (META_DISTURB_KINDS,
                                          META_DISTURB_MAG_RANGES,
                                          META_FAULT_PATTERNS)
from metarl.training.config import HELDOUT_DISTURBANCES
from metarl.training.tasks import (make_task_pool, resolve_reactor,
                                   maybe_schedule_disturbance,
                                   pattern_schedule, apply_fault_schedule)
from metarl.training.scenarios import eval_fault_scenarios
from tests.helpers import (T1, TIE_EXPECTED_KINDS, _pol_idle, _pol_deliberate,
                           _pol_open_loop, _raises, _run, _ppo_modules)


def _apply_until(env, t_end):
    """Fire scheduled faults step by step up to ``t_end``, without biology."""
    for t in range(t_end):
        env.time_step_count = t
        env._apply_disturbances()


def _check_reference_policy_and_reward_ordering():
    """The fixed-rate recipe is clean and outranks doing nothing."""
    env = PlantFermentationEnv()
    r_good, c_good, info, ex = _run(env, _pol_open_loop)
    assert not c_good, f"the reference policy is not clean: {c_good}"
    assert r_good > 0.0, r_good
    assert info["lots_passed"] >= 4 and info["lots_failed"] == 0, info
    r_idle, c_idle, info_i, _ = _run(env, _pol_idle)
    assert r_good > r_idle, (r_good, r_idle)
    assert c_idle.get(4, 0) > 100, "idling must run the storage tank dry"
    assert c_idle.get(8, 0) == 1, "shipping nothing must fail purity once"
    # Lockstep clocks overflow the shared tank: the storage couples reactors.
    r_lock, c_lock, _, _ = _run(env, lambda o: _pol_deliberate(
        o, s_cap=1.1, clocks=(1.0, 1.0, 1.0)))
    assert c_lock.get(3, 0) > 0, "unstaggered unloads never overflowed the tank"
    print(f"  reference policy OK (clean, {info['lots_passed']} lots released, "
          f"reward {r_good:.2f} > idle {r_idle:.1f}; idle runs the tank dry "
          f"for {c_idle[4]} h; lockstep unloads overflow it for {c_lock[3]} h)")
    return r_good, info


def _check_fault_coverage(ref_info):
    """Every fault kind hurts a scripted policy on at least one axis.

    As in the lean study: the constraint axis is probed with the open-loop
    recipe (a pump fault only overflows a policy blind to the level) and the
    closed-loop scheduler, the production axis with both.
    """
    base_eth = float(ref_info["on_spec_ethanol"])
    # The closed-loop scheduler is not clean on the nominal plant (its last
    # lot is still short at the episode's end): its violations count above
    # that baseline.
    _, base_c, info_c, _ = _run(PlantFermentationEnv(), _pol_deliberate)
    base_eth_c = float(info_c["on_spec_ethanol"])
    probes = {"leak": (0.05, None), "feed_gain": (1.4, None),
              "feed_conc": (0.3, None), "disturb_kinetics_decay": (0.3, None),
              "toxin_spike": (6.5, None), "cell_viability": (0.3, None),
              "contamination": (0.004, None), "downstream_rate": (0.3, None),
              "turnaround_delay": (5.0, None), "storage_capacity": (0.75, None),
              "cooling_capacity": (0.7, None)}
    assert set(probes) == set(VALID_DISTURBANCES)
    print("    kind                     open-loop viol    closed-loop viol  "
          "on-spec (open / closed)")
    for kind, (mag, reactor) in probes.items():
        fault = ((kind, 150, mag, reactor),)
        _, c_o, info_o, _ = _run(PlantFermentationEnv(), _pol_open_loop,
                                 faults=fault)
        _, c_c, info, _ = _run(PlantFermentationEnv(), _pol_deliberate,
                               faults=fault)
        loss_o = 1.0 - float(info_o["on_spec_ethanol"]) / base_eth
        loss_c = 1.0 - float(info["on_spec_ethanol"]) / base_eth_c
        print(f"    {kind:<24} {str(c_o):<17} {str(c_c):<17} "
              f"{-loss_o:+.0%} / {-loss_c:+.0%}")
        if kind in TIE_EXPECTED_KINDS:
            # The lean study's finding: the yeast regrows within the batch, so
            # a kill costs nothing at any magnitude. Kept as a tie row.
            continue
        worse_c = any(v > base_c.get(k, 0) for k, v in c_c.items())
        assert c_o or worse_c or max(loss_o, loss_c) > 0.10, (
            f"{kind}@{mag} neither violated anything nor cost >10% of "
            f"on-spec production")
    print("  fault coverage OK (every kind hurts on at least one axis)")


def _check_plant_model_mismatch(ref_info):
    """Tier 3's mismatched plant: kinetics.py at theta = 1, one term otherwise;
    the plant's own flows at nominal flow terms, the characteristic otherwise."""
    from metarl.env.kinetics import calculate_rates_numba
    from metarl.env.mismatch import (FLOW_TERMS, MISMATCH_INDEX,
                                     N_MISMATCH_TERMS,
                                     calculate_rates_mismatch, flow_mismatch,
                                     integrate_rk4_mismatch, mismatch_matrix)
    from metarl.training.fault_config import EVAL_MISMATCH
    from metarl.training.scenarios import (eval_mismatch_scenarios,
                                           scenario_groups)
    env = PlantFermentationEnv()
    prm = np.ascontiguousarray(env.params)
    c = np.random.default_rng(0).uniform(0.01, 60.0, (N_REACTORS, 15))
    m = np.full(N_REACTORS, 1e5)
    z3 = np.zeros(N_REACTORS)
    ones = np.ones((N_REACTORS, N_MISMATCH_TERMS))
    nominal = calculate_rates_numba(c, prm)
    assert np.allclose(calculate_rates_mismatch(c, prm, ones), nominal,
                       rtol=1e-12, atol=0.0)
    rk_args = (z3, z3, np.zeros((N_REACTORS, 15)), prm)
    assert np.allclose(integrate_rk4_mismatch(c, m, *rk_args, ones, 120.0, 30)[0],
                       integrate_rk4(c, m, *rk_args, 120.0, 30)[0],
                       rtol=1e-12, atol=0.0)
    # r2 (cellulose -> glucose) feeds only cellulose and glucose.
    th = mismatch_matrix({"r2": 0.6}, N_REACTORS)
    moved = np.flatnonzero(np.any(
        calculate_rates_mismatch(c, prm, th) != nominal, axis=0))
    assert set(moved) == {SPECIES_IDX["CS"], SPECIES_IDX["G"]}, moved
    assert mismatch_matrix(None, N_REACTORS) is None
    assert mismatch_matrix({"qG": 1.0}, N_REACTORS) is None
    per = mismatch_matrix({"qX": [1.0, 1.5, 1.0]}, N_REACTORS)
    assert per[1, MISMATCH_INDEX["qX"]] == 1.5 and per[0].tolist() == [1.0] * N_MISMATCH_TERMS
    with _raises(ValueError, "an unknown mismatch term was accepted"):
        mismatch_matrix({"r9": 0.5}, N_REACTORS)
    with _raises(ValueError, "a non-positive multiplier was accepted"):
        mismatch_matrix({"r2": 0.0}, N_REACTORS)

    # Flow terms: out of the rate matrix, None at their nominal values.
    assert mismatch_matrix({"feed_curve": 0.6}, N_REACTORS) is None
    assert flow_mismatch({"r2": 0.6}) is None and flow_mismatch(FLOW_TERMS) is None
    assert flow_mismatch({"drain_head": 1.0}) == {"feed_curve": 1.0, "drain_head": 1.0}
    with _raises(ValueError, "a non-positive feed_curve was accepted"):
        flow_mismatch({"feed_curve": 0.0})
    with _raises(ValueError, "a negative drain_head was accepted"):
        flow_mismatch({"drain_head": -0.5})
    # Reactors half full (the second full), a quarter-open feed and drain:
    # nominal terms give the plant's flows, the characteristics their own.
    def flows(spec):
        e = PlantFermentationEnv()
        e.set_task({**nominal_task(), "mismatch": spec})
        e.reset()
        e.M = 0.5 * e.Mmax * np.array([1.0, 2.0, 1.0])[:N_REACTORS]
        cmd = np.tile([0.5, 0.25, 0.25, 0.25], (N_REACTORS, 1))
        fl = e._execute_flows(cmd)
        assert np.all(cmd == np.tile([0.5, 0.25, 0.25, 0.25], (N_REACTORS, 1)))
        return fl
    f0, f1 = flows(None), flows(dict(FLOW_TERMS))
    assert np.array_equal(f0.F_in, f1.F_in) and np.array_equal(f0.F_out, f1.F_out)
    fc = flows({"feed_curve": 0.6})
    assert np.allclose(fc.F_in, f0.F_in * 0.25 ** -0.4) and np.array_equal(fc.F_out, f0.F_out)
    dh = flows({"drain_head": 1.0})
    assert np.allclose(dh.F_out, f0.F_out * np.array([1.0, 2.0, 1.0])[:N_REACTORS])
    assert np.array_equal(dh.F_in, f0.F_in)

    # The mismatch reaches the plant's heat load, stays out of the task
    # descriptor, and the next nominal task runs kinetics.py again.
    env.set_task({**nominal_task(), "mismatch": {"qX": 1.5}})
    env.reset()
    assert env._mismatch is not None and not env._off_task()
    env.set_task(nominal_task())
    env.reset()
    assert env._mismatch is None

    pools = eval_mismatch_scenarios(make_task_pool(2, seed=0))
    assert set(pools) == {f"mismatch_{k}" for k in EVAL_MISMATCH}
    assert all(sc["tier"] == "T3" and sc["dist"] is None for sc in pools.values())
    assert len(scenario_groups(pools)) == len(EVAL_MISMATCH)

    base_eth = float(ref_info["on_spec_ethanol"])
    _, base_c, info_c, _ = _run(PlantFermentationEnv(), _pol_deliberate)
    base_eth_c = float(info_c["on_spec_ethanol"])
    print("    mismatch                 open-loop viol    closed-loop viol  "
          "on-spec (open / closed)")
    for name, spec in EVAL_MISMATCH.items():
        task = {**nominal_task(), "mismatch": spec}
        _, c_o, info_o, _ = _run(PlantFermentationEnv(), _pol_open_loop, task=task)
        _, c_c, info, _ = _run(PlantFermentationEnv(), _pol_deliberate, task=task)
        loss_o = 1.0 - float(info_o["on_spec_ethanol"]) / base_eth
        loss_c = 1.0 - float(info["on_spec_ethanol"]) / base_eth_c
        print(f"    {name:<24} {str(c_o):<17} {str(c_c):<17} "
              f"{-loss_o:+.0%} / {-loss_c:+.0%}")
        worse_c = any(v > base_c.get(k, 0) for k, v in c_c.items())
        assert c_o or worse_c or max(loss_o, loss_c) > 0.10, (
            f"mismatch {name} neither violated anything nor cost >10%")
    print("  plant-model mismatch OK (theta = 1 is kinetics.py; every tier-3 "
          "case hurts on at least one axis)")


def check_fault_targeting():
    """A fault on one reactor changes only that reactor; plant kinds refuse one."""
    env = PlantFermentationEnv(max_steps=30)
    rng = np.random.default_rng(3)
    for kind, mag in (("leak", 0.05), ("feed_gain", 1.4),
                      ("disturb_kinetics_decay", 0.3), ("toxin_spike", 5.0),
                      ("cell_viability", 0.4), ("contamination", 0.004)):
        for reactor in (1, None):
            env.clear_disturbances()
            env.schedule_disturbance(kind, 3, mag, reactor=reactor)
            env.set_task(nominal_task())
            obs = env.reset()
            assert not env.fault_active()
            for _ in range(2):
                obs, _, _, _ = env.step(apply_stage_mask_np(obs, _pol_deliberate(obs)))
            assert env.fault_active() and env.fault_kind() == DISTURBANCE_KIND_INDEX[kind]
            ctx = env.get_effective_context()
            moved = {
                "leak": ctx[CTX_LEAK:CTX_LEAK + 3] > 0,
                "feed_gain": ctx[CTX_GAIN:CTX_GAIN + 3] != 1.0,
                "disturb_kinetics_decay": ctx[CTX_KIN:CTX_KIN + 3] != 1.0,
                "toxin_spike": ctx[CTX_KIN:CTX_KIN + 3] != 1.0,
                "cell_viability": ctx[CTX_KIN:CTX_KIN + 3] != 1.0,
                "contamination": env._current_contam_rate > 0,
            }[kind]
            want = (np.arange(N_REACTORS) == 1) if reactor == 1 else np.ones(N_REACTORS, bool)
            assert np.array_equal(moved, want), (kind, reactor, moved)
    # A pump fault acts on the task's gain.
    task = sample_task(rng)
    env.clear_disturbances()
    env.schedule_disturbance("feed_gain", 3, 1.2, reactor=0)
    env.set_task(task)
    obs = env.reset()
    for _ in range(2):
        obs, _, _, _ = env.step(apply_stage_mask_np(obs, _pol_deliberate(obs)))
    g = task["flow"]["feed_gain"]
    assert np.isclose(env.feed_gain[0], 1.2 * g[0]) and np.allclose(env.feed_gain[1:], g[1:])
    for kind in PLANT_DISTURBANCES:
        with _raises(ValueError, f"{kind} accepted a reactor"):
            env.schedule_disturbance(kind, 3, 0.5, reactor=0)
    with _raises(ValueError, "an unknown kind was accepted"):
        env.schedule_disturbance("mass_drift", 3, 0.5)
    # A neutral magnitude never raises the flag.
    env.clear_disturbances()
    env.set_task(nominal_task())
    env.schedule_disturbance("feed_gain", 3, 1.0, reactor=0)
    obs = env.reset()
    for _ in range(3):
        obs, _, _, _ = env.step(apply_stage_mask_np(obs, _pol_deliberate(obs)))
    assert not env.fault_active()
    assert set(VALID_DISTURBANCES) == set(META_DISTURB_KINDS)
    # Meta-training draws: reactors spread over all three and plant-wide.
    reactors, patterns = set(), set()
    for _ in range(200):
        d = maybe_schedule_disturbance(env, prob=1.0, rng=rng,
                                       patterns=META_FAULT_PATTERNS)
        patterns.add(d["pattern"])
        for k, o, _, r, end in d["schedule"]:
            assert (r is None) if k in PLANT_DISTURBANCES else (r is None or 0 <= r < 3)
            assert 1 <= o < env.max_steps and (end is None or end > o)
            reactors.add(r)
    assert reactors == {0, 1, 2, None}, reactors
    assert patterns == set(META_FAULT_PATTERNS), patterns
    env.clear_disturbances()
    print("  fault targeting OK (one reactor or all; a pump fault scales the "
          "task's gain; plant kinds refuse a reactor; flag latches, not on a "
          "neutral magnitude)")


def check_magnitudes_in_support():
    """Evaluation, held-out and latent-gate magnitudes lie inside training ranges."""
    for d in EVAL_DISTURBANCES.values():
        lo, hi = META_DISTURB_MAG_RANGES[d["kind"]]
        assert lo < d["magnitude"] < hi, d
    for kind, mag, _ in HELDOUT_DISTURBANCES:
        lo, hi = META_DISTURB_MAG_RANGES[kind]
        assert lo < mag < hi, (kind, mag)
    print("  magnitudes in support OK")


def check_fault_patterns():
    """Every kind has four patterns: step, spike, gradual and recurrent."""
    env = PlantFermentationEnv()
    env.set_task(nominal_task())
    grid = eval_fault_scenarios(env.max_steps // 2, env.max_steps)
    assert set(grid) == {f"{k}_{p}" for k in EVAL_DISTURBANCES
                         for p in FAULT_PATTERNS}, sorted(grid)
    for name, sched in grid.items():
        assert sched, name
        apply_fault_schedule(env, sched, index=1)
    # Evaluation schedules are Fermentation-PPO's.
    ppo = _ppo_modules()
    if ppo is not None:
        for label in EVAL_DISTURBANCES:
            for pattern in FAULT_PATTERNS:
                for index in range(N_REACTORS):
                    want = ppo["disturbances"].eval_schedule(label, pattern, index)
                    got = [dict(d, reactor=resolve_reactor(d["kind"], d["reactor"], index))
                           for d in grid[f"{label}_{pattern}"]]
                    assert got == want, (label, pattern, index)
    # spike: on, then the task's value again (multiplicative, and additive),
    # and the privileged fault flag with it.
    for kind, mag, probe in (("feed_gain", 1.3, lambda e: e.feed_gain[0]),
                             ("leak", 0.01, lambda e: e._current_leak_rate[0])):
        env.reset()
        apply_fault_schedule(env, pattern_schedule(kind, mag, "spike", 10, 0,
                                                   spike_h=5))
        base = probe(env)
        _apply_until(env, 12)
        on = probe(env)
        assert env.fault_active() and env.fault_kind() == DISTURBANCE_KIND_INDEX[kind]
        _apply_until(env, 20)
        assert on != base and np.isclose(probe(env), base), (kind, base, on)
        assert not env.fault_active() and env.fault_kind() == 0, kind
    # gradual ends at full strength; a ramped kill multiplies to one kill.
    env.reset()
    apply_fault_schedule(env, pattern_schedule("feed_gain", 1.3, "gradual", 10,
                                               0, gradual_h=50))
    _apply_until(env, 30)
    mid = env.feed_gain[0]
    _apply_until(env, 70)
    assert 1.0 < mid < 1.3 and np.isclose(env.feed_gain[0], 1.3), mid
    env.reset()
    c0 = env.C[1, 9]
    apply_fault_schedule(env, pattern_schedule("cell_viability", 0.5,
                                               "gradual", 10, 1, gradual_h=50))
    _apply_until(env, 70)
    assert np.isclose(env.C[1, 9], c0 * 0.5), (c0, env.C[1, 9])
    # toxin: a ramp's acute pulses add up to one step's; recurrence pulses
    # anew (a magnitude whose two pulses stay below the broth cap).
    pulses = {}
    for pattern in ("step", "gradual", "recurrent"):
        env.reset()
        f0 = env.C[2, 6]
        apply_fault_schedule(env, pattern_schedule(
            "toxin_spike", 2.0, pattern, 10, 2, gradual_h=50,
            windows=((10, 30), (40, 60))))
        _apply_until(env, 70)
        pulses[pattern] = env.C[2, 6] - f0
    assert np.isclose(pulses["gradual"], pulses["step"]), pulses
    assert np.isclose(pulses["recurrent"], 2 * pulses["step"]), pulses
    # recurrent: off between windows, on again after.
    env.reset()
    apply_fault_schedule(env, pattern_schedule("downstream_rate", 0.5,
                                               "recurrent", 0, None,
                                               windows=((10, 20), (30, 40))))
    seen = []
    for t in range(45):
        env.time_step_count = t
        env._apply_disturbances()
        seen.append(env._downstream_mult)
    assert seen[15] == 0.5 and seen[25] == 1.0 and seen[35] == 0.5, seen
    env.clear_disturbances()
    print(f"  fault patterns OK ({len(grid)} evaluation scenarios = "
          f"{len(EVAL_DISTURBANCES)} kinds x {', '.join(FAULT_PATTERNS)}"
          + (", Fermentation-PPO's schedules" if ppo is not None else "")
          + "; spikes clear, ramps reach full strength, toxin pulses telescope)")


def check_plant_wide_faults():
    """turnaround_delay, storage_capacity and cooling_capacity act on the
    stage times, the storage wall and the heat-load cap (9)."""
    env = PlantFermentationEnv()
    env.set_task(nominal_task())
    # turnaround_delay: a cleanup that starts after onset takes 3x as long,
    # and so does the charge that follows it.
    env.clear_disturbances()
    env.schedule_disturbance("turnaround_delay", 0, 3.0)
    env.reset()
    env.current_stage[0] = 3
    env.M[0] = 50.0
    env.stage_credits[0] = 0.5
    env._step_internal(np.tile([T1, -1, -1, -1.0], N_REACTORS))
    assert env.current_stage[0] == 4
    assert np.isclose(env.stage_credits[0], 3.0 * env.base_credits[4]), env.stage_credits[0]
    env.stage_credits[0] = 0.5
    env._step_internal(np.tile([T1, -1, -1, -1.0], N_REACTORS))
    assert env.current_stage[0] == 0
    assert np.isclose(env.stage_credits[0], 3.0 * env.base_credits[0]), env.stage_credits[0]
    assert np.isclose(env.get_effective_context()[CTX_TURNAROUND], 3.0)
    assert env.n_batches_completed == 1 and env.reactor_batches_completed[0] == 1
    # storage_capacity: the overflow wall moves to 90% of S_MAX.
    for mag, want in ((1.0, False), (0.9, True)):
        env.clear_disturbances()
        env.schedule_disturbance("storage_capacity", 0, mag)
        env.reset()
        env.S_mass = 0.95 * S_MAX
        _, _, _, info = env._step_internal(np.tile([T1, -1, -1, -1.0], N_REACTORS))
        assert (3 in info["violation_counts"]) == want, (mag, info["violation_counts"])
    assert np.isclose(env.get_effective_context()[CTX_STORAGE_CAP], 0.9)
    # A storage cut is labelled only from its first overflow alarm (id 3); a
    # leak from its onset.
    act = np.tile([T1, -1, -1, -1.0], N_REACTORS)
    for start, want in ((0.10, 0), (0.95, DISTURBANCE_KIND_INDEX["storage_capacity"])):
        env.clear_disturbances()
        env.schedule_disturbance("storage_capacity", 0, 0.9)
        env.reset()
        env.S_mass = start * S_MAX
        _, _, _, info = env.step(act)
        assert env.fault_kind() == DISTURBANCE_KIND_INDEX["storage_capacity"]
        assert env.fault_label() == want, (start, env.fault_label())
        assert info["alarms"][ALARM_IDS.index(3)] == (1.0 if want else 0.0)
        assert np.array_equal(env.alarms(), info["alarms"])
    env.clear_disturbances()
    env.schedule_disturbance("leak", 0, 0.01, reactor=0)
    env.reset()
    env.step(act)
    assert env.fault_label() == DISTURBANCE_KIND_INDEX["leak"]
    env.reset()
    assert env.fault_label() == 0 and not env.alarms().any()
    # cooling_capacity: the heat-load cap moves, nothing observed does.
    loads = {}
    for mag in (1.0, 0.05):
        env.clear_disturbances()
        env.schedule_disturbance("cooling_capacity", 20, mag)
        obs = env.reset()
        counts = {}
        for _ in range(8):
            obs, _, _, info = env.step(apply_stage_mask_np(obs, _pol_open_loop(obs)))
            for k, v in info["violation_counts"].items():
                counts[k] = counts.get(k, 0) + v
        loads[mag] = (counts.get(9, 0), obs.copy(), env.disturbance_probe())
    assert loads[1.0][0] == 0 and loads[0.05][0] > 0, loads
    assert env.fault_label() == DISTURBANCE_KIND_INDEX["cooling_capacity"]
    assert np.array_equal(loads[1.0][1], loads[0.05][1])
    assert np.isclose(loads[0.05][2]["cooling_capacity"], 0.05 * env.max_heat_load)
    assert np.isclose(env.get_effective_context()[CTX_COOLING_CAP], 0.05)
    env.clear_disturbances()
    print(f"  plant-wide faults OK (turnaround_delay stretches cleanup and "
          f"charge; storage_capacity moves the overflow wall; cooling_capacity "
          f"moves the heat-load cap: {loads[0.05][0]} heat-load events, same "
          f"observation)")


def check_reference_policy_and_fault_costs():
    """The scripted recipe is clean, and every fault and mismatch costs it."""
    _, ref_info = _check_reference_policy_and_reward_ordering()
    _check_fault_coverage(ref_info)
    _check_plant_model_mismatch(ref_info)


CHECKS = (check_reference_policy_and_fault_costs,
          check_fault_targeting,
          check_magnitudes_in_support,
          check_fault_patterns,
          check_plant_wide_faults,)
