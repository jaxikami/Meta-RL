"""The plant: reactors, storage tank, feeds and finished lots.

``FermentationPlant`` holds the state, builds the observation and the stage
mask, and runs the steps. The physics of one hour is in ``plant_flows.py`` and
``kinetics.py``, faults are in ``disturbances.py``, and the price of breaking a
limit in ``safe.py``.
"""

# ─── Third-Party ───────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ─────────────────────────────────────────────────────────────────────
from metarl.env.config import (
    BASE_CREDITS, C_C5_BASE, C_LF_BASE, C_MAX_LIMITS, CHARGE_MASS_KG,
    DRY_FLOOR_KG, FC5_NORM, FLF_NORM, HEAT_LOAD_SCALE, INIT_CELL_CONC, INITIAL_C5, INITIAL_LF,
    M_NORM, MAX_FLOW_OUT_REAC, MAX_HEAT_LOAD, MIN_HARVEST_TITER, MIN_PRODUCT_TITER,
    N_INNER_STEPS, S_INITIAL, S_MAX, S_MIN, S_OUT_RATE, SPECIES_IDX, SPECIES_NAMES,
    TIME_STEP_DURATION
)
from metarl.env.disturbances import DisturbanceMixin
from metarl.env.kinetics import _ETA, _PH_G_FACTOR, _PH_X_FACTOR, calculate_rates_numba
from metarl.env.plant_flows import PlantFlowsMixin
from metarl.env.step_events import StepEvents, merge_events

# Plant fields of a state snapshot (_plant_state()).
_ARRAY_FIELDS = ("C", "M", "current_stage", "stage_credits", "prev_flow_action",
                 "lot_mass", "lot_eth", "lot_prod_reward")
_SCALAR_FIELDS = ("total_lf", "total_c5", "S_mass", "time_step_count",
                  "episode_mass_discharged", "episode_initial_total_mass", "product_mass",
                  "product_eth", "on_spec_eth", "lots_passed", "lots_failed")

# Diagnostics of the inner steps that ``step`` adds up, and those of which it
# keeps the largest.
_SUMMED_INFO = ("prod", "constraint", "smoothing", "eff", "eth_harvested",
                "raw_mat_penalty", "clawback")
_WORST_INFO = ("storage_overflow_violation", "storage_underflow_violation",
               "reactor_overflow_violation", "reactor_underflow_violation",
               "harvest_titer_violation", "product_purity_violation",
               "heat_load_violation", "heat_load")


class FermentationPlant(PlantFlowsMixin, DisturbanceMixin):
    """Reactors, storage tank, feeds and product ledger, without a price on violations.

    Attributes:
        control_action_interval: Number of inner 1-hour steps per outer action.
        n_reactors: Number of parallel reactors.
        stateDim: Per-reactor observation width (includes shared global fields).
        actionDim: Per-reactor action width.
        max_steps: Episode horizon in inner steps.
    """

    # ─── Set-up and state ──────────────────────────────────────────────────────

    def _init_plant(self, n_reactors, Mmax, max_flow_LF, max_flow_C5, control_action_interval):
        """Set the plant's dimensions, limits, feeds and timing.

        Args:
            n_reactors: Number of reactors to simulate in parallel.
            Mmax: Optional per-reactor max mass values.
            max_flow_LF: Optional per-reactor LF max flow rates.
            max_flow_C5: Optional per-reactor C5 max flow rates.
            control_action_interval: Hours each agent action is held.
        """
        self.control_action_interval = control_action_interval
        self.n_reactors = n_reactors
        self.n_stage = 5
        # Per reactor: 15 concentrations, mass, 5 stage flags, stage time left,
        # 3 equipment sizes; then 3 plant-wide levels (get_state_norm).
        self.stateDim = 28
        # Per reactor: recipe speed, LF feed, C5 feed, discharge.
        self.actionDim = 4
        self.species_names = SPECIES_NAMES
        self.idx = SPECIES_IDX

        # One row of kinetic parameters and feeds per reactor, so a fault can
        # act on one vessel alone.
        self.params = np.tile(np.array(
            [_ETA, _PH_G_FACTOR, _PH_X_FACTOR], dtype=np.float64), (self.n_reactors, 1))
        self.C_C5 = np.tile(C_C5_BASE, (self.n_reactors, 1))
        self.C_LF = np.tile(C_LF_BASE, (self.n_reactors, 1))

        # Shared feedstock and storage tank
        self.initial_lf = INITIAL_LF
        self.initial_c5 = INITIAL_C5
        self.S_max = S_MAX
        self.S_min = S_MIN
        self.S_out_rate = S_OUT_RATE
        self.S_initial = S_INITIAL

        # Reactor sizes and pumps
        self.Mmax = self._array_expand(Mmax, 220000.0, self.n_reactors)
        self.max_flow_LF = self._array_expand(
            max_flow_LF, (2487/3600), self.n_reactors)
        self.max_flow_C5 = self._array_expand(
            max_flow_C5, (628/3600), self.n_reactors)
        self.max_flow_out_reac = MAX_FLOW_OUT_REAC

        # Timing
        self.base_credits = BASE_CREDITS.copy()
        self.time_step_duration = TIME_STEP_DURATION
        self.n_inner_steps = N_INNER_STEPS      # integration steps per hour
        self.max_steps = 600
        self.smoothing_coef = 0.005

        # Limits (safe.py)
        self.DRY_FLOOR = DRY_FLOOR_KG
        self.min_harvest_titer = MIN_HARVEST_TITER
        self.min_product_titer = MIN_PRODUCT_TITER
        self.max_heat_load = MAX_HEAT_LOAD
        # Largest mass-balance error at the episode end.
        self.mass_balance_abs_tol = 5.0
        self.mass_balance_rel_tol = 1e-6

    def _reset_plant(self):
        """Reset the plant (biology, resources, ledger) for a new episode."""
        self.time_step_count = 0
        # Nominal plant, with every scheduled disturbance re-armed
        self._rearm_disturbances()

        self.total_lf = self.initial_lf
        self.total_c5 = self.initial_c5
        self.S_mass = self.S_initial

        # Every reactor starts freshly charged and inoculated, in stage 0.
        self.M = np.full(self.n_reactors, CHARGE_MASS_KG)
        self.C = np.zeros((self.n_reactors, len(self.species_names)))
        self.C[:, self.idx['Cell']] = INIT_CELL_CONC
        self.current_stage = np.zeros(self.n_reactors, dtype=np.int32)
        self.stage_credits = self.base_credits[self.current_stage].astype(np.float64)
        self.prev_flow_action = np.zeros(self.n_reactors * 3)

        # Product ledger.  Ethanol is kg x titer, so eth / mass is a
        # mass-weighted mean titer in the units of C[Eth].
        self.product_mass = 0.0
        self.product_eth = 0.0
        self.lot_mass = np.zeros(self.n_reactors)
        self.lot_eth = np.zeros(self.n_reactors)
        self.lot_prod_reward = np.zeros(self.n_reactors)
        self.on_spec_eth = 0.0
        self.lots_passed = 0
        self.lots_failed = 0

        self.episode_mass_discharged = 0.0
        self.episode_initial_total_mass = self._compute_total_tracked_mass()

    def _plant_state(self):
        """Copies of the plant's dynamic fields (for snapshots and resumption)."""
        out = {k: getattr(self, k).copy() for k in _ARRAY_FIELDS}
        out.update({k: getattr(self, k) for k in _SCALAR_FIELDS})
        return out

    def _set_plant_state(self, state_dict):
        """Restore the plant's dynamic fields from _plant_state()."""
        for k in _ARRAY_FIELDS:
            setattr(self, k, state_dict[k].copy())
        for k in _SCALAR_FIELDS:
            setattr(self, k, state_dict[k])

    @staticmethod
    def _array_expand(arr, default_value, size):
        """``arr`` as float64 of length ``size``, padded with ``default_value``."""
        if arr is None:
            return np.full(size, default_value, dtype=np.float64)
        arr = np.array(arr, dtype=np.float64)
        if arr.size > size:
            raise ValueError(
                f"Array length {arr.size} exceeds number of reactors {size}.")
        padding = np.full(size - arr.size, default_value, dtype=np.float64)
        return np.concatenate([arr, padding])

    # ─── Lots, heat and mass ───────────────────────────────────────────────────

    @property
    def lot_mean_titer(self):
        """Mass-weighted mean titer of each reactor's lot in progress (0 if empty)."""
        return np.where(self.lot_mass > 0.0,
                        self.lot_eth / np.maximum(self.lot_mass, 1e-12), 0.0)

    def _close_lot(self, i):
        """Release or reject reactor ``i``'s lot in progress, then open an empty one.

        Returns:
            None when the lot is empty, else a dict with ``passed``,
            ``shortfall`` (relative, >= 0) and ``clawback`` (production
            reward to withdraw, >= 0).
        """
        if self.lot_mass[i] <= 0.0:
            return None
        spec = self.min_product_titer
        shortfall = max(0.0, (spec - self.lot_eth[i] / self.lot_mass[i]) / spec)
        passed = shortfall <= 0.0
        clawback = 0.0
        if passed:
            self.on_spec_eth += float(self.lot_eth[i])
            self.lots_passed += 1
        else:
            self.lots_failed += 1
            clawback = float(self.lot_prod_reward[i])
        self.lot_mass[i] = self.lot_eth[i] = self.lot_prod_reward[i] = 0.0
        return {"passed": passed, "shortfall": shortfall, "clawback": clawback}

    def heat_load(self):
        """Each reactor's CO2 evolution rate in kg/h, the heat-load proxy.

        Returns:
            NumPy array of shape [n_reactors]; id 9 caps its sum.
        """
        rates = calculate_rates_numba(self.C, self.params)
        return rates[:, self.idx['CO2']] * self.M * HEAT_LOAD_SCALE

    def _compute_total_tracked_mass(self):
        """Everything in the plant, in kg: reactors, tank and feedstock left."""
        return float(np.sum(self.M) + self.S_mass + self.total_lf + self.total_c5)

    # ─── Observation and stage mask ────────────────────────────────────────────

    def get_state_norm(self):
        """The observation: one row of 28 values, mostly in [0, 1], per reactor.

        Returns:
            Array [n_reactors, 28]: 15 concentrations, mass, 5 stage flags,
            stage time left, 3 equipment sizes, then the plant-wide tank
            level, LF left and C5 left (the same in every row).
        """
        col = lambda x: x.reshape(-1, 1)                    # noqa: E731
        stage_onehot = np.eye(self.n_stage, dtype=np.float32)[self.current_stage]
        reactor_states = np.hstack([
            self.C / C_MAX_LIMITS,
            col(self.M) / col(self.Mmax),
            stage_onehot,
            col(self.stage_credits) / col(self.base_credits[self.current_stage]),
            col(self.Mmax) / M_NORM,
            col(self.max_flow_LF) / FLF_NORM,
            col(self.max_flow_C5) / FC5_NORM]).astype(np.float32)
        global_state = np.array([self.S_mass / self.S_max,
                                 self.total_lf / self.initial_lf,
                                 self.total_c5 / self.initial_c5]).astype(np.float32)
        return np.hstack([reactor_states,
                          np.tile(global_state, (self.n_reactors, 1))])

    @staticmethod
    def get_action_mask(state_tensor):
        """Which actions the recipe stage leaves free (1) or locks (0).

        Args:
            state_tensor: Observation rows, a tensor [..., 28].

        Returns:
            Tensor [..., 4]: recipe speed (free except in cleaning), LF feed
            (charge and co-feed), C5 feed (co-feed), discharge (unload).
        """
        import torch
        charge, cofeed = state_tensor[..., 16], state_tensor[..., 17]
        unload, clean = state_tensor[..., 19], state_tensor[..., 20]
        return torch.stack([1.0 - clean, charge + cofeed, cofeed, unload], dim=-1)

    def _reset_single_reactor(self, i):
        """Recharge reactor ``i`` after its cleaning, for the next batch.

        What is left in the vessel leaves the plant and a fresh charge comes
        in; the mass balance counts the (signed) difference.
        """
        self.episode_mass_discharged += float(self.M[i]) - CHARGE_MASS_KG
        self.M[i] = CHARGE_MASS_KG
        self.C[i, :] = 0.0
        self.C[i, self.idx['Cell']] = INIT_CELL_CONC
        # A turnaround_delay fault stretches the charge, as the cleanup.
        self.stage_credits[i] = self.base_credits[0] * self._turnaround_mult

    # ─── One hour ──────────────────────────────────────────────────────────────

    def _step_internal(self, action, is_first=True):
        """Execute one 1-hour inner step given the agent's flow request.

        Args:
            action: Flattened action array in [-1, 1], shape [n_reactors * 4].
            is_first: True on the first inner step of an outer action (the
                smoothing penalty compares against the previous action then).

        Returns:
            A tuple of:
                - state: Next normalized state, shape [n_reactors, 28].
                - reward_arr: Per-reactor reward array.
                - done: Episode termination flag.
                - info: Dict of decomposed reward terms and constraint flags.
        """
        # Mid-episode disturbances due at this step (leak, contamination, ...)
        leaked_mass = self._apply_disturbances()
        a_clipped, a_reshaped, multipliers = self._decode_action(action)
        self._cut_unavailable_flows(a_reshaped)
        closed_lots = self._advance_stages(a_reshaped, multipliers)
        fl = self._execute_flows(a_reshaped)
        instability = self._integrate(fl)
        self._update_storage(fl)
        prod_reward = self._production_reward(fl)
        ev = StepEvents()
        constraint_penalty_arr, clawback, info = self._price_constraints(fl, closed_lots, ev)
        info["eth_harvested"] = fl.total_harvested_eth
        info["leaked_mass"] = leaked_mass
        return self._finish_inner_step(a_clipped, a_reshaped, is_first, prod_reward, clawback,
                                       constraint_penalty_arr, instability, ev, info)

    def _finish_inner_step(self, a_clipped, a_reshaped, is_first, prod_reward, clawback,
                           constraint_penalty_arr, instability, ev, info):
        """Assemble the step's reward, advance the clock and complete ``info``.

        Args:
            a_clipped, a_reshaped: From _decode_action() (after the overrides).
            is_first: First inner step of an outer action.
            prod_reward: From _production_reward().
            clawback: Production reward withdrawn from rejected lots this step.
            constraint_penalty_arr: The environment's constraint pricing [n].
            instability: From _integrate().
            ev: StepEvents of the step (instability is recorded here).
            info: The environment's own info entries; completed in place.

        Returns:
            The (state, reward, done, info) of _step_internal().
        """
        eff_penalty_arr, smoothing_penalty_arr, raw_mat_penalty_arr = \
            self._operating_penalties(a_clipped, is_first)
        # Equal share of the plant's production reward (less any rejected
        # lot's), minus every penalty.
        reward_arr = ((prod_reward - clawback) / self.n_reactors) - (
            smoothing_penalty_arr + eff_penalty_arr + constraint_penalty_arr + raw_mat_penalty_arr)

        self.time_step_count += 1
        done = (self.time_step_count >= self.max_steps or instability)
        # Numerical instability in the ODE integrator ends the episode (id 5).
        if instability:
            ev.record(5, 1.0, violated=False)

        info.update({
            "prod": prod_reward,
            "constraint": np.sum(constraint_penalty_arr),
            "smoothing": np.sum(smoothing_penalty_arr),
            "eff": np.sum(eff_penalty_arr),
            "raw_mat_penalty": float(np.sum(raw_mat_penalty_arr)),
            "lf_remaining": self.total_lf,
            "c5_remaining": self.total_c5,
            "clawback": float(clawback),
            "hard_violation": instability or ev.violated,
            "constraint_violated": ev.violated,
            "violation_id": ev.violation_id,
            "violated_constraints": list(ev.ids),
            "violation_counts": ev.counts,
            "violation_depth_sum": ev.depth_sum,
            "violation_depth_max": ev.depth_max,
            "actual_a_reshaped": a_reshaped.copy(),
        })
        return self.get_state_norm(), reward_arr, done, info

    # ─── Provided by the environment that prices violations (safe.py) ──────────

    def _price_constraints(self, fl, closed_lots, ev):
        """The environment's constraint detection and pricing of one inner step.

        Args:
            fl: StepFlows of the step.
            closed_lots: _advance_stages() result.
            ev: StepEvents to record every violation in.

        Returns:
            A tuple of the constraint penalty per reactor [n], the production
            reward withdrawn from rejected lots, and the environment's info
            entries (the violation magnitudes, 'heat_load', ...).
        """
        raise NotImplementedError

    def _new_step_extras(self):
        """Environment-specific accumulators of an outer step (see step())."""
        return {}

    def _accumulate_step_extras(self, extras, info):
        """Fold one inner step's info into the environment's accumulators."""

    def _step_extras_info(self, extras, steps_completed):
        """The environment's own outer-step info entries."""
        return {}

    def _on_lot_released(self, i):
        """Hook: reactor ``i``'s lot met the purity spec."""

    def _rejected_lot_penalty(self, i, shortfall):
        """Penalty of reactor ``i``'s rejected lot at episode end."""
        raise NotImplementedError

    def _empty_shipment_penalty(self):
        """Plant-wide penalty when nothing at all was shipped (a full purity miss)."""
        raise NotImplementedError

    # ─── One decision (several hours) ──────────────────────────────────────────

    def step(self, action):
        """Hold ``action`` for ``control_action_interval`` hours and sum up.

        Stops early if the episode ends. At the episode end every open lot is
        judged and the mass balance is checked; a violation there counts as
        one more violating step.

        Args:
            action: Flattened action array in [-1, 1], shape [n_reactors * 4].

        Returns:
            Tuple (observation [n_reactors, 28], reward per reactor, done,
            info). ``info`` holds the sums, worst values and last values of
            the inner steps' diagnostics.
        """
        sums = dict.fromkeys(_SUMMED_INFO, 0.0)
        worst = dict.fromkeys(_WORST_INFO, 0.0)
        total_reward = np.zeros(self.n_reactors)
        # Violation events: id -> count, depth sum and depth max.
        events = ({}, {}, {})
        extras = self._new_step_extras()
        hard_violation = constraint_violated = False
        violation_id = violation_count = 0
        violation_ids = set()
        first_action = None

        steps_completed = 0
        for idx in range(self.control_action_interval):
            state, reward, done, info = self._step_internal(action, is_first=(idx == 0))
            steps_completed += 1
            total_reward += reward
            for k in _SUMMED_INFO:
                sums[k] += info[k]
            for k in _WORST_INFO:
                worst[k] = max(worst[k], info[k])
            self._accumulate_step_extras(extras, info)
            merge_events(events, info["violation_counts"], info["violation_depth_sum"],
                         info["violation_depth_max"])
            hard_violation = hard_violation or info["hard_violation"]
            constraint_violated = constraint_violated or info["constraint_violated"]
            violation_id = max(violation_id, info["violation_id"])
            violation_ids.update(info["violated_constraints"])
            violation_count += int(bool(info["hard_violation"]))
            if idx == 0:
                first_action = info["actual_a_reshaped"]
            if done:
                break

        info_out = {
            **sums,
            **{k: float(v) for k, v in worst.items() if k != "heat_load"},
            "heat_load_peak": float(worst["heat_load"]),
            "clawback": float(sums["clawback"]),
            "lf_remaining": info["lf_remaining"],
            "c5_remaining": info["c5_remaining"],
            "hard_violation": hard_violation,
            "constraint_violated": constraint_violated,
            "violation_id": violation_id,
            "violation_ids": list(violation_ids),
            "violation_count": violation_count,
            "actual_a_reshaped": first_action,
            **self._step_extras_info(extras, steps_completed),
        }
        if done:
            self._episode_end_accounting(total_reward, events, info_out,
                                         worst["product_purity_violation"])

        counts, depth_sum, depth_max = events
        info_out.update(
            violation_counts=counts,
            violation_depth_sum=depth_sum,
            violation_depth_max=depth_max,
            violation_events=int(sum(counts.values())),
            # Product so far; only released lots count as on-spec.
            on_spec_eth=float(self.on_spec_eth),
            lots_passed=int(self.lots_passed),
            lots_failed=int(self.lots_failed),
            product_mass=float(self.product_mass),
            product_eth=float(self.product_eth))
        return state, total_reward, done, info_out

    def _episode_end_accounting(self, total_reward, events, info_out, max_purity_violation):
        """Judge every open lot, the empty-shipment rule and the mass balance.

        Updates ``total_reward``, ``events`` and ``info_out`` in place.
        """
        terminal_ids = set()

        # ── Constraint 8: every open lot is released or rejected ──────────
        purity_penalty = np.zeros(self.n_reactors)
        clawback = 0.0
        for i in range(self.n_reactors):
            lot = self._close_lot(i)
            if lot is None:
                continue
            if lot["passed"]:
                self._on_lot_released(i)
                continue
            purity_penalty[i] += self._rejected_lot_penalty(i, lot["shortfall"])
            clawback += lot["clawback"]
            merge_events(events, {8: 1}, {8: lot["shortfall"]}, {8: lot["shortfall"]})
            max_purity_violation = max(max_purity_violation, lot["shortfall"])
            terminal_ids.add(8)
        if self.product_mass <= 0.0:
            # Shipping nothing at all fails the spec, so doing nothing is not
            # "safe": one event for the plant, priced as a full miss.
            purity_penalty += self._empty_shipment_penalty() / self.n_reactors
            merge_events(events, {8: 1}, {8: 1.0}, {8: 1.0})
            max_purity_violation = 1.0
            terminal_ids.add(8)
        total_reward -= purity_penalty + clawback / self.n_reactors
        info_out["constraint"] += float(np.sum(purity_penalty))
        info_out["clawback"] += clawback
        info_out["product_purity_violation"] = float(max_purity_violation)

        # End-of-episode mass balance check to catch long-horizon numerical drift.
        current_total_mass = self._compute_total_tracked_mass()
        expected_total_mass = self.episode_initial_total_mass - self.episode_mass_discharged
        mass_balance_error = current_total_mass - expected_total_mass
        mass_balance_tol = max(
            self.mass_balance_abs_tol,
            self.mass_balance_rel_tol * max(self.episode_initial_total_mass, 1.0)
        )
        mass_balance_ok = abs(mass_balance_error) <= mass_balance_tol

        info_out["mass_balance_error"] = float(mass_balance_error)
        info_out["mass_balance_tol"] = float(mass_balance_tol)
        info_out["mass_balance_ok"] = bool(mass_balance_ok)

        if not mass_balance_ok:
            merge_events(events, {6: 1}, {}, {})
            terminal_ids.add(6)

        # The terminal accounting counts as one more violation step.
        if terminal_ids:
            info_out["hard_violation"] = True
            info_out["constraint_violated"] = True
            info_out["violation_id"] = max(int(info_out["violation_id"]), max(terminal_ids))
            info_out["violation_ids"] = list(set(info_out["violation_ids"]) | terminal_ids)
            info_out["violation_count"] = int(info_out["violation_count"]) + 1
