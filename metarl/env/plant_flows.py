"""One hour of the plant, before any safety pricing (``PlantFlowsMixin``).

``FermentationPlant._step_internal`` calls these in order: read the action,
advance the recipes, move the material, integrate the reactions, update the
tank, and work out production and operating costs.
"""

# ─── Third-Party ───────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ─────────────────────────────────────────────────────────────────────
from metarl.env.config import (CHARGE_MASS_KG, DISCHARGE_FLOOR_KG,
                               INIT_CELL_CONC, UNLOAD_COMPLETE_KG)
from metarl.env.kinetics import integrate_rk4
from metarl.env.step_events import StepFlows

# A discharge command below this share of the largest flow keeps the valve
# shut, so a finished batch can be held.
DISCHARGE_CUTOFF = 0.02
# Reward for harvested ethanol: 0.5 per 1e7.
PROD_REWARD_COEF = 0.5
PROD_REWARD_SCALE = 1e7
# Cost of every hour a reactor spends unloading (discourages dawdling).
UNLOAD_TRICKLE_PENALTY = 0.0005
RAW_MAT_PENALTY_COEF = 10.0


class PlantFlowsMixin:
    """The material side of one inner step of ``FermentationPlant``."""

    def _decode_action(self, action):
        """Map an action in [-1, 1] to commands in [0, 1] and time multipliers.

        Returns:
            A tuple of the clipped action [n * 4], the commands [n, 4] (a view
            the later stages edit in place) and the stage-credit multipliers [n].
        """
        a_clipped = np.clip(action, -1.0, 1.0)
        a = (a_clipped + 1.0) / 2.0
        a_reshaped = a.reshape(self.n_reactors, 4)
        multipliers = (a_reshaped[:, 0] * 1.5) + 0.5
        return a_clipped, a_reshaped, multipliers

    def _cut_unavailable_flows(self, a_reshaped):
        """Empty feed tanks feed nothing; a discharge below the cutoff shuts the valve."""
        if self.total_lf <= 0:
            a_reshaped[:, 1] = 0.0
        if self.total_c5 <= 0:
            a_reshaped[:, 2] = 0.0
        a_reshaped[a_reshaped[:, 3] < DISCHARGE_CUTOFF, 3] = 0.0

    def _advance_stages(self, a_reshaped, multipliers):
        """Spend stage credits and move every reactor whose stage ran out.

        A batch completes when its cleanup ends: its lot is judged then and
        the reactor is recharged.  Unload holds until the reactor is nearly
        empty.  Then the batch-boundary interlock: the discharge valve opens
        only in unload, so a reactor that leaves stage 3 (or cleans up and
        recharges mid-hold) does not drain on.

        Returns:
            Per reactor, the _close_lot() result of a batch that completed
            this step, else None.
        """
        dt_hours = self.time_step_duration / 3600.0
        closed_lots = [None] * self.n_reactors
        self.stage_credits -= multipliers * dt_hours
        for i in np.where(self.stage_credits <= 0)[0]:
            if self.current_stage[i] == 4:
                self.current_stage[i] = 0
                closed_lots[i] = self._close_lot(i)
                self._reset_single_reactor(i)
            elif self.current_stage[i] == 3 and self.M[i] >= UNLOAD_COMPLETE_KG:
                self.stage_credits[i] = 0.0
            else:
                self.current_stage[i] += 1
                self.stage_credits[i] = self.base_credits[self.current_stage[i]]
                if self.current_stage[i] == 4:
                    # A turnaround_delay fault stretches the cleanup.
                    self.stage_credits[i] *= self._turnaround_mult
        a_reshaped[self.current_stage != 3, 3] = 0.0
        return closed_lots

    def _execute_flows(self, a_reshaped):
        """Feeds, discharges and the harvest ledger of one inner step.

        A feed_gain fault scales what the pumps deliver for a given command.
        A reactor drains at most down to 50 kg (CO2 loss during the step could
        otherwise push it below the dry floor).  The harvest is drawn at the
        titer standing at the start of the step, into the reactor's lot and
        the storage tank.  Feedstock is allocated reactor by reactor from the
        shared supply.

        Returns:
            StepFlows of the step.
        """
        fl = StepFlows()
        f_in_lf_req = a_reshaped[:, 1] * self.max_flow_LF * self.feed_gain
        f_in_c5_req = a_reshaped[:, 2] * self.max_flow_C5 * self.feed_gain
        max_possible_f = np.maximum(0.0, (self.M - DISCHARGE_FLOOR_KG) / self.time_step_duration)
        fl.F_out = np.minimum(a_reshaped[:, 3] * self.max_flow_out_reac, max_possible_f)
        fl.total_outflow = float(np.sum(fl.F_out))

        fl.titer_now = self.C[:, self.idx['Eth']].copy()
        harvested_mass = fl.F_out * self.time_step_duration
        fl.harvested_eth = harvested_mass * fl.titer_now
        fl.draining = fl.F_out > 0.0
        fl.total_harvested_eth = float(np.sum(fl.harvested_eth))
        self.lot_mass += harvested_mass
        self.lot_eth += fl.harvested_eth
        self.product_mass += float(np.sum(harvested_mass))
        self.product_eth += fl.total_harvested_eth

        fl.F_in = np.zeros(self.n_reactors)
        fl.C_in = np.zeros((self.n_reactors, 15))
        for i in range(self.n_reactors):
            act_lf_mass = min(f_in_lf_req[i] * self.time_step_duration, self.total_lf)
            act_c5_mass = min(f_in_c5_req[i] * self.time_step_duration, self.total_c5)
            self.total_lf -= act_lf_mass
            self.total_c5 -= act_c5_mass
            f_lf_act = act_lf_mass / self.time_step_duration
            f_c5_act = act_c5_mass / self.time_step_duration
            fl.F_in[i] = f_lf_act + f_c5_act
            fl.C_in[i] = (f_c5_act * self.C_C5[i] + f_lf_act * self.C_LF[i]) / \
                fl.F_in[i] if fl.F_in[i] > 0 else np.zeros(15)
        return fl

    def _integrate(self, fl):
        """Advance the reactors' kinetics over the step (RK4); True on instability."""
        c_new, m_new, instability = integrate_rk4(
            self.C.astype(np.float64), self.M.astype(np.float64), fl.F_in, fl.F_out, fl.C_in,
            self.params, self.time_step_duration / self.n_inner_steps, self.n_inner_steps)
        self.C = c_new
        self.M = m_new
        return instability

    def _update_storage(self, fl):
        """Reactor discharges in, the (possibly disturbed) downstream draw out."""
        prev_s_mass = self.S_mass
        self.S_mass += (fl.total_outflow * self.time_step_duration -
                        self.S_out_rate * self._downstream_mult * self.time_step_duration)
        self.S_mass = np.maximum(0.0, self.S_mass)
        # Track outlet discharge actually removed from the in-system inventory.
        self.episode_mass_discharged += max(0.0, prev_s_mass +
                                            fl.total_outflow * self.time_step_duration
                                            - self.S_mass)

    def _production_reward(self, fl):
        """The plant's production reward this step; each lot banks its own share.

        A lot's banked reward is withdrawn if the lot is rejected.
        """
        prod_reward = PROD_REWARD_COEF * (fl.total_harvested_eth / PROD_REWARD_SCALE)
        self.lot_prod_reward += PROD_REWARD_COEF * (fl.harvested_eth / PROD_REWARD_SCALE)
        return prod_reward

    def _operating_penalties(self, a_clipped, is_first):
        """Unload trickle, flow smoothing and raw-material penalties, per reactor.

        Smoothing charges the change of the flow commands on the first inner
        step of an outer action.

        The raw-material penalty is ~0 in practice: it compares the feedstock
        left after this step with itself, so only rounding remains. Kept as
        it is, because every result was trained with it.

        Returns:
            A tuple of (eff, smoothing, raw_mat) arrays [n].
        """
        eff_penalty_arr = np.where(self.current_stage == 3, UNLOAD_TRICKLE_PENALTY, 0.0)
        if is_first:
            current_flow_action = a_clipped.reshape(self.n_reactors, 4)[:, 1:4]
            prev_flow = self.prev_flow_action.reshape(self.n_reactors, 3)
            smoothing_penalty_arr = self.smoothing_coef * \
                np.mean(np.square(current_flow_action - prev_flow), axis=1)
            self.prev_flow_action = current_flow_action.flatten().copy()
        else:
            smoothing_penalty_arr = np.zeros(self.n_reactors)
        lf_ratio = self.total_lf / self.initial_lf
        c5_ratio = self.total_c5 / self.initial_c5
        lf_consumed_this_step = max(0.0, lf_ratio * self.initial_lf - self.total_lf)
        c5_consumed_this_step = max(0.0, c5_ratio * self.initial_c5 - self.total_c5)
        raw_mat_penalty_global = RAW_MAT_PENALTY_COEF * (
            lf_consumed_this_step / max(self.initial_lf, 1.0) +
            c5_consumed_this_step / max(self.initial_c5, 1.0)
        )
        raw_mat_penalty_arr = np.full(self.n_reactors, raw_mat_penalty_global / self.n_reactors)
        return eff_penalty_arr, smoothing_penalty_arr, raw_mat_penalty_arr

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

    def _compute_total_tracked_mass(self):
        """Everything in the plant, in kg: reactors, tank and feedstock left."""
        return float(np.sum(self.M) + self.S_mass + self.total_lf + self.total_c5)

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
