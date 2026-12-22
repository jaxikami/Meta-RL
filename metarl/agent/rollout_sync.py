"""Rollout copies (``RolloutSyncMixin``): CPU networks and worker payloads."""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import _on_rollout_device


class RolloutSyncMixin:
    """Keeps the acting copies and the workers on the trained weights."""

    def _init_rollout_copies(self):
        """A CPU copy (``*_r``) of every network that acts."""
        self._actor_r = _on_rollout_device(self.actor)
        self._encoder_r = _on_rollout_device(self.encoder)
        self._apn_r = _on_rollout_device(self.apn)
        self._base_r = _on_rollout_device(self.base_actor)
        self._gate_r = _on_rollout_device(self.gate)
        self._fault_r = _on_rollout_device(self.fault_head)
        self._roll_stale = False
        self._base_stale = False
        # Whether the base policy reads exactly the actor's history (a warm
        # start freezes it), so acting folds each observation once.
        self._base_shares_history = False
        self._share_check = True

    def _mark_rollout_stale(self):
        self._roll_stale = self._actor_r is not self.actor
        self._share_check = True

    def _mark_base_stale(self):
        self._base_stale = (self.base_actor is not None
                            and self._base_r is not self.base_actor)
        self._share_check = True

    @staticmethod
    def _history_inputs(actor):
        """The tensors ``history_step`` reads: the history and the input norm."""
        return {k: v for k, v in actor.state_dict().items()
                if k.split(".")[0] in ("history", "obs_norm")}

    def _sync_rollout(self):
        """Refresh the rollout copies if the training weights changed."""
        if self._roll_stale:
            self._actor_r.load_state_dict(self.actor.state_dict())
            if self.use_context:
                self._encoder_r.load_state_dict(self.encoder.state_dict())
            if self.gate is not None:
                self._gate_r.load_state_dict(self.gate.state_dict())
            if self.fault_head is not None:
                self._fault_r.load_state_dict(self.fault_head.state_dict())
            self._roll_stale = False
        if self._base_stale:
            self._base_r.load_state_dict(self.base_actor.state_dict())
            self._base_stale = False
        if self._share_check:
            # Bitwise-equal weights on one device give bitwise-equal features.
            self._base_shares_history = self._base_r is not None and all(
                torch.equal(a, b) for a, b in zip(
                    self._history_inputs(self._actor_r).values(),
                    self._history_inputs(self._base_r).values()))
            self._share_check = False

    def rollout_weights(self):
        """Everything a rollout needs, as picklable arrays (worker processes)."""
        to_np = lambda m: {k: v.detach().cpu().numpy()          # noqa: E731
                           for k, v in m.state_dict().items()}
        return {
            "actor": to_np(self.actor),
            "encoder": to_np(self.encoder) if self.use_context else None,
            "base_actor": (to_np(self.base_actor) if self.adapt_gate
                           else None),
            "gate": to_np(self.gate) if self.adapt_gate else None,
            # ``load`` may adopt a checkpoint's sharpness.
            "gate_sharpness": self.gate_sharpness,
            "ret_rms": (self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count),
            # The shield as refined so far: a worker's is built from disk.
            "apn_kinetic": (None if self.kinetic is None
                            else to_np(self.kinetic)),
            # Not needed to act, but five_reactor's workers decode z with it.
            "aux": None if self.aux is None else to_np(self.aux),
            "fault_head": (None if self.fault_head is None
                           else to_np(self.fault_head)),
            "gate_kind_allow": (None if self.gate_kind_allow is None
                                else self.gate_kind_allow.copy()),
        }

    def load_rollout_weights(self, weights):
        """Install a ``rollout_weights`` payload from another agent.

        Raises:
            ValueError: If this agent has the adaptation gate and the payload
                does not.
        """
        as_t = lambda d: {k: torch.from_numpy(v) for k, v in d.items()}  # noqa: E731
        self.actor.load_state_dict(as_t(weights["actor"]))
        if self.use_context and weights["encoder"] is not None:
            self.encoder.load_state_dict(as_t(weights["encoder"]))
        if self.adapt_gate:
            if weights.get("gate") is None or weights.get("base_actor") is None:
                raise ValueError("rollout weights carry no adaptation gate, "
                                 "but this agent has one")
            self.base_actor.load_state_dict(as_t(weights["base_actor"]))
            self.gate.load_state_dict(as_t(weights["gate"]))
            self.gate_sharpness = float(weights.get("gate_sharpness",
                                                    self.gate_sharpness))
            self._mark_base_stale()
        self.ret_rms.mean, self.ret_rms.var, self.ret_rms.count = (
            float(v) for v in weights["ret_rms"])
        if weights.get("apn_kinetic") is not None and self.kinetic is not None:
            self.install_kinetic(as_t(weights["apn_kinetic"]))
        if weights.get("aux") is not None and self.aux is not None:
            self.aux.load_state_dict(as_t(weights["aux"]))
        if (weights.get("fault_head") is not None
                and self.fault_head is not None):
            self.fault_head.load_state_dict(as_t(weights["fault_head"]))
        self.set_gate_kinds(weights.get("gate_kind_allow"))
        self._mark_rollout_stale()
