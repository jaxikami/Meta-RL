"""``PEARLAgent``: one agent class for every arm, built from the parts beside it.

    acting.py        choose an action, update z after each step
    shield.py        the safety layer (APN) around the chosen action
    learning.py      one training update (soft actor-critic plus losses on z)
    windows.py       the training data of one update
    checkpoint.py    save, load, start from another arm
    rollout_sync.py  copies of the networks for the CPU and the workers

    actor.py, critic.py, trunk.py, history.py, inference.py: the networks

``saferl`` is this class with ``use_context=False``: no encoder, z always 0.
``meta`` adds the encoder and the adaptation gate. docs/method.md explains
the method.
"""

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import TASK_CONTEXT_DIM, N_REACTORS
from metarl.env.layout import (OBS_LAYOUT_VERSION, ACTION_DIM_PER_REACTOR,
                               PRIVILEGED_STATE_DIM)
from metarl.env.faults import N_DISTURBANCE_KINDS
from metarl.env.fault_tracking import N_ALARMS
from metarl.agent.common import (device, ROLLOUT_DEVICE, LOG_ALPHA_MIN, NET,
                                 NET_ARCH, RunningMeanStd, RunningObsNorm,
                                 _adamw)
from metarl.agent.actor import TanhGaussianActor
from metarl.agent.critic import Critic
from metarl.agent.inference import RecurrentContextEncoder, AuxHead, AdaptGate
from metarl.agent.acting import ActingMixin
from metarl.agent.shield import ShieldMixin
from metarl.agent.learning import LearningMixin
from metarl.agent.checkpoint import CheckpointMixin
from metarl.agent.rollout_sync import RolloutSyncMixin


class PEARLAgent(ActingMixin, ShieldMixin, LearningMixin, CheckpointMixin,
                 RolloutSyncMixin):
    """The controller of every arm.

    Attributes:
        z_mode: How z is read from its distribution: 'sample' (training),
            'mean' (testing), 'zero' or 'fixed' (probes).
        kl_lambda: Current weight of the penalty that keeps z compact.
        gate_override: Forces the gate to this opening (probes); None: off.
    """

    def __init__(self, obs_dim, action_dim, use_context=True, use_mask=True,
                 apn=None, adapt_gate=False, pomdp=False, net=None,
                 lr=5e-4, encoder_lr=None, weight_decay=1e-2, gamma=0.99,
                 tau=5e-3, alpha_min=None, explore_noise_beta=0.0,
                 kl_lambda=0.1, aux_weight=1.0, aux_sample_frac=1.0,
                 aux_state_targets=(), fault_cls_weight=0.0,
                 encoder_update_every=1,
                 gate_weight=1.0, gate_sharpness=2.0, gate_init_bias=-4.0,
                 apn_penalty_weight=0.01, apn_safety_grad_weight=1.0):
        """Build the networks and optimizers.

        ``training/arms.py`` passes the study's settings; the defaults here
        serve the tests.

        Args:
            obs_dim, action_dim: Widths of the flat observation and action.
            use_context: Whether the agent infers z (else z is 0).
            use_mask: Whether the stage mask locks valves.
            apn: The shield (``MultiHeadAPN``), or None for no shield.
            adapt_gate: Whether the source's policy acts until the gate opens.
            pomdp: Whether the plant is partly hidden, so that the shield
                needs an estimate of its state.
            net: Network sizes that differ from ``NET``.
            lr, encoder_lr, weight_decay: Optimizer settings (``encoder_lr``
                None: ``lr``).
            gamma, tau: Discount; speed of the target critics.
            alpha_min: Lowest exploration temperature (None: no limit).
            explore_noise_beta: 0 is white exploration noise, 1 pink.
            kl_lambda: Weight of the penalty that keeps z compact.
            aux_weight: Weight of predicting the plant parameters from z.
            aux_sample_frac: Share of that loss on a sampled z; the rest is on
                its mean.
            aux_state_targets: Privileged-state channels z must predict too,
                as (channel, centre, scale).
            fault_cls_weight: Weight of naming the fault kind from z (0: no
                classifier).
            encoder_update_every: The encoder learns on one update in this
                many.
            gate_weight, gate_sharpness, gate_init_bias: The gate's loss
                weight, steepness and starting value.
            apn_penalty_weight, apn_safety_grad_weight: Weights of the
                shield's two terms in the actor's loss.
        """
        if adapt_gate and not use_context:
            raise ValueError("adapt_gate needs use_context: the gate reads z")
        if aux_state_targets and not use_context:
            raise ValueError("aux_state_targets needs use_context")
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.use_context = use_context
        self.use_mask = use_mask
        self.adapt_gate = bool(adapt_gate)

        # ── Learning settings ────────────────────────────────────────────────
        self.gamma = gamma
        self.tau = tau
        self.weight_decay = float(weight_decay)
        self.kl_lambda = kl_lambda
        self.aux_weight = float(aux_weight)
        self.aux_sample_frac = float(aux_sample_frac)
        self.aux_state_targets = tuple(
            (int(c), float(m), float(s)) for c, m, s in aux_state_targets)
        # Per-entry weights of the aux loss (None: all 1).
        self.aux_target_weights = None
        self.fault_cls_weight = float(fault_cls_weight) if use_context else 0.0
        self.encoder_update_every = int(encoder_update_every)
        self.gate_weight = float(gate_weight)
        self.gate_sharpness = float(gate_sharpness)
        # Set by the warm start (training/warm_start.py).
        self.actor_z_mean = False
        self.actor_nominal_weight = 1.0
        self.history_frozen = False
        self.obs_norm_frozen = False
        self._actor_decay_ref = None
        self._n_updates = 0

        # ── Networks ─────────────────────────────────────────────────────────
        net = {**NET, **(net or {})}
        self._z_dim = net["latent_dim"]
        self.trans_dim = obs_dim + action_dim + 1 + N_ALARMS + obs_dim
        # The critics also read the true plant parameters and state.
        self._critic_c_dim = self._z_dim + TASK_CONTEXT_DIM + PRIVILEGED_STATE_DIM
        # Stored in every checkpoint and compared when one is loaded.
        self.net_config = {
            "arch": NET_ARCH, "n_reactors": int(N_REACTORS),
            "obs_dim": int(obs_dim), "action_dim": int(action_dim),
            "adapt_gate": self.adapt_gate,
            "task_context_dim": int(TASK_CONTEXT_DIM),
            "obs_layout": int(OBS_LAYOUT_VERSION),
            **{k: v for k, v in net.items() if k != "head_hidden"}}
        self._build_networks(net, gate_init_bias)
        self._build_optimizers(lr, encoder_lr if encoder_lr else lr)

        # ── Exploration temperature (SAC's alpha) ────────────────────────────
        self._entropy_per_dim = -1.0
        self.log_alpha = torch.zeros(1, requires_grad=True, device=device)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=lr)
        self._log_alpha_min = (LOG_ALPHA_MIN if alpha_min is None
                               else max(LOG_ALPHA_MIN, float(np.log(alpha_min))))

        # ── Acting ───────────────────────────────────────────────────────────
        self.z_mode = "sample"
        self._z_fixed = None
        self.explore_noise_beta = float(explore_noise_beta)
        # Scale of the rewards, tracked over the last 1e5 steps.
        self.ret_rms = RunningMeanStd(max_count=1e5)
        self.gate_override = None
        # Least gate opening in a training episode; None: no minimum.
        self.gate_floor = None
        # Per fault kind (index 0: no fault), whether the gate may open for it
        # (``set_gate_kinds``); None: for every kind.
        self.gate_kind_allow = None
        self.last_gate = float("nan")
        # What a locked valve does: clock at 1x (tanh of -0.3466), no flow.
        _d = torch.full((N_REACTORS, ACTION_DIM_PER_REACTOR), -10.0)
        _d[:, 0] = -0.34657359
        self._default_a = torch.tanh(_d.reshape(-1)).to(device)
        self._default_a_r = self._default_a.to(ROLLOUT_DEVICE)
        self._init_shield(apn, apn_penalty_weight, apn_safety_grad_weight,
                          pomdp)
        self._init_rollout_copies()
        self.clear_z()

    def _build_networks(self, net, gate_init_bias):
        """Create every network, in a fixed order.

        The order decides which random draws initialise which network.
        """
        obs_dim, action_dim, z_dim = self.obs_dim, self.action_dim, self._z_dim
        self.obs_norm = RunningObsNorm(obs_dim).to(device)
        self.delta_norm = (RunningObsNorm(obs_dim).to(device)
                           if self.use_context else None)
        self.encoder = RecurrentContextEncoder(
            self.trans_dim, z_dim, net["encoder_hidden"], obs_dim,
            self.obs_norm, self.delta_norm).to(device)

        def make_actor(norm):
            return TanhGaussianActor(obs_dim, action_dim, z_dim, norm,
                                     net).to(device)

        def make_critic():
            return Critic(action_dim, self._critic_c_dim,
                          self.actor.history.out_dim, net).to(device)

        self.actor = make_actor(self.obs_norm)
        self.critic = make_critic()
        self.critic_target = make_critic()
        self.critic_target.load_state_dict(self.critic.state_dict())

        # The policy that acts while the gate is shut (never trained), and
        # the gate itself.
        self.base_actor = self.gate = None
        if self.adapt_gate:
            self.base_actor = make_actor(RunningObsNorm(obs_dim))
            self.base_actor.load_state_dict(self.actor.state_dict())
            for p in self.base_actor.parameters():
                p.requires_grad_(False)
            self.gate = AdaptGate(z_dim, init_bias=gate_init_bias).to(device)

        # Training only: predicts the true plant parameters from z ...
        self.aux = (AuxHead(z_dim, TASK_CONTEXT_DIM + len(self.aux_state_targets),
                            net["head_hidden"]).to(device)
                    if self.use_context else None)
        # ... and names the fault kind ("no fault" first).
        self.fault_head = (AuxHead(z_dim, N_DISTURBANCE_KINDS + 1,
                                   net["head_hidden"]).to(device)
                           if self.fault_cls_weight > 0.0 else None)

    def _build_optimizers(self, lr, encoder_lr):
        """One optimizer per network the update steps."""
        def adam(net, rate=lr):
            return (None if net is None
                    else torch.optim.Adam(net.parameters(), lr=rate))

        # The actor's history module has its own optimizer, stepped by the
        # critic's loss; ``history_frozen`` stops it.
        self.actor_opt = _adamw(self.actor, lr, self.weight_decay,
                                skip=("history",))
        self.history_opt = _adamw(self.actor.history, lr, self.weight_decay)
        self.critic_opt = _adamw(self.critic, lr, self.weight_decay)
        # The encoder and aux heads stay on plain Adam: the KL bottleneck
        # already regularises the encoder.
        self.encoder_opt = adam(self.encoder, encoder_lr)
        self.gate_opt = adam(self.gate)
        self.aux_opt = adam(self.aux)
        self.fault_head_opt = adam(self.fault_head)

    def param_counts(self):
        """Trainable parameter counts per network, for logging."""
        def count(m):
            return 0 if m is None else sum(p.numel() for p in m.parameters())
        return {"actor": count(self.actor), "critic": count(self.critic),
                "history": count(self.actor.history),
                "encoder": count(self.encoder) if self.use_context else 0,
                "gate": count(self.gate)}

    def set_aux_target_weight(self, index, weight):
        """Weight one entry of the aux regression (the rest stay 1).

        Args:
            index: Entry of the aux target (descriptor, then state targets).
            weight: Its weight in the mean squared error.

        Raises:
            ValueError: Without an aux head, or for an index past it.
        """
        if self.aux is None:
            raise ValueError("aux target weights need a context agent")
        width = self.aux.net[-1].out_features
        if not 0 <= int(index) < width:
            raise ValueError(f"aux target index {index} outside 0..{width - 1}")
        if self.aux_target_weights is None:
            self.aux_target_weights = torch.ones(width, device=device)
        self.aux_target_weights[int(index)] = float(weight)

    def set_gate_kinds(self, allow):
        """Let the adaptation gate open only for some fault kinds (None: all).

        Args:
            allow: One flag per fault kind, index 0 for "no fault" (unused)
                and DISTURBANCE_INDEX_MAP's codes after it. Acting weighs the
                gate by the allowed share of the fault-kind classifier's
                belief on z.

        Raises:
            ValueError: If ``allow`` is given and this agent has no gate or
                no fault-kind classifier, or it has the wrong length.
        """
        if allow is None:
            self.gate_kind_allow = None
            return
        if not self.adapt_gate or self.fault_head is None:
            raise ValueError("a per-kind gate needs the adaptation gate and "
                             "the fault-kind classifier")
        a = np.asarray(allow, dtype=np.float32).ravel()
        if a.size != N_DISTURBANCE_KINDS + 1:
            raise ValueError(f"expected {N_DISTURBANCE_KINDS + 1} per-kind "
                             f"flags, got {a.size}")
        self.gate_kind_allow = a
