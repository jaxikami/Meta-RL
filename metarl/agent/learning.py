"""The meta-gradient update (``LearningMixin``).

The actor's per-reactor history features, then the critics (whose loss also
trains the history module unless it is frozen), encoder, auxiliary head and
gate detector, then the actor (with the APN's safety gradient and mapping
penalty and the warm-start anchor; it reads the history detached), then the
temperature.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
from dataclasses import dataclass

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import MIN_HARVEST_TITER, TITER_SCALE
from metarl.env.faults import N_DISTURBANCE_KINDS
from metarl.env.layout import ETHANOL_CHANNELS, STAGE_CHANNELS, reactor_action
from metarl.env.plant import DISCHARGE_CUTOFF
from metarl.agent.common import device, LOG_ALPHA_MAX, ENTROPY_TERM_CLIP
from metarl.agent.replay import WINDOW_CHUNK_LEN, _to_device, _as_long

# Pre-tanh outlet command whose flow fraction (tanh + 1) / 2 is half the cutoff.
HOLD_PRE_TANH_TARGET = float(np.arctanh(DISCHARGE_CUTOFF - 1.0))


def window_resets(lo, hi, rows):
    """Rows at which a windowed batch's GRUs restart, from host-side indices.

    Built in NumPy before the upload: on the device, the boolean indexing
    and the window check each synchronise.

    Args:
        lo, hi: Int arrays [K, L] from ``sample_windows_np``.
        rows: R, the rows per window.

    Returns:
        Bool array [K, R]: True at every row some transition's context
        starts at.

    Raises:
        ValueError: If a context fills the whole window.
    """
    lo, hi = np.asarray(lo), np.asarray(hi)
    W = rows - lo.shape[1] + 1
    if np.any(hi - lo >= W):
        raise ValueError(
            f"a context filled the whole {W}-transition window, so it may "
            f"not reach its episode start; the recurrent encoder needs a "
            f"context_size longer than any episode")
    reset = np.zeros((lo.shape[0], rows), dtype=bool)
    k, p = np.nonzero(lo < rows)
    reset[k, lo[k, p]] = True
    return reset


@dataclass
class _Batch:
    """One update's sample on the training device, with z and history features."""
    o: torch.Tensor
    a: torch.Tensor
    r: torch.Tensor           # scaled by ret_rms and reward_scale
    o2: torch.Tensor
    d: torch.Tensor
    ctx: torch.Tensor         # the true task descriptor
    fault_code: torch.Tensor
    fault: torch.Tensor       # 1.0 where a fault acts
    priv: torch.Tensor
    priv2: torch.Tensor
    z: torch.Tensor
    mu: torch.Tensor
    kl: torch.Tensor
    feat: torch.Tensor        # with a graph unless the history is frozen
    feat2: torch.Tensor
    feat_d: torch.Tensor


class LearningMixin:
    """The meta-gradient update of ``PEARLAgent``."""

    @staticmethod
    def _resets_of(rows, lo, hi):
        """``window_resets`` for device-side ``lo`` / ``hi`` (tests only)."""
        reset = window_resets(lo.cpu().numpy(), hi.cpu().numpy(),
                              rows[2].shape[1])
        return torch.as_tensor(reset, device=lo.device)

    def _window_posterior(self, rows, lo, hi, reset=None):
        """Posterior over z for every transition of a windowed batch.

        Runs the GRU along each chunk's rows, zeroing the state at every row
        some transition's context starts at (``reset``, from
        ``window_resets``), and reads transition ``p``'s posterior from the
        state after row ``hi - 1`` -- the state the online GRU held when the
        action was taken, provided each context reaches its episode start.

        Raises:
            ValueError: If ``reset`` is not given and a context fills the
                whole window.
        """
        if reset is None:
            reset = self._resets_of(rows, lo, hi)
        o, a, r, o2, al = rows
        K, R = r.shape
        L = lo.shape[1]
        r = r.reshape(K, R, 1).float()
        if self.ret_rms is not None:
            r = r / self.ret_rms.std
        trans = torch.cat([o.float(), a.float(), r, al.float(), o2.float()],
                          dim=-1)
        enc = self.encoder
        x = enc.embed_inputs(trans.reshape(K * R, -1)).reshape(K, R, -1)
        keep = (~reset).to(x.dtype).t().unsqueeze(-1)        # [R, K, 1]
        h = torch.zeros(K, enc.hidden, device=x.device)
        states = []
        for q in range(R):
            h = enc.cell(x[:, q], h * keep[q])
            states.append(h)
        states = torch.stack(states, dim=1)
        last = (hi - 1).clamp(min=0)
        h_sel = states.gather(
            1, last.unsqueeze(-1).expand(-1, -1, enc.hidden))
        mu, sigma_sq = enc.posterior(h_sel.reshape(K * L, enc.hidden))
        empty = (hi <= lo).reshape(-1, 1)
        mu = torch.where(empty, torch.zeros_like(mu), mu)
        sigma_sq = torch.where(empty, torch.ones_like(sigma_sq), sigma_sq)
        return mu, sigma_sq

    def _history_features(self, rows, lo, hi, o, o2, reset=None):
        """The actor's history features at each transition and its successor.

        Rows of the sampled windows give each transition's GRU state after
        the previous transition of its episode; its observation and the next
        one are folded from there (``ReactorHistory.window``). With a graph
        unless the history module is frozen.

        Returns:
            Tuple (features at o, features at o2), each [B, N, feature_dim].
        """
        if reset is None:
            reset = self._resets_of(rows, lo, hi)
        obs_rows = rows[0].float()
        with torch.set_grad_enabled(not self.history_frozen):
            return self.actor.history_window(obs_rows, reset, hi, hi <= lo,
                                             o, o2)

    def _stall_flags(self, o, priv):
        """[B, N] 1.0 where a reactor is unloading a batch below the harvest spec.

        Reads the privileged exact titer, so it is a training-time signal only.
        """
        titer = priv[:, list(ETHANOL_CHANNELS)] * TITER_SCALE
        unload = o[:, STAGE_CHANNELS[:, 3]] > 0.5
        below = titer < MIN_HARVEST_TITER * (1.0 + self.hold_margin)
        return (unload & below).float()

    def _critic_cond(self, z, ctx, priv=None):
        """The critics' conditioning vector: z [, task] [, privileged state]."""
        parts = [z]
        if self.critic_task_context:
            parts.append(ctx)
        if self.critic_privileged_dim:
            if priv is None or priv.shape[-1] != self.critic_privileged_dim:
                raise ValueError(
                    f"the critics read a {self.critic_privileged_dim}-wide "
                    f"privileged state, got "
                    f"{None if priv is None else tuple(priv.shape)}: build "
                    f"the replay with priv_dim={self.critic_privileged_dim}")
            parts.append(priv)
        return parts[0] if len(parts) == 1 else torch.cat(parts, dim=-1)

    def set_anchor_weights(self, pre=None, kinds=None):
        """Set the anchor's weight before a fault and per fault kind after one.

        Args:
            pre: Weight before any fault (``anchor_weight``); None keeps it.
            kinds: Weights after a fault, indexed by fault code (length
                ``N_DISTURBANCE_KINDS + 1``; index 0 mirrors ``pre``), or one
                number for every kind; None sets every kind to ``pre``.
        """
        if pre is not None:
            self.anchor_weight = float(pre)
        w = np.asarray(self.anchor_weight if kinds is None else kinds,
                       dtype=np.float32).reshape(-1)
        if w.size == 1:
            w = np.full(N_DISTURBANCE_KINDS + 1, float(w[0]), np.float32)
        if w.size != N_DISTURBANCE_KINDS + 1:
            raise ValueError(f"expected {N_DISTURBANCE_KINDS + 1} per-kind "
                             f"anchor weights, got {w.size}")
        if self.anchor_weight < 0.0 or np.any(w < 0.0):
            raise ValueError("anchor weights must be >= 0")
        w = w.copy()
        w[0] = self.anchor_weight
        self._anchor_kind_np = w
        self._anchor_on = bool(self.anchor_weight > 0.0 or np.any(w > 0.0))
        self.anchor_kind_weights = torch.tensor(w, device=device)

    def anchor_kind_weights_np(self):
        """The per-kind post-fault anchor weights (index 0 = pre-fault)."""
        return self._anchor_kind_np.copy()

    @torch.no_grad()
    def _decay_toward_source(self):
        """Turn this step's AdamW decay into decay toward the loaded weights (L2-SP)."""
        for group in self.actor_opt.param_groups:
            step = float(group["lr"]) * float(group.get("weight_decay", 0.0))
            if step == 0.0:
                continue
            for p in group["params"]:
                ref = self._actor_decay_ref.get(id(p))
                if ref is not None and p.grad is not None:
                    p.add_(ref, alpha=step)

    def _anchor_terms(self, o, feat, zd, fault, gate=None, weight=None,
                      stall=None):
        """The warm-start anchor's penalty and its diagnostics.

        The squared gap between this actor's and the loaded policy's mean
        actions on the stage's free dimensions, at each transition's own
        latent; ``anchor_weight`` before a fault, ``anchor_fault_frac`` x the
        acting kind's weight after one (each dimension scaled by
        ``anchor_fault_dim_scale``).

        ``feat`` are the (frozen) history features both policies read.

        Returns:
            Tuple (penalty, gap_nominal, gap_fault).
        """
        with torch.no_grad():
            ref_mean, _ = self.anchor_actor(feat, zd)
            ref_a = torch.tanh(ref_mean)
            mask_free = self._stage_mask(o)

        g_dims = (torch.tanh(self.actor(feat, zd)[0]) - ref_a).pow(2)
        if mask_free is not None:
            g_dims = g_dims * mask_free
        gap = g_dims.sum(dim=-1)
        gap_post = (g_dims * self.anchor_fault_dim_scale.to(o.device)).sum(dim=-1)
        flag = (fault > 0).to(gap.dtype)
        with torch.no_grad():
            kw = self.anchor_kind_weights.to(o.device)
            kind = fault.long().clamp(0, kw.numel() - 1)
            w_gap = torch.where(flag > 0, self.anchor_fault_frac * kw[kind],
                                torch.full_like(gap, self.anchor_weight))
        if stall is not None:
            w_gap = w_gap * (1.0 - stall)
        pen_gap = torch.where(flag > 0, gap_post, gap)
        penalty = ((w_gap * pen_gap).mean() if weight is None
                   else (weight * w_gap * pen_gap).sum())

        with torch.no_grad():
            acted = gap.detach()
            if gate is not None:
                acted = gate.pow(2) * acted
            nan = torch.full((), float("nan"), device=o.device)
            n_f = flag.sum()
            n_n = flag.numel() - n_f
            gap_fault = torch.where(
                n_f > 0, (acted * flag).sum() / n_f.clamp(min=1.0), nan)
            gap_nominal = torch.where(
                n_n > 0, (acted * (1.0 - flag)).sum() / n_n.clamp(min=1.0),
                nan)
        return penalty, gap_nominal, gap_fault

    def update(self, replay, meta_batch=4, batch_size=256, context_size=64,
               min_buffer=None, want_stats=True, train_actor=True):
        """Run one meta-gradient step over a sample of tasks.

        The lean agent's update: the sampled tasks are trained as ONE batch
        (one optimizer step per network and one Polyak update), the critic
        and encoder first (with the KL, auxiliary and gate losses), then the
        actor (SAC loss, APN safety gradient and mapping penalty, warm-start
        anchor, all gate-weighted behind the gate), then the temperature.

        Returns:
            Dict of scalar diagnostics (empty when ``want_stats`` is False),
            or None if no task has enough data.
        """
        thresh = batch_size if min_buffer is None else min_buffer
        ready = [t for t in replay.task_ids() if replay.size(t) >= thresh]
        if not ready:
            return None
        self._n_updates += 1
        step_encoder = (self.use_context
                        and self._n_updates % self.encoder_update_every == 0)
        tasks = np.random.choice(ready, size=min(meta_batch, len(ready)),
                                 replace=False)
        b = self._sample_batch(replay, tasks, batch_size, context_size,
                               step_encoder)

        # gate_open: the learned detector's opening (what deployment acts
        # through); gate_act: the opening the training rollouts acted through
        # (fully open under train_gate_open).
        gate_open = gate_act = None
        if self.adapt_gate:
            with torch.no_grad():
                gate_open = self._gate_open(self.gate, b.z.detach())
                gate_act = (torch.ones_like(gate_open) if self.train_gate_open
                            else gate_open)
        # The hold rule reads the privileged titer: only arms that store it.
        hold_on = self.hold_penalty_weight > 0.0 or self.hold_gate_target
        stalled = (self._stall_flags(b.o, b.priv) if hold_on
                   else torch.zeros(b.o.shape[0], 1, device=b.o.device))
        stall_any = stalled.amax(dim=-1)

        critic_terms = self._critic_step(b, gate_act, stall_any, step_encoder)
        actor_terms = (self._actor_step(b, gate_act, stalled, stall_any)
                       if train_actor else self._idle_actor_terms())
        self._polyak_update()
        self._mark_rollout_stale()
        if not want_stats:
            return {}
        return self._update_stats(b, critic_terms, actor_terms, gate_open,
                                  stall_any)

    def _sample_batch(self, replay, tasks, batch_size, context_size,
                      step_encoder):
        """Sample causal windows of every task, then z and the history features."""
        # Causal windows for every arm: the policy is recurrent.
        chunk = max(1, min([WINDOW_CHUNK_LEN]
                           + [replay.size(t) for t in tasks]))
        parts = [replay.sample_windows_np(t, batch_size, context_size,
                                          chunk_len=chunk)
                 for t in tasks]
        batch = _to_device(np.concatenate([p[0][i] for p in parts])
                           for i in range(len(parts[0][0])))
        rows = _to_device(np.concatenate([p[1][i] for p in parts])
                          for i in range(len(parts[0][1])))
        lo_np = np.concatenate([p[2] for p in parts])
        hi_np = np.concatenate([p[3] for p in parts])
        reset = torch.as_tensor(window_resets(lo_np, hi_np, rows[2].shape[1]),
                                device=device)
        lo, hi = _as_long(lo_np), _as_long(hi_np)
        if self.use_context:
            # The encoder steps on one update in ``encoder_update_every``;
            # between, its posterior is read without a graph (the heads still
            # train on it).
            with torch.set_grad_enabled(step_encoder):
                mu, sigma_sq = self._window_posterior(rows, lo, hi, reset)
            std = torch.sqrt(torch.clamp(sigma_sq, min=1e-8))
            z = mu + std * torch.randn_like(std)
            kl = 0.5 * torch.sum(
                sigma_sq + mu.pow(2) - 1.0 - torch.log(sigma_sq + 1e-8),
                dim=-1).mean()
        else:
            z = mu = torch.zeros(batch[0].shape[0], self._z_dim, device=device)
            kl = torch.zeros((), device=device)
        o, a, r, o2, d, ctx_true, fault_code, priv, priv2, _ = batch
        o, a, o2, d = o.float(), a.float(), o2.float(), d.float()
        if self.adapt_gate and not self.history_frozen:
            raise ValueError("the gate's base policy reads the actor's history "
                             "features: freeze the history module (a warm "
                             "start does)")
        feat, feat2 = self._history_features(rows, lo, hi, o, o2, reset)
        fault_code = fault_code.float()
        r = r.float()
        if self.ret_rms is not None:
            r = r / self.ret_rms.std
        r = r * self.reward_scale
        return _Batch(o=o, a=a, r=r, o2=o2, d=d, ctx=ctx_true.float(),
                      fault_code=fault_code, fault=(fault_code > 0).float(),
                      priv=priv.float(), priv2=priv2.float(), z=z, mu=mu,
                      kl=kl, feat=feat, feat2=feat2.detach(),
                      feat_d=feat.detach())

    def _aux_loss(self, b):
        """The auxiliary head's regression from z (and partly from mu)."""
        if self.aux_mode == "reward":
            aux_target = b.r.detach()

            def aux_err(latent):
                pred = self.aux(latent, b.o, b.a).squeeze(-1)
                return F.mse_loss(pred, aux_target)
        else:
            aux_target = b.ctx
            if self.aux_state_targets:
                aux_target = torch.cat(
                    [b.ctx] + [((b.priv[:, c] - m) / s).unsqueeze(-1)
                               for c, m, s in self.aux_state_targets],
                    dim=-1)

            w = self.aux_target_weights

            def aux_err(latent):
                if w is None:
                    return F.mse_loss(self.aux(latent), aux_target)
                return ((self.aux(latent) - aux_target) ** 2 * w).mean()
        aux_loss = torch.zeros((), device=device)
        f = self.aux_sample_frac
        if f < 1.0:
            aux_loss = aux_loss + (1.0 - f) * aux_err(b.mu)
        if f > 0.0:
            aux_loss = aux_loss + f * aux_err(b.z)
        return aux_loss

    def _fault_cls_loss(self, mu, fault_code):
        """Which fault kind acts (0: none), from the posterior mean.

        Each class present in the batch weighs the same, so the rare kinds
        shape the encoder as much as the undisturbed majority.
        """
        k = self.fault_head.net[-1].out_features
        tgt = fault_code.long().clamp(0, k - 1)
        ce = F.cross_entropy(self.fault_head(mu), tgt, reduction="none")
        onehot = F.one_hot(tgt, k).to(ce.dtype)
        count = onehot.sum(dim=0)
        per_class = (onehot * ce.unsqueeze(-1)).sum(dim=0) / count.clamp(min=1.0)
        present = (count > 0).to(ce.dtype)
        return (per_class * present).sum() / present.sum()

    def _critic_step(self, b, gate_act, stall_any, step_encoder):
        """Step the critics, history, encoder, aux head, gate and fault head.

        Returns:
            Dict of the critic-side losses.
        """
        with torch.no_grad():
            a2, logp2, _ = self._safe_sample(b.o2, b.feat2, b.z.detach(),
                                             gate=gate_act)
            q1_t, q2_t = self.critic_target(
                b.feat2, a2, self._critic_cond(b.z.detach(), b.ctx, b.priv2))
            entropy_term = torch.clamp(self.alpha.detach() * logp2,
                                       -ENTROPY_TERM_CLIP, ENTROPY_TERM_CLIP)
            if gate_act is not None:
                entropy_term = gate_act * entropy_term
            target = b.r + (1.0 - b.d) * self.gamma * (
                torch.min(q1_t, q2_t) - entropy_term)
        # Unless critic_detach_z, z is not detached here: this is the
        # encoder's Bellman gradient. The history features are not detached
        # either, unless the history module is frozen.
        z_q = b.z.detach() if self.critic_detach_z else b.z
        q1, q2 = self.critic(b.feat, b.a, self._critic_cond(z_q, b.ctx, b.priv))
        critic_loss = (F.smooth_l1_loss(q1, target, beta=1.0)
                       + F.smooth_l1_loss(q2, target, beta=1.0))
        zero = torch.zeros((), device=device)
        aux_loss = self._aux_loss(b) if self.aux is not None else zero
        gate_loss = fault_cls_loss = zero
        if self.adapt_gate:
            gate_target = (torch.maximum(b.fault, stall_any)
                           if self.hold_gate_target else b.fault)
            gate_loss = F.binary_cross_entropy_with_logits(self.gate(b.mu),
                                                           gate_target)
        if self.fault_head is not None:
            fault_cls_loss = self._fault_cls_loss(b.mu, b.fault_code)

        critic_obj = critic_loss
        if self.use_context:
            critic_obj = critic_obj + self.kl_lambda * b.kl
        if self.aux is not None:
            critic_obj = critic_obj + self.aux_weight * aux_loss
        if self.adapt_gate:
            critic_obj = critic_obj + self.gate_weight * gate_loss
        if self.fault_head is not None:
            critic_obj = critic_obj + self.fault_cls_weight * fault_cls_loss
        # (module, optimizer) pairs this loss steps, each clipped to norm 5.
        stepped = [(self.critic, self.critic_opt)]
        if not self.history_frozen:
            stepped.append((self.actor.history, self.history_opt))
        if step_encoder:
            stepped.append((self.encoder, self.encoder_opt))
        if self.aux is not None:
            stepped.append((self.aux, self.aux_opt))
        if self.adapt_gate:
            stepped.append((self.gate, self.gate_opt))
        if self.fault_head is not None:
            stepped.append((self.fault_head, self.fault_head_opt))
        for _, opt in stepped:
            opt.zero_grad()
        critic_obj.backward()
        for net, opt in stepped:
            nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
        return {"critic_loss": critic_loss, "aux_loss": aux_loss,
                "gate_loss": gate_loss, "fault_cls_loss": fault_cls_loss}

    @staticmethod
    def _idle_actor_terms():
        """``_actor_step``'s diagnostics on an update that leaves the actor be."""
        zero = torch.zeros((), device=device)
        nan = torch.full((), float("nan"), device=device)
        return {"actor_loss": nan, "alpha_loss": zero, "map_loss": zero,
                "safety_loss": zero, "anchor_loss": zero, "hold_loss": zero,
                "anchor_gap_nominal": nan, "anchor_gap_fault": nan}

    def _actor_step(self, b, gate_act, stalled, stall_any):
        """Step the actor (z detached: it does not shape inference), then alpha.

        The actor reads the posterior mean under ``actor_z_mean`` (as it does
        when deployed), else the sampled z. Transitions without a fault label
        weigh ``actor_nominal_weight`` against 1 for the labelled ones.

        Returns:
            Dict of the actor-side losses and the anchor's gaps.
        """
        terms = self._idle_actor_terms()
        zd = (b.mu if self.actor_z_mean else b.z).detach()
        w_raw = gate_act
        if self.actor_nominal_weight != 1.0:
            w_lab = b.fault + self.actor_nominal_weight * (1.0 - b.fault)
            w_raw = w_lab if w_raw is None else w_raw * w_lab
        w_gate = (None if w_raw is None
                  else w_raw / w_raw.sum().clamp(min=1.0))

        def batch_mean(x):
            return x.mean() if w_gate is None else (w_gate * x).sum()

        a_pi, logp_pi, n_active = self._safe_sample(b.o, b.feat_d, zd,
                                                    gate=gate_act)
        q1_pi, q2_pi = self.critic(b.feat_d, a_pi,
                                   self._critic_cond(zd, b.ctx, b.priv))
        actor_loss = batch_mean(self.alpha.detach() * logp_pi
                                - torch.min(q1_pi, q2_pi))
        apn_obs = (b.priv[:, :self.obs_dim]
                   if (self.pomdp and self.critic_privileged_dim >= self.obs_dim)
                   else None)
        actor_loss, terms["safety_loss"], terms["map_loss"] = (
            self._apn_actor_terms(actor_loss, b.o, b.feat_d, zd, gate_act,
                                  batch_mean, apn_obs=apn_obs))

        if self.anchor_actor is not None and self._anchor_on:
            anchor_pen, gap_nominal, gap_fault = self._anchor_terms(
                b.o, b.feat_d, zd, b.fault_code, gate=gate_act, weight=w_gate,
                stall=stall_any if self.hold_penalty_weight > 0.0 else None)
            actor_loss = actor_loss + anchor_pen
            terms.update(anchor_loss=anchor_pen, anchor_gap_nominal=gap_nominal,
                         anchor_gap_fault=gap_fault)

        # Hold rule: keep the outlet shut on a below-spec batch. Applied to
        # the ungated actor so the actor itself learns it. Any discharge above
        # DISCHARGE_CUTOFF drains (and violates every inner step), so the
        # hinge acts on the pre-tanh mean until the command is below half the
        # cutoff, averaged over the stalled entries only.
        if self.hold_penalty_weight > 0.0:
            out_dims = [reactor_action(i, 3) for i in range(stalled.shape[1])]
            pre = self.actor(b.feat_d, zd)[0][:, out_dims]
            excess = F.relu(pre - HOLD_PRE_TANH_TARGET)
            hold_pen = (stalled * excess).sum() / stalled.sum().clamp(min=1.0)
            actor_loss = actor_loss + self.hold_penalty_weight * hold_pen
            terms["hold_loss"] = hold_pen

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 5.0)
        self.actor_opt.step()
        if self._actor_decay_ref is not None:
            self._decay_toward_source()
        terms["actor_loss"] = actor_loss

        # Temperature: the target entropy counts the ACTIVE dimensions only.
        alpha_loss = -batch_mean(self.log_alpha
                                 * (logp_pi.detach()
                                    + self._entropy_per_dim
                                    * n_active.detach()))
        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(self._log_alpha_min, LOG_ALPHA_MAX)
        terms["alpha_loss"] = alpha_loss
        return terms

    @torch.no_grad()
    def _polyak_update(self):
        p_list = list(self.critic.parameters())
        tp_list = list(self.critic_target.parameters())
        torch._foreach_mul_(tp_list, 1.0 - self.tau)
        torch._foreach_add_(tp_list, p_list, alpha=self.tau)

    @torch.no_grad()
    def _update_stats(self, b, critic_terms, actor_terms, gate_open,
                      stall_any):
        """The update's scalar diagnostics."""
        nan = torch.full((), float("nan"), device=device)
        gate_nominal = gate_fault = nan
        if gate_open is not None:
            n_f = b.fault.sum()
            n_n = b.fault.numel() - n_f
            gate_fault = torch.where(
                n_f > 0, (gate_open * b.fault).sum() / n_f.clamp(min=1.0), nan)
            gate_nominal = torch.where(
                n_n > 0, (gate_open * (1.0 - b.fault)).sum() / n_n.clamp(min=1.0),
                nan)
        c, a = critic_terms, actor_terms
        return {
            "gate_loss": float(c["gate_loss"]),
            "gate_nominal": float(gate_nominal),
            "gate_fault": float(gate_fault),
            "critic_loss": float(c["critic_loss"]),
            "actor_loss": float(a["actor_loss"]),
            "alpha_loss": float(a["alpha_loss"]),
            "kl": float(b.kl),
            "aux_loss": float(c["aux_loss"]),
            "fault_cls_loss": float(c["fault_cls_loss"]),
            "map_loss": float(a["map_loss"]),
            "safety_loss": float(a["safety_loss"]),
            "anchor_loss": float(a["anchor_loss"]),
            "hold_loss": float(a["hold_loss"]),
            "stall_frac": float(stall_any.mean()),
            "anchor_gap_nominal": float(a["anchor_gap_nominal"]),
            "anchor_gap_fault": float(a["anchor_gap_fault"]),
            # |posterior mean|, not |sample|.
            "z_norm": float(b.mu.abs().mean()),
            "alpha": float(self.alpha.item()),
        }
