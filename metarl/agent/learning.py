"""The meta-gradient update (``LearningMixin``).

The actor's per-reactor history features, then the critics (whose loss also
trains the history module unless it is frozen), encoder, auxiliary head and
gate detector, then the actor (with the APN's safety gradient and mapping
penalty; it reads the history detached), then the temperature.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.agent.common import device, LOG_ALPHA_MAX, ENTROPY_TERM_CLIP
from metarl.agent.windows import WindowMixin


class LearningMixin(WindowMixin):
    """The meta-gradient update of ``PEARLAgent``."""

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

    def update(self, replay, meta_batch=4, batch_size=256, context_size=64,
               min_buffer=None, want_stats=True, train_actor=True):
        """Run one meta-gradient step over a sample of tasks.

        The lean agent's update: the sampled tasks are trained as ONE batch
        (one optimizer step per network and one Polyak update), the critic
        and encoder first (with the KL, auxiliary and gate losses), then the
        actor (SAC loss, APN safety gradient and mapping penalty, all
        gate-weighted behind the gate), then the temperature.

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
        critic_terms = self._critic_step(b, gate_act, step_encoder)
        actor_terms = (self._actor_step(b, gate_act)
                       if train_actor else self._idle_actor_terms())
        self._polyak_update()
        self._mark_rollout_stale()
        if not want_stats:
            return {}
        return self._update_stats(b, critic_terms, actor_terms, gate_open)

    def _aux_loss(self, b):
        """The auxiliary head's regression from z (and partly from mu)."""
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

    def _critic_step(self, b, gate_act, step_encoder):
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
            gate_loss = F.binary_cross_entropy_with_logits(self.gate(b.mu),
                                                           b.fault)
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
                "safety_loss": zero}

    def _actor_step(self, b, gate_act):
        """Step the actor (z detached: it does not shape inference), then alpha.

        The actor reads the posterior mean under ``actor_z_mean`` (as it does
        when deployed), else the sampled z. Transitions without a fault label
        weigh ``actor_nominal_weight`` against 1 for the labelled ones.

        Returns:
            Dict of the actor-side losses.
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
    def _update_stats(self, b, critic_terms, actor_terms, gate_open):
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
            # |posterior mean|, not |sample|.
            "z_norm": float(b.mu.abs().mean()),
            "alpha": float(self.alpha.item()),
        }
