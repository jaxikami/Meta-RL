"""What a training run prints: its header, progress bar and summary."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

try:
    import tqdm
    _trange = tqdm.trange
except ImportError:                                    # pragma: no cover
    _trange = range

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.env.safe import FermentationEnv
from metarl.agent.common import LATENT_DIM, device
from metarl.training.config import (CONTEXT_SIZE, USE_FILM, NET_ACTOR_HIDDEN,
                                    NET_CRITIC_HIDDEN, NET_CRITIC_TOKEN_HIDDEN,
                                    NET_MIXER_LAYERS, NET_MIXER_HEADS,
                                    NET_DEPTH, NET_ENCODER_HIDDEN,
                                    Z_INFORM_MIN_SNR, SELECT_MAX_VIOL,
                                    SELECT_MAX_TAIL_VIOL, SELECT_TAIL_FRAC,
                                    GATE_FAULT_KINDS, SELECT_SMOOTH_CHECKS)


def print_header(spec, env, agent, n_tasks, n_collect):
    """The arm, its networks and the plant, before training."""
    use_context = spec.use_context
    pc = agent.param_counts()
    dev_name = (f"{device} ({torch.cuda.get_device_name(device)})"
                if device.type == "cuda" else str(device))
    print(f"\n{'=' * 78}\nTRAIN {spec.label}  ({spec.blurb})\n"
          f"  {spec.summary()}  "
          f"tasks={'fresh per episode' if spec.multitask else n_tasks}"
          f"  film={USE_FILM}  aux={'task' if use_context else 'n/a'}  "
          f"device={dev_name}\n"
          f"  net: {N_REACTORS} reactor tokens, {NET_MIXER_LAYERS} attention "
          f"blocks x {NET_MIXER_HEADS} heads; actor token/trunk "
          f"{NET_ACTOR_HIDDEN} x{NET_DEPTH} ({pc['actor'] / 1e6:.2f}M); critics "
          f"token {NET_CRITIC_TOKEN_HIDDEN}, trunk {NET_DEPTH}x"
          f"{NET_CRITIC_HIDDEN} ({pc['critic'] / 1e6:.2f}M for the pair)"
          + (f"; GRU {NET_ENCODER_HIDDEN} ({pc['encoder'] / 1e6:.2f}M), "
             f"latent {LATENT_DIM}" if use_context else "") + "\n"
          + (f"  posterior: GRU over the episode (training window "
             f"{CONTEXT_SIZE}); aux also regresses privileged channels "
             f"{[c for c, _, _ in agent.aux_state_targets]}; critics read z + "
             f"the true task + the true plant state and clock "
             f"({agent.critic_privileged_dim} ch) (privileged, training "
             f"only)\n" if use_context else "")
          + f"{'=' * 78}")
    obs_desc = ("biorefinery POMDP (10 unmeasured species zeroed, noisy CER & "
                "levels, 20 h / 10 h-delayed noisy assays)"
                if getattr(env, "pomdp", False) else "observed exactly")
    print(f"  plant: Fermentation-PPO's {FermentationEnv.__name__}, "
          f"{obs_desc}; control interval "
          f"{env.control_action_interval} h")


def postfix(spec, agent, stats, pstats, avg_r, avg_v, ho, stopper):
    """The progress bar's fields."""
    post = {"Rwd": f"{avg_r:.1f}", "Viol": f"{avg_v:.1f}",
            "hoV": f"{ho['gate_violations']:.1f}",
            "hoT": f"{ho['gate_viol_tail']:.1f}"}
    if os.environ.get("PLANT_VERBOSE_PBAR", "0") == "1":
        post.update({"QL": f"{stats['critic_loss']:.1f}",
                     "a": f"{stats['alpha']:.2f}"})
        if spec.use_context:
            post.update({"snr": f"{ho['z_snr']:.2f}",
                         "KL": f"{stats['kl']:.3f}",
                         "aux": f"{stats['aux_loss']:.3f}"})
        if spec.apn:
            post.update({"Pok": f"{pstats['proj_noop_frac']:.2f}"})
    if spec.warm_start and agent.adapt_gate:
        post.update({"gate": f"{stats['gate_nominal']:.2f}/"
                             f"{stats['gate_fault']:.2f}"})
    if stopper is not None:
        post.update({"Pat": stopper.patience_bar()})
    return post


def print_summary(spec, agent, best, ref_score, gate_skip, log, ho):
    """What selection picked, what each gate rejected, and warnings."""
    label = spec.label
    if spec.warm_start and best.iteration == 0:
        print(f"[{label}] WARNING: no check beat {spec.warm_start}'s held-out "
              f"score; the selected checkpoint is that policy.")
    if spec.multitask:
        gated = [k + (f" (vs {spec.warm_start})"
                      if any(n.startswith(k + "@") for n in gate_skip) else "")
                 for k in GATE_FAULT_KINDS]
        gate_src = "undisturbed + " + "/".join(gated)
    else:
        gate_src = "undisturbed"
    print(f"[{label}] best held-out ({gate_src} gate): violations={best.viol:.2f} "
          f"worst-episode={best.worst:.1f} on-spec ethanol={best.eth:.3e} "
          f"plant score ({SELECT_SMOOTH_CHECKS}-check mean)={best.score:.4e}"
          + (f" panel violations={best.panel_viol:.2f}" if spec.multitask else "")
          + f" at iter {best.iteration}")
    if ref_score is not None:
        print(f"[{label}] {spec.warm_start} as it runs, on the same checks: "
              f"plant score={ref_score['score']:.4e} panel violations="
              f"{ref_score['disturbed_violations']:.2f}")
    print(f"[{label}] tail gate (SELECT_MAX_TAIL_VIOL={SELECT_MAX_TAIL_VIOL} on "
          f"the worst {SELECT_TAIL_FRAC:.0%} of episodes) "
          f"rejected {best.tail_rejects} check(s) the mean band would have "
          f"admitted")
    if not best.feasible:
        print(f"[{label}] WARNING: no checkpoint was ever feasible (mean <= "
              f"{SELECT_MAX_VIOL} and tail <= {SELECT_MAX_TAIL_VIOL}"
              + "); selection fell back to minimum-mean-violations. Treat this "
                "arm's checkpoint as selected on safety alone. If the plant's "
                "nominal optimum itself violates more than the gate allows, "
                "calibrate SELECT_MAX_VIOL / SELECT_MAX_TAIL_VIOL.")
    if spec.use_context and np.isfinite(ho.get("z_snr", float("nan"))):
        print(f"[{label}] final latent separability SNR = {ho['z_snr']:.4f} "
              f"(gate wants > {Z_INFORM_MIN_SNR})")
    if agent.adapt_gate and best.iteration in log["heldout_iter"]:
        g = log["heldout_gate_late"][log["heldout_iter"].index(best.iteration)]
        print(f"[{label}] adaptation gate at the selected check (iter "
              f"{best.iteration}), mean opening over the second half: "
              + ", ".join(f"{k} {v:.2f}" for k, v in g.items()))
