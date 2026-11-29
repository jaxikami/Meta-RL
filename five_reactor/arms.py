"""The sub-study's one arm, registered in ``metarl``'s ``ARMS``.

Registered at import. The module also lists itself in ``ARM_MODULES``, which
every rollout worker imports at start-up, so ``get_arm`` resolves it there
too (a spawned worker does not re-import ``five_reactor.__main__``).
"""

# ─── Local ────────────────────────────────────────────────────────────────────
import five_reactor  # noqa: F401  (selects the layout before metarl loads)
from metarl.training.arms import ARM_MODULES, ARMS, ArmSpec
from five_reactor.config import ARM

if __name__ not in ARM_MODULES:
    ARM_MODULES.append(__name__)

# meta's switches less the warm start: there is no saferl here, so no anchor,
# L2-SP decay, adaptation gate or no-regression selection either.
ARMS.setdefault(ARM, ArmSpec(
    ARM, ARM.upper(), multitask=True, use_context=True, lagrangian=True,
    action_mask=True, apn=True, apn_soft=False, warm_start=None,
    blurb="meta-RL from scratch on the five-reactor plant: duals + stage "
          "mask + action projection + latent task inference, a known "
          "downstream-draw change at mid-episode"))
SPEC = ARMS[ARM]
