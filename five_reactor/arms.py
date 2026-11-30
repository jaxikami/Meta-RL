"""The sub-study's two arms, registered in ``metarl``'s ``ARMS``.

Registered at import. The module also lists itself in ``ARM_MODULES``, which
every rollout worker imports at start-up, so ``get_arm`` resolves them there
too (a spawned worker does not re-import ``five_reactor.__main__``).
"""

# ─── Local ────────────────────────────────────────────────────────────────────
import five_reactor  # noqa: F401  (selects the layout before metarl loads)
from metarl.training.arms import ARM_MODULES, ARMS, ArmSpec
from five_reactor.config import ARM, ARM_UNAWARE

if __name__ not in ARM_MODULES:
    ARM_MODULES.append(__name__)


def _spec(name, blurb):
    # meta's switches less the warm start: there is no saferl here, so no
    # anchor, L2-SP decay, adaptation gate or no-regression selection either.
    # The two arms differ only in their training episodes (KNOWS_CHANGE).
    return ArmSpec(name, name.upper(), multitask=True, use_context=True,
                   lagrangian=True, action_mask=True, apn=True, apn_soft=False,
                   warm_start=None, blurb=blurb)


ARMS.setdefault(ARM, _spec(
    ARM, "meta-RL from scratch on the five-reactor plant, trained with the "
         "known downstream-draw change at mid-episode"))
ARMS.setdefault(ARM_UNAWARE, _spec(
    ARM_UNAWARE, "meta-RL from scratch on the five-reactor plant, trained "
                 "without any change (not told one will come)"))
SPEC = ARMS[ARM]
SPECS = {ARM: ARMS[ARM], ARM_UNAWARE: ARMS[ARM_UNAWARE]}
