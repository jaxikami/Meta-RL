"""The ablation's variants, registered in ``ARMS`` as ``abl_<config>``."""

# ─── Standard Library ─────────────────────────────────────────────────────────
import itertools
from dataclasses import dataclass

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.training.arms import ARMS, ArmSpec, get_arm, ARM_MODULES


# The reference row: the seed's saferl, also every warm-started variant's
# source.
REFERENCE = "saferl"
COMPONENTS = ("z", "multitask", "lagrangian", "mask", "apn", "warmstart")
COMPONENT_LABELS = {"z": "z", "multitask": "multi-task",
                    "lagrangian": "Lagrangian", "mask": "mask", "apn": "APN",
                    "warmstart": "warm start"}


@dataclass(frozen=True)
class AblationConfig:
    """Which of meta's components are active in one variant.

    Attributes:
        z: Latent task inference (``use_context``).
        multitask: Disturbed multi-task training (``multitask``).
        lagrangian: Adaptive dual multipliers (``lagrangian``).
        mask: Structural stage mask (``action_mask``).
        apn: Hard inventory shield (``apn``).
        warmstart: Warm start from saferl (``warm_start``).
    """
    z: bool = True
    multitask: bool = True
    lagrangian: bool = True
    mask: bool = True
    apn: bool = True
    warmstart: bool = True

    @property
    def removed(self):
        """Components switched off in this variant, in COMPONENTS order."""
        return [c for c in COMPONENTS if not getattr(self, c)]

    @property
    def name(self):
        """Identifier used on the command line and in output paths."""
        if not self.removed:
            return "full"
        if len(self.removed) == len(COMPONENTS):
            return "none"
        return "no_" + "_".join(self.removed)

    @property
    def label(self):
        """Human-readable name for tables and plots."""
        if not self.removed:
            return "Full"
        if len(self.removed) == len(COMPONENTS):
            return "w/o all"
        return "w/o " + " + ".join(COMPONENT_LABELS[c] for c in self.removed)

    @property
    def arm(self):
        """Key of the variant's ``ArmSpec`` in ``ARMS`` (and its file stem)."""
        return f"abl_{self.name}"

    def spec(self):
        """The variant's ``ArmSpec``: ``ARMS["meta"]`` less the removed parts."""
        meta = ARMS["meta"]
        return ArmSpec(
            self.arm, self.arm.upper(),
            multitask=meta.multitask and self.multitask,
            use_context=meta.use_context and self.z,
            lagrangian=meta.lagrangian and self.lagrangian,
            action_mask=meta.action_mask and self.mask,
            apn=meta.apn and self.apn,
            warm_start=meta.warm_start if self.warmstart else None,
            blurb=f"ablation of meta: {self.label}")


# Every combination, ordered full -> single ablations -> pairs -> ... -> none.
ALL_CONFIGS = {
    cfg.name: cfg for cfg in sorted(
        (AblationConfig(*flags)
         for flags in itertools.product((True, False), repeat=len(COMPONENTS))),
        key=lambda c: (len(c.removed), [COMPONENTS.index(r) for r in c.removed]))
}
LOO_CONFIGS = ["full"] + [f"no_{c}" for c in COMPONENTS]

# Registered at import. Rollout workers import this module at start-up
# (``ARM_MODULES``), so ``get_arm`` resolves every variant there too.
for _cfg in ALL_CONFIGS.values():
    ARMS.setdefault(_cfg.arm, _cfg.spec())
if __name__ not in ARM_MODULES:
    ARM_MODULES.append(__name__)


def factorial_configs(components):
    """Every config whose removed components all lie in ``components``."""
    keep = set(components)
    return [n for n, c in ALL_CONFIGS.items() if set(c.removed) <= keep]


def config_label(name):
    """Display label of a config or of the reference row."""
    if name == REFERENCE:
        return "saferl (reference)"
    return ALL_CONFIGS[name].label


def _spec_of(name):
    """The ``ArmSpec`` a config (or the reference) trains."""
    return get_arm(REFERENCE if name == REFERENCE else ALL_CONFIGS[name].arm)
