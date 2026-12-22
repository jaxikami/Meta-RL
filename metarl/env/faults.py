"""A number for every fault kind (0: no fault).

The fault-kind classifier's classes, and what ``fault_kind()`` reports. What
each kind does to the plant is in ``disturbances.py``.
"""

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.disturbances import VALID_DISTURBANCES

DISTURBANCE_INDEX_MAP = {i + 1: k for i, k in enumerate(VALID_DISTURBANCES)}
DISTURBANCE_KIND_INDEX = {k: i for i, k in DISTURBANCE_INDEX_MAP.items()}
N_DISTURBANCE_KINDS = len(DISTURBANCE_INDEX_MAP)
