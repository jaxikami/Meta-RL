"""Delete every output trained before the APN's storage run-out head.

Run from the repository root (step 1 does):  python slurm_code/remove_stale.py
--dry-run lists what would be deleted and deletes nothing. Deletion is
permanent.

What is stale:
    apn_kinetic.pth       a KineticNet without the drain head (step 1 then
                          retrains it), and a dataset without the discharge
                          profile.
    agent checkpoints     one whose embedded KineticNet has no drain head:
                          trained against the old shield. One with no
                          KineticNet (an APN-off variant) is stale when
                          written before CUTOFF.
    logs and results      every file under results/ written before CUTOFF:
                          they come from the stale checkpoints. The ablation
                          skips a run whose record holds an evaluation, so a
                          stale record left in place would be reported as new.
    stale_pre_runout/     folders an earlier version of this script moved the
                          stale files into.

The checks read each file's content where they can, so re-running this after
the retrain leaves the new outputs in place.
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import argparse
import os
import shutil
import sys
from datetime import datetime, timezone

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np
import torch

# The production KineticNet with the run-out head was written at 21:04 EST on
# 2026-11-28; nothing before it was trained against the new shield.
CUTOFF = datetime(2026, 11, 29, 2, 0, tzinfo=timezone.utc).timestamp()
OLD_STALE_DIR = "stale_pre_runout"
POLICY_TREES = ("policy", os.path.join("five_reactor", "policy"))
RESULT_TREES = ("results", os.path.join("five_reactor", "results"))


def _files(tree):
    """Every file under ``tree``, outside an old stale folder."""
    for root, dirs, names in os.walk(tree):
        dirs[:] = [d for d in dirs if d != OLD_STALE_DIR]
        for name in names:
            yield os.path.join(root, name)


def _old_stale_dirs():
    for tree in POLICY_TREES + RESULT_TREES:
        for root, dirs, _ in os.walk(tree):
            if OLD_STALE_DIR in dirs:
                yield os.path.join(root, OLD_STALE_DIR)
            dirs[:] = [d for d in dirs if d != OLD_STALE_DIR]


def _kinetic_has_drain(state_dict):
    return any(k.startswith("drain_head.") for k in state_dict)


def _stale_checkpoint(path):
    """Why a .pth under policy/ is stale, or '' when it is current."""
    try:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:                    # unreadable: leave it, say so
        print(f"  [skip] {path}: unreadable ({exc.__class__.__name__})")
        return ""
    if not isinstance(ckpt, dict):
        return ""
    if os.path.basename(path) == "apn_kinetic.pth":
        sd = ckpt.get("state_dict", {})
        return "" if _kinetic_has_drain(sd) else "KineticNet without the drain head"
    if "apn_kinetic" in ckpt:
        return ("" if _kinetic_has_drain(ckpt["apn_kinetic"])
                else "trained against a KineticNet without the drain head")
    if "actor" in ckpt and os.path.getmtime(path) < CUTOFF:
        return "no KineticNet, written before the run-out head"
    return ""


def _stale_dataset(path):
    with np.load(path) as data:
        return "" if "drain" in data.files else "dataset without the discharge profile"


def find_stale():
    """(path, reason) for every stale file or old stale folder."""
    out = [(d, "folder of stale files moved aside earlier") for d in _old_stale_dirs()]
    for tree in POLICY_TREES:
        for path in _files(tree):
            if path.endswith(".pth"):
                reason = _stale_checkpoint(path)
            elif os.path.basename(path) == "apn_kinetic_data.npz":
                reason = _stale_dataset(path)
            else:
                reason = ""
            if reason:
                out.append((path, reason))
    for tree in RESULT_TREES:
        for path in _files(tree):
            if os.path.getmtime(path) < CUTOFF:
                out.append((path, "result written before the run-out head"))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="list, delete nothing")
    args = parser.parse_args(argv)
    stale = find_stale()
    if not stale:
        print("[stale] nothing stale")
        return 0
    verb = "would delete" if args.dry_run else "deleting"
    print(f"[stale] {verb} {len(stale)} item(s):")
    for path, reason in stale:
        print(f"  {path}  ({reason})")
        if args.dry_run:
            continue
        if os.path.isdir(path):
            shutil.rmtree(path)
        else:
            os.remove(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
