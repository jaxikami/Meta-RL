"""The PEARL meta-RL agent (SAC backbone) every arm runs.

    pearl       ``PEARLAgent``: construction
    acting      online posterior and action selection (``ActingMixin``)
    shield      the APN: projection, L3, KineticNet refresh (``ShieldMixin``)
    observer    the APN's nominal state estimate in POMDP mode
    windows     the update's sample: windows, z, history (``WindowMixin``)
    learning    the meta-gradient update (``LearningMixin``)
    checkpoint  save / load / warm start (``CheckpointMixin``)
    rollout_sync  CPU acting copies and worker payloads (``RolloutSyncMixin``)
    history     per-reactor GRU and cross-reactor attention
    trunk       the FiLM trunk the actor and critics share
    actor       the recurrent plant policy
    critic      the twin token Q networks
    inference   GRU context encoder, aux heads, the gate's detector
    replay      per-task replay with causal context windows
    common      devices, constants and small utilities
"""
