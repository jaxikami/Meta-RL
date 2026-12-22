"""The controller. ``PEARLAgent`` (pearl.py) puts these parts together.

    acting        choose an action; update z after every step
    shield        apply the safety layer (``metarl/apn``)
    learning      one training update
    windows       the training data of one update
    replay        the store of past steps
    checkpoint    save, load, start from another arm
    rollout_sync  copies of the networks for the CPU and the workers

    actor         the network that chooses actions
    critic        the networks that rate actions (training only)
    history       memory of each reactor's past, read by both
    trunk         hidden layers that z can modulate (FiLM)
    inference     the encoder that computes z, the gate, training-only heads

    observer      the shield's estimate of a partly hidden plant
    common        network sizes, devices, small helpers
"""
