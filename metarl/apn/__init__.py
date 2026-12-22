"""The shield: an action projection network (APN).

It predicts how close an action comes to each limit and moves the action just
enough to stay safe. docs/method.md explains it.

    apn          ``MultiHeadAPN``: one head per limit, and the correction
    kinetic      KineticNet, the network behind the learned heads
    adaptation   corrections made during an episode, from alarms and errors
    constants    limits, safety margins and file paths
    plant_sim    a fast copy of the plant that labels training data
    data, train  make KineticNet's training data; train it
    refiner      keeps KineticNet up to date while an agent trains
    validate     checks the shield against the real plant
    validation_plots   the figure of that check

The agent uses the shield through ``metarl/agent/shield.py``. The package
comes from the sister project Fermentation-PPO; the smoke test checks that the
code is still the same.
"""
