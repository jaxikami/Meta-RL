"""The three-reactor plant with central storage: Fermentation-PPO's environment.

Ported from Fermentation-PPO's ``envs/`` with only the import paths changed,
so Safe PPO and the arms here are benchmarked on one plant
(``tests/smoke_test.py`` steps both side by side when ../Fermentation-PPO is
present):

    kinetics      Numba kinetics and RK4 integrator          (envs/kinetics.py)
    disturbances  mid-episode faults and evaluation scenarios (envs/disturbances.py)
    plant         ``FermentationPlant``: the plant itself     (envs/plant.py)
    safe          ``FermentationEnv``: Lagrangian shaping     (envs/safe.py)
    config        their constants (envs/config.py), then this project's
                  observation offsets and task distribution

This project's own modules:

    layout        the flat observation / action layout and the stage mask
    faults        fault kind codes, aliases and selection presets
    mismatch      off-model rate laws and actuator characteristics
    pomdp         the sensor model of ``PLANT_POMDP=1``
    fault_tracking  which faults acted, the labels, alarms and probes
    adapter       ``PlantFermentationEnv``: the environment behind the
                  meta-RL interface (tasks, flat views, per-reactor ledger)
"""
