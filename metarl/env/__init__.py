"""The simulated plant.

    adapter         ``PlantFermentationEnv``, the plant as the agent sees it;
                    start here
    config          sizes and constants, and the plant parameters that vary
                    between episodes ("tasks")
    layout          which number in the observation and the action is what

    plant           state, observation, stage mask and the steps
    plant_flows     what moves in one hour: feeds, discharges, stages
    kinetics        the chemistry
    step_events     records of one hour: flows and broken limits
    safe            limits and what breaking them costs

    disturbances    the faults and what they do
    faults          a number for every fault kind
    fault_tracking  which faults have acted (training labels, alarms)
    mismatch        plants that differ from the model
    pomdp           realistic sensors (``PLANT_POMDP=1``)

The plant comes from the sister project Fermentation-PPO; the smoke test
checks that both still behave the same.
"""
