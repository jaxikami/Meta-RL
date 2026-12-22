# Meta-RL

The README and `docs/` are written for readers new to the project: plain words, terms defined in the README's glossary, no run history outside `docs/design_notes.md`.

- Python: `C:/Users/jaxi0/miniconda3/envs/work/python.exe` (the base env's torch is broken). Ruff: `<that python> -m ruff`.
- Check every change with `python tests/smoke_test.py` (~1 min, one process per `tests/checks_*.py` area, prints `ALL SMOKE CHECKS PASSED`; `python tests/smoke_test.py shield` runs one area).
- `five_reactor/` is a sub-study on `metarl` (five vessels, `PLANT_LAYOUT=five`, two from-scratch meta arms, a known mid-episode change; see its README). After changing `metarl`, also run `python five_reactor/smoke_test.py` (~1 min, prints `FIVE-REACTOR SMOKE PASSED`).

## Keep the plant's behaviour

- The plant (`metarl/env/{kinetics,disturbances,plant,plant_flows,step_events,safe}.py`, the constants at the top of `metarl/env/config.py`) and the shield (`metarl/apn/`) come from `../Fermentation-PPO`, so that both projects benchmark on one plant. They may be tidied here, but must give the same numbers.
- The smoke test enforces this (`check_parity_with_fermentation_ppo`): the files in `SAME_CODE` (`tests/helpers.py`) must have the same code, comments and imports aside; `plant.py` and `safe.py` are arranged differently, so both plants run side by side under every evaluation fault. Editing the code of a `SAME_CODE` file means moving it from the first check to the second.
- New behaviour belongs in `metarl/env/adapter.py` and `fault_tracking.py` (plant) or `metarl/agent/shield.py` (shield).
- Numba recompiles an edited `kinetics.py` (`fastmath`), and the first run can then be off by one ULP: run the check again before investigating.
- The raw-material penalty is ~0 (see `docs/design_notes.md`). Fixing it changes the reward.
- Changing a network shape, the observation layout or a reward-relevant constant invalidates every checkpoint in `policy/` (and the APN's KineticNet, `policy/apn_kinetic.pth`). Say so before doing it.

## Reference repositories

The global `process-control-rl` skill (`~/.claude/skills/process-control-rl`) distils REINFORCE-PSE, emedd33's tank-control thesis, InstaDeep's outer-value-function paper and awesome-metarl. How they bear on this project:

- **Baselines:** the benchmark is `saferl` vs `meta` only. There is no unconstrained-RL arm, and Fermentation-PPO's Standard PPO environment is not here. Neither arm has a classical baseline tuned on the reward. A scripted recipe exists only in the smoke test, and freeze-and-fine-tune is a cheaper adaptation baseline than the `meta` warm start.
- **Smoothness:** the reward already penalises flow-command changes. Report action smoothness next to violations in evaluations.
- **Outer value function:** not applicable as is. No hyperparameter is meta-learned (`gamma` is fixed; task inference is through z). It would matter only if a meta-learned discount or entropy target were added.
- **Literature:** the design follows PEARL and VariBAD. awesome-metarl has no safe or constrained meta-RL to compare against.

## Skills

`.claude/skills/{refactor,refactor-plan,ruff-recursive-fix,lean-comments}` are copied unchanged from github/awesome-copilot (MIT). Comments give a one-line reason. The measurements behind a setting go in `docs/design_notes.md`, not in the code; add an entry there when a setting changes.
