"""Trajectories of both arms on one evaluation task: schedule and control charts.

For each scenario, one task of ``evaluate``'s pool is replayed for saferl
(CERL) and meta (meta-RL) exactly as ``evaluate`` scored it: the same task and
faults, the selected checkpoints, the shared shield, deterministic actions,
from the start (``scenario_rollouts`` guarantees its branched rows equal this
run). One figure per scenario:

    schedule        each reactor's stage over the episode (Gantt), one lane per
                    arm, with the fault onsets
    storage tank    level against the underflow limit and the usable capacity
    heat load       the plant's peak CO2 evolution per decision, against the
                    cooling cap
    on-spec ethanol cumulative, released in lots
    burden          cumulative violation burden B (limit-hours; ends at the
                    episode's reported B)
    meta-RL gate    how far meta's correction is open, over the hours the
                    fault is visible

Which task: eval.json's paired net-production gap, meta - saferl, per task.
``pick="median"`` (default) takes the task whose gap is the scenario's
median, so the figure shows a typical episode; "best" and "worst" take the
extremes. Without scenario names, the three scenarios with the largest mean
gap are drawn. The figure's title states the choice, and each arm's replayed
Pi is checked against eval.json's.

Usage (needs eval.json and the checkpoints of a finished run):
    python -m metarl plot_trajectories [scenario ...]
    PLANT_TRAJ_PICK=best python -m metarl plot_trajectories leak_extreme
"""

# ─── Standard Library ─────────────────────────────────────────────────────────
import json
import os

# ─── Third-Party ──────────────────────────────────────────────────────────────
import numpy as np

# ─── Local ────────────────────────────────────────────────────────────────────
from metarl.env.config import N_REACTORS
from metarl.training.arms import (ARM_ORDER, ARMS, _build_agent,
                                  _load_preferring_best, arm_paths)
from metarl.training.config import (DEPTH_CONSTRAINTS, EVAL_EPISODES,
                                    EVAL_Z_MODE, LOG_DIR, SEED)
from metarl.training.evaluate import (_share_shield, eval_scenarios,
                                      eval_task_pools)
from metarl.training.plots import (ARM_COLORS, PLOT_GRID, PLOT_INK, PLOT_INK2,
                                   PLOT_NEUTRAL, PLOT_SURFACE, _pyplot,
                                   _savefig, scenario_label)
from metarl.training.rollouts import _advance, _episode_metrics, _start_episode
from metarl.training.tasks import (as_fault_schedule, make_arm_env,
                                   seed_everything)

ARM_NAMES = {"saferl": "CERL", "meta": "meta-RL"}
# The recipe's stages in order. Inoculum to unload take four categorical
# slots in an order that passes the palette checks (adjacent CVD and normal
# vision); clean-up, when the reactor makes nothing, is the neutral.
STAGES = (("inoculum", "#eb6834"), ("fed-batch", "#6250d6"), ("batch", "#eda100"),
          ("unload", "#008300"), ("clean-up", PLOT_NEUTRAL))
DEFAULT_SCENARIOS = 3
PICKS = ("median", "best", "worst")


def _record(env, agent, task, dist, index):
    """One deterministic episode with the plant state after every decision.

    Returns:
        (ep accumulator from rollouts, list of per-step dicts, episode metrics).
    """
    steps = []

    def rec(env, info):
        depth = info.get("violation_depth_sum", {})
        steps.append({
            "t": int(env.time_step_count),
            "S": float(env.S_mass),
            "S_min": float(env.S_min),
            "S_cap": float(env.S_max * getattr(env, "_storage_cap_mult", 1.0)),
            "heat": float(info["heat_load_peak"]),
            "heat_cap": float(env.max_heat_load * getattr(env, "_cooling_cap_mult", 1.0)),
            "on_spec": float(info.get("on_spec_ethanol", np.nan)),
            "burden": float(sum(float(depth.get(c, depth.get(str(c), 0.0)))
                                for c in DEPTH_CONSTRAINTS)),
            "M": np.asarray(env.M, dtype=float).tolist(),
        })

    # As evaluate's rollouts act: the posterior mean, not a sample.
    prev_mode, agent.z_mode = agent.z_mode, EVAL_Z_MODE
    try:
        ep = _start_episode(env, agent, task, dist, index)
        _advance(env, agent, ep, recorder=rec)
        return ep, steps, _episode_metrics(env, agent, ep)
    finally:
        agent.z_mode = prev_mode


def _paired_gaps(results, scenario):
    """Per-task Pi gap meta - saferl in eval.json, or None if missing."""
    res = results.get(scenario, {})
    a = res.get("meta", {}).get("score_per_ep")
    b = res.get("saferl", {}).get("score_per_ep")
    if not a or not b:
        return None
    return np.asarray(a, dtype=float) - np.asarray(b, dtype=float)


def _pick_task(gaps, pick):
    if pick == "best":
        return int(np.argmax(gaps))
    if pick == "worst":
        return int(np.argmin(gaps))
    return int(np.argmin(np.abs(gaps - np.median(gaps))))


def _default_scenarios(results, n=DEFAULT_SCENARIOS):
    """The ``n`` scenarios with the largest mean paired Pi gap meta - saferl."""
    gaps = {s: _paired_gaps(results, s) for s in results}
    ranked = sorted((g.mean(), s) for s, g in gaps.items() if g is not None)
    return [s for _, s in ranked[::-1][:n]]


def _stage_bars(ep, horizon):
    """Per reactor: [(stage, start h, length h), ...] from the decision log."""
    t = np.asarray(ep["t_traj"], dtype=float)
    st = np.asarray(ep["stage_traj"], dtype=int)              # [T, N]
    ends = np.append(t[1:], horizon)
    out = []
    for r in range(st.shape[1]):
        bars, start = [], 0
        for k in range(1, len(t) + 1):
            if k == len(t) or st[k, r] != st[start, r]:
                bars.append((int(st[start, r]), t[start], ends[k - 1] - t[start]))
                start = k
        out.append(bars)
    return out


def _fault_window(sched, horizon):
    """(onset, end) of every scheduled fault, in hours, and its reactor."""
    return [(d["onset"], d["end"] if d["end"] is not None else horizon, d["reactor"], d["kind"])
            for d in sched]


def _style(ax):
    ax.set_facecolor(PLOT_SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(PLOT_GRID)
    ax.tick_params(colors=PLOT_INK2, labelsize=8)
    ax.grid(axis="y", color=PLOT_GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def plot_scenario(name, runs, faults, horizon, title):
    """One scenario's figure from both arms' recorded episodes."""
    plt = _pyplot("trajectories")
    if plt is None:
        return
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(10.0, 12.5), facecolor=PLOT_SURFACE)
    gs = fig.add_gridspec(6, 1, height_ratios=[2.2, 1, 1, 1, 1, 0.8], hspace=0.38)
    axes = [fig.add_subplot(gs[0])]
    axes += [fig.add_subplot(gs[i], sharex=axes[0]) for i in range(1, 6)]
    for ax in axes:
        _style(ax)

    # Schedule: one lane per (reactor, arm), CERL above meta-RL.
    ax = axes[0]
    lanes, labels = [], []
    for r in range(N_REACTORS):
        for arm in ARM_ORDER:
            lanes.append((r, arm))
            labels.append(f"R{r + 1} {ARM_NAMES[arm]}")
    for y, (r, arm) in enumerate(lanes[::-1]):
        for stage, x0, w in runs[arm]["bars"][r]:
            # A 2 px gap between consecutive stage bars, in hours.
            ax.broken_barh([(x0, max(w - 0.8, 0.1))], (y - 0.36, 0.72),
                           facecolors=STAGES[stage][1], edgecolor="none")
    ax.set_yticks(range(len(lanes)), labels[::-1], fontsize=8, color=PLOT_INK)
    ax.set_ylim(-0.7, len(lanes) - 0.3)
    ax.grid(False)
    for r in range(1, N_REACTORS):
        ax.axhline(r * len(ARM_ORDER) - 0.5, color=PLOT_GRID, linewidth=0.8)
    ax.legend(handles=[Patch(color=c, label=s) for s, c in STAGES], ncol=5, fontsize=8,
              frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0))
    ax.set_title("Schedule", loc="left", fontsize=10, color=PLOT_INK, pad=22)

    # Control charts: both arms, the limits in neutral dashes.
    series = (
        (axes[1], "S", 1e-3, "Storage tank (t)", (("S_min", "underflow limit"),
                                                 ("S_cap", "usable capacity"))),
        (axes[2], "heat", 1.0, "Heat load (kg CO$_2$/h)", (("heat_cap", "cooling cap"),)),
        (axes[3], "on_spec", 1e-6, "On-spec ethanol, cumulative (kt)", ()),
        (axes[4], "burden", None, "Violation burden B, cumulative (limit-h)", ()),
    )
    for ax, key, scale, ylabel, limits in series:
        for arm in ARM_ORDER:
            steps = runs[arm]["steps"]
            t = [s["t"] for s in steps]
            y = np.asarray([s[key] for s in steps], dtype=float)
            if key == "burden":
                y = np.cumsum(y)
            elif scale is not None:
                y = y * scale
            # CERL wider underneath: before the fault, and while the gate
            # is closed, meta-RL acts as CERL and the lines coincide.
            ax.plot(t, y, color=ARM_COLORS[arm], label=ARM_NAMES[arm],
                    linewidth=3.4 if arm == "saferl" else 1.6)
        ref = runs[ARM_ORDER[0]]["steps"]
        for lim, lab in limits:
            vals = np.asarray([s[lim] for s in ref]) * (scale or 1.0)
            ax.plot([s["t"] for s in ref], vals, color=PLOT_INK2, linewidth=1.0,
                    linestyle=(0, (4, 3)))
            ax.annotate(lab, (ref[-1]["t"], vals[-1]), xytext=(4, 0), textcoords="offset points",
                        fontsize=7.5, color=PLOT_INK2, va="center")
        ax.set_title(ylabel, loc="left", fontsize=9.5, color=PLOT_INK)
    axes[1].legend(fontsize=8, frameon=False, loc="lower right", ncol=2,
                   bbox_to_anchor=(1.0, 1.0))
    axes[4].text(1.01, 0.5, "\n".join(f"{ARM_NAMES[arm]}: B = {runs[arm]['metrics']['burden']:.3g}"
                                      for arm in ARM_ORDER),
                 transform=axes[4].transAxes, fontsize=7.5, color=PLOT_INK2, va="center")

    # meta-RL's gate over the decisions, with the hours the fault is visible.
    ax = axes[5]
    ep = runs["meta"]["ep"]
    gate = np.asarray([np.nan if g is None else float(np.mean(g)) for g in ep["gate_traj"]])
    t = np.asarray(ep["t_traj"], dtype=float)
    visible = np.asarray(ep["label_traj"], dtype=bool)
    ax.fill_between(t, 0, 1, where=visible, step="post", color=PLOT_GRID, linewidth=0,
                    label="fault visible")
    ax.step(t, gate, where="post", color=ARM_COLORS["meta"], linewidth=2.0, label="gate opening")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=8, frameon=False, loc="upper left", ncol=2)
    ax.set_title("meta-RL adaptation gate", loc="left", fontsize=9.5, color=PLOT_INK)
    ax.set_xlabel("time (h)", fontsize=9, color=PLOT_INK2)
    ax.set_xlim(0, horizon)

    for onset, end, reactor, kind in faults:
        for a in axes:
            a.axvline(onset, color=PLOT_INK, linewidth=1.0, linestyle=(0, (2, 2)))
        where = "plant" if reactor is None else f"R{int(reactor) + 1}"
        axes[0].annotate(f"{kind} ({where})", (onset, len(lanes) - 0.3), xytext=(3, 2),
                         textcoords="offset points", fontsize=7.5, color=PLOT_INK)
    for a in axes[:-1]:
        plt.setp(a.get_xticklabels(), visible=False)
    fig.subplots_adjust(top=0.9, bottom=0.05, left=0.12, right=0.86)
    fig.suptitle(title, x=0.12, y=0.975, ha="left", fontsize=10.5, color=PLOT_INK,
                 fontweight="bold")
    _savefig(fig, f"trajectory_{name}")


def plot_trajectories(scenarios=None, pick=None):
    """Replay and draw each scenario's chosen task for both arms.

    Args:
        scenarios: eval.json scenario names; None draws the
            ``DEFAULT_SCENARIOS`` with the largest mean gap.
        pick: "median" (default; ``PLANT_TRAJ_PICK``), "best" or "worst".
    """
    pick = pick or os.environ.get("PLANT_TRAJ_PICK", "median")
    if pick not in PICKS:
        raise SystemExit(f"pick must be one of {', '.join(PICKS)}, got {pick!r}")
    path = os.path.join(LOG_DIR, "eval.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} not found: run python -m metarl evaluate first")
    with open(path) as f:
        results = json.load(f)
    scenarios = list(scenarios or _default_scenarios(results))

    seed_everything(SEED)
    envs, agents = {}, {}
    for arm in ARM_ORDER:
        spec = ARMS[arm]
        envs[arm] = make_arm_env(spec)
        agents[arm] = _build_agent(envs[arm], spec)
        final_path, best_path = arm_paths(spec)
        _load_preferring_best(agents[arm], best_path, final_path, arm)
    _share_shield(agents)
    env0 = envs[ARM_ORDER[-1]]
    horizon = int(env0.max_steps)
    pools = eval_scenarios(*eval_task_pools(EVAL_EPISODES), horizon // 2, horizon)

    record = {}
    for name in scenarios:
        if name not in pools:
            print(f"[trajectories] unknown scenario {name!r}; skipped")
            continue
        gaps = _paired_gaps(results, name)
        if gaps is None:
            print(f"[trajectories] {name}: no per-task scores in eval.json; skipped")
            continue
        k = _pick_task(gaps, pick)
        sc = pools[name]
        sched = as_fault_schedule(sc["dist"], k) if sc["dist"] else []
        runs = {}
        for arm in ARM_ORDER:
            ep, steps, metrics = _record(envs[arm], agents[arm], sc["tasks"][k], sc["dist"], k)
            runs[arm] = {"ep": ep, "steps": steps, "metrics": metrics,
                         "bars": _stage_bars(ep, horizon)}
            ref = results[name][arm]["score_per_ep"][k]
            ok = abs(metrics["score"] - ref) <= 1e-6 * max(1.0, abs(ref))
            print(f"[trajectories] {name} task {k} {arm}: Pi {metrics['score']:.4e} "
                  f"(eval.json {ref:.4e}{'' if ok else ', MISMATCH'})")
        on_spec = results[name]["saferl"].get("on_spec_ethanol_per_ep", [np.nan])[k]
        rel = gaps[k] / on_spec if on_spec else np.nan
        title = (f"{scenario_label(name)}: task {k}, the {pick} paired gap of {len(gaps)}\n"
                 f"meta-RL - CERL net production {gaps[k] / 1e3:+,.1f} t ({100 * rel:+.2f}% of "
                 f"CERL's on-spec ethanol); scenario median {np.median(gaps) / 1e3:+,.1f} t")
        plot_scenario(name, runs, _fault_window(sched, horizon), horizon, title)
        record[name] = {
            "task": k, "pick": pick, "gap": float(gaps[k]),
            "faults": [list(f) for f in _fault_window(sched, horizon)],
            "arms": {arm: {"metrics": {m: runs[arm]["metrics"][m]
                                       for m in ("score", "burden", "on_spec_ethanol",
                                                 "violations")},
                           "steps": runs[arm]["steps"],
                           "stages": np.asarray(runs[arm]["ep"]["stage_traj"]).tolist(),
                           "decision_t": runs[arm]["ep"]["t_traj"],
                           "gate": [None if g is None else float(np.mean(g))
                                    for g in runs[arm]["ep"]["gate_traj"]]}
                     for arm in ARM_ORDER}}
        print(f"[trajectories] wrote trajectory_{name}.png")
    os.makedirs(LOG_DIR, exist_ok=True)
    out = os.path.join(LOG_DIR, f"trajectories_{pick}.json")
    with open(out, "w") as f:
        json.dump(record, f, default=float)
    print(f"[trajectories] data in {out}")
    return record
