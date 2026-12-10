"""One closed-loop experiment = central allocation (Stages 1-3 + VCG) followed by
decentralized agent execution, evaluated with the agents' TRUE cost weights.

This is a function-based port of ``run_experiments.py`` from the April-2026 Monte Carlo
folders (``run_closed_loop_for_mu`` + ``experiment_E2_truth_vs_lie_cost``). The numerical
set-up (weights, bounds, solver options, cost evaluation) is unchanged.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from casadi import DM, diag, inf

from .agent import Agent
from .central_planner import CentralPlanner
from .dynamics import make_dynamics

# ----------------------------------------------------------------------------
# Fixed simulation constants (config.yaml of the April-2026 code)
# ----------------------------------------------------------------------------
DT = 0.1
TSIM = 30.0
TCENTRAL = 30.0
K = 50
RADIUS = 0.3
EPSILON_0, ALPHA, BETA, EPSILON_MIN, EPSILON_MAX = 1.0, 1500.0, 1.0, 1e-8, 0.7

Q_BASE = np.diag([22.5, 22, 60, 60])
QF_TRUE = 100 * np.diag([22.5, 22, 60, 60])
R_TRUE = 10 * np.diag([0.1, 0.1])  # = diag(1, 1)

X_LB = [-inf, -inf, -10.5, -10.5]
X_UB = [inf, inf, 10.5, 10.5]
U_LB = [-22.5, -22.5]
U_UB = [22.5, 22.5]

MISREPORT_FACTOR = 100.0  # lambda in the paper


@dataclass
class Scenario:
    x0s: list  # list of length-4 arrays
    goals: list  # list of length-4 arrays
    Q_factor: list | None = None  # per-agent scaling of Q (MC); None -> all ones
    landing_times: dict | None = None  # {agent_index: T_landing}; None -> 30 s for all
    variant: str = "P4"  # "P2" | "P3" | "P4"

    def __post_init__(self):
        self.x0s = [np.asarray(x, dtype=float) for x in self.x0s]
        self.goals = [np.asarray(g, dtype=float) for g in self.goals]
        n = len(self.x0s)
        if self.Q_factor is None:
            self.Q_factor = [1.0] * n
        self.Q_factor = np.asarray(self.Q_factor, dtype=float).flatten()

    @property
    def agent_no(self):
        return len(self.x0s)

    def true_weights(self):
        n = self.agent_no
        Q = [self.Q_factor[i] * Q_BASE for i in range(n)]
        Qf = [QF_TRUE] * n
        R = [R_TRUE] * n
        return [Q, Qf, R]

    def nominal_weights(self):
        n = self.agent_no
        return [
            [1 * diag([1, 1, 1, 1])] * n,
            [10 * diag([1, 1, 1, 1])] * n,
            [1 * np.diag([0.1, 0.1])] * n,
        ]


def misreported_weights(true_wts, liar_idx, factor=MISREPORT_FACTOR):
    """Agent ``liar_idx`` (0-based) reports (lambda Q, lambda Qf, lambda R)."""
    Qs, Qfs, Rs = [], [], []
    for i in range(len(true_wts[0])):
        Qi, Qfi, Ri = (true_wts[k][i].copy() for k in range(3))
        if i == liar_idx:
            Qi, Qfi, Ri = factor * Qi, factor * Qfi, factor * Ri
        Qs.append(Qi)
        Qfs.append(Qfi)
        Rs.append(Ri)
    return [Qs, Qfs, Rs]


def _pairwise_min_dist(trajs, tag, label):
    per_pair, global_min = {}, np.inf
    for i, j in combinations(range(len(trajs)), 2):
        ti, tj = np.asarray(trajs[i]), np.asarray(trajs[j])
        d = np.sqrt((ti[0] - tj[0]) ** 2 + (ti[1] - tj[1]) ** 2)
        dmin = float(np.min(d))
        per_pair[(i, j)] = dmin
        global_min = min(global_min, dmin)
        print(
            f"[{tag}] {label} min distance between agent{i + 1} and agent{j + 1}: {dmin:.5f}"
        )
    return global_min, per_pair


def run_closed_loop(
    sc: Scenario, posted_design_wts=None, tag="run", results_dir="results"
):
    """Central planning at t=0 with the *posted* weights, then one-shot decentralized
    execution by every agent with its TRUE weights. Returns metrics + raw outputs."""
    n = sc.agent_no
    nx, nu = len(sc.x0s[0]), 2
    true_wts = sc.true_weights()
    if posted_design_wts is None:
        posted_design_wts = true_wts
    bounds = [X_LB, X_UB, U_LB, U_UB]
    params = [ALPHA, BETA]
    F = make_dynamics(nx, nu, DT)

    agents = [
        Agent(
            f"agent{i + 1}",
            DM(sc.x0s[i]),
            DM(sc.goals[i]),
            F,
            [true_wts[0][i], true_wts[1][i], true_wts[2][i]],
            bounds,
            params,
            variant=sc.variant,
        )
        for i in range(n)
    ]

    mu_mode, mu_fixed = ("fixed", 0.5) if sc.variant == "P3" else ("opt", None)
    planner = CentralPlanner(
        sc.goals,
        RADIUS,
        nx,
        nu,
        K,
        np.round(TCENTRAL),
        DT,
        sc.nominal_weights(),
        posted_design_wts,
        bounds,
        F,
        EPSILON_0,
        EPSILON_MIN,
        EPSILON_MAX,
        mu_mode=mu_mode,
        mu_fixed=mu_fixed,
        variant=sc.variant,
        landing_times=sc.landing_times,
    )
    t = 0.0
    agent_states = [a.state for a in agents]
    agent_histories = [a.history for a in agents]
    t0 = time.perf_counter()
    plan_output = planner.plan(
        agent_states, agent_histories, t, save_dir=results_dir, exp_tag=tag
    )
    central_runtime_s = time.perf_counter() - t0
    print(f"[{tag}] ****Central Planning time: {central_runtime_s:.4f} seconds ****")
    print(
        f"[{tag}] VCG Payments:", {aid: plan_output[aid]["vcg"] for aid in plan_output}
    )

    # ---------------- decentralized execution ----------------
    t0 = time.perf_counter()
    for agent in agents:
        if agent.check_goal_reached():
            agent.update_state(agent.state)
            continue
        aid = int(agent.id.replace("agent", "")) - 1
        po = plan_output[aid]
        agent.set_epsilon(po["epsilon"])
        agent.set_vcg(po["vcg"], po["vcg_trunc"])
        vor = po["voronoi"]
        agent.set_halfspace_constraints(vor["A"], vor["b"], vor["time"])
        agent.set_spline(
            po["spline"]["x_vals"], po["spline"]["y_vals"], po["spline"]["knots"]
        )
        other_splines = [plan_output[j]["spline"] for j in plan_output if j != aid]
        u, X, _ = agent.solve_mpc(
            RADIUS,
            K,
            t,
            DT,
            TSIM,
            po["residual"],
            po["traj"],
            other_splines=other_splines,
            t_entry=po["entry_time_windows"],
        )
        for k in range(X.shape[1]):
            agent.update_state(X[:, k])
        for k in range(u.shape[1]):
            agent.control_history.append(u[:, k])
    agent_runtime_s = time.perf_counter() - t0
    print(f"[{tag}] ****Agent Planning time: {agent_runtime_s:.4f} seconds ****")

    central_trajs = [np.asarray(plan_output[i]["traj"]) for i in range(n)]
    agent_trajs = [np.hstack([x.full() for x in a.history]).squeeze() for a in agents]
    c_min, c_pairs = _pairwise_min_dist(central_trajs, tag, "Central")
    a_min, a_pairs = _pairwise_min_dist(agent_trajs, tag, "Agent")

    # ---------------- costs with TRUE weights (0.5-scaled quadratic, as in the code) ----------
    agent_costs, agent_vals, agent_utils, agent_payments = {}, {}, {}, {}
    for i, a in enumerate(agents):
        traj = agent_trajs[i]
        Us = np.hstack([u.full() for u in a.control_history]).squeeze()
        Qi, Qfi, Ri = true_wts[0][i], true_wts[1][i], true_wts[2][i]
        xg = np.asarray(sc.goals[i]).reshape(-1, 1)
        Es = traj[:, :-1] - xg
        lx = 0.5 * np.sum(Es * (Qi @ Es), axis=0)
        lu = 0.5 * np.sum(Us * (Ri @ Us), axis=0)
        eT = traj[:, -1] - xg.ravel()
        cost = float(lx.sum() + lu.sum() + 0.5 * (eT @ Qfi @ eT))
        pay = float(plan_output[i]["vcg"])
        agent_costs[a.id], agent_vals[a.id] = cost, -cost
        agent_payments[a.id], agent_utils[a.id] = pay, -cost - pay

    central_costs, central_vals, central_utils = {}, {}, {}
    for i, a in enumerate(agents):
        traj = central_trajs[i]
        control = np.asarray(plan_output[i]["control"])
        Qi, Qfi, Ri = true_wts[0][i], true_wts[1][i], true_wts[2][i]
        xg = np.asarray(sc.goals[i]).reshape(-1, 1)
        Es = traj[:, :-1] - xg
        lx = 0.5 * np.sum(Es * (Qi @ Es), axis=0)
        lu = 0.5 * np.sum(control * (Ri @ control), axis=0)
        eT = traj[:, -1] - xg.ravel()
        cost = float(lx.sum() + lu.sum() + 0.5 * (eT @ Qfi @ eT))
        pay = float(plan_output[i]["vcg"])
        central_costs[a.id], central_vals[a.id], central_utils[a.id] = (
            cost,
            -cost,
            -cost - pay,
        )

    print(f"[{tag}] Agent costs:", agent_costs)
    print(f"[{tag}] Agent payments:", agent_payments)
    return {
        "planner": planner,
        "agents": agents,
        "plan_output": plan_output,
        "agent_trajs": agent_trajs,
        "central_trajs": central_trajs,
        "central_time": np.asarray(plan_output[0]["time"]),
        "agent_costs": agent_costs,
        "agent_vals": agent_vals,
        "agent_utils": agent_utils,
        "agent_payments": agent_payments,
        "central_costs": central_costs,
        "central_vals": central_vals,
        "central_utils": central_utils,
        "central_runtime_s": central_runtime_s,
        "agent_runtime_s": agent_runtime_s,
        "central_min_pairwise_dist": c_min,
        "agent_min_pairwise_dist": a_min,
        "central_pairwise_mins": c_pairs,
        "agent_pairwise_mins": a_pairs,
    }


def to_jsonable(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [to_jsonable(v) for v in x]
    return x


SUMMARY_KEYS = [
    "agent_costs",
    "agent_vals",
    "agent_utils",
    "agent_payments",
    "central_costs",
    "central_vals",
    "central_utils",
    "central_runtime_s",
    "agent_runtime_s",
    "central_min_pairwise_dist",
    "agent_min_pairwise_dist",
    "central_pairwise_mins",
    "agent_pairwise_mins",
]


def truth_vs_lie(
    sc: Scenario,
    lieid: int,
    run_id=None,
    factor=MISREPORT_FACTOR,
    results_dir="results",
    return_raw=False,
):
    """Monte Carlo unit: (1) everyone truthful, (2) agent ``lieid`` (1-based) reports lambda*theta.
    Returns the same summary dict (same keys) as the April-2026 ``run_XXXX_summary.json``."""
    true_wts = sc.true_weights()
    res_truth = run_closed_loop(sc, true_wts, tag="E2_truth", results_dir=results_dir)
    res_lie = run_closed_loop(
        sc,
        misreported_weights(true_wts, lieid - 1, factor),
        tag="E2_lie",
        results_dir=results_dir,
    )
    summary = {
        "run_id": run_id,
        "variant": sc.variant,
        "start_state": to_jsonable(sc.x0s),
        "end_state": to_jsonable(sc.goals),
        "Q_factor": to_jsonable(sc.Q_factor),
        "lieid": int(lieid),
    }
    for pre, res in (("truth", res_truth), ("lie", res_lie)):
        for k in SUMMARY_KEYS:
            summary[f"{pre}_{k}"] = to_jsonable(res[k])
    if return_raw:
        return summary, res_truth, res_lie
    return summary
