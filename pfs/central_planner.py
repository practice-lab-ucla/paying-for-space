# Central planner for "Paying for Space" (CDC 2026).
# Consolidated from the April-2026 Monte Carlo code folders:
#   bilevel_optv3_MC (P4), bilevel_optv3_baseline0MC (P3), bilevel_optv3_baselineStage1MC (P2).
# The numerical code is kept verbatim; the only behavioural switches are
#   variant   : "P4" (default) | "P3" | "P2"  (see README, Ablation study)
#   landing_times : optional {global_agent_index: T_landing [s]}; default = 30 s for all agents
#                   (the value used in every Monte Carlo run).

import cvxpy as cp
import numpy as np
from casadi import DM, Opti, horzcat, vertcat

from .utils import add_obstacle_avoidance_constraint


class CentralPlanner:
    def __init__(
        self,
        goals,
        radius,
        nx,
        nu,
        K,
        Tsim,
        dt,
        design_wts_nom,
        design_wts,
        bounds,
        F,
        epsilon_i,
        epsilon_min,
        epsilon_max,
        mu_mode="opt",
        mu_fixed=None,
        variant="P4",
        landing_times=None,
        default_landing_time=30,
    ):
        if variant not in ("P2", "P3", "P4"):
            raise ValueError(f"unknown variant {variant!r}")
        self.variant = variant
        self.landing_times = landing_times
        self.default_landing_time = default_landing_time

        self.goals = goals
        self.radius = radius
        self.nx = nx
        self.nu = nu
        self.K = K
        self.F = F
        self.Tsim = Tsim
        self.dt = dt
        self.last_out_traj = None
        self.last_out_control = None
        self.last_vcg_payments = None
        self.last_coeff = None
        self.last_residual = None
        self.last_time_eval = None
        self.last_epsilon = None
        self.last_voronoi = None
        self.last_full_cost = None
        self.last_mu = None
        self.design_wts = design_wts
        self.design_wts_nom = design_wts_nom
        self.bounds = bounds
        self.epsilon_i = epsilon_i
        self.epsilon_min = epsilon_min
        self.epsilon_max = epsilon_max
        self.mu_mode = mu_mode  # "opt" or "fixed"
        self.mu_fixed = mu_fixed  # scalar in [0,1] when using "fixed"
        self.last_entry_time_windows = None
        # default: place plots in ./results unless changed from run_experiments
        self.output_dir = getattr(self, "output_dir", "results")
        # optional short tag for this experiment (set by run_experiments)
        self.exp_tag = getattr(self, "exp_tag", None)

    def compute_crossing_times_cvxpy(
        self,
        active_indices,
        p_start_list,
        p_wp,
        T_min_list,
        T_max_list,
        T_pref,
        order_pairs=None,
        delta_sep=0.5,
        w_pref=None,
        solver_opts=None,
    ):
        """
        Small convex QP (cvxpy) returning continuous crossing times T_sol (seconds).
        Inputs are lists aligned with active_indices (length m).
        order_pairs: list of (i_local, j_local) requiring T_i + delta_sep <= T_j.
        Returns (T_sol_array, success_bool).
        """
        m = len(active_indices)
        if m == 0:
            return np.array([]), True

        if w_pref is None:
            w_pref = np.ones(m)

        # preferred times default: straight-line / nominal speed guess (if T_pref not provided)
        if T_pref is None:
            T_pref = np.zeros(m)
            v_ref = 1.0
            for idx in range(m):
                d = np.linalg.norm(np.asarray(p_wp) - np.asarray(p_start_list[idx]))
                T_pref[idx] = d / max(1e-3, v_ref)

        T = cp.Variable(m)

        # Quadratic objective: sum w_i (T_i - T_pref_i)^2
        W = np.array(w_pref).reshape((m,))
        obj = cp.sum(cp.multiply(W, cp.square(T - T_pref)))

        cons = []
        for i in range(m):
            cons += [T[i] >= float(T_min_list[i])]
            cons += [T[i] <= float(T_max_list[i])]

        if order_pairs is not None:
            for i_local, j_local in order_pairs:
                cons += [T[i_local] + float(delta_sep) <= T[j_local]]

        prob = cp.Problem(cp.Minimize(obj), cons)

        try:
            prob.solve(solver=cp.OSQP, **(solver_opts or {"verbose": False}))
        except Exception:
            try:
                prob.solve(**(solver_opts or {"verbose": False}))
            except Exception as e:
                print("[compute_crossing_times_cvxpy] solver failed:", e)
                return None, False

        if T.value is None:
            return None, False

        T_sol = np.array(T.value).reshape((m,))
        # clamp numerical violations
        for i in range(m):
            T_sol[i] = float(max(T_min_list[i], min(T_max_list[i], T_sol[i])))
        return T_sol, True

    def compute_entry_time_map(self, active_indices, T_pref, agent_states):
        """
        Returns entry_time_map: {global_agent_index : T_i}
        Priority based on self.Q_reported.
        """

        # waypoint
        p_wp = p_wp = np.array([4, 0])  # np.array(self.goals[active_indices[0]][:2])

        # start positions
        p_start_list = [np.array(agent_states[i][:2]) for i in active_indices]

        # Tmin/Tmax (simple distance-based)
        T_min = []
        T_max = []

        for idx in range(len(active_indices)):
            tmin = 0.1  # d / v_nom
            T_min.append(tmin)
            T_max.append(tmin + 5.0)

        # Priority from Q_reported (higher → earlier)
        Q_all, Qf_all, R_all = self.design_wts
        Q = [Q_all[i] for i in active_indices]
        scores = [(i, Q[i][0][0]) for i in range(len(active_indices))]
        scores.sort(key=lambda x: -x[1])
        order = [s[0] for s in scores]

        order_pairs = [(order[k], order[k + 1]) for k in range(len(order) - 1)]

        # Solve QP
        T_sol, _ = self.compute_crossing_times_cvxpy(
            active_indices,
            p_start_list,
            p_wp,
            T_min,
            T_max,
            T_pref,
            order_pairs=order_pairs,
            delta_sep=0.3,
        )
        for i, j in enumerate(active_indices):
            if self.landing_times is None:
                T_sol[i] = (
                    self.default_landing_time
                )  # Monte Carlo setting (30 s for every agent)
            else:
                T_sol[i] = self.landing_times[j]  # nominal / scalability setting
        return {active_indices[i]: float(T_sol[i]) for i in range(len(active_indices))}

    def is_agent_done(self, state, goal, tol=1e-2):
        return np.linalg.norm(state - goal) < tol

    # ----------------- NEW PRIVATE HELPERS -----------------

    # Paper-style version (Fig. 3), taken verbatim from bilevel_optv1/central_planner.py

    # ----------------- END NEW HELPERS -----------------

    def plan(
        self, agent_states, agent_histories, curr_time, save_dir=None, exp_tag=None
    ):
        if save_dir is not None:
            self.output_dir = save_dir
        if exp_tag is not None:
            self.exp_tag = exp_tag

        active_indices = []
        active_states = []
        active_goals = []

        # === Initialize parameters for Central planner ===
        Tsim = self.Tsim
        dt = self.dt
        t_span = [0, Tsim + dt]
        t_eval = np.arange(*t_span, dt) + curr_time
        for i, (state, goal) in enumerate(zip(agent_states, self.goals)):
            if not self.is_agent_done(state, goal):
                active_indices.append(i)
                active_states.append(state)
                active_goals.append(goal)

        agent_no = len(active_indices)
        # Compute Weighted Voronoi Regions at each time step
        weighted_voronoi_coeffs = {}

        if agent_no == 0:
            print(
                "[Planner] All agents have reached their goals. Reusing last results."
            )
            results = {}
            for i in range(len(self.goals)):
                last_state = np.array(agent_states[i])
                knots = list(t_eval)  # list(self.last_time_eval[i])
                vcg_i = 0.0
                epsilon_bar_i = self.epsilon_max
                weighted_voronoi_coeffs[i] = {"A": [], "b": [], "time": []}
                results[i] = {
                    "traj": np.tile(
                        last_state.reshape(self.nx, 1), (1, len(knots) + 1)
                    ),
                    "control": np.tile(np.zeros((self.nu, 1)), (1, len(knots))),
                    "vcg": vcg_i,
                    "vcg_trunc": 0.0,
                    "epsilon": epsilon_bar_i,
                    "time": knots,
                    "spline": {
                        "x_vals": [float(last_state[0])] * len(knots),
                        "y_vals": [float(last_state[1])] * len(knots),
                        "knots": knots,
                    },
                    "residual": 0.0,
                    "voronoi": weighted_voronoi_coeffs[i],
                    "full_cost": 0.0,
                    "mu": 0.0,
                    "entry_time_windows": 0.0,
                }
            self.last_out_traj = [results[i]["traj"] for i in sorted(results.keys())]
            self.last_out_control = [
                results[i]["control"] for i in sorted(results.keys())
            ]
            self.last_vcg_payments = [results[i]["vcg"] for i in sorted(results.keys())]
            self.last_vcg_trunc = [
                results[i]["vcg_trunc"] for i in sorted(results.keys())
            ]
            self.last_epsilon = [results[i]["epsilon"] for i in sorted(results.keys())]
            self.last_coeff = [results[i]["spline"] for i in sorted(results.keys())]
            self.last_time_eval = [results[i]["time"] for i in sorted(results.keys())]
            self.last_residual = [
                results[i]["residual"] for i in sorted(results.keys())
            ]
            self.last_voronoi = [results[i]["voronoi"] for i in sorted(results.keys())]
            self.last_full_cost = [
                results[i]["full_cost"] for i in sorted(results.keys())
            ]
            self.last_mu = [results[i]["mu"] for i in sorted(results.keys())]
            self.last_entry_time_windows = [
                results[i]["entry_time_windows"] for i in sorted(results.keys())
            ]
            return results

        Tref = None
        entry_time_map = self.compute_entry_time_map(active_indices, Tref, agent_states)

        trajectories_full, full_costs, controls_full, Xref_stage2 = (
            self.run_ocp_simulation(
                agent_states,
                self.goals,
                active_indices,
                t_eval,
                entry_time_windows=entry_time_map,
            )
        )
        # self.plot_trajectories_with_refs(
        # )

        voronoi_wts = np.zeros(len(active_indices))
        for k, t in enumerate(t_eval):
            positions = np.array([traj[:2, k] for traj in trajectories_full])
            A_list, b_list = self.compute_weighted_voronoi_v2(positions, voronoi_wts, t)
            for idx, agent_idx in enumerate(active_indices):
                if agent_idx not in weighted_voronoi_coeffs:
                    weighted_voronoi_coeffs[agent_idx] = {"A": [], "b": [], "time": []}
                weighted_voronoi_coeffs[agent_idx]["A"].append(A_list[idx])
                weighted_voronoi_coeffs[agent_idx]["b"].append(b_list[idx])
                weighted_voronoi_coeffs[agent_idx]["time"].append(t)

        pp = 0

        trajectories_full_hs, full_costs_hs, controls_hs, mu, b_list_mod, A_opt = (
            self.run_ocp_simulation_halfspace(
                trajectories_full,
                agent_states,
                self.goals,
                weighted_voronoi_coeffs,
                active_indices,
                t_eval,
                pp,
                Xref_stage2,
                entry_time_windows=entry_time_map,
                dt=self.dt,
            )
        )

        # self.plot_trajectories_with_refs(
        # )

        # self.animate_central_plan(
        # )

        # %%%%%%%% Added after  optimizing A matrix in halfspace solver %%%%%%%%
        for k, t in enumerate(t_eval):
            for idx, agent_idx in enumerate(active_indices):
                weighted_voronoi_coeffs[agent_idx]["A"][k] = A_opt[idx][k]

        ##################################################################
        # New: time-gradient XY plot saved uniquely per experiment
        # try:
        #     self.plot_trajectories_time_gradient(
        #         trajectories_full,
        #     )
        # except Exception as e:

        # try:
        #     self.compare_stage1_stage2(
        #     )
        # except Exception as e:

        # ---------- NEW: nicer 3D halfspace + traj visualization ----------
        # self.plot_halfspaces_and_trajectories_3d(
        # )

        #     self.plot_agent_halfspaces_3d1(
        #     )

        # ---------- end 3D halfspace visualization ----------

        ##################################################################

        # === Compute VCG payments ===
        vcg_payments = []
        vcg_trunc = []

        if agent_no > 1:
            epsilon_safe = []
            r = self.radius
            for i, idxi in enumerate(active_indices):
                print(f"\n[VCG] Evaluating payment for Agent {i + 1}...")
                keep = [idxj for idxj in active_indices if idxj != idxi]
                Trefi = None
                entry_time_map_minus = self.compute_entry_time_map(
                    keep, Trefi, agent_states
                )

                (
                    trajectories_minus_full,
                    full_minus_costs,
                    controls_minus_full,
                    Xref_stage2_minus,
                ) = self.run_ocp_simulation(
                    agent_states,
                    self.goals,
                    keep,
                    t_eval,
                    entry_time_windows=entry_time_map_minus,
                )

                weighted_voronoi_coeffs_minus = {}
                for k, t in enumerate(t_eval):
                    positions_minus = np.array(
                        [traj[:2, k] for traj in trajectories_minus_full]
                    )  # traj_full_ref])
                    voronoi_wts_minus = np.zeros(len(keep))
                    A_list_minus, b_list_minus = self.compute_weighted_voronoi_v2(
                        positions_minus, voronoi_wts_minus, t
                    )
                    for idx, agent_idx in enumerate(keep):
                        if agent_idx not in weighted_voronoi_coeffs_minus:
                            weighted_voronoi_coeffs_minus[agent_idx] = {
                                "A": [],
                                "b": [],
                                "time": [],
                            }
                        weighted_voronoi_coeffs_minus[agent_idx]["A"].append(
                            A_list_minus[idx]
                        )
                        weighted_voronoi_coeffs_minus[agent_idx]["b"].append(
                            b_list_minus[idx]
                        )
                        weighted_voronoi_coeffs_minus[agent_idx]["time"].append(t)

                (
                    trajectories_minus_i_hs,
                    cost_minus_i_hs,
                    controls_minus_hs,
                    mu_minus,
                    b_list_mod_minus,
                    A_list_mod_minus,
                ) = self.run_ocp_simulation_halfspace(
                    trajectories_minus_full,
                    agent_states,
                    self.goals,
                    weighted_voronoi_coeffs_minus,
                    keep,
                    t_eval,
                    pp,
                    Xref_stage2_minus,
                    entry_time_windows=entry_time_map_minus,
                    dt=self.dt,
                )

                # P2 (Stage-1 only): payments are computed from the exact Stage-1 solution.
                full_costs_np = np.array(
                    full_costs if self.variant == "P2" else full_costs_hs
                )
                # costs when agent i is removed (sum of remaining agents' costs)
                C_all = float(np.sum(full_costs_np))  # total cost with all agents
                c_i = float(full_costs_np[i])  # agent i's own cost in the full solution

                # cost_with_i should be OTHERs' cost when i is present:
                cost_with_i = C_all - c_i  # = sum of others' costs in the full run

                # cost_without_i should be total cost when i removed (others re-optimized):
                cost_without_i = float(
                    np.sum(
                        full_minus_costs if self.variant == "P2" else cost_minus_i_hs
                    )
                )  # = C_{-i}

                # VCG payment: cost without i  -  (sum of others' costs with i)
                p_i = -cost_without_i + cost_with_i
                vcg_payments.append(p_i)

                vcg_trunc.append(cost_with_i)
                traj_i = trajectories_full_hs[i][:2]
                min_dist_i = np.inf
                for j, idxj in enumerate(active_indices):
                    if idxi == idxj:
                        continue
                    traj_j = trajectories_full_hs[j][:2]
                    dists = np.sqrt(np.sum((traj_i - traj_j) ** 2, axis=0))
                    min_dist_ij = np.min(dists)
                    min_dist_i = min(min_dist_i, min_dist_ij)
                epsilon_i = 0.5 * (min_dist_i - 2 * r)
                if epsilon_i < 0:
                    print(
                        f"[VCG] Agent {i + 1} has negative safe epsilon: {epsilon_i}."
                    )
                epsilon_i = np.clip(epsilon_i, self.epsilon_min, self.epsilon_max)
                epsilon_safe.append(epsilon_i)

            for k, t in enumerate(t_eval):
                for idx, agent_idx in enumerate(active_indices):
                    weighted_voronoi_coeffs[agent_idx]["b"][k] = b_list_mod[idx][k]

        else:
            print("[VCG] Only one agent, no payment needed.")
            vcg_payments = [0.0]
            epsilon_safe = [self.epsilon_max]
            agent_idx = active_indices[0]
            weighted_voronoi_coeffs[agent_idx] = {"A": [], "b": [], "time": []}
            mu = 0.0

        # === Build full agent-wise output ===
        results = {}
        for idx, agent_idx in enumerate(active_indices):
            pos_np = trajectories_full_hs[idx][:2]
            times = (t_eval).tolist()
            x_vals = pos_np[0, :].tolist()
            y_vals = pos_np[1, :].tolist()

            epsilon_bar_i = epsilon_safe[idx]

            results[agent_idx] = {
                "traj": trajectories_full_hs[idx],
                "control": controls_hs[idx],
                "vcg": vcg_payments[idx],
                "vcg_trunc": vcg_trunc[idx],
                "epsilon": epsilon_bar_i,
                "time": times,
                "spline": {"x_vals": x_vals, "y_vals": y_vals, "knots": times},
                "residual": 0.0,
                "voronoi": weighted_voronoi_coeffs[agent_idx],
                "full_cost": full_costs_np[idx],
                "mu": mu,
                "entry_time_windows": entry_time_map[agent_idx],
            }

        # Add done agents from last known trajectories
        for i in range(len(self.goals)):
            if i not in results:
                last_state = np.array(agent_states[i]).reshape(self.nx, 1)
                T = trajectories_full[0].shape[1]
                knots = list(t_eval + curr_time * 0.0)
                vcg_i = 0.0
                epsilon_bar_i = self.epsilon_max
                results[i] = {
                    "traj": np.tile(last_state.reshape(self.nx, 1), (1, T)),
                    "control": np.tile(np.zeros((self.nu, 1)), (1, T - 1)),
                    "vcg": 0.0,
                    "vcg_trunc": 0.0,
                    "epsilon": epsilon_bar_i,
                    "time": knots,
                    "spline": {
                        "x_vals": [float(last_state[0])] * len(knots),
                        "y_vals": [float(last_state[1])] * len(knots),
                        "knots": knots,
                    },
                    "residual": 0.0,
                    "voronoi": {"A": [], "b": [], "time": []},
                    "full_cost": 0.0,
                    "mu": 0.0,
                    "entry_time_windows": 0.0,
                }

        # Store results for future reference
        self.last_out_traj = [results[i]["traj"] for i in sorted(results.keys())]
        self.last_out_control = [results[i]["control"] for i in sorted(results.keys())]
        self.last_vcg_payments = [results[i]["vcg"] for i in sorted(results.keys())]
        self.last_vcg_trunc = [results[i]["vcg_trunc"] for i in sorted(results.keys())]
        self.last_epsilon = [results[i]["epsilon"] for i in sorted(results.keys())]
        self.last_coeff = [results[i]["spline"] for i in sorted(results.keys())]
        self.last_time_eval = [results[i]["time"] for i in sorted(results.keys())]
        self.last_residual = [results[i]["residual"] for i in sorted(results.keys())]
        self.last_voronoi = [results[i]["voronoi"] for i in sorted(results.keys())]
        self.last_full_cost = [results[i]["full_cost"] for i in sorted(results.keys())]
        self.last_mu = [results[i]["mu"] for i in sorted(results.keys())]
        self.last_entry_time_windows = [
            results[i]["entry_time_windows"] for i in sorted(results.keys())
        ]
        return results

    # (rest of your methods unchanged: compute_weighted_voronoi_v2, generate_linear_refs,
    # run_ocp_simulation, run_ocp_simulation_halfspace, build_agent_planner, build_agent_planner_halfspace, etc.)
    # I left them untouched below to preserve your logic; paste your existing definitions here.
    #
    # ... (other methods you already had) ...

    def compute_weighted_voronoi_v2(self, positions, weights, t):
        n_agents = positions.shape[0]
        A_list = []
        b_list = []

        if n_agents > 1:
            for i in range(n_agents):
                Ai = []
                bi = []
                for j in range(n_agents):
                    if i == j:
                        continue
                    pi = positions[i]
                    pj = positions[j]

                    normal = pj - pi
                    normal /= np.linalg.norm(normal) + 1e-5

                    delta_mag = -1  # wj- wi #(wi - wj) / (wi + wj + 1e-6)
                    dist = np.linalg.norm(pi - pj) / 2
                    delta_mag = delta_mag * dist - np.sign(delta_mag) * self.radius

                    offsetf0 = np.dot(
                        normal, pi
                    )  # pi-normal*self.radius) #midpoint+shift.squeeze())

                    normal = normal  # * (side)
                    offsetf = offsetf0 + 0 * np.dot(
                        normal, normal * self.radius
                    )  # * (side)

                    Ai.append(normal)
                    bi.append(offsetf)

                A_list.append(np.array(Ai))
                b_list.append(np.array(bi))

        return A_list, b_list

    def run_ocp_simulation(
        self, x0_all, xg_all, agent_indices, t_eval, entry_time_windows=None
    ):
        """
        Run centralized single-shot optimal control problem for selected agents.

        Args:
            x0_all: (DM) full initial state matrix (nx × total_agents)
            xg_all: (list of DM) full goal list
            agent_indices: (list of int) selected agent indices (e.g., [0, 2])
            radius: safety margin
            t_eval: array of simulation times
            F: CasADi dynamics function
            build_agent_planner_func: function that returns the OCP planner

        Returns:
            x_hist: list of DM states over time (each of shape nx × selected_agent_count)
            trajectories: list of NumPy arrays for each agent (shape: nx × time_steps)
        """
        radius = self.radius
        # Extract relevant agent data
        x0_subset = horzcat(*[DM(x0_all[i]) for i in agent_indices])
        xg_subset = [DM(xg_all[i]) for i in agent_indices]
        agent_no = len(agent_indices)

        # Build planner

        # Init states
        x = x0_subset
        x_hist = []  # [x]
        u_hist = []
        outputs, J_i_vals, J_terminal_vals = self.build_agent_planner(
            x,
            xg_subset,
            radius,
            agent_no,
            agent_indices,
            entry_time_windows=entry_time_windows,
        )
        U_out = DM(outputs[0])
        X_out = DM(outputs[1])
        cost_per_agent = [DM(J_i_vals[i] + J_terminal_vals[i]) for i in range(agent_no)]

        x_hist.append(X_out)
        u_hist.append(U_out)

        # Extract trajectories
        X_opt = horzcat(*x_hist)
        X_np = np.array(X_opt)
        trajectories = [X_np[:, i::agent_no] for i in range(agent_no)]
        U_opt = horzcat(*u_hist)
        U_np = np.array(U_opt)
        controls = [U_np[:, i::agent_no] for i in range(agent_no)]
        return trajectories, cost_per_agent, controls, X_out

    def run_ocp_simulation_halfspace(
        self,
        trajectories_full,
        x0_all,
        xg_all,
        weighted_voronoi_coeffs,
        agent_indices,
        t_eval,
        pp,
        Xref_stage2,
        entry_time_windows=None,
        dt=None,
    ):
        radius = self.radius
        # Extract relevant agent data
        x0_subset = horzcat(*[DM(x0_all[i]) for i in agent_indices])
        xg_subset = [DM(xg_all[i]) for i in agent_indices]
        agent_no = len(agent_indices)

        # Build planner

        # Init states
        x = x0_subset
        x_hist = []  # [x]
        u_hist = []
        outputs, J_i_vals, J_terminal_vals = self.build_agent_planner_halfspace(
            trajectories_full,
            x,
            xg_subset,
            radius,
            agent_no,
            weighted_voronoi_coeffs,
            agent_indices,
            pp,
            Xref_stage2,
            entry_time_windows=entry_time_windows,
            dt=self.dt,
        )

        U_out = DM(outputs[0])
        X_out = DM(outputs[1])
        mu = outputs[2]
        b_list_mod = outputs[3]
        A_mod = outputs[4]

        cost_per_agent = [DM(J_i_vals[i] + J_terminal_vals[i]) for i in range(agent_no)]

        x_hist.append(X_out)
        u_hist.append(U_out)
        # Extract trajectories
        X_opt = horzcat(*x_hist)
        U_opt = horzcat(*u_hist)
        X_np = np.array(X_opt)
        U_np = np.array(U_opt)
        trajectories = [X_np[:, i::agent_no] for i in range(agent_no)]
        if self.variant == "P2":
            # P2: the reference broadcast to agents is the Stage-1 (nominal) trajectory.
            trajectories = trajectories_full
        controls = [U_np[:, i::agent_no] for i in range(agent_no)]
        return trajectories, cost_per_agent, controls, mu, b_list_mod, A_mod

    def build_agent_planner(
        self, x0, x_ref, radius, agent_no, agent_indices, entry_time_windows=None
    ):
        F = self.F
        nx = self.nx
        nu = self.nu
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q_all, Qf_all, R_all = self.design_wts

        Q = [Q_all[i] for i in agent_indices]
        Qf = [Qf_all[i] for i in agent_indices]
        R = [R_all[i] for i in agent_indices]
        steps = int(self.Tsim / self.dt)

        opti = Opti()
        X = opti.variable(nx, (steps + 1) * agent_no)
        U = opti.variable(nu, steps * agent_no)
        eta_ic = opti.variable(nx, agent_no)  # noqa: F841  unused, but part of the NLP that produced the published results

        J_i = [0] * agent_no
        J_terminal_i = [0] * agent_no
        J_total = 0.0

        # Dynamics and cost
        for i in range(agent_no):
            x_ref_i = DM(x_ref[i])
            for k in range(steps):
                idx = k * agent_no + i
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + agent_no] == x_next)
                J_i[i] += 0.5 * (
                    (xk - x_ref_i).T @ Q[i] @ (xk - x_ref_i) + uk.T @ R[i] @ uk
                )  # stage cost

                # State and control constraints
                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        k_entry = int(round(t_entry / self.dt))
                        if k >= k_entry:
                            opti.subject_to(xk == x_ref_i)

                # ## corridor constraints
                opti.subject_to(xk[1] - ((xk[0]) ** 2) / 300.0 - 0.01 <= 0.0)
                opti.subject_to(xk[1] + ((xk[0]) ** 2) / 300.0 + 0.01 >= 0.0)

            x_final = X[:, steps * agent_no + i]
            # State and control constraints
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

            J_terminal_i[i] += (
                0.5 * (x_final - x_ref_i).T @ Qf[i] @ (x_final - x_ref_i)
            )  # terminal cost
            opti.subject_to(
                X[:, i] == x0[:, i]
            )  # +0*eta_ic[:, i])     #initial condition
            opti.subject_to(x_final == x_ref_i)  # final condition

        # Collision constraints
        for k in range(steps + 1):
            for i in range(agent_no):
                xi = X[:, k * agent_no + i]
                for j in range(i + 1, agent_no):
                    xj = X[:, k * agent_no + j]
                    add_obstacle_avoidance_constraint(opti, xi, xj, radius)

        # Add agent costs to total
        for j_expr in J_i:
            J_total += j_expr
        for j_expr in J_terminal_i:
            J_total += j_expr
        opti.minimize(J_total)

        # Solver setup
        opti.solver(
            "ipopt",
            {
                "ipopt.tol": 1e-6,
                "ipopt.constr_viol_tol": 1e-6,
                "ipopt.acceptable_tol": 1e-6,
                "ipopt.acceptable_constr_viol_tol": 1e-6,
                "ipopt.print_level": 0,
                "print_time": 0,
                "ipopt.max_iter": 5000,
            },
        )
        sol = opti.solve()
        outputs = [sol.value(U), sol.value(X)]
        return (
            outputs,
            [sol.value(e) for e in J_i],
            [sol.value(e) for e in J_terminal_i],
        )

    def build_agent_planner_halfspace(
        self,
        trajectories_full,
        x0,
        x_ref,
        radius,
        agent_no,
        weighted_voronoi_coeffs,
        agent_indices,
        pp,
        Xref_stage2,
        entry_time_windows=None,
        dt=None,
    ):
        F = self.F
        nx = self.nx
        nu = self.nu
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q_all, Qf_all, R_all = self.design_wts
        steps = int(self.Tsim / self.dt)

        # symbolic A/b stores (MX expressions)
        A_list_store0 = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        b_list_store0 = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        b_list_store = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        time_stamps_store0 = [None for _ in range(agent_no)]

        A_vals_return = A_list_store0
        b_vals_return = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        mu_list = [None for _ in range(steps + 1)]
        mu_vals_return = [None for _ in range(agent_no)]

        for j in range(agent_no):
            voronoi = weighted_voronoi_coeffs[agent_indices[j]]
            Amat, Bvec, tvec = voronoi["A"], voronoi["b"], voronoi["time"]
            for k in range(steps + 1):
                A_list_store0[j][k] = DM(Amat[k])
                b_list_store0[j][k] = DM(Bvec[k])
                b_list_store[j][k] = DM(Bvec[k]) * 0.0
                time_stamps_store0[j] = np.array(tvec)

        for i in range(agent_no):
            b_list_store = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
            for j in range(agent_no):
                for k in range(steps + 1):
                    b_list_store[j][k] = DM(b_list_store0[j][k]) * 0.0

            g = agent_indices[i]
            Q = Q_all[g]
            Qf = Qf_all[g]
            R = R_all[g]

            opti = Opti()
            X = opti.variable(nx, (steps + 1))
            U = opti.variable(nu, (steps))

            mu_array = [opti.variable(1, agent_no) for _ in range(steps + 1)]

            J_i0 = 0.0
            J_terminal_i0 = 0.0
            J_total0 = 0.0

            # Dynamics + per-agent cost and constraints
            x_ref_i = DM(x_ref[i])
            for k in range(steps):
                idx = k
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + 1] == x_next)

                J_i0 += 0.5 * ((xk - x_ref_i).T @ Q @ (xk - x_ref_i) + uk.T @ R @ uk)

                # State and control constraints
                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        k_entry = int(round(t_entry / self.dt))
                        if k >= k_entry:
                            opti.subject_to(xk == x_ref_i)

                # # corridor constraints
                opti.subject_to(xk[1] - ((xk[0]) ** 2) / 300.0 - 0.01 <= 0.0)
                opti.subject_to(xk[1] + ((xk[0]) ** 2) / 300.0 + 0.01 >= 0.0)

            x_final = X[:, steps]
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

            J_terminal_i0 += 0.5 * (x_final - x_ref_i).T @ Qf @ (x_final - x_ref_i)

            opti.subject_to(X[:, 0] == x0[:, i])  # + 0 * eta_ic[:, i])
            opti.subject_to(x_final == x_ref_i)

            # note: you had a 1e8 * 0 penalty multiplied by 0 previously; keep it omitted for now

            # μ constraints if variable
            for k in range(steps + 1):
                mu = mu_array[k]

                opti.subject_to(mu[0, i] == 0)
                for m in range(agent_no):
                    if m != i:
                        opti.subject_to(opti.bounded(0, mu[0, m], 1))

            # Half-space constraints assembled with μ
            neighbours = [j for j in range(agent_no) if j != i]
            for k in range(steps + 1):
                xi = X[:, k]
                pi = xi[0:2]

                b_new_rows = []
                mu_k = mu_array[k]

                for m_idx, j in enumerate(neighbours):
                    b_i_expr = b_list_store0[i][k][m_idx]
                    # find index of i in j's neighbor list
                    others_j = [t for t in range(agent_no) if t != j]
                    pos_i_in_j = others_j.index(i)
                    b_j_expr = b_list_store0[j][k][pos_i_in_j]

                    # mu_k is agent_no x agent_no matrix (MX)
                    mu_ij = mu_k[0, neighbours[m_idx]]
                    # else:

                    comb_b = mu_ij * b_i_expr - (1 - mu_ij) * b_j_expr - 1 * radius
                    b_new_rows.append(comb_b)

                b_combined = vertcat(*b_new_rows)
                b_list_store[i][k] = b_combined

                # Use symbolic A_list_store directly (don't cast to DM)
                A_row = A_list_store0[i][k]  # (m,2) MX
                opti.subject_to(A_row @ pi <= b_list_store[i][k])

            # # Collision constraints
            # Objective

            J_total0 = J_i0 + J_terminal_i0

            opti.minimize(J_total0)

            opti.solver(
                "ipopt",
                {
                    "ipopt.tol": 1e-6,
                    "ipopt.constr_viol_tol": 1e-6,
                    "ipopt.acceptable_tol": 1e-6,
                    "ipopt.acceptable_constr_viol_tol": 1e-6,
                    "ipopt.print_level": 0,
                    "print_time": 0,
                    "ipopt.max_iter": 5000,
                },
            )

            sol = opti.solve()

            # Collect numeric results

            X_sol = sol.value(X)

            mu_vals = [
                np.array(sol.value(mu_array[k])).reshape(-1) for k in range(steps + 1)
            ]
            mu_vals_return[i] = mu_vals

        # Build symmetric mu_list[k] for each time step
        for k in range(steps + 1):
            mu_k = np.zeros((agent_no, agent_no), dtype=float)

            for i in range(agent_no):
                for j in range(agent_no):
                    if i == j:
                        continue
                    mu_ij = float(mu_vals_return[i][k][j])
                    mu_ji = float(mu_vals_return[j][k][i])
                    mu_k[i, j] = 0.5 * (mu_ij + (1.0 - mu_ji))

            if self.mu_mode == "fixed":
                for i in range(agent_no):
                    for j in range(agent_no):
                        if i == j:
                            continue
                        if i < j:
                            mu_k[i, j] = self.mu_fixed

                            mu_k[j, i] = 1.0 - self.mu_fixed

            mu_list[k] = mu_k

        # ------------------------------------------------------------
        # Recompute b_vals_return using symmetrized mu_list
        # ------------------------------------------------------------
        for i in range(agent_no):
            neighbours_i = [j for j in range(agent_no) if j != i]

            for k in range(steps + 1):
                b_new_rows = []

                for m_idx, j in enumerate(neighbours_i):
                    # original b for agent i and agent j
                    b_i = float(np.array(b_list_store0[i][k]).ravel()[m_idx])

                    others_j = [t for t in range(agent_no) if t != j]
                    pos_i_in_j = others_j.index(i)
                    b_j = float(np.array(b_list_store0[j][k]).ravel()[pos_i_in_j])

                    mu_new = mu_list[k][i, j]

                    b_i_new = mu_new * b_i - (1.0 - mu_new) * b_j - 1 * radius
                    b_new_rows.append(b_i_new)

                b_vals_return[i][k] = np.array(b_new_rows)

        #   ****** store mu_vals row for each agent
        # then do this..for any time step k, for agent pair i-j,
        #     mu i_j-new = (mui_j+(1-muj_i))/2 and construct back mu list...mu_list[0] in matrix...list length of K
        #     further...compute b_vals return as for agent i at time [k]=
        #     store b_i_new in b_vals_return[i][k]

        #########################################################################
        Q2 = [Q_all[i] for i in agent_indices]
        Qf2 = [Qf_all[i] for i in agent_indices]
        R2 = [R_all[i] for i in agent_indices]

        opti = Opti()
        # X: columns are (steps+1)*agent_no stacked states
        X = opti.variable(nx, (steps + 1) * agent_no)
        U = opti.variable(nu, steps * agent_no)

        J_i = [0] * agent_no
        J_terminal_i = [0] * agent_no
        J_total = 0.0

        # Dynamics + per-agent cost and constraints
        for i in range(agent_no):
            x_ref_i = DM(x_ref[i])
            for k in range(steps):
                idx = k * agent_no + i
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + agent_no] == x_next)

                J_i[i] += 0.5 * (
                    (xk - x_ref_i).T @ Q2[i] @ (xk - x_ref_i) + uk.T @ R2[i] @ uk
                )

                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        k_entry = int(round(t_entry / self.dt))
                        if k >= k_entry:
                            opti.subject_to(
                                xk == x_ref_i
                            )  # hard waypoint constraint at entry time

                # # corridor constraints
                opti.subject_to(xk[1] - ((xk[0]) ** 2) / 300.0 - 0.01 <= 0.0)
                opti.subject_to(xk[1] + ((xk[0]) ** 2) / 300.0 + 0.01 >= 0.0)

            x_final = X[:, steps * agent_no + i]
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

            J_terminal_i[i] += (
                0.5 * (x_final - x_ref_i).T @ Qf2[i] @ (x_final - x_ref_i)
            )

            opti.subject_to(X[:, i] == x0[:, i])  # + 0 * eta_ic[:, i])
            opti.subject_to(x_final == x_ref_i)

            # Half-space constraints assembled with μ
        for i in range(agent_no):
            for k in range(steps + 1):
                xi = X[:, k * agent_no + i]
                pi = xi[0:2]

                A_row = A_list_store0[i][k]  # (m,2) MX
                opti.subject_to(A_row @ pi <= b_vals_return[i][k])

        # # Collision constraints
        # Objective
        for j_expr in J_i:
            J_total += j_expr
        for j_expr in J_terminal_i:
            J_total += j_expr

        opti.minimize(J_total)

        opti.solver(
            "ipopt",
            {
                # 'ipopt.warm_start_init_point': 'yes',
                "ipopt.tol": 1e-6,
                "ipopt.constr_viol_tol": 1e-6,
                "ipopt.acceptable_tol": 1e-6,
                "ipopt.acceptable_constr_viol_tol": 1e-6,
                "ipopt.print_level": 0,
                "print_time": 0,
                "ipopt.max_iter": 5000,
            },
        )

        sol = opti.solve()

        # Collect numeric results
        U_sol = sol.value(U)
        X_sol = sol.value(X)

        # prepare numeric A/b returns
        for i in range(agent_no):
            for k in range(steps + 1):
                A_vals_return[i][k] = np.array(A_list_store0[i][k])

            # J values numeric
        J_i_vals = [float(val) for val in sol.value(vertcat(*J_i)).reshape(-1)]
        J_terminal_vals = [
            float(val) for val in sol.value(vertcat(*J_terminal_i)).reshape(-1)
        ]

        outputs = [U_sol, X_sol, mu_list, b_vals_return, A_vals_return]
        return outputs, J_i_vals, J_terminal_vals

        # === plotting function ===

    #     # Determine plot limits

    #     # Save
