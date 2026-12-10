"""Decentralized agent: plans its own trajectory inside the corridor allocated by the central planner,
using its true cost weights (paper Sec. III-E). Variant P2 instead tracks the Stage-1 reference without a corridor."""

import numpy as np
from casadi import DM, Opti
from scipy.interpolate import CubicSpline


class Agent:
    def __init__(
        self,
        agent_id,
        initial_state,
        goal,
        dynamics_fn,
        design_wts,
        bounds,
        params,
        variant="P4",
    ):  # , mpc_solver=None):
        # variant "P2": agent tracks the broadcast Stage-1 reference (weight 1e5) and receives NO corridor.
        # variants "P3"/"P4": agent plans freely inside its allocated corridor (tracking weight 0).
        self.variant = variant
        self.track_w = (1 if variant == "P2" else 0) * 1e5
        self.use_corridor = variant != "P2"
        self.id = agent_id
        self.state = initial_state  # e.g., np.array([x, y, vx, vy])
        self.goal = goal
        self.dynamics_fn = dynamics_fn
        self.design_wts = design_wts
        self.bounds = bounds  # [x_lb, x_ub, u_lb, u_ub]
        self.params = params  # [alpha, beta]
        self.history = []  # [initial_state]
        self.control_history = []
        self.x_ref = None
        self.coeff = None  # For polynomial coefficients
        self.time_eval = 0.0  # Time evaluation for trajectory
        self.u_last = None
        # Spline components
        self.cs_x = None
        self.cs_y = None
        self.knots = None

    def update_state(self, new_state):
        self.state = new_state
        self.history.append(new_state)

    def set_epsilon(self, epsilon):
        self.epsilon = epsilon

    def set_vcg(self, vcg, vcg_trunc):
        self.vcg = vcg
        self.vcg_trunc = vcg_trunc

    def set_halfspace_constraints(self, A, b, time_stamps):
        self.halfspace_A = [np.array(A_t) for A_t in A]  # List of (n_h, 2)
        self.halfspace_b = [np.array(b_t) for b_t in b]  # List of (n_h,)
        self.halfspace_times = np.array(time_stamps)

    def get_halfspaces_at_time(self, t):
        idx = np.searchsorted(self.halfspace_times, t, side="right") - 1
        idx = np.clip(idx, 0, len(self.halfspace_times) - 1)
        return self.halfspace_A[idx], self.halfspace_b[idx]

    def set_spline(self, x_vals, y_vals, knots):
        """
        Store spline interpolators for reference trajectory.
        """
        self.knots = np.array(knots)
        self.cs_x = CubicSpline(self.knots, np.array(x_vals))
        self.cs_y = CubicSpline(self.knots, np.array(y_vals))

    def solve_mpc(
        self, radius, K, t, dt, Tsim, residual, reft, other_splines=None, t_entry=None
    ):
        u, X, ref_traj = self.build_agent_planner(
            self.state, radius, K, t, dt, Tsim, residual, reft, other_splines, t_entry
        )
        self.u_last = u[:, -1]
        X = DM(X)
        u = DM(u)
        return u, X, ref_traj

    def check_goal_reached(self, threshold=1e-2):
        return np.linalg.norm(self.state - self.goal) < threshold

    def build_agent_planner(
        self, x0, radius, K, t, dt, Tsim, residual, reft, other_splines, t_entry
    ):
        opti = Opti()
        x_ref = self.goal
        ###### Edited##### to make it single-shot MPC
        K = int(Tsim / dt)
        F = self.dynamics_fn
        nx = x_ref.shape[0]
        nu = 2
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q, Qf, R = self.design_wts
        self.time_eval = t
        alpha, beta = self.params
        self.phi = abs(self.vcg)  # alpha * abs(self.vcg) / (abs(self.vcg) + beta)

        t_span = [0, (K + 1) * dt]
        t_sim = np.arange(*t_span, dt) + t

        # Build reference trajectory from spline
        ref_traj = DM.zeros(2, len(t_sim))
        for i, ti in enumerate(t_sim):
            ref_traj[0, i] = self.cs_x(ti)
            ref_traj[1, i] = self.cs_y(ti)

        X = opti.variable(nx, (K + 1))
        U = opti.variable(nu, K)
        A0, b0 = self.get_halfspaces_at_time(t_sim[0])
        num_hs = A0.shape[0]
        eta_hs = np.zeros(
            (num_hs, K + 1)
        )  # opti.variable(num_hs, K+1) #np.zeros((num_hs, K+1)) #eta_hs = opti.variable(num_hs, K+1)

        J_i = 0.0
        J_terminal_i = 0.0
        J_total = 0.0

        # Dynamics and cost
        x_ref_i = DM(x_ref)

        agent_no = 1

        for k in range(K):
            # Reference evaluation from spline
            refk0 = ref_traj[:, k]
            idx = k * agent_no
            xk = X[:, idx]
            uk = U[:, idx]
            x_next = F(xk, uk)

            opti.subject_to(X[:, idx + agent_no] == x_next)

            J_i += (
                1 * 0.5 * ((xk - x_ref_i).T @ Q @ (xk - x_ref_i) + uk.T @ R @ uk)
            )  # stage cost
            # 1 J_i += 1e6* (eta_i[k])**2
            J_i += self.track_w * (xk[:2] - refk0).T @ (xk[:2] - refk0)

            # State and control constraints
            opti.subject_to(opti.bounded(x_lb, xk, x_ub))
            opti.subject_to(opti.bounded(u_lb, uk, u_ub))

            if t_entry is not None:
                k_entry = int(round(t_entry / dt))
                if k >= k_entry:
                    opti.subject_to(xk == x_ref_i)

            # # # ## corridor constraints
            opti.subject_to(xk[1] - ((xk[0]) ** 2) / 300.0 - 0.01 <= 0.0)
            opti.subject_to(xk[1] + ((xk[0]) ** 2) / 300.0 + 0.01 >= 0.0)
            # inside your build loop where xk is MX
            # s = if_else(xk[0] >= -2.0,
            #             0.0)   # s == 1 if -2 <= xk[0] <= 2 else 0

            # # Big-M gating:

            # # convert to discrete indices

            # # gating constraints

            # # use s_sig in constraints

        # 1 for k in range(K):
        # 1         opti.subject_to(opti.bounded(0, eta_i[k], 1e-2))  # epsilon constraint

        x_final = X[:, K * agent_no]
        J_terminal_i += (
            1 * 0.5 * (x_final - x_ref_i).T @ Qf @ (x_final - x_ref_i)
        )  # terminal cost
        # 1 J_terminal_i += 1e6 * (eta_i[K])**2
        ref_final0 = ref_traj[:, K]
        J_terminal_i += (
            self.track_w * (x_final[:2] - ref_final0).T @ (x_final[:2] - ref_final0)
        )
        # 1 final_dist_sq = sumsqr(x_final[0] - ref_final0[0]) + sumsqr(x_final[1] - ref_final0[1])
        # 1 opti.subject_to(opti.bounded(0, eta_i[K], 1e-2))  # epsilon constraint

        opti.subject_to(X[:, 0] == x0)  # initial condition
        opti.subject_to(x_final == x_ref_i)  # initial condition

        J_total = J_i + J_terminal_i
        Ak_store = []
        bk_store = []
        error_store = []
        for k, t_k in enumerate(t_sim):
            A_k = self.halfspace_A[k]
            b_k0 = self.halfspace_b[k]
            b_k = b_k0.reshape(-1, 1)
            Ak_store.append(A_k)
            bk_store.append(b_k)
            error = A_k @ ref_traj[:, k] - b_k
            error_store.append(error)
            #     else:
            # Optional shrinkage margin
            xk = X[:2, k]  # assuming position is the first two states
            # Add half-space constraint A*x ≤ b for current step
            if self.use_corridor:
                opti.subject_to(A_k @ xk <= b_k + 0 * eta_hs[:, k].reshape(-1, 1))

        # After constraints are set up:
        # Add agent costs to total

        opti.minimize(J_total)

        # Solver setup
        # opti.solver('ipopt', {
        #     'ipopt.tol': 1e-6,
        #     'ipopt.constr_viol_tol': 1e-6,
        #     'ipopt.acceptable_tol': 1e-6,
        #     'ipopt.acceptable_constr_viol_tol': 1e-6,
        #     'ipopt.print_level': 0,
        #     'print_time': 0,
        #     'ipopt.max_iter': 1000
        # })

        X_agent = reft  # DM.ones(reft.shape)
        opti.set_initial(X, X_agent)
        opti.solver(
            "ipopt",
            {
                "ipopt.warm_start_init_point": "yes",
                "ipopt.tol": 1e-6,
                "ipopt.constr_viol_tol": 1e-6,
                "ipopt.acceptable_tol": 1e-6,
                "ipopt.acceptable_constr_viol_tol": 1e-6,
                "ipopt.print_level": 0,
                "print_time": 0,
                "ipopt.max_iter": 5000,
            },
        )

        try:
            sol = opti.solve()
        except RuntimeError as e:
            print("Solver failed. Investigating infeasibility...")
            # Check solver status first
            solver_status = opti.return_status()
            print(f"Solver status: {solver_status}")

            #         # Safely check debug values
            #         else:
            # else:
            # raise e  # Optional: re-raise the error to stop the program explicitly
            # (the original code fell through to an UnboundLocalError here; the run is lost either way)
            raise RuntimeError(
                f"agent {self.id} decentralized solve failed with status {solver_status}"
            ) from e

        # try:
        # except RuntimeError as e:

        #     # Optional: dump other debug info
        #     raise e  # Re-raise to exit or trigger debugger

        return sol.value(U), sol.value(X), ref_traj  # , sol.value(eta_i)

    #         ax.contourf(X_grid, Y_grid, region_numeric, zdir='z', offset=t_k,
    #                     levels=[0.5, 1], cmap='viridis', alpha=0.5)

    #     # Plot the reference trajectory as a continuous line
    #     ax.plot(ref_traj[0, :], ref_traj[1, :], t_sim,
    #             color='red', linewidth=2.0, label='Ref Trajectory')

    #     # Plot current agent position clearly
    #     ax.scatter(current_state[0], current_state[1], current_time,
    #             c='blue', marker='x', s=70, label='Current Position')
