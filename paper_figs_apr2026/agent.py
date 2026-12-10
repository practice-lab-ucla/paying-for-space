import numpy as np
from scipy.interpolate import CubicSpline
from casadi import *
from casadi import log, exp
import ipdb
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection 
from mpl_toolkits.mplot3d import Axes3D
import plotly.graph_objects as go
import plotly.graph_objects as go
import os

# from dynamics import make_dynamics

class Agent:
    def __init__(self, agent_id, initial_state, goal, dynamics_fn, design_wts, bounds, params): #, mpc_solver=None):
        self.id = agent_id
        self.state = initial_state  # e.g., np.array([x, y, vx, vy])
        self.goal = goal
        self.dynamics_fn = dynamics_fn
        # self.mpc_solver = mpc_solver  # Function: solve_mpc(state, goal, x_ref, lambda_val)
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

    def set_reference(self, x_ref):
        self.x_ref = x_ref

    def set_coefficients(self, coeff, time_eval):
        self.coeff = coeff
        self.time_eval = time_eval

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
        idx = np.searchsorted(self.halfspace_times, t, side='right') - 1
        idx = np.clip(idx, 0, len(self.halfspace_times)-1)
        return self.halfspace_A[idx], self.halfspace_b[idx]
    
    def get_halfspaces_at_time_v1(self, t, dt, Tsim):
        idx= int(t/dt)
        idx = np.clip(idx, 0, int(Tsim/dt))
        return self.halfspace_A[idx], self.halfspace_b[idx]
        
    def set_spline(self, x_vals, y_vals, knots):
        """
        Store spline interpolators for reference trajectory.
        """
        self.knots = np.array(knots)
        self.cs_x = CubicSpline(self.knots, np.array(x_vals))
        self.cs_y = CubicSpline(self.knots, np.array(y_vals))

    def solve_mpc(self,radius, K, t, dt,Tsim, residual, reft, other_splines=None, t_entry=None):
        # planner = self.build_agent_planner(radius, K, t, dt,residual, reft, other_splines)
        # u, eta,X,ref_traj = planner(self.state)
        u, X,ref_traj = self.build_agent_planner(self.state, radius, K, t, dt,Tsim,residual, reft, other_splines, t_entry)
        self.u_last = u[:,-1]
        X=DM(X)
        u=DM(u) 
        return u,X, ref_traj

    def apply_control(self, X, u, t, reft):
        self.state = self.dynamics_fn(self.state, u)
        self.history.append(self.state)
        self.control_history.append(u)

    def check_goal_reached(self, threshold=1e-2):
        return np.linalg.norm(self.state - self.goal) < threshold

    def build_agent_planner(self, x0, radius, K, t, dt, Tsim, residual, reft, other_splines, t_entry):
        opti  = Opti()
        x_ref = self.goal
        ###### Edited##### to make it single-shot MPC
        K= int(Tsim/dt)
        F = self.dynamics_fn
        nx=x_ref.shape[0]
        nu = 2
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q, Qf, R = self.design_wts
        # Q=Q*10
        # R=R*0.1
        # Qf=Qf*1
        self.time_eval=t
        alpha, beta = self.params
        self.phi =abs(self.vcg) # alpha * abs(self.vcg) / (abs(self.vcg) + beta)
        # ipdb.set_trace()


        t_span = [0, (K+1)* dt]
        t_sim = np.arange(*t_span, dt)+t

        # Build reference trajectory from spline
        ref_traj = DM.zeros(2, len(t_sim))
        for i, ti in enumerate(t_sim):
            ref_traj[0, i] = self.cs_x(ti)
            ref_traj[1, i] = self.cs_y(ti)

        # if abs(t - 0.3) < 1e-6:
        #     ipdb.set_trace()  # Debugging line

        X = opti.variable(nx, (K + 1))
        U = opti.variable(nu, K)
        eta_i = DM.zeros(1,K+1) #opti.variable(1,K+1) #DM.zeros(1,K+1) #DM.zeros(1,K+1) #opti.variable(1,K+1)
        # x0 = opti.parameter(nx)
        A0, b0 = self.get_halfspaces_at_time(t_sim[0])
        num_hs = A0.shape[0]
        eta_hs = np.zeros((num_hs, K+1)) #opti.variable(num_hs, K+1) #np.zeros((num_hs, K+1)) #eta_hs = opti.variable(num_hs, K+1)
        eta_lb= [-10.05]*num_hs
        eta_ub= [10.05]*num_hs

        J_i = 0.0
        J_terminal_i = 0.0
        J_total = 0.0

        # Dynamics and cost
        x_ref_i = DM(x_ref)
  
        agent_no=1
        slope=(x_ref_i[:2]-x0[:2])/K
        pho = self.phi
        
        for k in range(K):
            # Reference evaluation from spline
            refk0 = ref_traj[:, k]
            idx = k * agent_no
            xk = X[:, idx]
            uk = U[:, idx]
            x_next = F(xk, uk)

            opti.subject_to(X[:, idx + agent_no] == x_next)

            J_i += 1*0.5 * ((xk-x_ref_i).T @ Q @ (xk - x_ref_i) + uk.T @ R @ uk)  #stage cost
            #1 J_i += 1e6* (eta_i[k])**2
            J_i += 0*1e5* (xk[:2]-refk0).T @ (xk[:2]-refk0)

            # State and control constraints
            opti.subject_to(opti.bounded(x_lb, xk, x_ub))
            opti.subject_to(opti.bounded(u_lb, uk, u_ub))


            if t_entry is not None:

                k_entry = int(round(t_entry / dt))
                if k >= k_entry:      
                    # ipdb.set_trace()
                    opti.subject_to(xk == x_ref_i) 
            # if t_entry is not None:

            #     k_entry = int(round(t_entry / dt))
            #     if k >= k_entry:      
            #                 # ipdb.set_trace()  
            #         J_terminal_i += 0.5 * (xk - x_ref_i).T @ Qf @ (xk - x_ref_i)

            #     # # ipdb.set_trace()
            #     if k == k_entry:
            #         print(k)
            #         p_wp = DM([4, 0])  # DM(self.goals[gidx][:2])
            #         pos_k = xk[0:2]
            #         opti.subject_to(sumsqr(pos_k - p_wp) <= 0.01**2)
          
            # # # ## corridor constraints
            # # # if 1/dt <= k <= 3/dt:  # only enforce in middle portion of horizon (t=3..12s)
            opti.subject_to(xk[1]-((xk[0])**2)/300.0 -0.01 <= 0.0)
            opti.subject_to(xk[1]+((xk[0])**2)/300.0 +0.01 >= 0.0)
            # inside your build loop where xk is MX
            # s = if_else(xk[0] >= -2.0,
            #             if_else(xk[0] <=  2.0, 1.0, 0.0),
            #             0.0)   # s == 1 if -2 <= xk[0] <= 2 else 0

            # # Big-M gating:
            # M = 1000.0   # choose relative to your state scale; try 100 (or radius*50) and tune
            # opti.subject_to( xk[1] <=  radius + (1.0 - s) * M )
            # opti.subject_to( xk[1] >= -radius - (1.0 - s) * M )

            # tunnel_start = 5.0   # seconds into horizon
            # tunnel_end   = 10.0  # seconds into horizon

            # # convert to discrete indices
            # start_idx = int(tunnel_start / self.dt)
            # end_idx   = int(tunnel_end   / self.dt)

            # if start_idx <= k <= end_idx:
            #     opti.subject_to(xk[1] <=  radius)
            #     opti.subject_to(xk[1] >= -radius)
            
            # alpha0 = 12.0                # steepness (tune 5..50)
            # xstate0 = xk[0]

            # # s ≈ 1 when -2 <= xstate0 <= 2, ≈ 0 otherwise
            # s_smooth = 0.5*(1.0 + tanh(alpha0*(2.0 - fabs(xstate0))))

            # # gating constraints
            # M = 100.0
            # opti.subject_to( xk[1] <=  radius + (1.0 - s_smooth) * M )
            # opti.subject_to( xk[1] >= -radius - (1.0 - s_smooth) * M )

            # def sigmoid(z):
            #     return 1.0/(1.0 + exp(-z))

            # alpha0 = 12.0
            # s_sig = sigmoid(alpha0*(2.0 - xk[0])) * sigmoid(alpha0*(2.0 + xk[0]))

            # # use s_sig in constraints
            # M=20.0
            # opti.subject_to( xk[1] <=  radius + (1.0 - s_sig) * M )
            # opti.subject_to( xk[1] >= -radius - (1.0 - s_sig) * M )

            # r = radius  # your agent radius

            # dx = xk[0]
            # s = sqrt(1 + (dx/25.0)**2)  # = sqrt(1 + (f'(x))^2) = sqrt(1 + (g'(x))^2)

            # # Upper boundary: y <= x^2/50 + 0.05  →  y - f(x) + r*s <= 0
            # opti.subject_to( xk[1] - (dx**2)/50.0 - 0.2 + r*s <= 0 )

            # # Lower boundary: y >= -x^2/50 - 0.05  →  g(x) - y + r*s <= 0
            # opti.subject_to( - (dx**2)/50.0 - 0.2 - xk[1] + r*s <= 0 )


        #1 for k in range(K):
        #         xk= X[:,k]
        #         refk0 = ref_traj[:, k]
        #         dist_sq = sumsqr(xk[0] - refk0[0]) + sumsqr(xk[1] - refk0[1])
        #         tube_penalty = (dist_sq - self.epsilon**2)
        #         # J_i += 1e5*pho * tube_penalty
        #         # violation = fmax(dist_sq - self.epsilon**2, 0)
        #         # J_i += 1e5 * violation
        #         opti.subject_to(dist_sq <= (self.epsilon)**2+ eta_i[k])
        #         opti.subject_to(eta_i[k] >= 0)
        #1         opti.subject_to(opti.bounded(0, eta_i[k], 1e-2))  # epsilon constraint



        x_final = X[:, K * agent_no]
        # J_terminal_i += 1* 0.5 * (x_final - x_ref_i).T @ Qf @ (x_final - x_ref_i)   #terminal cost
        #1 J_terminal_i += 1e6 * (eta_i[K])**2
        ref_final0 = ref_traj[:, K]
        J_terminal_i += 0*1e5* (x_final[:2]-ref_final0).T @ (x_final[:2]-ref_final0)
        #1 final_dist_sq = sumsqr(x_final[0] - ref_final0[0]) + sumsqr(x_final[1] - ref_final0[1])
        # tube_penalty_final = (final_dist_sq - self.epsilon**2)
        # opti.subject_to(final_dist_sq <= (self.epsilon)**2+ eta_i[K])
        # # opti.subject_to(eta_i[K] >= 0)
        #1 opti.subject_to(opti.bounded(0, eta_i[K], 1e-2))  # epsilon constraint

        opti.subject_to(X[:, 0] == x0)     #initial condition
        # opti.subject_to(x_final == x_ref_i)     #initial condition
        # J_total += 1e5 * sumsqr(x_final - x_ref_i)
        # opti.subject_to(x_final[:2] ==ref_final0 ) 

        J_total =J_i+ J_terminal_i
        Ak_store=[]
        bk_store=[]
        error_store=[]
        margin= radius
        # ipdb.set_trace()
        for k,t_k in enumerate(t_sim):
            # A_k, b_k0 = self.get_halfspaces_at_time_v1(t_k, dt, Tsim)
            A_k= self.halfspace_A[k]
            b_k0= self.halfspace_b[k]
            # A_k, b_k0 = self.get_halfspaces_at_time(t_k)
            b_k = b_k0.reshape(-1, 1)
            Ak_store.append(A_k)
            bk_store.append(b_k)
            error= A_k@ref_traj[:,k]-b_k
            error_store.append(error)
            # delta=[]
            # for i in range(len(b_k)):
            #     dot_out= np.dot(A_k[i],x0[:2])
            #     if dot_out> 0.0:
            #         delta.append(-0.2)
            #     else:
            #         delta.append(0.2)
            # delta=np.array(delta).reshape(-1,1)
                # Optional shrinkage margin
            # delta = np.full_like(b_k, -0.1)
            xk = X[:2, k]  # assuming position is the first two states
            # Add half-space constraint A*x ≤ b for current step
            # if k < k_entry:
            opti.subject_to(A_k @ xk <= b_k + 0* eta_hs[:, k].reshape(-1,1))
            # J_total += 1e3 * sumsqr(A_k @ xk - b_k) # sumsqr(eta_hs[:, k])
            # opti.subject_to(opti.bounded(eta_lb, eta_hs[:, k], eta_ub))  # tight limit to prevent large violations opti.subject_to(eta_hs[:,k] >= 0)
            # J_total += 1e10 *0 * sumsqr(eta_hs[:, k]) # sumsqr(A_k @ xk - b_k) # sumsqr(eta_hs[:, k])

        # After constraints are set up:
        ref_traj_np = np.array(ref_traj.full())
        # if np.abs(t - 1.7) < 1e-6:
        #     ipdb.set_trace()  # Debugging line
        #     self.plot_agent_halfspaces(t_sim, t, Ak_store, bk_store, ref_traj_np, self.state)
        # if t>5 and t<12: 
        #     self.plot_agent_halfspaces(t_sim, t, Ak_store, bk_store, ref_traj_np, self.state)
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

        X_agent= reft #DM.ones(reft.shape)
        opti.set_initial(X, X_agent)
        opti.solver('ipopt', {
                'ipopt.warm_start_init_point': 'yes',
                'ipopt.tol': 1e-6,
                'ipopt.constr_viol_tol': 1e-6,
                'ipopt.acceptable_tol': 1e-6,
                'ipopt.acceptable_constr_viol_tol': 1e-6,
                'ipopt.print_level': 0,
                'print_time': 0,
                'ipopt.max_iter': 5000
            })
        # opts = {}
        # opts['qpsol'] = 'osqp'  #'qpoases'
        # opts['qpsol_options'] = {'verbose': False}
        # opts['print_header'] = False  # Suppress header printing
        # opts['print_iteration'] = False  # Suppress iteration printing
        # opts['print_time'] = False  # Suppress time printing
        # opts['max_iter'] = 5000
        # opti.solver('sqpmethod',opts)


        try:
            sol = opti.solve()
        except RuntimeError as e:
            print("Solver failed. Investigating infeasibility...")
            # Check solver status first
            solver_status = opti.return_status()
            print(f"Solver status: {solver_status}")

            fail_traj = DM.zeros(2, len(t_sim))
            if solver_status == 'Infeasible_Problem_Detected':
                for k, (A_k, b_k) in enumerate(zip(Ak_store, bk_store)):
                    # Safely check debug values
                    if opti.debug.x is not None:
                        xk_val = opti.debug.value(X[:2, k])
                        fail_traj[:, k] = xk_val
                        violation = np.max(A_k @ xk_val - b_k.flatten())
                        print(f"[Step {k}] Max violation of halfspace A x <= b: {violation:.6f}")
                    else:
                        print(f"[Step {k}] Solver failed without providing debug solution.")
                ipdb.set_trace()
            else:
                print("Solver terminated due to a numerical or internal error:", solver_status)
            raise e  # Optional: re-raise the error to stop the program explicitly


        # try:
        #     sol = opti.solve()
        # except RuntimeError as e:
        #     print("Solver failed. Investigating infeasibility...")

        #     for k, (A_k, b_k) in enumerate(zip(Ak_store, bk_store)):
        #         xk_val = opti.debug.value(X[:2, k])
        #         lhs = A_k @ xk_val
        #         rhs = b_k
        #         violation = lhs - rhs
        #         max_violation = np.max(violation)
        #         print(f"[Step {k}] Max violation of halfspace A x <= b: {max_violation:.6f}")
        #         if max_violation > 0:
        #             print("LHS:", lhs.flatten())
        #             print("RHS:", rhs.flatten())
        #             print("xk:", xk_val.flatten())

        #     # Optional: dump other debug info
        #     print("First control input:", opti.debug.value(U[:, 0]))
        #     print("Initial state x0:", x0)
        #     raise e  # Re-raise to exit or trigger debugger


        # ipdb.set_trace()  # Debugging line after solver
        return sol.value(U), sol.value(X), ref_traj  #, sol.value(eta_i)
        # return opti.to_function('planner', [x0], [U[:,0], eta_i,X,ref_traj ])


    # def plot_agent_halfspaces(self, t_sim, current_time, Ak_store, bk_store, ref_traj, current_state):

    #     fig = plt.figure(figsize=(10, 8))
    #     ax = fig.add_subplot(111, projection='3d')

    #     grid_points = 50
    #     X_range = np.linspace(np.min(ref_traj[0, :]) - 1, np.max(ref_traj[0, :]) + 1, grid_points)
    #     Y_range = np.linspace(np.min(ref_traj[1, :]) - 1, np.max(ref_traj[1, :]) + 1, grid_points)
    #     X_grid, Y_grid = np.meshgrid(X_range, Y_range)

    #     # Plot halfspaces sparsely (e.g., every 10 steps)
    #     skip_interval = 10
    #     for idx in range(0, len(t_sim), skip_interval):
    #         t_k = t_sim[idx]
    #         A_k = Ak_store[idx]
    #         b_k = bk_store[idx]

    #         region = np.ones_like(X_grid, dtype=bool)
    #         for (a, b_val) in zip(A_k, b_k.flatten()):
    #             region &= ((a[0]*X_grid + a[1]*Y_grid) <= b_val)

    #         region_numeric = region.astype(float)
    #         Z_layer = np.full_like(X_grid, t_k)

    #         ax.contourf(X_grid, Y_grid, region_numeric, zdir='z', offset=t_k, 
    #                     levels=[0.5, 1], cmap='viridis', alpha=0.5)

    #     # Plot the reference trajectory as a continuous line
    #     ax.plot(ref_traj[0, :], ref_traj[1, :], t_sim, 
    #             color='red', linewidth=2.0, label='Ref Trajectory')

    #     # Plot current agent position clearly
    #     ax.scatter(current_state[0], current_state[1], current_time, 
    #             c='blue', marker='x', s=70, label='Current Position')

    #     ax.set_xlabel('X')
    #     ax.set_ylabel('Y')
    #     ax.set_zlabel('Time')
    #     ax.set_title(f"Agent {self.id}: Feasible Regions & Reference Trajectory over MPC Horizon")
    #     ax.legend()

    #     plt.tight_layout()
    #     plt.savefig(f"./figures_debug/agent_{self.id}_halfspaces_time{current_time:.2f}.png", dpi=300)
    #     plt.close()

    def plot_agent_halfspaces(self, t_sim, current_time, Ak_store, bk_store, ref_traj, current_state):

        grid_points = 100
        X_range = np.linspace(np.min(ref_traj[0, :]) - 1, np.max(ref_traj[0, :]) + 1, grid_points)
        Y_range = np.linspace(np.min(ref_traj[1, :]) - 1, np.max(ref_traj[1, :]) + 1, grid_points)
        X_grid, Y_grid = np.meshgrid(X_range, Y_range)

        fig = go.Figure()

        skip_interval = max(len(t_sim)//10, 1)  # fewer slices for clarity

        for idx in range(0, len(t_sim), skip_interval):
            t_k = t_sim[idx]
            A_k = Ak_store[idx]
            b_k = bk_store[idx]

            region = np.ones_like(X_grid, dtype=bool)
            for (a, b_val) in zip(A_k, b_k.flatten()):
                region &= ((a[0]*X_grid + a[1]*Y_grid) <= b_val)

            Z_layer = np.full_like(X_grid, t_k)

            region_plot = np.where(region, 1.0, np.nan)  # Only plot feasible regions

            fig.add_trace(go.Surface(
                x=X_grid, 
                y=Y_grid, 
                z=Z_layer,
                surfacecolor=region_plot,
                colorscale='Greens',
                opacity=0.6,
                showscale=False,
                name=f"Feasible region at t={t_k:.2f}s"
            ))

        # Plot reference trajectory explicitly
        fig.add_trace(go.Scatter3d(
            x=ref_traj[0, :],
            y=ref_traj[1, :],
            z=t_sim,
            mode='lines+markers',
            line=dict(color='red', width=5),
            marker=dict(size=3, color='red'),
            name='Ref Trajectory'
        ))

        # Current agent position
        fig.add_trace(go.Scatter3d(
            x=[current_state[0]],
            y=[current_state[1]],
            z=[current_time],
            mode='markers',
            marker=dict(size=8, color='blue'),
            name='Current Position'
        ))

        fig.update_layout(
            title=f"Agent {self.id}: Feasible Regions and Reference Trajectory over Time",
            scene=dict(
                xaxis_title='X',
                yaxis_title='Y',
                zaxis_title='Time',
            ),
            width=1000,
            height=800,
        )

        # Ensure the directory exists
        # output_dir = "./figures_debug/"
        # os.makedirs(output_dir, exist_ok=True)

        # Save interactive HTML plot
        fig.write_html(os.path.join("./figures_debug/", f"agent_{self.id}_halfspaces_time{current_time:.2f}.html"))


