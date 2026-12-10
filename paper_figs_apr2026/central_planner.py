from networkx import radius
import numpy as np
import numpy as _np
from scipy.interpolate import CubicSpline
from casadi import *
from utils import compute_line_deviation, add_obstacle_avoidance_constraint
import ipdb
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
import matplotlib as mpl
import os
from datetime import datetime
import uuid
from mpl_toolkits.mplot3d.art3d import Poly3DCollection, Line3DCollection
import matplotlib.cm as cm
import cvxpy as cp

plt.rcParams.update({
    "text.usetex": False,      # if LaTeX is installed
    "font.family": "serif",
    "font.size": 12,
    "axes.labelsize": 12,
    "axes.titlesize": 12,
    "legend.fontsize": 12,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
})

class CentralPlanner:
    def __init__(self, goals, radius, nx, nu, K, Tsim, dt, design_wts_nom, design_wts, bounds, F, epsilon_i, epsilon_min, epsilon_max, mu_mode="opt", mu_fixed=None):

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
        self.mu_mode = mu_mode    # "opt" or "fixed"
        self.mu_fixed = mu_fixed  # scalar in [0,1] when using "fixed"
        self.last_entry_time_windows = None
        # default: place plots in ./results unless changed from run_experiments
        self.output_dir = getattr(self, "output_dir", "results")
        # optional short tag for this experiment (set by run_experiments)
        self.exp_tag = getattr(self, "exp_tag", None)

    def draw_parabola_halfspaces(self, radius, ax, xlim=None, ylim=None):
        if xlim is None or ylim is None:
            xlim = ax.get_xlim()
            ylim = ax.get_ylim()

        x = np.linspace(xlim[0], xlim[1], 600)
        limt0 = 300.0
        limt1 = radius
        y_top = x**2 / limt0 + limt1+0.01
        y_bottom = -x**2 / limt0 - limt1-0.01

        y_top_clip = np.clip(y_top, ylim[0], ylim[1])
        y_bottom_clip = np.clip(y_bottom, ylim[0], ylim[1])

        ax.plot(x, y_top, linewidth=2, linestyle='-', alpha=0.9, zorder=1)
        ax.plot(x, y_bottom, linewidth=2, linestyle='-', alpha=0.9, zorder=1)

        m_top = y_top < ylim[1]
        ax.fill_between(
            x, np.maximum(y_top_clip, ylim[0]), ylim[1],
            where=m_top, alpha=0.18, zorder=0
        )

        m_bot = y_bottom > ylim[0]
        ax.fill_between(
            x, ylim[0], np.minimum(y_bottom_clip, ylim[1]),
            where=m_bot, alpha=0.18, zorder=0
        )

    def compute_crossing_times_cvxpy(self, active_indices, p_start_list, p_wp,
                                    T_min_list, T_max_list, T_pref,
                                    order_pairs=None, delta_sep=0.5,
                                    w_pref=None, solver_opts=None):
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
            for (i_local, j_local) in order_pairs:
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
        p_wp = p_wp = np.array([4, 0]) #np.array(self.goals[active_indices[0]][:2])

        # start positions
        p_start_list = [np.array(agent_states[i][:2]) for i in active_indices]

        # Tmin/Tmax (simple distance-based)
        v_nom = 1.0
        T_min = []
        T_max = []

        for idx in range(len(active_indices)):
            d = np.linalg.norm(p_wp - p_start_list[idx])
            tmin = 0.1 #d / v_nom
            T_min.append(tmin)
            T_max.append(tmin + 5.0)

        # Priority from Q_reported (higher → earlier)
        Q_all, Qf_all, R_all = self.design_wts
        Q  = [Q_all[i]  for i in active_indices]
        scores = [(i, Q[i][0][0]) for i in range(len(active_indices))]
        scores.sort(key=lambda x: -x[1])
        order = [s[0] for s in scores]

        order_pairs = [(order[k], order[k+1]) for k in range(len(order)-1)]
        # ipdb.set_trace()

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
        for i, j  in enumerate(active_indices): #range(len(active_indices)):
            T_sol[i] = 18+ (3-j)*2.0
        # ipdb.set_trace()
        return {active_indices[i]: float(T_sol[i]) for i in range(len(active_indices))}
    
    def _unique_save_path(self, base_name, ext="png"):
        """
        Build a unique path inside self.output_dir using exp_tag, timestamp and uuid.
        """
        # experiment-specific directory
        tag = self.exp_tag if (self.exp_tag is not None) else "default"
        dirpath = os.path.join(self.output_dir, tag)
        os.makedirs(dirpath, exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        uid = uuid.uuid4().hex[:8]
        filename = f"{base_name}_{timestamp}_{uid}.{ext}"
        return os.path.join(dirpath, filename)


    def is_agent_done(self, state, goal, tol=1e-2):
        return np.linalg.norm(state - goal) < tol

    def update_time(self, t):
        self.Tsim = np.round(self.Tsim - t)

    # ----------------- NEW PRIVATE HELPERS -----------------
    def clip_polygon_halfspace(self, poly, n, b):
        """Clip 2D polygon by halfspace n·x <= b"""
        def inside(p):
            return n @ p <= b + 1e-9

        def intersect(p1, p2):
            d = p2 - p1
            t = (b - n @ p1) / (n @ d)
            return p1 + t * d

        out = []
        for i in range(len(poly)):
            p, q = poly[i], poly[(i+1) % len(poly)]
            pin, qin = inside(p), inside(q)
            if pin and qin:
                out.append(q)
            elif pin and not qin:
                out.append(intersect(p, q))
            elif not pin and qin:
                out.append(intersect(p, q))
                out.append(q)
        return out

        # from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        # import matplotlib.pyplot as plt
        # import numpy as np


    def plot_halfspaces_and_trajectories_3d(
        self,
        trajectories,            # list of (2,T) arrays
        A_list_per_agent,        # list[agent][time] -> (m,2)
        b_list_per_agent,        # list[agent][time] -> (m,)
        t_eval,                  # (T,)
        dt,
        xlim=(-12,12),
        ylim=(-6,6),
        skip_t=None,
        save_path=None,
        show=True
    ):
        fig = plt.figure(figsize=(9,7))
        ax = fig.add_subplot(111, projection="3d")

        # -------- colors per agent --------
        n_agents = len(A_list_per_agent)
        agent_colors = plt.cm.tab10(np.linspace(0, 1, n_agents))

        # -------- reduce time slices aggressively --------
        if skip_t is None:
            skip_t = max(1, len(t_eval) // 20)   # ~20 slabs total

        # -------- base polygon (big bounding box) --------
        base_poly = np.array([
            [xlim[0], ylim[0]],
            [xlim[1], ylim[0]],
            [xlim[1], ylim[1]],
            [xlim[0], ylim[1]],
        ])

        # ================= HALFSPACE CORRIDORS =================
        for i in range(n_agents):
            for k in range(0, len(t_eval), skip_t):

                poly = base_poly.copy()
                A = A_list_per_agent[i][k]
                b = b_list_per_agent[i][k]

                # intersect all halfspaces (rows correspond to neighbors)
                for r in range(A.shape[0]):
                    # ipdb.set_trace()
                    poly = self.clip_polygon_halfspace(poly, A[r], b[r])
                    if len(poly) == 0:
                        break

                if len(poly) < 3:
                    continue

                z0 = t_eval[k]
                z1 = z0 + 0.4 * dt   # thin slab (important!)

                faces = []
                for j in range(len(poly)):
                    p, q = poly[j], poly[(j+1) % len(poly)]
                    faces.append([
                        (p[0], p[1], z0),
                        (q[0], q[1], z0),
                        (q[0], q[1], z1),
                        (p[0], p[1], z1),
                    ])

                pc = Poly3DCollection(
                    faces,
                    facecolor=agent_colors[i],
                    edgecolor=agent_colors[i],
                    alpha=0.12,       # translucent corridor
                    linewidth=0.8
                )
                ax.add_collection3d(pc)

        # ================= TRAJECTORIES =================
        for traj in trajectories:
            x, y = traj[0], traj[1]
            z = t_eval
            colors = cm.viridis((z - z.min()) / (z.max() - z.min()))

            for k in range(len(z) - 1):
                ax.plot(
                    x[k:k+2], y[k:k+2], z[k:k+2],
                    color=colors[k],
                    linewidth=3.0,   # make trajectories dominant
                    alpha=1.0
                )

        # -------- axes & view --------
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("time (s)")
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(float(t_eval.min()), float(t_eval.max()))
        ax.set_title("Feasible halfspace corridors with trajectories (x–y–t)")

        ax.view_init(elev=22, azim=-60)

        # -------- save & show --------
        if save_path is not None:
            fig.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"[Saved 3D halfspace plot] {save_path}")

        if show:
            plt.show()

   
    def plot_agent_halfspaces_3d1(self,
                                agent_local_index,
                                trajectories_full_hs,
                                A_list_per_agent,
                                b_list_per_agent,
                                t_eval,
                                xlim=None, ylim=None,
                                z_thickness=None,
                                skip_t=1,
                                facecolor=None,
                                edgecolor="k",
                                facealpha=0.30,
                                save_path=None,
                                show=True):
        """
        Plot 3D (x,y,t) halfspace slabs for a single agent (indexed by
        agent_local_index in the lists A_list_per_agent/b_list_per_agent),
        and plot that agent's trajectory colored by time.

        - agent_local_index: index into A_list_per_agent/b_list_per_agent and trajectories_full_hs
        (i.e., 0..n_active-1, NOT global agent ID if you used active_indices).
        - trajectories_full_hs: list of (nx, T) arrays for each active agent (use [:2,:]).
        - A_list_per_agent: list per agent -> list per time -> array (m,2).
        - b_list_per_agent: list per agent -> list per time -> array (m,).
        - t_eval: array-like times of length T.
        """
        import numpy as _np
        import matplotlib.pyplot as plt
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        import matplotlib.cm as cm
        import matplotlib.colors as mcolors

        def _lighten_color(color, amount=0.75):
            c = _np.array(mcolors.to_rgb(color))
            return tuple(1 - amount * (1 - c))

        # ---- helpers (local, small and robust) ----
        def _to_np(x):
            return _np.asarray(x, dtype=float)

        def _clip_poly_by_halfspace(poly, n, b, eps=1e-9):
            """
            Clip polygon (list of [x,y]) by halfspace n·p <= b.
            Returns list of points (possibly empty). Works with list or ndarray input.
            """
            if poly is None or len(poly) == 0:
                return []
            poly_pts = [ _np.asarray(p, dtype=float) for p in poly ]

            def inside(pt):
                return float(n[0]*pt[0] + n[1]*pt[1]) <= (float(b) + eps)

            def intersect(p1, p2):
                p1 = _np.asarray(p1, dtype=float); p2 = _np.asarray(p2, dtype=float)
                d = p2 - p1
                denom = n[0]*d[0] + n[1]*d[1]
                if abs(denom) < 1e-12:
                    return None
                t = (float(b) - (n[0]*p1[0] + n[1]*p1[1])) / denom
                # clamp
                if t < -1e-9 or t > 1+1e-9:
                    return None
                return (p1 + t*d).tolist()

            out = []
            N = len(poly_pts)
            for i in range(N):
                cur = poly_pts[i]; nxt = poly_pts[(i+1)%N]
                cur_in = inside(cur); nxt_in = inside(nxt)
                if cur_in and nxt_in:
                    out.append(nxt.tolist())
                elif cur_in and (not nxt_in):
                    p = intersect(cur, nxt)
                    if p is not None:
                        out.append(p)
                elif (not cur_in) and nxt_in:
                    p = intersect(cur, nxt)
                    if p is not None:
                        out.append(p)
                    out.append(nxt.tolist())
                # else both outside -> nothing
            return out

        # ---- prepare data ----
        n_agents_active = len(trajectories_full_hs)
        if agent_local_index < 0 or agent_local_index >= n_agents_active:
            raise IndexError("agent_local_index out of range for provided trajectories")
        T = len(t_eval)
        times = _to_np(t_eval).ravel()
        if z_thickness is None:
            dt = float(_np.mean(_np.diff(times))) if T>1 else 1.0
            z_thickness = 0.6 * dt
        else:
            dt = float(_np.mean(_np.diff(times))) if T>1 else 1.0

        # XY bounds
        traj = _to_np(trajectories_full_hs[agent_local_index])
        if traj.shape[0] < 2:
            raise ValueError("trajectory must have at least 2 rows (x,y)")
        all_x = traj[0,:]; all_y = traj[1,:]
        if xlim is None:
            xpad = 1.0; xlim = (float(all_x.min()-xpad), float(all_x.max()+xpad))
        if ylim is None:
            ypad = 1.0; ylim = (float(all_y.min()-ypad), float(all_y.max()+ypad))

        # choose face color if none: one color from a qualitative palette
        if facecolor is None:
            # pick a color using a cycle based on agent index
            # palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
            palette = ["#d62728", "#2ca02c", "#1f77b4", "#ff7f0e", "#9467bd"]
            facecolor = palette[agent_local_index % len(palette)]

        # base polygon to start clipping
        base_poly = [(xlim[0], ylim[0]), (xlim[1], ylim[0]), (xlim[1], ylim[1]), (xlim[0], ylim[1])]

        # ---- build figure ----
        fig = plt.figure(figsize=(9,7))
        ax = fig.add_subplot(111, projection='3d')

        # draw stacked halfspace slabs for this one agent
        A_list = A_list_per_agent[agent_local_index]
        b_list = b_list_per_agent[agent_local_index]

        for k in range(0, min(len(A_list), T), max(1, skip_t)):
            A_k = _to_np(A_list[k])
            b_k = _to_np(b_list[k]).ravel()
            # start from full base and clip by all rows
            poly = [p for p in base_poly]
            # A_k may be shape (m,2). iterate rows in order (this preserves your described ordering).
            for r in range(A_k.shape[0]):
                nvec = A_k[r,:2].tolist()
                br = float(b_k[r])
                poly = _clip_poly_by_halfspace(poly, nvec, br)
                if len(poly) < 3:
                    break
            if len(poly) < 3:
                continue

            z0 = float(times[k])
            z1 = z0 + z_thickness

            faces = []
            # side faces
            for j in range(len(poly)):
                p = poly[j]; q = poly[(j+1)%len(poly)]
                faces.append([(p[0], p[1], z0),
                            (q[0], q[1], z0),
                            (q[0], q[1], z1),
                            (p[0], p[1], z1)])
            # optional top face to make region readable
            top = [(p[0], p[1], z1) for p in poly]
            faces.append(top)

            # pc = Poly3DCollection(faces, facecolors=facecolor, edgecolors=edgecolor,
            #                       linewidths=0.4, alpha=facealpha)
            halfspace_facecolor = _lighten_color(facecolor, amount=0.65)

            pc = Poly3DCollection(
                faces,
                facecolors=halfspace_facecolor,
                edgecolors=halfspace_facecolor,
                linewidths=0.35,
                alpha=facealpha
            )
            ax.add_collection3d(pc)

        # ---- plot agent trajectory (color graded by time) ----
        # cmap = cm.get_cmap("viridis")
        # zvals = times
        # zmin, zmax = float(zvals.min()), float(zvals.max()) if zvals.size>0 else (0.0,1.0)
        # # draw small segment-by-segment to approximate gradient
        # for k in range(len(zvals)-1):
        #     c = cmap((float(zvals[k]) - zmin) / max(1e-12, zmax - zmin))
        #     ax.plot([traj[0,k], traj[0,k+1]],
        #             [traj[1,k], traj[1,k+1]],
        #             [zvals[k], zvals[k+1]],
        #             color=c, linewidth=2.5)

        zvals = times

        ax.plot(
            traj[0, :],
            traj[1, :],
            zvals,
            color=facecolor,
            linewidth=3.0,
            solid_capstyle='round'
        )

        # mark start and goal
        ax.scatter(traj[0,0], traj[1,0], zvals[0], color='k', s=40, marker='o', label='start')
        ax.scatter(traj[0,-1], traj[1,-1], zvals[-1], color='k', s=40, marker='s', label='goal')
        ax.view_init(elev=22, azim=-58)

        # ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        # ax.set_zlim(float(times[0] - 0.5*dt), float(times[-1] + 0.5*dt))
        # # ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("time (s)")
        # ax.set_xlabel("x (m)", labelpad=2)
        # ax.set_ylabel("y (m)", labelpad=2)
        # ax.set_zlabel("")   # suppress default clipped 3D z-label

        # # manual z-axis label
        # ax.text2D(0.96, 0.55, r"time (s)", transform=ax.transAxes,
        #         rotation=90, va='center', ha='left')
        # ax.set_title(f"Agent {agent_local_index+1} halfspace corridor & trajectory $(x$-$y$-$t)$")

        # colorbar for time (create a proxy line)
        # sm = cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=zmin, vmax=zmax))
        # sm.set_array([])
        # cb = fig.colorbar(sm, ax=ax, fraction=0.04, pad=0.08)
        # cb.set_label("time (s)")

        ax.view_init(elev=22, azim=-58)

        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        ax.set_zlim(float(times[0] - 0.5*dt), float(times[-1] + 0.5*dt))

        ax.set_xlabel(r"$x \ (m)$", labelpad=2)
        ax.set_ylabel(r"$y (m)$", labelpad=2)
        ax.set_zlabel("")

        ax.text2D(0.96, 0.55, r"time (s)", transform=ax.transAxes,
                rotation=90, va='center', ha='left')

        ax.set_title(rf"Agent {agent_local_index+1} halfspace corridor & trajectory $(x$-$y$-$t)$", fontsize=12)
        # legend
        ax.legend(loc='upper left')

        # save if requested

        fig.subplots_adjust(left=0.02, right=0.86, bottom=0.06, top=0.94)

        # save if requested
        if save_path is not None:
            fig.savefig(save_path, dpi=300, bbox_inches='tight', pad_inches=0.1)
            print(f"[Saved] {save_path}")

        # show interactively (rotatable)
        if show:
            plt.show()
        else:
            plt.close(fig)

    # ----------------- END NEW HELPERS -----------------

    def plan(self, agent_states, agent_histories, curr_time, save_dir=None, exp_tag=None):
        if save_dir is not None:
            self.output_dir = save_dir
        if exp_tag is not None:
            self.exp_tag = exp_tag

        active_indices = []
        active_states = []
        active_goals = []

        # === Initialize parameters for Central planner ===
        # Tsim=20
        # dt=0.1
        Tsim= self.Tsim
        dt= self.dt
        polydeg = 5  # Polynomial degree for trajectory fitting
        # curr_time=np.round(curr_time, 2)  # 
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
            print("[Planner] All agents have reached their goals. Reusing last results.")
            results = {}
            for i in range(len(self.goals)):
                last_state = np.array(agent_states[i])
                knots = list(t_eval) #list(self.last_time_eval[i])
                alpha=0.0
                vcg_i=0.0
                epsilon_bar_i =  self.epsilon_max
                weighted_voronoi_coeffs[i]={"A": [], "b": [], "time": []}
                results[i] = {
                    "traj": np.tile(last_state.reshape(self.nx, 1), (1, len(knots)+1)),
                    "control": np.tile(np.zeros((self.nu, 1)), (1, len(knots))),
                    "vcg": vcg_i,
                    "vcg_trunc": 0.0,
                    "epsilon": epsilon_bar_i,
                    "time": knots,
                    "spline": {
                        "x_vals": [float(last_state[0])] * len(knots),
                        "y_vals": [float(last_state[1])] * len(knots),
                        "knots": knots
                    },
                    "residual": 0.0,
                    "voronoi": weighted_voronoi_coeffs[i],
                    "full_cost": 0.0,
                    "mu": 0.0,
                    "entry_time_windows": 0.0
                }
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
            self.last_entry_time_windows = [results[i]["entry_time_windows"] for i in sorted(results.keys())]
            return results

        Tref=None
        entry_time_map = self.compute_entry_time_map(active_indices, Tref, agent_states)

        trajectories_full, full_costs, controls_full= self.run_ocp_simulation(agent_states, self.goals, active_indices, t_eval, entry_time_windows=entry_time_map)
        self.plot_trajectories_with_refs(
            trajectories=trajectories_full,
            x0_all=agent_states,
            xg_all= self.goals,
            agent_indices=active_indices,
            title="3-Agent Trajectories with References"
        )
 
        if agent_no > 1:
            self.plot_pairwise_distances(trajectories_full, active_indices, self.radius, "central_planner_agent_pairwise_distances.png")

        voronoi_wts= np.zeros(len(active_indices)) 
        for k,t in enumerate(t_eval):
            positions = np.array([traj[:2, k] for traj in trajectories_full])
            A_list, b_list = self.compute_weighted_voronoi_v2(positions, voronoi_wts, t)
            for idx, agent_idx in enumerate(active_indices):
                if agent_idx not in weighted_voronoi_coeffs:
                    weighted_voronoi_coeffs[agent_idx] = {"A": [], "b": [], "time": []}           
                weighted_voronoi_coeffs[agent_idx]["A"].append(A_list[idx])
                weighted_voronoi_coeffs[agent_idx]["b"].append(b_list[idx])
                weighted_voronoi_coeffs[agent_idx]["time"].append(t)   

        pp=0

        trajectories_full_hs, full_costs_hs, controls_hs, mu, b_list_mod, A_opt = \
            self.run_ocp_simulation_halfspace(
                trajectories_full,
                agent_states,
                self.goals,
                weighted_voronoi_coeffs,
                active_indices,
                t_eval,
                pp,
                entry_time_windows=entry_time_map,
                dt=self.dt
            )
        
        # trajectories_full_hs,   full_costs_hs, controls_hs, mu, b_list_mod, A_opt = self.run_ocp_simulation_halfspace(agent_states, self.goals, weighted_voronoi_coeffs, active_indices, t_eval, pp)
        self.plot_trajectories_with_refs(
            trajectories=trajectories_full_hs,
            x0_all=agent_states,
            xg_all= self.goals,
            agent_indices=active_indices,
            title="3-Agent Trajectories with References (Half-Space Constraints)"
        )
        
        # ipdb.set_trace()  # Debugging line
        # self.animate_central_plan(
        #     trajectories_full=trajectories_full_hs,
        #     t_eval=t_eval,
        #     radius=self.radius,
        #     save_path="central_planner_ref_traj_halfspace.gif"
        # )

        #%%%%%%%% Added after  optimizing A matrix in halfspace solver %%%%%%%%
        for k,t in enumerate(t_eval):
            for idx, agent_idx in enumerate(active_indices):
                weighted_voronoi_coeffs[agent_idx]["A"][k] = A_opt[idx][k]

        if agent_no > 1:
            self.plot_pairwise_distances(trajectories_full_hs, active_indices, self.radius, "central_planner_agent_pairwise_distances_halfspace.png")

        ##################################################################
        # New: time-gradient XY plot saved uniquely per experiment
        try:
            savepath = self._unique_save_path("central_time_gradient")
            self.plot_trajectories_time_gradient(
                trajectories_full,
                t_eval=t_eval,
                cmap="viridis",
                linewidth=3,
                title="Central plan (time gradient)",
                save_path=savepath
            )
        except Exception as e:
            print("Warning: time-gradient plot failed:", e)

        try:
            savepath2 = self._unique_save_path("compare_stage1_stage2")
            self.compare_stage1_stage2(
                stage1_trajs=trajectories_full,
                stage2_trajs= trajectories_full_hs,
                t_eval=t_eval,
                stage1_cmap="plasma",
                stage2_cmap="viridis",
                linewidth=2,
                num_bins=30,
                save_path=savepath2,
                suptitle="Stage1 vs Stage2"
            )
        except Exception as e:
            print("Warning: compare_stage1_stage2 plot skipped:", e)

        # ---------- NEW: nicer 3D halfspace + traj visualization ----------
        savepath3d = self._unique_save_path("halfspaces_trajectories_3d")
        self.plot_halfspaces_and_trajectories_3d(
            trajectories=trajectories_full_hs,
            A_list_per_agent=[weighted_voronoi_coeffs[i]["A"] for i in active_indices],
            b_list_per_agent=b_list_mod,
            t_eval=t_eval,
            dt=self.dt,
            skip_t=15,
            save_path=savepath3d,
            show=True      # set False if running batch experiments
        )

        for idx_local in range(len(trajectories_full_hs)):
            savepath = self._unique_save_path(f"agent{active_indices[idx_local]+1}_halfspace3d")
            self.plot_agent_halfspaces_3d1(
                agent_local_index=idx_local,
                trajectories_full_hs=trajectories_full_hs,
                A_list_per_agent=[weighted_voronoi_coeffs[i]["A"] for i in active_indices],
                b_list_per_agent=b_list_mod,        # as returned by your halfspace solver
                t_eval=t_eval,
                skip_t=15, #max(1, int(len(t_eval)/40)),   # downsample the stacks visually
                facealpha=0.15,
                facecolor=None,   # auto pick
                save_path=savepath,
                show=False        # set True if you want interactive rotation now
            )

       
        # ---------- end 3D halfspace visualization ----------

        ##################################################################

        # === Compute VCG payments ===
        vcg_payments = []
        vcg_trunc = []

        if agent_no > 1:
            epsilon_safe = []
            r = self.radius
            for i,idxi in enumerate(active_indices):
                print(f"\n[VCG] Evaluating payment for Agent {i+1}...")
                keep = [idxj for idxj in active_indices if idxj != idxi]
                # traj_full_ref= [trajectories_full[indexx] for indexx in keep]
                Trefi= None
                entry_time_map_minus = self.compute_entry_time_map(keep, Trefi, agent_states)

                trajectories_minus_full, full_minus_costs, controls_minus_full= self.run_ocp_simulation(agent_states, self.goals, keep, t_eval, entry_time_windows=entry_time_map_minus)

                weighted_voronoi_coeffs_minus = {}
                for k,t in enumerate(t_eval):
                    positions_minus = np.array([traj[:2, k] for traj in trajectories_minus_full]) #traj_full_ref])
                    voronoi_wts_minus= np.zeros(len(keep))
                    A_list_minus, b_list_minus = self.compute_weighted_voronoi_v2(positions_minus, voronoi_wts_minus, t)
                    for idx, agent_idx in enumerate(keep):
                        if agent_idx not in weighted_voronoi_coeffs_minus:
                            weighted_voronoi_coeffs_minus[agent_idx] = {"A": [], "b": [], "time": []}           
                        weighted_voronoi_coeffs_minus[agent_idx]["A"].append(A_list_minus[idx])
                        weighted_voronoi_coeffs_minus[agent_idx]["b"].append(b_list_minus[idx])
                        weighted_voronoi_coeffs_minus[agent_idx]["time"].append(t)   
                # if i==1:
                #     ipdb.set_trace()

                trajectories_minus_i_hs, cost_minus_i_hs, controls_minus_hs, mu_minus, b_list_mod_minus, A_list_mod_minus = \
                    self.run_ocp_simulation_halfspace(
                        trajectories_minus_full,
                        agent_states,
                        self.goals,
                        weighted_voronoi_coeffs_minus,
                        keep,
                        t_eval,
                        pp,
                        entry_time_windows=entry_time_map_minus,
                        dt=self.dt
                    )

                # trajectories_minus_i_hs, cost_minus_i_hs, controls_minus_hs, mu_minus, b_list_mod_minus, A_list_mod_minus = self.run_ocp_simulation_halfspace(agent_states, self.goals, weighted_voronoi_coeffs_minus, keep, t_eval, pp)

                # cost_minus_i_np = np.array(cost_minus_i_hs)
                # cost_without_i = np.sum(cost_minus_i_np)
                full_costs_np= np.array(full_costs_hs)
                # cost_with_i = np.sum(full_costs_np[j] for j,idxj in enumerate(keep) if idxj !=idxi)
                # p_i = -cost_without_i + cost_with_i
                # vcg_payments.append(p_i)
                # costs when agent i is removed (sum of remaining agents' costs)
                C_all = float(np.sum(full_costs_np))         # total cost with all agents
                c_i  = float(full_costs_np[i])               # agent i's own cost in the full solution

                # cost_with_i should be OTHERs' cost when i is present:
                cost_with_i    = C_all - c_i                 # = sum of others' costs in the full run

                # cost_without_i should be total cost when i removed (others re-optimized):
                cost_without_i = float(np.sum(cost_minus_i_hs))   # = C_{-i}


                # VCG payment: cost without i  -  (sum of others' costs with i)
                p_i = -cost_without_i + cost_with_i
                # ipdb.set_trace()
                vcg_payments.append(p_i)

                vcg_trunc.append(cost_with_i)
                # ipdb.set_trace()
                traj_i = trajectories_full_hs[i][:2]
                min_dist_i = np.inf
                for j,idxj in enumerate(active_indices):
                    if idxi == idxj:
                        continue
                    traj_j = trajectories_full_hs[j][:2]
                    dists = np.sqrt(np.sum((traj_i - traj_j) ** 2, axis=0))
                    min_dist_ij = np.min(dists)
                    min_dist_i = min(min_dist_i, min_dist_ij)
                epsilon_i = 0.5 * (min_dist_i - 2 * r)
                if epsilon_i < 0:
                    print(f"[VCG] Agent {i+1} has negative safe epsilon: {epsilon_i}.")
                epsilon_i = np.clip(epsilon_i, self.epsilon_min, self.epsilon_max)
                epsilon_safe.append(epsilon_i)

            for k,t in enumerate(t_eval):
                for idx, agent_idx in enumerate(active_indices):
                    weighted_voronoi_coeffs[agent_idx]["b"][k] = b_list_mod[idx][k]

        else:
            print("[VCG] Only one agent, no payment needed.")
            vcg_payments = [0.0]
            epsilon_safe = [self.epsilon_max]
            agent_idx=active_indices[0]
            weighted_voronoi_coeffs[agent_idx]={"A": [], "b": [], "time": []}
            mu=0.0

        # === Build full agent-wise output ===
        results = {}
        for idx, agent_idx in enumerate(active_indices):
            pos_np = trajectories_full_hs[idx][:2]
            times = (t_eval).tolist()
            x_vals = pos_np[0, :].tolist()
            y_vals = pos_np[1, :].tolist()

            cs_x = CubicSpline(times, x_vals)
            cs_y = CubicSpline(times, y_vals)
            x_fit = cs_x(times)
            y_fit = cs_y(times)
            err = np.sqrt((x_fit - pos_np[0, :])**2 + (y_fit - pos_np[1, :])**2)

            epsilon_bar_i = epsilon_safe[idx]

            results[agent_idx] = {
                "traj": trajectories_full_hs[idx],
                "control": controls_hs[idx],
                "vcg": vcg_payments[idx],
                "vcg_trunc": vcg_trunc[idx],
                "epsilon": epsilon_bar_i,
                "time": times,
                "spline": {
                    "x_vals": x_vals,
                    "y_vals": y_vals,
                    "knots": times
                },
                "residual": 0.0,
                "voronoi": weighted_voronoi_coeffs[agent_idx],
                "full_cost": full_costs_np[idx],
                "mu": mu,
                "entry_time_windows": entry_time_map[agent_idx]
            }

        # Add done agents from last known trajectories
        for i in range(len(self.goals)):
            if i not in results:
                last_state = np.array(agent_states[i]).reshape(self.nx, 1)
                T = trajectories_full[0].shape[1]
                traj_constant = np.tile(last_state, (1, T))
                knots = list(t_eval + curr_time*0.0)
                alpha = 0.0
                vcg_i = 0.0
                epsilon_bar_i = self.epsilon_max
                results[i] = {
                    "traj": np.tile(last_state.reshape(self.nx, 1), (1, T)),
                    "control": np.tile(np.zeros((self.nu, 1)), (1, T-1)),
                    "vcg": 0.0,
                    "vcg_trunc": 0.0,
                    "epsilon": epsilon_bar_i,
                    "time": knots,
                    "spline": {
                        "x_vals": [float(last_state[0])] * len(knots),
                        "y_vals": [float(last_state[1])] * len(knots),
                        "knots": knots
                    },
                    "residual": 0.0,
                    "voronoi": {"A": [], "b": [], "time": []},
                    "full_cost": 0.0,
                    "mu": 0.0,
                    "entry_time_windows": 0.0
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
        self.last_entry_time_windows = [results[i]["entry_time_windows"] for i in sorted(results.keys())]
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

        if n_agents >1:
            for i in range(n_agents):
                Ai = []
                bi = []
                for j in range(n_agents):
                    if i == j:
                        continue
                    pi = positions[i]
                    pj = positions[j]
                    wi = weights[i]
                    wj = weights[j]
                    
                    normal= (pj-pi)
                    distc= np.linalg.norm(normal)
                    normal /= (np.linalg.norm(normal)+ 1e-5)
                    midpoint = 0.5 * (pi + pj)
                    offset = np.dot(normal, midpoint) # instead of mid point
                    normalf= np.transpose(normal)

                    delta_mag = -1 #wj- wi #(wi - wj) / (wi + wj + 1e-6)
                    dist= np.linalg.norm(pi-pj)/2 
                    delta_mag= delta_mag* dist- np.sign(delta_mag)* self.radius
                    delta_magf= np.clip(delta_mag, -dist+self.radius, dist-self.radius) 
                  
                    shift= normal* delta_magf
                    # shift= shift*0.0  
                    # ipdb.set_trace()
                    offsetf0= np.dot(normal, pi) #pi-normal*self.radius) #midpoint+shift.squeeze())

                    normal= normal #* (side)
                    offsetf= offsetf0 +0*np.dot(normal, normal*self.radius) #* (side) 

                    Ai.append(normal)
                    bi.append(offsetf)

                # ipdb.set_trace()

                A_list.append(np.array(Ai))
                b_list.append(np.array(bi))


        return A_list, b_list


    def generate_linear_refs(self, x0_list, xg_list, len):
        refs = []
        for x0, xg in zip(x0_list, xg_list):
            x_line = np.linspace(x0[0], xg[0], len)
            y_line = np.linspace(x0[1], xg[1], len)
            refs.append(np.stack([x_line, y_line]).squeeze())  # shape (2, T) ************** squeeze is very important
        return refs
    
    def run_ocp_simulation(self, x0_all, xg_all, agent_indices, t_eval, entry_time_windows=None):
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
        # ipdb.set_trace()
        F= self.F
        radius = self.radius
        K = self.K
        nx=self.nx
        nu=self.nu
        # Extract relevant agent data
        x0_subset =horzcat(*[DM(x0_all[i]) for i in agent_indices]) 
        xg_subset = [DM(xg_all[i]) for i in agent_indices]
        agent_no = len(agent_indices)

        # Build planner
        # planner = self.build_agent_planner(xg_subset, radius, agent_no)

        # Init states
        x = x0_subset
        x_hist =[]# [x]
        u_hist=[]
        outputs,J_i_vals, J_terminal_vals = self.build_agent_planner(x, xg_subset, radius, agent_no,agent_indices, entry_time_windows=entry_time_windows)
        # ipdb.set_trace()
        U_out = DM(outputs[0])
        X_out = DM(outputs[1])
        # J_i_vals = outputs[2:2 + agent_no] #DM(outputs[2:2 + agent_no])
        # J_terminal_vals =  outputs[2 + agent_no:] #DM(outputs[2 + agent_no:])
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
        return trajectories, cost_per_agent, controls

    # def run_ocp_simulation_halfspace(self, x0_all, xg_all, weighted_voronoi_coeffs, agent_indices, t_eval,pp):
    def run_ocp_simulation_halfspace(self, trajectories_full, x0_all, xg_all, weighted_voronoi_coeffs,
                                 agent_indices, t_eval, pp,
                                 entry_time_windows=None, dt=None):
        F= self.F
        radius = self.radius
        K = self.K
        nx=self.nx
        nu=self.nu
        # Extract relevant agent data
        x0_subset =horzcat(*[DM(x0_all[i]) for i in agent_indices]) 
        xg_subset = [DM(xg_all[i]) for i in agent_indices]
        agent_no = len(agent_indices)

        # Build planner
        # planner = self.build_agent_planner(xg_subset, radius, agent_no)

        # Init states
        x = x0_subset
        x_hist = [] #[x]
        u_hist=[]
        # outputs,J_i_vals, J_terminal_vals = self.build_agent_planner_halfspace(x, xg_subset, radius, agent_no, weighted_voronoi_coeffs,agent_indices,pp)
        outputs,J_i_vals, J_terminal_vals = self.build_agent_planner_halfspace(
            trajectories_full, x, xg_subset, radius, agent_no,
            weighted_voronoi_coeffs, agent_indices, pp,
            entry_time_windows=entry_time_windows,
            dt=self.dt
        )
        
        
        # ipdb.set_trace()
        # U_out = DM(outputs[0])
        U_out = DM(outputs[0])
        X_out = DM(outputs[1])
        mu= (outputs[2])
        b_list_mod= (outputs[3])
        A_mod= (outputs[4])

              
        # J_i_vals = outputs[2:2 + agent_no] #DM(outputs[2:2 + agent_no])
        # J_terminal_vals =  outputs[2 + agent_no:] #DM(outputs[2 + agent_no:])
        cost_per_agent = [DM(J_i_vals[i] + J_terminal_vals[i]) for i in range(agent_no)]

        x_hist.append(X_out)
        u_hist.append(U_out)
        # Extract trajectories
        X_opt = horzcat(*x_hist)
        U_opt = horzcat(*u_hist)
        X_np = np.array(X_opt)
        U_np = np.array(U_opt)
        trajectories = [X_np[:, i::agent_no] for i in range(agent_no)]
        # trajectories= trajectories_full # override with stage 1 trajs for better visualization of halfspace changes
        controls = [U_np[:, i::agent_no] for i in range(agent_no)]
        return trajectories, cost_per_agent, controls, mu, b_list_mod, A_mod

    def build_agent_planner(self, x0, x_ref, radius, agent_no, agent_indices, entry_time_windows=None):
        K=self.K
        F=self.F
        nx=self.nx
        nu=self.nu
        x_lb, x_ub, u_lb, u_ub = self.bounds
        # Q, Qf, R = self.design_wts_nom
        Q_all, Qf_all, R_all = self.design_wts
    
        Q  = [Q_all[i]  for i in agent_indices]
        Qf = [Qf_all[i] for i in agent_indices]
        R  = [R_all[i]  for i in agent_indices]
        steps=int(self.Tsim / self.dt)

        opti = Opti()
        X = opti.variable(nx, (steps + 1) * agent_no)
        U = opti.variable(nu, steps * agent_no)
        # x0 = opti.parameter(nx, agent_no)
        eta_ic = opti.variable(nx,agent_no)  # slack for initial condition
        eta_ic_lb=[-0.001]*nx
        eta_ic_ub=[0.001]*nx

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
                J_i[i] += 0.5 * ((xk - x_ref_i).T @ Q[i] @ (xk - x_ref_i) + uk.T @ R[i] @ uk)  #stage cost


                # State and control constraints
                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        ## print(t_entry)
                        k_entry = int(round(t_entry / self.dt))
                        # # ipdb.set_trace()
                        if k >= k_entry:      
                            # ipdb.set_trace()
                            opti.subject_to(xk == x_ref_i)                  

                # ## corridor constraints
                opti.subject_to(xk[1]-((xk[0])**2)/300.0 -0.01<= 0.0)
                opti.subject_to(xk[1]+((xk[0])**2)/300.0 +0.01>= 0.0)
                # r = radius  # your agent radius


            x_final = X[:, steps * agent_no + i]
            # State and control constraints
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))


            J_terminal_i[i] += 0.0 * (x_final - x_ref_i).T @ Qf[i] @ (x_final - x_ref_i)   #terminal cost
            opti.subject_to(X[:, i] == x0[:, i]) #+0*eta_ic[:, i])     #initial condition
            opti.subject_to(x_final == x_ref_i)  #final condition
            # opti.subject_to(opti.bounded(eta_ic_lb, eta_ic[:,i], eta_ic_ub))
            # J_i[i] += 1e8 *0 * sumsqr(eta_ic[:,i])

        # Collision constraints
        for k in range(steps+1):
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
        # ipdb.set_trace()
        opti.minimize(J_total)

        # Solver setup
        opti.solver('ipopt', {
            'ipopt.tol': 1e-6,
            'ipopt.constr_viol_tol': 1e-6,
            'ipopt.acceptable_tol': 1e-6,
            'ipopt.acceptable_constr_viol_tol': 1e-6,
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.max_iter': 10000
        })
        sol= opti.solve()
        outputs= [sol.value(U), sol.value(X)]
        J_i_vals = sol.value(vertcat(*J_i))
        J_terminal_vals = sol.value(vertcat(*J_terminal_i))
        return outputs, [sol.value(e) for e in J_i], [sol.value(e) for e in J_terminal_i]

    # def build_agent_planner_halfspace(self, x0, x_ref, radius, agent_no, weighted_voronoi_coeffs, agent_indices, pp):
    def build_agent_planner_halfspace(self, trajectories_full, x0, x_ref, radius, agent_no,
                                  weighted_voronoi_coeffs, agent_indices, pp,
                                  entry_time_windows=None, dt=None):
        K = self.K
        F = self.F
        nx = self.nx
        nu = self.nu
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q_all, Qf_all, R_all = self.design_wts
        steps = int(self.Tsim / self.dt)
        
            # symbolic A/b stores (MX expressions)
        A_list_store0   = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        b_list_store0  = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        b_list_store   = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        time_stamps_store0 = [None for _ in range(agent_no)]

        A_vals_return= A_list_store0
        b_vals_return = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
        mu_list = [None for _ in range(steps + 1)]
        mu_vals_return = [None for _ in range(agent_no)]   
                    
        for j in range(agent_no):
            voronoi =  weighted_voronoi_coeffs[agent_indices[j]]
            Amat, Bvec, tvec = voronoi["A"], voronoi["b"], voronoi["time"]
            for k in range(steps+1):
                A_list_store0[j][k] = DM(Amat[k])
                b_list_store0[j][k] = DM(Bvec[k])
                b_list_store[j][k] = DM(Bvec[k])*0.0
                time_stamps_store0[j] = np.array(tvec)     

        for i in range(agent_no):

            b_list_store   = [[None for _ in range(steps + 1)] for _ in range(agent_no)]
            for j in range(agent_no):
                for k in range(steps + 1):
                    b_list_store[j][k] =  DM(b_list_store0[j][k])*0.0 

            g= agent_indices[i]
            Q  = Q_all[g]
            Qf = Qf_all[g]
            R  = R_all[g]


            opti = Opti()
            X = opti.variable(nx, (steps + 1)) 
            U = opti.variable(nu, (steps))
    


            mu_array = [opti.variable(1, agent_no) for _ in range(steps + 1)]
            mu_is_variable = True


            J_i0          = 0.0
            J_terminal_i0 = 0.0
            J_total0      = 0.0

            # Dynamics + per-agent cost and constraints
            # for i in range(agent_no):
            x_ref_i = DM(x_ref[i])
            for k in range(steps):
                idx = k 
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + 1] == x_next)

                J_i0 += 0.5 * ((xk - x_ref_i).T @ Q @ (xk - x_ref_i)+ uk.T @ R @ uk) 

                # opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                # State and control constraints
                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        ## print(t_entry)
                        k_entry = int(round(t_entry / self.dt))
                        # # ipdb.set_trace()
                        if k >= k_entry:      
                            # ipdb.set_trace()
                            opti.subject_to(xk == x_ref_i)  
 
                # # corridor constraints
                # # if 1/self.dt <= k <= 3/self.dt:  # only enforce in middle portion of horizon (t=3..12s)
                opti.subject_to(xk[1] - ((xk[0])**2) / 300.0 - 0.01 <= 0.0)
                opti.subject_to(xk[1] + ((xk[0])**2) / 300.0 + 0.01 >= 0.0)


            x_final = X[:, steps]
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

            J_terminal_i0 += 0.0 * (x_final - x_ref_i).T @ Qf @ (x_final - x_ref_i)

            opti.subject_to(X[:, 0] == x0[:, i]) # + 0 * eta_ic[:, i])
            opti.subject_to(x_final == x_ref_i)
            # opti.subject_to(opti.bounded(eta_ic_lb, eta_ic[:, i], eta_ic_ub))
            

            # note: you had a 1e8 * 0 penalty multiplied by 0 previously; keep it omitted for now

            # μ constraints if variable
            for k in range(steps + 1):
                mu = mu_array[k]
    
                opti.subject_to(mu[0, i] == 0)
                for m in range(agent_no):
                    if m != i:
                        opti.subject_to(opti.bounded(0, mu[0, m], 1))
                        # opti.subject_to(mu[m, i] + mu[i, m] == 1)

            # Half-space constraints assembled with μ
            # for i in range(agent_no):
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

                    # if mu_is_variable:
                        # mu_k is agent_no x agent_no matrix (MX)
                    mu_ij = mu_k[0, neighbours[m_idx]]
                    # else:
                    #     mu_ij = DM(self.mu_fixed)

                    comb_b = mu_ij * b_i_expr - (1 - mu_ij) * b_j_expr -1*radius
                    # comb_b = 0.5 * b_i_expr - (1 - 0.5) * b_j_expr - radius
                    b_new_rows.append(comb_b)

                b_combined = vertcat(*b_new_rows)
                b_list_store[i][k] = b_combined

                # Use symbolic A_list_store directly (don't cast to DM)
                A_row = A_list_store0[i][k]   # (m,2) MX
                opti.subject_to(A_row @ pi <= b_list_store[i][k])


            # # Collision constraints
            # for k in range(steps+1):
            #     for i in range(agent_no):
            #         xi = X[:, k * agent_no + i]
            #         for j in range(i + 1, agent_no):
            #             xj = X[:, k * agent_no + j]
            #             add_obstacle_avoidance_constraint(opti, xi, xj, radius)
            # Objective
            # for j_expr in J_i:
            #     J_total += j_expr
            # for j_expr in J_terminal_i:
            #     J_total += j_expr
            
            J_total0 = J_i0 + J_terminal_i0

            opti.minimize(J_total0)

            opti.solver('ipopt', {
                'ipopt.tol': 1e-6,
                'ipopt.constr_viol_tol': 1e-6,
                'ipopt.acceptable_tol': 1e-6,
                'ipopt.acceptable_constr_viol_tol': 1e-6,
                'ipopt.print_level': 0,
                'print_time': 0,
                'ipopt.max_iter': 5000
            })

            sol = opti.solve()

            # Collect numeric results
            
            X_sol = sol.value(X)

            mu_vals = [np.array(sol.value(mu_array[k])).reshape(-1) for k in range(steps + 1)]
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

            mu_list[k] = mu_k


        # ------------------------------------------------------------
        # Recompute b_vals_return using symmetrized mu_list
        # b_i_new = mu_ij_new * b_i - (1 - mu_ij_new) * b_j - radius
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

                    b_i_new = mu_new * b_i - (1.0 - mu_new) * b_j - 1*radius
                    # b_i_new = b_i-radius
                    b_new_rows.append(b_i_new)

                b_vals_return[i][k] = np.array(b_new_rows)

        #   ****** store mu_vals row for each agent 
        # then do this..for any time step k, for agent pair i-j,
        #     mu i_j-new = (mui_j+(1-muj_i))/2 and construct back mu list...mu_list[0] in matrix...list length of K
        #     further...compute b_vals return as for agent i at time [k]=
        #     b_i_new = mu_i_j-new * b_i - (1-mu_i_j-new)*b_j - radius
        #     store b_i_new in b_vals_return[i][k]


        # ipdb.set_trace()
        #########################################################################
        Q2  = [Q_all[i]  for i in agent_indices]
        Qf2 = [Qf_all[i] for i in agent_indices]
        R2  = [R_all[i]  for i in agent_indices]

        opti = Opti()
        # X: columns are (steps+1)*agent_no stacked states
        X = opti.variable(nx, (steps + 1) * agent_no)
        # Xprime= opti.variable(nx, (steps + 1) * agent_no)  
        U= opti.variable(nu, steps * agent_no)

        J_i          = [0] * agent_no
        J_terminal_i = [0] * agent_no
        J_total      = 0.0

        # Dynamics + per-agent cost and constraints
        for i in range(agent_no):
            x_ref_i = DM(x_ref[i])
            for k in range(steps):
                idx = k * agent_no + i
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + agent_no] == x_next)

                J_i[i] += 0.5 * ((xk - x_ref_i).T @ Q2[i] @ (xk - x_ref_i)
                                + uk.T @ R2[i] @ uk)
                
                xk_plus_1= X[:, idx + agent_no]
                dist_to_goal_k= sumsqr(xk[0:2] - x_ref_i[0:2])
                dist_to_goal_k_plus_1= sumsqr(xk_plus_1[0:2] - x_ref_i[0:2])
                
                # opti.subject_to((dist_to_goal_k_plus_1 - dist_to_goal_k) <= -1e-3)  # enforce progress towards goal at each step

                opti.subject_to(opti.bounded(x_lb, xk, x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))

                if entry_time_windows is not None:
                    gidx = agent_indices[i]  # global index
                    if gidx in entry_time_windows:
                        t_entry = entry_time_windows[gidx]
                        ## print(t_entry)
                        k_entry = int(round(t_entry / self.dt))
                        # # ipdb.set_trace()
                        if k >= k_entry:      
                            # ipdb.set_trace()
                            opti.subject_to(xk == x_ref_i)  # hard waypoint constraint at entry time
                #             # J_terminal_i[i] += 0.5 * (xk - x_ref_i).T @ Qf[i] @ (xk - x_ref_i)
                #             # opti.subject_to(sumsqr(xk[0:2] - x_ref_i[0:2]) <= 0.01**2)

                # # corridor constraints
                # # if 1/self.dt <= k <= 3/self.dt:  # only enforce in middle portion of horizon (t=3..12s)
                opti.subject_to(xk[1] - ((xk[0])**2) / 300.0 - 0.01 <= 0.0)
                opti.subject_to(xk[1] + ((xk[0])**2) / 300.0 + 0.01 >= 0.0)


            x_final = X[:, steps * agent_no + i]
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

            J_terminal_i[i] += 0* 0.5 * (x_final - x_ref_i).T @ Qf2[i] @ (x_final - x_ref_i)

            opti.subject_to(X[:, i] == x0[:, i]) # + 0 * eta_ic[:, i])
            opti.subject_to(x_final == x_ref_i)
            # opti.subject_to(opti.bounded(eta_ic_lb, eta_ic[:, i], eta_ic_ub))

                # Half-space constraints assembled with μ
        for i in range(agent_no):
            # neighbours = [j for j in range(agent_no) if j != i]
            for k in range(steps + 1):
                xi = X[:, k * agent_no + i]
                pi = xi[0:2]


                A_row = A_list_store0[i][k]   # (m,2) MX
                opti.subject_to(A_row @ pi <= b_vals_return[i][k])


        # # Collision constraints
        # for k in range(steps+1):
        #     for i in range(agent_no):
        #         xi = X[:, k * agent_no + i]
        #         for j in range(i + 1, agent_no):
        #             xj = X[:, k * agent_no + j]
        #             add_obstacle_avoidance_constraint(opti, xi, xj, radius)
        # Objective
        for j_expr in J_i:
            J_total += j_expr
        for j_expr in J_terminal_i:
            J_total += j_expr

        opti.minimize(J_total)

        opti.solver('ipopt', {
            'ipopt.tol': 1e-6,
            'ipopt.constr_viol_tol': 1e-6,
            'ipopt.acceptable_tol': 1e-6,
            'ipopt.acceptable_constr_viol_tol': 1e-6,
            'ipopt.print_level': 0,
            'print_time': 0,
            'ipopt.max_iter': 5000
        })

        sol = opti.solve()

        # Collect numeric results
        U_sol = sol.value(U)
        X_sol = sol.value(X)



        # ipdb.set_trace()
        # prepare numeric A/b returns
        for i in range(agent_no):
            for k in range(steps+1):
                A_vals_return[i][k] = np.array(A_list_store0[i][k])


            # J values numeric
        J_i_vals        = [float(val) for val in sol.value(vertcat(*J_i)).reshape(-1)]
        J_terminal_vals = [float(val) for val in sol.value(vertcat(*J_terminal_i)).reshape(-1)]

        # ipdb.set_trace()
        outputs = [U_sol,X_sol, mu_list, b_vals_return, A_vals_return]
        return outputs, J_i_vals, J_terminal_vals
  
    

        #=== plotting function ===
    def plot_trajectories_with_refs(self, trajectories, x0_all, xg_all, agent_indices, title="Trajectories"):
        t_len = trajectories[0].shape[1]
        colors = ['r', 'g', 'b', 'm', 'c', 'y']
        
        plt.figure(figsize=(8, 6))
        
        for i, traj in enumerate(trajectories):
            agent_id = agent_indices[i]
            # Actual trajectory
            x_vals = np.array(traj[0, :])
            y_vals = np.array(traj[1, :])
            plt.plot(x_vals, y_vals, color=colors[i], label=f"Agent {agent_id+1} Traj", linewidth=2)
            
            # Straight-line reference
            x0 = np.array(x0_all[agent_id][:2])
            xg = np.array(xg_all[agent_id][:2])
            x_line = np.linspace(x0[0], xg[0], t_len)
            y_line = np.linspace(x0[1], xg[1], t_len)
            plt.plot(x_line, y_line, '--', color=colors[i], label=f"Agent {agent_id+1} Ref")

            # Start & Goal markers
            plt.scatter(x0[0], x0[1], color=colors[i], marker='o', s=50)
            plt.scatter(xg[0], xg[1], color=colors[i], marker='x', s=50)

        plt.title(title)
        plt.xlabel("x")
        plt.ylabel("y")
        plt.grid(True)
        plt.axis('equal')
        plt.legend()
        plt.tight_layout()
        savepath = self._unique_save_path(title.replace(" ", "_").lower())
        plt.savefig(savepath, dpi=300)
        print(f"Plot saved as {savepath}")
        plt.close()

    # def animate_central_plan(self, trajectories_full, t_eval, radius, save_path="central_plan_video.gif"):
    #     colors = ['r', 'g', 'b', 'm', 'c', 'y']
    #     n_agents = len(trajectories_full)
    #     T = trajectories_full[0].shape[1]

    #     # Determine plot limits
    #     all_x = np.hstack([traj[0] for traj in trajectories_full])
    #     all_y = np.hstack([traj[1] for traj in trajectories_full])
    #     padding = 1.0
    #     x_min, x_max = np.min(all_x) - padding, np.max(all_x) + padding
    #     y_min, y_max = np.min(all_y) - padding, np.max(all_y) + padding

    #     fig, ax = plt.subplots(figsize=(8, 6))
    #     ax.set_xlim(x_min, x_max)
    #     ax.set_ylim(y_min, y_max)
    #     ax.set_aspect('equal')
    #     ax.set_title("Centralized Planned Trajectories")
    #     ax.set_xlabel("X")
    #     ax.set_ylabel("Y")
    #     ax.grid(True)

    #     circles = []
    #     trails = []

    #     for i in range(n_agents):
    #         color = colors[i % len(colors)]
    #         circle = Circle((0, 0), radius, color=color, alpha=0.5)
    #         ax.add_patch(circle)
    #         trail_line, = ax.plot([], [], color=color, linewidth=2, label=f"Agent {i+1}")
    #         circles.append(circle)
    #         trails.append(trail_line)

    #     ax.legend()

    #     def animate(k):
    #         for i in range(n_agents):
    #             traj = trajectories_full[i]
    #             if k < traj.shape[1]:
    #                 x, y = traj[0, k], traj[1, k]
    #                 circles[i].center = (x, y)
    #                 trails[i].set_data(traj[0, :k+1], traj[1, :k+1])
    #         return circles + trails

    #     ani = animation.FuncAnimation(fig, animate, frames=T, interval=80, blit=True)

    #     # Save
    #     ani.save(save_path, writer='pillow', fps=20)
    #     plt.close()
    #     print(f"[Saved] Central planner animation: {save_path}")



    def animate_central_plan(self, trajectories_full, t_eval, radius,
                            save_path="central_plan_video.gif",
                            playback=0.25,    # <1 slower, >1 faster
                            fps=20,          # output GIF fps (frames/sec)
                            dpi=120):
        """
        playback: 0.5 = half speed (slower), 2.0 = double speed (faster)
        fps:      GIF frame rate (higher = smoother but larger file)
        """
        colors = ['r', 'g', 'b', 'm', 'c', 'y']
        n_agents = len(trajectories_full)
        T = trajectories_full[0].shape[1]

        plt.rcParams.update({
        "text.usetex": False,
        "font.family": "serif",
        "mathtext.fontset": "cm",
        "font.size": 12,
        "axes.titlesize": 12,
        "axes.labelsize": 12,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "figure.titlesize": 12})

        # -------- plot limits --------
        all_x = np.hstack([traj[0] for traj in trajectories_full])
        all_y = np.hstack([traj[1] for traj in trajectories_full])
        padding = 1.0
        x_min, x_max = np.min(all_x) - padding, np.max(all_x) + padding
        y_min, y_max = np.min(all_y) - padding, np.max(all_y) + padding

        fig, ax = plt.subplots(figsize=(8, 6), dpi=dpi)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.set_title("Centralized Planned Trajectories")
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True)

        fig, ax = plt.subplots(figsize=(8, 6), dpi=dpi)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_aspect('equal')
        ax.legend(fontsize=12)
        ax.set_title("Agent Trajectory", fontsize=12)
        ax.set_xlabel(r"$x$ (m)", fontsize=12)
        ax.set_ylabel(r"$y$ (m)", fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True)
        # ax.set_title("Centralized Planned Trajectories")
        # ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.grid(True)

        # ---- DRAW STATIC PARABOLA CORRIDOR ONCE (recommended) ----
        # draw_parabola_halfspaces is defined in your main code (module-level)
        try:
            # prefer passing explicit xlim/ylim so the helper can use correct ranges
            self.draw_parabola_halfspaces(radius, ax, xlim=(x_min, x_max), ylim=(y_min, y_max))
        except TypeError:
            # fallback if helper signature is different: try calling with ax only
            self.draw_parabola_halfspaces(radius, ax)
        except Exception as e:
            # don't break animation if draw fails — warn and continue
            print(f"Warning: draw_parabola_halfspaces failed: {e}")


        # -------- artists --------
        circles, trails = [], []
        for i in range(n_agents):
            color = colors[i % len(colors)]
            c = Circle((0, 0), radius, color=color, alpha=0.5)
            ax.add_patch(c)
            line, = ax.plot([], [], color=color, linewidth=2, label=f"Agent {i+1}")
            circles.append(c); trails.append(line)
        ax.legend()

        # -------- frame indexing for speed control --------
        if playback <= 0:
            playback = 1.0
        if np.isclose(playback, 1.0):
            frame_ids = np.arange(T)
        elif playback < 1.0:
            # slower: duplicate frames
            reps = int(np.ceil(1.0 / playback))  # e.g., 0.5 -> 2x duplicate
            frame_ids = np.repeat(np.arange(T), reps)
        else:
            # faster: skip frames
            step = int(np.ceil(playback))        # e.g., 2.0 -> take every 2nd
            frame_ids = np.arange(0, T, step)
            if frame_ids[-1] != T-1:
                frame_ids = np.append(frame_ids, T-1)  # ensure last frame included

        def animate(t_idx):
            # t_idx is the actual time index from frame_ids
            for i in range(n_agents):
                traj = trajectories_full[i]
                if t_idx < traj.shape[1]:
                    x, y = float(traj[0, t_idx]), float(traj[1, t_idx])
                    circles[i].center = (x, y)
                    trails[i].set_data(traj[0, :t_idx+1], traj[1, :t_idx+1])
            return circles + trails

        # interval is for on-screen preview; writer fps sets GIF playback speed
        ani = animation.FuncAnimation(fig, animate, frames=frame_ids,
                                    interval=1000 / max(fps,1), blit=True, repeat=False)

        writer = animation.PillowWriter(fps=fps, metadata=dict(loop=0))  # loop=0 = infinite
        ani.save(save_path, writer=writer)
        plt.close(fig)
        print(f"[Saved] Central planner animation: {save_path}  "
            f"(frames: {len(frame_ids)}, fps: {fps}, playback={playback})")



    def _linecollection_from_xy(self, x, y, t, cmap="viridis", linewidth=3, num_bins=40, discrete=True):
        """
        Helper: return a LineCollection for an (x,y,t) trajectory.
        - x, y: 1D arrays length T
        - t: 1D array of length T (time) used to color by time
        - discrete: if True, colors are discretized into `num_bins` bands (abrupt changes)
                    if False, continuous colormap is used.
        Returns: (LineCollection, norm, cmap_used)
        """
        x = np.asarray(x).ravel()
        y = np.asarray(y).ravel()
        t = np.asarray(t).ravel()
        if len(x) < 2 or len(y) < 2 or len(t) < 2:
            # trivial fallback
            lc = LineCollection([], linewidths=linewidth)
            norm = mpl.colors.Normalize(0, 1)
            return lc, norm, plt.get_cmap(cmap)

        # build segments: shape (T-1, 2, 2)
        points = np.vstack([x, y]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        # segment times (midpoint time for each segment) - preserve all samples
        seg_times = 0.5 * (t[:-1] + t[1:])

        if discrete:
            # discrete colormap: use N=num_bins discrete colours
            cmap_used = mpl.cm.get_cmap(cmap, num_bins)
            # boundaries form num_bins bands between tmin..tmax
            tmin, tmax = float(np.min(t)), float(np.max(t))
            if tmax <= tmin:
                # degenerate -> use small epsilon
                tmax = tmin + 1e-6
            boundaries = np.linspace(tmin, tmax, num_bins + 1)
            # BoundaryNorm maps values to the discrete color indexes (banded)
            norm = mpl.colors.BoundaryNorm(boundaries, cmap_used.N)
            lc = LineCollection(segments, cmap=cmap_used, norm=norm, linewidths=linewidth)
            # setting array to seg_times will make colorbar/legend use the same norm
            lc.set_array(seg_times)
            # give explicit edgecolor handling to avoid Matplotlib warnings
            lc.set_linewidth(linewidth)
        else:
            cmap_used = mpl.cm.get_cmap(cmap)
            norm = mpl.colors.Normalize(vmin=float(np.min(t)), vmax=float(np.max(t)))
            lc = LineCollection(segments, cmap=cmap_used, norm=norm, linewidths=linewidth)
            lc.set_array(seg_times)

        return lc, norm, cmap_used


    def plot_trajectories_time_gradient(self, trajectories_full, t_eval, ax=None,
                                        cmap="viridis", linewidth=3, num_bins=40,
                                        discrete=True, show_legend=False,
                                        title=None, save_path=None):
        """
        Plot all agent XY trajectories as lines whose color encodes time.
        - If discrete=True, colors are shown as bands (good to see abrupt changes -> collisions).
        - Preserves all data points (no downsampling).
        """
        if ax is None:
            fig, ax = plt.subplots(figsize=(8, 5))
        else:
            fig = ax.figure

        n_agents = len(trajectories_full)
        if n_agents == 0:
            return fig, ax

        # gather global bounds
        all_x = np.hstack([np.asarray(traj[0]).ravel() for traj in trajectories_full])
        all_y = np.hstack([np.asarray(traj[1]).ravel() for traj in trajectories_full])
        pad = 0.12 * max(np.ptp(all_x) if all_x.size else 1, np.ptp(all_y) if all_y.size else 1)
        if all_x.size:
            ax.set_xlim(np.min(all_x) - pad, np.max(all_x) + pad)
        if all_y.size:
            ax.set_ylim(np.min(all_y) - pad, np.max(all_y) + pad)

        first_norm = None
        first_cmap = None

        # plot each agent as a single LineCollection (no double plotting)
        for i, traj in enumerate(trajectories_full):
            x = np.asarray(traj[0]).ravel()
            y = np.asarray(traj[1]).ravel()
            lc, norm, cmap_used = self._linecollection_from_xy(x, y, np.asarray(t_eval),
                                                               cmap=cmap, linewidth=linewidth,
                                                               num_bins=num_bins, discrete=discrete)
            ax.add_collection(lc)

            # mark start & goal
            ax.plot(x[0], y[0], marker="s", markersize=6, linestyle="", color="k", zorder=5)
            ax.plot(x[-1], y[-1], marker="o", markersize=6, linestyle="", color="k", zorder=5)

            if first_norm is None:
                first_norm = norm
                first_cmap = cmap_used

        # colorbar using a proxy ScalarMappable built from chosen cmap/norm
        if first_norm is None:
            # nothing was plotted
            return fig, ax

        sm = mpl.cm.ScalarMappable(cmap=first_cmap, norm=first_norm)
        sm.set_array([])  # required for some mpl versions
        cbar = fig.colorbar(sm, ax=ax, fraction=0.08, pad=0.02)
        cbar.set_label("time (s)")

        # aesthetics
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.8)
        if title:
            ax.set_title(title)
        if show_legend:
            # start/goal markers are black squares/circles - add manual legend
            proxies = [Line2D([0], [0], marker='s', color='k', linestyle='', label='start'),
                       Line2D([0], [0], marker='o', color='k', linestyle='', label='goal')]
            ax.legend(handles=proxies, loc='best')
        fig.tight_layout()

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)
        return fig, ax


    def compare_stage1_stage2(self, stage1_trajs, stage2_trajs, t_eval,
                              stage1_cmap="plasma", stage2_cmap="viridis",
                              linewidth=2, num_bins=30,
                              save_path=None, suptitle=None):
        """
        Create a subplot for each agent showing stage1 (dashed) and stage2 (solid) trajectories,
        both colored by time. Uses discrete banded colormaps (num_bins).
        - stage1_trajs and stage2_trajs: lists of arrays (nx, T)
        - two different colormaps are shown; a small stacked pair of colorbars is placed on the right.
        - legend placed horizontally below all subplots (single legend, no duplicated title).
        """
        n_agents = len(stage1_trajs)
        if n_agents == 0:
            return None, None

        n_cols = min(3, n_agents)
        n_rows = int(np.ceil(n_agents / n_cols))
        fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3.2 * n_rows), squeeze=False)

        t_min = float(np.min(t_eval))
        t_max = float(np.max(t_eval))
        # use same boundaries for both cmaps so time bins align visually
        boundaries = np.linspace(t_min, t_max, num_bins + 1)
        norm = mpl.colors.BoundaryNorm(boundaries, num_bins)

        mappables = []  # will create colorbars for both cmaps

        for i in range(n_agents):
            ax = axes[i // n_cols][i % n_cols]
            s1 = stage1_trajs[i]
            s2 = stage2_trajs[i]

            x1 = np.asarray(s1[0]).ravel()
            y1 = np.asarray(s1[1]).ravel()
            x2 = np.asarray(s2[0]).ravel()
            y2 = np.asarray(s2[1]).ravel()

            # stage1 (dashed) - discrete colormap
            cmap1 = mpl.cm.get_cmap(stage1_cmap, num_bins)
            lc1 = LineCollection(np.concatenate([np.vstack([x1, y1]).T[:-1].reshape(-1,1,2),
                                                 np.vstack([x1, y1]).T[1:].reshape(-1,1,2)], axis=1),
                                 cmap=cmap1, norm=norm, linewidths=linewidth)
            seg_times1 = 0.5 * (t_eval[:-1] + t_eval[1:])
            lc1.set_array(seg_times1)
            lc1.set_linestyle('--')
            ax.add_collection(lc1)

            # stage2 (solid)
            cmap2 = mpl.cm.get_cmap(stage2_cmap, num_bins)
            lc2 = LineCollection(np.concatenate([np.vstack([x2, y2]).T[:-1].reshape(-1,1,2),
                                                 np.vstack([x2, y2]).T[1:].reshape(-1,1,2)], axis=1),
                                 cmap=cmap2, norm=norm, linewidths=linewidth)
            seg_times2 = 0.5 * (t_eval[:-1] + t_eval[1:])
            lc2.set_array(seg_times2)
            ax.add_collection(lc2)

            # annotate start / goal
            ax.plot(x1[0], y1[0], "s", markersize=5, color="k")
            ax.plot(x2[-1], y2[-1], "o", markersize=5, color="k")

            # autoscale plot bounds
            allxs = np.hstack([x1, x2])
            allys = np.hstack([y1, y2])
            pad = 0.12 * max(np.ptp(allxs) if allxs.size else 1, np.ptp(allys) if allys.size else 1)
            if allxs.size:
                ax.set_xlim(np.min(allxs) - pad, np.max(allxs) + pad)
            if allys.size:
                ax.set_ylim(np.min(allys) - pad, np.max(allys) + pad)

            ax.set_aspect("equal", adjustable="box")
            ax.set_title(f"Agent {i+1}")
            ax.set_xlabel("x"); ax.set_ylabel("y")
            ax.grid(True, linestyle=":", linewidth=0.6, alpha=0.8)

            # store mappables (one per cmap) once (so we can create colorbars later)
            if i == 0:
                mappables.append(mpl.cm.ScalarMappable(cmap=cmap1, norm=norm))
                mappables.append(mpl.cm.ScalarMappable(cmap=cmap2, norm=norm))

        # remove unused axes (if any)
        for idx in range(n_agents, n_rows * n_cols):
            r = idx // n_cols; c = idx % n_cols
            axes[r][c].axis('off')

        # single horizontal legend below all subplots (dashed = stage1, solid = stage2)
        proxies = [Line2D([0], [0], color='k', linestyle='--', lw=2),
                   Line2D([0], [0], color='k', linestyle='-', lw=2)]
        fig.legend(proxies, ['Stage 1', 'Stage 2'],
                   loc='lower center', ncol=2, fontsize='medium',
                   bbox_to_anchor=(0.5, -0.04), frameon=False)

        # Title only once
        if suptitle:
            fig.suptitle(suptitle, fontsize=16)

        fig.tight_layout(rect=[0, 0.0, 0.88, 0.95])  # leave space on right for colorbars & bottom for legend

        # create two small stacked colorbars on the right (so both colormaps are visible)
        cbar_ax1 = fig.add_axes([0.90, 0.15, 0.02, 0.7])   # left colorbar (stage1)
        cbar1 = fig.colorbar(mappables[0], cax=cbar_ax1)
        cbar1.set_label('time (s) - stage1')

        cbar_ax2 = fig.add_axes([0.94, 0.15, 0.02, 0.7])   # right colorbar (stage2)
        cbar2 = fig.colorbar(mappables[1], cax=cbar_ax2)
        cbar2.set_label('time (s) - stage2')

        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            plt.close(fig)

        return fig, axes

    def plot_pairwise_distances(self, trajectories_full, agent_indices, radius, save_path):
        """
        Plot pairwise inter-agent distances over time with safety threshold line.
        """
        colors = ['r', 'g', 'b', 'm', 'c', 'y']
        T = trajectories_full[0].shape[1]
        time = np.arange(T) * self.dt

        plt.figure(figsize=(12, 6))

        for i in range(len(agent_indices)):
            for j in range(i + 1, len(agent_indices)):
                traj_i = trajectories_full[i][:2, :]  # shape (2, T)
                traj_j = trajectories_full[j][:2, :]  # shape (2, T)

                dists = np.linalg.norm(traj_i - traj_j, axis=0)  # shape (T,)
                color = colors[(i + j) % len(colors)]
                plt.plot(time, dists, color=color, label=f"agent{agent_indices[i]+1} <-> agent{agent_indices[j]+1}")

        # Safety threshold line (e.g., 2 * radius)
        plt.axhline(y=2 * radius, color='k', linestyle='--', label="Safety threshold (2×radius)")

        plt.xlabel("Time (s)")
        plt.ylabel("Inter-agent Distance")
        plt.title("Pairwise Agent Distances Over Time")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()

    def run_ocp_simulation_halfspaceE(self, x0_all, xg_all, weighted_voronoi_coeffs, agent_indices, t_eval,pp,trajectories_full_hs):
        F= self.F
        radius = self.radius
        K = self.K
        nx=self.nx
        nu=self.nu
        # Extract relevant agent data
        x0_subset =horzcat(*[DM(x0_all[i]) for i in agent_indices]) 
        xg_subset = [DM(xg_all[i]) for i in agent_indices]
        agent_no = len(agent_indices)
        # agent_no=1
        # Build planner
        # planner = self.build_agent_planner(xg_subset, radius, agent_no)

        # Init states
        x = x0_subset
        x_hist = [x]

        outputs,J_i_vals, J_terminal_vals = self.build_agent_planner_halfspaceE(x, xg_subset, radius, agent_no, weighted_voronoi_coeffs,agent_indices,pp,trajectories_full_hs)
        # ipdb.set_trace()
        U_out = DM(outputs[0])
        X_out = DM(outputs[1])
        mu= (outputs[2])
        b_list_mod= (outputs[3])

              
        # J_i_vals = outputs[2:2 + agent_no] #DM(outputs[2:2 + agent_no])
        # J_terminal_vals =  outputs[2 + agent_no:] #DM(outputs[2 + agent_no:])
        cost_per_agent = [DM(J_i_vals[i] + J_terminal_vals[i]) for i in range(agent_no)]

        x_hist.append(X_out)

        # Extract trajectories
        X_opt = horzcat(*x_hist)
      
        X_np = np.array(X_opt)
        trajectories = [X_np[:, i::agent_no] for i in range(agent_no)]
        return trajectories, cost_per_agent, mu, b_list_mod

 
   
    def build_agent_planner_halfspaceE(self, x0, x_ref, radius, agent_no, weighted_voronoi_coeffs, agent_indices, pp,trajectories_full_hs):
        K=self.K
        F=self.F
        nx=self.nx
        nu=self.nu
        x_lb, x_ub, u_lb, u_ub = self.bounds
        Q, Qf, R = self.design_wts
        steps=int(self.Tsim / self.dt)
        # agent_no=1

        opti = Opti()
        X = opti.variable(nx, (steps + 1) * agent_no)
        U = opti.variable(nu, steps * agent_no)
        mu_array= [DM.zeros(agent_no, agent_no) for i in range(steps+1)] #half space shifting slack


        eta_ic = opti.variable(nx,agent_no)  # slack for initial condition
        eta_ic_lb=[-0.001]*nx
        eta_ic_ub=[0.001]*nx
 
        J_i = [0] * agent_no
        J_terminal_i = [0] * agent_no
        J_total = 0.0

     
        A_list_store0     = [[None for _ in range(steps+1)] for _ in range(agent_no)]
        b_list_store0     = [[None for _ in range(steps+1)] for _ in range(agent_no)]
        b_list_store      = [[None for _ in range(steps+1)] for _ in range(agent_no)]
        time_stamps_store0 = [None for _ in range(agent_no)]

        for i in range(agent_no):
            voronoi =  weighted_voronoi_coeffs[agent_indices[i]]
            Amat, Bvec, tvec = voronoi["A"], voronoi["b"], voronoi["time"]
            for k in range(steps+1):
                A_list_store0[i][k] = DM(Amat[k])
                b_list_store0[i][k] = DM(Bvec[k])
                b_list_store[i][k] = DM(Bvec[k])*0.0
            time_stamps_store0[i] = np.array(tvec)


        # Dynamics and cost
        for i in range(agent_no):
            x_ref_i = DM(x_ref[i])


            for k in range(steps):

                idx = k * agent_no + i
                xk = X[:, idx]
                uk = U[:, idx]
                x_next = F(xk, uk)
                opti.subject_to(X[:, idx + agent_no] == x_next)
                J_i[i] += 0.5 * ((xk - x_ref_i).T @ Q[i] @ (xk - x_ref_i) + uk.T @ R[i] @ uk)  #stage cost


                # State and control constraints
                opti.subject_to(opti.bounded(x_lb, xk , x_ub))
                opti.subject_to(opti.bounded(u_lb, uk, u_ub))
                ## corridior constraints
                opti.subject_to(xk[1]-((xk[0])**2)/100.0 -0.01<= 0.0)
                opti.subject_to(xk[1]+((xk[0])**2)/100.0 +0.01>= 0.0)

            x_final = X[:, steps * agent_no + i]
            # State and control constraints
            opti.subject_to(opti.bounded(x_lb, x_final, x_ub))

                # ## corridior constraints
            # opti.subject_to(x_final[1]-((x_final[0])**2)/50.0 -0.01<= 0.0)
            # opti.subject_to(x_final[1]+((x_final[0])**2)/50.0 +0.01>= 0.0)

            J_terminal_i[i] += 0.5 * (x_final - x_ref_i).T @ Qf[i] @ (x_final - x_ref_i)   #terminal cost
            opti.subject_to(X[:, i] == x0[:, i]+0*eta_ic[:, i])     #initial condition
            opti.subject_to(x_final == x_ref_i)  #final condition
            opti.subject_to(opti.bounded(eta_ic_lb, eta_ic[:,i], eta_ic_ub))
            J_i[i] += 1e8 *0 * sumsqr(eta_ic[:,i])

     
        # Dynamics and cost

        # for k in range(steps+1):
        #     # Amat= DM(A_list_store[i][k])
        #     # bvec= DM(b_list_store[i][k])

        #     mu= mu_array[k] #[k]
        #     for m in range(agent_no):
        #         opti.subject_to(mu[m,m]==0)
            
        #     # opti.subject_to(mu+mu.T==0)
        #     for m in range(agent_no):
        #         for n in range(m+1, agent_no):
        #             # if n!=m:
        #             opti.subject_to(opti.bounded(0, mu[m,n],1))
        #             opti.subject_to(mu[m,n]+mu[n,m]==1)
        #         # opti.bounded(0, mu, 1)        

        for i in range(agent_no):

            indx= [j for j in range(agent_no) if j!=i]

            for k in range(steps+1):
    

                # mu= mu_array[k]
                # b_new_rows = []

                # ######################################
                # for m, j in enumerate(indx):
                #     # bi: i's entry that corresponds to its m-th other
                #     bi = b_list_store0[i][k][m]

                #     # bj: j's entry that corresponds to i
                #     others_j = [t for t in range(agent_no) if t != j]
                #     pos_i_in_j = others_j.index(i)   # 0..agent_no-2
                #     bj = b_list_store0[j][k][pos_i_in_j]
                #     # symbolic combination with mu
                #     comb = mu[i, indx[m]]*(bi) - (1 - mu[i, indx[m]])*(bj)
                #     # comb = 0.2*(bi) - (1 - 0.8)*(bj)
                #     b_new_rows.append(comb)                            

                # r_vec=DM([radius]* (agent_no-1))
                # b_list_store[i][k] = vertcat(*b_new_rows) -1*r_vec  #shifted half space with safety margin
                
                xi = X[:, (k) * agent_no + i]
                b_list_store[i][k] = DM(b_list_store0[i][k]) #-0*r_vec
                opti.subject_to(DM(A_list_store0[i][k]) @ xi[:2] <= b_list_store[i][k])  #half space constraint


        # Add agent costs to total
        for j_expr in J_i:
            J_total += j_expr
        for j_expr in J_terminal_i:
            J_total += j_expr   
        opti.minimize(J_total)

        # # Solver setup
        # opti.solver('ipopt', {
        #     'ipopt.print_level': 0,
        #     'print_time': 0,
        #     'ipopt.max_iter': 100
        # })
        # Solver setup
        X_agent= DM(trajectories_full_hs)
        opti.set_initial(X, X_agent)
        opti.solver('ipopt', {
            'ipopt.warm_start_init_point': 'yes',
            'ipopt.tol': 1e-8,
            'ipopt.constr_viol_tol': 1e-8,
            'ipopt.acceptable_tol': 1e-7,
            'ipopt.acceptable_constr_viol_tol': 1e-7,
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

        # if pp==1:
        #     ipdb.set_trace()

        # i=0
        # for k in range(steps+1):
        #     trajs = DM(trajectories_full_hs[:2,k])
        #     error= DM(A_list_store0[i][k]) @ trajs - DM(b_list_store0[i][k])
        #     mx= mmax(error)
        #     if float(mx)>0:
        #         print("Validation*********violation at k",k," :",mx)
                
            
        # ipdb.set_trace()
        sol= opti.solve()
        mu_vals = [(mu_array[k]) for k in range(steps)]
        b_vals_return = [[sol.value(b_list_store[i][k]) #.reshape(-1)  # → ((agent_no-1),)
           for k in range(steps+1)]
          for i in range(agent_no)]
        outputs= [sol.value(U), sol.value(X), mu_vals, b_vals_return]
        J_i_vals = sol.value(vertcat(*J_i))
        J_terminal_vals = sol.value(vertcat(*J_terminal_i))
        return outputs, [sol.value(e) for e in J_i], [sol.value(e) for e in J_terminal_i]



