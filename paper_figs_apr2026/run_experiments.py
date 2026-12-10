# run_experiments_E1_E3.py
import datetime
import numpy as np
import ipdb
import yaml
from casadi import *
import matplotlib.pyplot as plt
from itertools import combinations
import matplotlib.animation as animation
from matplotlib.patches import Circle
from itertools import combinations

from agent import Agent
from central_planner import CentralPlanner
from dynamics import make_dynamics
import os
os.makedirs("results", exist_ok=True)

# ============================================================
# 0. Common setup (mirrors your main / mu-sweep code)
# ============================================================
with open("config.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# --- simulation params ---
dt        = cfg["simulation"]["dt"]
Tsim      = cfg["simulation"]["Tsim"]
Tcentral  = cfg["simulation"]["Tcentral"]
K         = cfg["simulation"]["K"]
replan_interval = cfg["simulation"]["replan_interval"]
agent_no  = cfg["agents"]["agent_no"]
goals     = [np.array(g) for g in cfg["agents"]["goals"]]
x0s       = [np.array(x0) for x0 in cfg["agents"]["initial_states"]]
radius    = cfg["agents"]["radius"]

nx = len(x0s[0])
nu = 2
steps = int(Tsim / dt)

# --- design weights (true types) ---
# Q = [
#         np.diag([1500.0, 1500.0, 100.0, 100.0]),   # agent 1
#         np.diag([300.0, 300.0, 2, 2]),     # agent 2
#         np.diag([8.0, 8.0, 0.5, 0.5]),     # agent 3
#     ]

# R = [
#         np.diag([20, 20]),
#         np.diag([10.0, 10.0]),
#         np.diag([0.5, 0.5]),
#     ]

# Q = [
#         np.diag([15.0, 15.0, 1.0, 1.0]),   # agent 1
#         np.diag([3.0, 3.0, 0.2, 0.2]),     # agent 2
#         np.diag([8.0, 8.0, 0.5, 0.5]),     # agent 3
#     ]

# R = [
#         np.diag([0.2, 0.2]),
#         np.diag([1.0, 1.0]),
#         np.diag([0.5, 0.5]),
#     ]

# Qf = [100.0 * Q[i] for i in range(agent_no)]

Q  = [100 * np.diag([22.5, 22, 60, 60])] * agent_no
Qf = [1000 * np.diag([22.5, 22, 60, 60])] * agent_no
R  = [10 * np.diag([0.1, 0.1])] * agent_no


# Q[2]= Q[2]*600.0
# Qf[2]= Qf[2]*600.0
# # R[0] = R[0]*6.0

# Q[1]= Q[1]*40.0
# Qf[1]= Qf[1]*40.0
# R[1] = R[1]*40.0
design_wts_true = [Q, Qf, R]

# --- nominal weights reported to planner (for halfspaces) ---
# For the truthful E1 baseline you’re using Q_nom = Q, etc.
# Q_nom  = Q
# Qf_nom = Qf
# R_nom  = R
Q_nom  =  [1 * diag([1, 1, 1, 1])] * agent_no
Qf_nom =  [10 * diag([1, 1, 1, 1])] * agent_no
R_nom  =  [1 * np.diag([0.1, 0.1])] * agent_no

design_wts_nom = [Q_nom, Qf_nom, R_nom]
# design_wts_nom= design_wts_true
# design_wts_nom = [Q*8, Qf*8, R]

# --- bounds ---
x_lb = [-casadi.inf, -casadi.inf, -10.5, -10.5]
x_ub = [ casadi.inf,  casadi.inf,  10.5,  10.5]
u_lb = [-22.5, -22.5]
u_ub = [22.5,  22.5]
bounds = [x_lb, x_ub, u_lb, u_ub]

# --- VCG epsilon params ---
epsilon_0   = cfg["simulation"]["epsilon_0"]
alpha       = cfg["simulation"]["alpha"]
beta        = cfg["simulation"]["beta"]
epsilon_min = cfg["simulation"]["epsilon_min"]
epsilon_max = cfg["simulation"]["epsilon_max"]
epsilon_i   = epsilon_0
params      = [alpha, beta]

# --- dynamics ---
F = make_dynamics(nx, nu, dt)

colors = ['r', 'g', 'b', 'm', 'c', 'y']


# ============================================================
# Helper: draw corridor halfspaces (for XY plots)
# ============================================================
def draw_parabola_halfspaces(radius, ax, xlim=None, ylim=None):
    if xlim is None or ylim is None:
        xlim = ax.get_xlim()
        ylim = ax.get_ylim()

    x = np.linspace(xlim[0], xlim[1], 600)
    limt0 = 300.0
    limt1 = radius

    y_top = x**2 / limt0 + limt1 + 0.01
    y_bottom = -x**2 / limt0 - limt1 - 0.01

    # clip only for filling
    y_top_clip = np.clip(y_top, ylim[0], ylim[1])
    y_bottom_clip = np.clip(y_bottom, ylim[0], ylim[1])

    # boundary curves
    ax.plot(x, y_top, color='black', linewidth=2, alpha=0.9, zorder=2)
    ax.plot(x, y_bottom, color='black', linewidth=2, alpha=0.9, zorder=2)

    fill_color = 'orange'

    # top forbidden region
    m_top = y_top < ylim[1]
    ax.fill_between(
        x,
        y_top_clip,
        ylim[1],
        where=m_top,
        color=fill_color,
        alpha=0.18,
        interpolate=True,
        zorder=0
    )

    # bottom forbidden region
    m_bot = y_bottom > ylim[0]
    ax.fill_between(
        x,
        ylim[0],
        y_bottom_clip,
        where=m_bot,
        color=fill_color,
        alpha=0.18,
        interpolate=True,
        zorder=0
    )
# def draw_parabola_halfspaces(radius, ax, xlim=None, ylim=None):
#     if xlim is None or ylim is None:
#         xlim = ax.get_xlim()
#         ylim = ax.get_ylim()

#     x = np.linspace(xlim[0], xlim[1], 600)
#     limt0 = 300.0
#     limt1 = radius
#     y_top = x**2 / limt0 + limt1+0.01
#     y_bottom = -x**2 / limt0 - limt1-0.01

#     y_top_clip = np.clip(y_top, ylim[0], ylim[1])
#     y_bottom_clip = np.clip(y_bottom, ylim[0], ylim[1])

#     ax.plot(x, y_top, color='black', linewidth=2, linestyle='-', alpha=0.9, zorder=1)
#     ax.plot(x, y_bottom, color='black', linewidth=2, linestyle='-', alpha=0.9, zorder=1)

#     m_top = y_top < ylim[1]
#     ax.fill_between(
#         x, np.maximum(y_top_clip, ylim[0]), ylim[1],
#         where=m_top, alpha=0.18, zorder=0
#     )

#     m_bot = y_bottom > ylim[0]
#     ax.fill_between(
#         x, ylim[0], np.minimum(y_bottom_clip, ylim[1]),
#         where=m_bot, alpha=0.18, zorder=0
#     )

# ==========================================================
# Plotting of mu
# ==========================================================

# def plot_mu_and_xy_vs_time(plan_output, mu_list, save_path=None, show=False):
#     """
#     Plot three-panel figure:
#       - panel 1: mu[0,1], mu[1,2], mu[2,0] vs time
#       - panel 2: agent x positions vs time
#       - panel 3: agent y positions vs time

#     plan_output: dict keyed by agent index (0..n-1) with keys:
#         - "time": list of times (same for all agents)
#         - "traj": array shape (nx, T) -- note: traj includes states over time
#     mu_list: either list of (n,n) matrices (length T) or np.array shape (T,n,n)
#     save_path: if provided, save figure there
#     show: if True, plt.show() (helpful for interactive runs). Default False.
#     """
#     # --- sanitize mu_list into array (T, n, n)
#     mu_arr = np.array(mu_list)
#     if mu_arr.ndim == 2 and mu_arr.shape[0] == 0:
#         print("[plot_mu] empty mu_list, skipping plot.")
#         return
#     # If mu_list is a single matrix (no time), broadcast to length 1
#     if mu_arr.ndim == 2:
#         mu_arr = mu_arr[np.newaxis, ...]

#     T = mu_arr.shape[0]
#     n = mu_arr.shape[1]
#     if n < 3:
#         raise ValueError("plot_mu_and_xy_vs_time expects at least 3 agents (n>=3).")

#     # extract time vector: try plan_output[0]["time"]
#     try:
#         times = np.array(plan_output[0]["time"])
#         if times.size != T:
#             # If mismatch, try to use range(T)
#             if len(times) > 0 and len(times) < T:
#                 # If times shorter, still use mu length for x-axis
#                 times = np.arange(T)
#             else:
#                 # fallback
#                 times = np.arange(T)
#     except Exception:
#         times = np.arange(T)

#     # pick the three mu series:
#     mu01 = mu_arr[:, 0, 1]
#     mu12 = mu_arr[:, 1, 2]
#     mu20 = mu_arr[:, 2, 0]

#     # Collect agent trajectories (x,y) from plan_output
#     # plan_output keys might be agent indices 0..n-1 (or ints)
#     xs = []
#     ys = []
#     # ensure ordering by agent index 0..n-1
#     for i in range(n):
#         traj_i = np.array(plan_output[i]["traj"])   # (nx, T)
#         if traj_i.ndim != 2:
#             raise ValueError(f"Unexpected traj shape for agent {i}: {traj_i.shape}")
#         xs.append(traj_i[0, :])   # x is state index 0
#         ys.append(traj_i[1, :])   # y is state index 1

#     # If times length mismatch with trajectory columns, try to reconcile:
#     traj_T = xs[0].shape[0]
#     if len(times) != traj_T:
#         # try to get times from plan_output time entries
#         try:
#             times = np.array(plan_output[0]["time"])
#         except Exception:
#             times = np.arange(traj_T)

#     # --- Build figure ---
#     fig, axs = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
#     # Panel 1: mu series
#     axs[0].plot(times, mu01, label="mu[0,1] (1-2)")
#     axs[0].plot(times, mu12, label="mu[1,2] (2-3)")
#     axs[0].plot(times, mu20, label="mu[2,0] (3-1)")
#     axs[0].set_ylabel("mu value")
#     axs[0].set_title("Selected mu entries vs time")
#     axs[0].legend()
#     axs[0].grid(True)

#     # Panel 2: x coords
#     for i in range(n):
#         axs[1].plot(times, xs[i], label=f"agent{i+1} x")
#     axs[1].set_ylabel("x")
#     axs[1].set_title("Agent x-coordinates vs time")
#     axs[1].legend(ncol=2)
#     axs[1].grid(True)

#     # Panel 3: y coords
#     for i in range(n):
#         axs[2].plot(times, ys[i], label=f"agent{i+1} y")
#     axs[2].set_ylabel("y")
#     axs[2].set_xlabel("time (s)")
#     axs[2].set_title("Agent y-coordinates vs time")
#     axs[2].legend(ncol=2)
#     axs[2].grid(True)

#     plt.tight_layout()

#     if save_path is not None:
#         try:
#             plt.savefig(save_path, dpi=300)
#             print(f"[plot_mu] saved plot to: {save_path}")
#         except Exception as e:
#             print(f"[plot_mu] failed to save: {e}")

#     if show:
#         plt.show()
#     else:
#         plt.close(fig)
def plot_mu_and_xy_vs_time(plan_output, mu_list, save_path=None, show=False):
    """
    Plot selected mu entries separately as a function of time.

    Parameters
    ----------
    plan_output : dict
        Dict keyed by agent index (0..n-1), expected to contain:
            - "time": list/array of times
            - "traj": array of shape (nx, T)
    mu_list : list or np.ndarray
        Either:
            - list of (n, n) matrices of length T, or
            - np.ndarray of shape (T, n, n)
    save_path : str, optional
        If provided, save the figure to this path.
    show : bool, optional
        If True, display the figure. Default is False.
    """
    import numpy as np
    import matplotlib.pyplot as plt

    # -----------------------------
    # Matplotlib text configuration
    # -----------------------------
    plt.rcParams["text.usetex"] = False          # use mathtext, not full LaTeX
    plt.rcParams["mathtext.fontset"] = "cm"      # TeX-like math font
    plt.rcParams["font.family"] = "serif"

    title_fs = 18
    label_fs = 16
    tick_fs = 13
    legend_fs = 13
    lw = 2.0

    # -----------------------------
    # Sanitize mu_list -> (T, n, n)
    # -----------------------------
    mu_arr = np.array(mu_list)

    if mu_arr.size == 0:
        print("[plot_mu] empty mu_list, skipping plot.")
        return

    if mu_arr.ndim == 2:
        mu_arr = mu_arr[np.newaxis, ...]

    if mu_arr.ndim != 3:
        raise ValueError(f"mu_list must have shape (T,n,n) or be a list of (n,n) matrices. Got shape {mu_arr.shape}.")

    T, n, _ = mu_arr.shape

    if n < 2:
        raise ValueError("At least 2 agents are required to plot mu entries.")

    # -----------------------------
    # Extract time vector
    # -----------------------------
    try:
        times = np.array(plan_output[0]["time"]).squeeze()
        if times.size != T:
            times = np.arange(T)
    except Exception:
        times = np.arange(T)

    # -----------------------------
    # Build figure
    # -----------------------------
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot selected interaction terms if they exist
    plotted_any = False

    if n > 1:
        ax.plot(
            times,
            mu_arr[:, 0, 1],
            linewidth=lw,
            label=r"$\mu_{12}$ (agent 1-2 interaction)"
        )
        plotted_any = True

    if n > 2:
        ax.plot(
            times,
            mu_arr[:, 1, 2],
            linewidth=lw,
            label=r"$\mu_{23}$ (agent 2-3 interaction)"
        )
        ax.plot(
            times,
            mu_arr[:, 2, 0],
            linewidth=lw,
            label=r"$\mu_{31}$ (agent 3-1 interaction)"
        )
        plotted_any = True

    if not plotted_any:
        print("[plot_mu] no valid mu entries available for plotting.")
        plt.close(fig)
        return

    # -----------------------------
    # Labels, title, legend, ticks
    # -----------------------------
    ax.set_title(r"$\mu_{ij}$ as function of time", fontsize=title_fs)
    ax.set_xlabel("time(s)", fontsize=label_fs)
    ax.set_ylabel(r"$\mu$ value", fontsize=label_fs)

    ax.tick_params(axis="both", labelsize=tick_fs)
    ax.legend(fontsize=legend_fs)
    ax.grid(True)

    plt.tight_layout()

    # -----------------------------
    # Save / show
    # -----------------------------
    if save_path is not None:
        try:
            plt.savefig(save_path, dpi=300, bbox_inches="tight")
            print(f"[plot_mu] saved plot to: {save_path}")
        except Exception as e:
            print(f"[plot_mu] failed to save: {e}")

    if show:
        plt.show()
    else:
        plt.close(fig)
# ============================================================
# Truth vs Lie Trajectory Plot Helper
# ============================================================

def plot_truth_vs_lie_xy(trajs_truth, trajs_lie, save_path="E2_truth_vs_lie_xy.png"):
    """
    trajs_truth, trajs_lie:
        list of (nx, T) numpy arrays
    """

    plt.figure(figsize=(8, 6))

    for i in range(len(trajs_truth)):
        traj_t = trajs_truth[i]
        traj_l = trajs_lie[i]

        x_t = traj_t[0, :]
        y_t = traj_t[1, :]

        x_l = traj_l[0, :]
        y_l = traj_l[1, :]

        color = colors[i % len(colors)]

        # Truthful = solid
        plt.plot(x_t, y_t, color=color, linewidth=2,
                 label=f"agent{i+1} truth")

        # Lie = dashed
        plt.plot(x_l, y_l, color=color, linestyle='--', linewidth=2,
                 label=f"agent{i+1} lie")
        
                        # ---- Start markers (circle) ----
        plt.plot(x_t[0], y_t[0], marker='o', color=color, markersize=8)
        plt.plot(x_l[0], y_l[0], marker='o', color=color, markersize=8)

        # ---- End markers (cross) ----
        plt.plot(x_t[-1], y_t[-1], marker='x', color=color, markersize=8, mew=2)
        plt.plot(x_l[-1], y_l[-1], marker='x', color=color, markersize=8, mew=2)

    plt.xlabel("X")
    plt.ylabel("Y")
    plt.title("Central planned trajectories: Truth (solid) vs Lie (dashed)")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"[E2] Saved XY comparison plot: {save_path}")

def plot_central_vs_agent(
    central_trajs,
    agent_trajs,
    dt,
    save_dir="results",
    base_colors=None,
    linewidth=2,
    arrow_fraction=0.25,
    cmap_lighten=0.92,
    cmap_dark_scale=0.28,
    gradient_steps=4,         # <--- number of discrete color steps (increase -> more bands)
    swatch_width=0.03,        # larger swatch width
    swatch_height=0.18,       # larger swatch height
    swatch_x0=0.90,           # swatch x start (in figure coords, move left/right as needed)
    swatch_y0=0.78,           # swatch y start (top)
):
    """
    Plot central vs agent trajectories with *stepped* color gradients (no dots),
    solid overlay for central and dotted overlay for agents, arrow for direction,
    and larger gradient swatches per agent.

    New/important args:
      gradient_steps: int, number of discrete color bands along each trajectory.
                      Set to 1 for single color, ~4-8 for clear bands, >12 approximates smooth.
      swatch_*: controls size/placement of the swatch boxes on the right.
    """
    import os
    import numpy as np
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.lines import Line2D
    from matplotlib.colors import to_rgb
    from matplotlib import transforms

    os.makedirs(save_dir, exist_ok=True)

    n_agents = len(agent_trajs)
    if base_colors is None:
        base_colors = ["seagreen", "crimson", "darkviolet", "orange", "teal", "brown"]
    if len(base_colors) < n_agents:
        repeats = int(np.ceil(n_agents / len(base_colors)))
        base_colors = (base_colors * repeats)[:n_agents]

    def make_gradient_colors(base_color, nseg):
        """Return RGBA colors from dark(start) -> light(end), shape (nseg, 4)."""
        rgb = np.array(to_rgb(base_color))
        start = rgb * cmap_dark_scale            # darker start
        end = rgb * cmap_lighten + (1 - cmap_lighten) * np.array([1.0, 1.0, 1.0])  # light end
        t = np.linspace(0.0, 1.0, nseg)[:, None]
        colors = (1 - t) * start[None, :] + t * end[None, :]
        alphas = np.ones((nseg, 1))
        return np.concatenate([colors, alphas], axis=1)

    # =======================
    # FIGURE 1: time comparison (unchanged)
    # =======================
    fig1, axs = plt.subplots(n_agents, 1, figsize=(8, 3 * n_agents))
    if n_agents == 1:
        axs = [axs]

    for i in range(n_agents):
        traj_c = np.asarray(central_trajs[i])
        traj_a = np.asarray(agent_trajs[i])

        Tc = traj_c.shape[1]
        Ta = traj_a.shape[1]

        t_c = np.arange(Tc) * dt
        t_a = np.arange(Ta) * dt

        ax = axs[i]

        # x(t)
        ax.plot(t_c, traj_c[0, :], 'r--', label="central x")
        ax.plot(t_a, traj_a[0, :], 'r-', label="agent x")

        # y(t)
        ax.plot(t_c, traj_c[1, :], 'b--', label="central y")
        ax.plot(t_a, traj_a[1, :], 'b-', label="agent y")

        ax.set_title(f"Agent {i + 1}")
        ax.set_xlabel("time (s)")
        ax.set_ylabel("position")
        ax.grid(True)
        ax.legend()

    plt.tight_layout()
    fig1.savefig(os.path.join(save_dir, "figure1_time_compare.png"), dpi=300)
    plt.close(fig1)

    # =======================
    # FIGURE 2: XY comparison with stepped gradient and bigger swatches
    # =======================
    fig2 = plt.figure(figsize=(10, 8))
    ax2 = fig2.add_subplot(111)

    legend_proxies = []

    for i in range(n_agents):
        traj_c = np.asarray(central_trajs[i])
        traj_a = np.asarray(agent_trajs[i])

        base_color = base_colors[i]

        # --- CENTRAL trajectory (stepped gradient) ---
        pts_c = np.stack([traj_c[0, :], traj_c[1, :]], axis=1)
        Tc = pts_c.shape[0]
        if Tc > 1:
            segs_c = np.stack([pts_c[:-1], pts_c[1:]], axis=1)  # shape (Tc-1, 2, 2)
            nseg_c = segs_c.shape[0]
            # create gradient_steps discrete colors, then map each segment to nearest step index
            quant_colors = make_gradient_colors(base_color, gradient_steps)  # (steps,4)
            # Map segments to step indices (linear)
            # step_idx in [0, gradient_steps-1]
            step_idx = np.round(np.linspace(0, gradient_steps - 1, nseg_c)).astype(int)
            colors_c = quant_colors[step_idx]
            lc_c = LineCollection(segs_c, colors=colors_c, linewidths=linewidth + 0.6, zorder=2)
            ax2.add_collection(lc_c)
            # overlay solid mid-tone to emphasize central = solid
            mid_rgb = quant_colors[max(0, gradient_steps // 2), :3]
            ax2.plot(pts_c[:, 0], pts_c[:, 1], '-', color=mid_rgb, linewidth=linewidth + 1.0, zorder=3)
        else:
            ax2.plot(pts_c[:, 0], pts_c[:, 1], 'o', color=base_color, zorder=3)

        # --- AGENT trajectory (stepped gradient) ---
        pts_a = np.stack([traj_a[0, :], traj_a[1, :]], axis=1)
        Ta = pts_a.shape[0]
        if Ta > 1:
            segs_a = np.stack([pts_a[:-1], pts_a[1:]], axis=1)
            nseg_a = segs_a.shape[0]
            quant_colors_a = make_gradient_colors(base_color, gradient_steps)
            step_idx_a = np.round(np.linspace(0, gradient_steps - 1, nseg_a)).astype(int)
            colors_a = quant_colors_a[step_idx_a]
            lc_a = LineCollection(segs_a, colors=colors_a, linewidths=linewidth, zorder=4)
            ax2.add_collection(lc_a)
            # overlay dotted mid-tone so agent = dotted
            mid_rgb_a = quant_colors_a[max(0, gradient_steps // 2), :3]
            ax2.plot(pts_a[:, 0], pts_a[:, 1], linestyle=':', color=mid_rgb_a, linewidth=max(1.0, linewidth - 0.6), zorder=5)
        else:
            ax2.plot(pts_a[:, 0], pts_a[:, 1], 'o', color=base_color, zorder=5)

        # --- arrows to show direction (choose mid-last segment for arrow color) ---
        def draw_direction_arrow(pts, quant_colors, nseg):
            npts = pts.shape[0]
            if npts < 2:
                return
            j = max(0, npts - 2)
            dx = pts[-1, 0] - pts[j, 0]
            dy = pts[-1, 1] - pts[j, 1]
            # choose arrow color from the last visible step (or mid)
            c_idx = min(len(quant_colors)-1, int(np.round((nseg-1) * 1.0)))
            color = quant_colors[c_idx, :3]
            ax2.arrow(pts[j, 0], pts[j, 1], dx * arrow_fraction, dy * arrow_fraction,
                      head_width=0.14, head_length=0.22, length_includes_head=True,
                      color=color, zorder=8, linewidth=0.8)

        if Tc > 1:
            draw_direction_arrow(pts_c, make_gradient_colors(base_color, gradient_steps), nseg_c)
        if Ta > 1:
            draw_direction_arrow(pts_a, make_gradient_colors(base_color, gradient_steps), nseg_a)

        # --- start & end markers (use first/last quant colors) ---
        qc = make_gradient_colors(base_color, gradient_steps)
        if Tc >= 1:
            ax2.plot(traj_c[0, 0], traj_c[1, 0], marker='o', color=qc[0, :3], markersize=8, zorder=9)
            ax2.plot(traj_c[0, -1], traj_c[1, -1], marker='x', color=qc[-1, :3], markersize=8, mew=2, zorder=9)
        if Ta >= 1:
            qa = make_gradient_colors(base_color, gradient_steps)
            ax2.plot(traj_a[0, 0], traj_a[1, 0], marker='o', color=qa[0, :3], markersize=8, zorder=9)
            ax2.plot(traj_a[0, -1], traj_a[1, -1], marker='x', color=qa[-1, :3], markersize=8, mew=2, zorder=9)

        # --- Legend proxies ---
        proxy_c = Line2D([0], [0], color=mid_rgb, lw=3, linestyle='-', label=f"(central level traj) agent{i+1}") #({base_color} start→end)")
        proxy_a = Line2D([0], [0], color=mid_rgb_a, lw=2, linestyle=':', label=f"(agent level traj) agent{i+1}") # ({base_color} start→end)")
        legend_proxies.append(proxy_c)
        legend_proxies.append(proxy_a)

        # --- bigger gradient swatch (stepped) ---
        sw_x = swatch_x0
        sw_y = swatch_y0 - i * (swatch_height + 0.03)
        cax = fig2.add_axes([sw_x, sw_y, swatch_width, swatch_height])
        # create a vertical image with discrete colors (top = start, bottom = end)
        step_colors = make_gradient_colors(base_color, gradient_steps)[:, :3]  # (steps,3)
        # Build image of size (gradient_steps x 1 x 3) and show
        cax.imshow(step_colors[::-1, :].reshape((gradient_steps, 1, 3)), aspect='auto', extent=[0, 1, 0, 1])
        cax.set_xticks([])
        cax.set_yticks([0, 1])
        cax.set_yticklabels(['end', 'start'], fontsize=8)
        cax.yaxis.tick_right()
        cax.yaxis.set_label_position("right")
        cax.set_ylabel(f"Agent {i+1}", fontsize=9)
        for spine in cax.spines.values():
            spine.set_visible(False)

    ax2.set_xlabel("x")
    ax2.set_ylabel("y")
    ax2.set_title("Central vs Agent Trajectories (XY)")
    ax2.axis("equal")
    ax2.grid(True)

    # legend (unique labels)
    by_label = {}
    for p in legend_proxies:
        by_label[p.get_label()] = p
    ax2.legend(by_label.values(), by_label.keys(), loc='upper right', fontsize='small', framealpha=0.9)

    # optional: draw parabola/halfspaces if your function exists
    try:
        draw_parabola_halfspaces(radius, ax2, ax2.get_xlim(), ax2.get_ylim())
    except Exception:
        pass

    plt.tight_layout(rect=[0, 0, 0.88, 1.0])  # leave room on right for larger swatches
    fig2_path = os.path.join(save_dir, "figure2_xy_compare.png")
    fig2.savefig(fig2_path, dpi=300)
    plt.close(fig2)

    print(f"Saved figure1_time_compare.png and {fig2_path}")

###### agent level ######################
def animate_agent_states(agent_histories,
                         radius,
                         save_path="agent_states_video.gif",
                         playback=0.25,   # <1 slower, >1 faster
                         fps=20,
                         dpi=120,
                         title="Closed-loop Agent States"):
    """
    Animate agent XY states from their closed-loop histories.

    Parameters
    ----------
    agent_histories : list
        List of agent.history lists. Each history entry can be CasADi DM, numpy array,
        or something with .full().
    radius : float
        Agent radius for drawing circles.
    save_path : str
        Output gif path.
    playback : float
        <1 slower by duplicating frames, >1 faster by skipping frames.
    fps : int
        Output gif frame rate.
    dpi : int
        Figure DPI.
    title : str
        Plot title.
    """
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
    })

    def _to_numpy_col(x):
        if hasattr(x, "full"):
            x = x.full()
        x = np.asarray(x, dtype=float)
        return x.reshape(-1, 1)

    # ---- convert histories -> trajectories_full, each shape (nx, T) ----
    trajectories_full = []
    for hist in agent_histories:
        if len(hist) == 0:
            raise ValueError("One of the agent histories is empty. Cannot animate.")
        traj = np.hstack([_to_numpy_col(x) for x in hist])
        trajectories_full.append(traj)

    n_agents = len(trajectories_full)
    T = min(traj.shape[1] for traj in trajectories_full)  # safe common length

    # ---- plot limits ----
    all_x = np.hstack([traj[0, :T] for traj in trajectories_full])
    all_y = np.hstack([traj[1, :T] for traj in trajectories_full])
    padding = 1.0
    x_min, x_max = np.min(all_x) - padding, np.max(all_x) + padding
    y_min, y_max = np.min(all_y) - padding, np.max(all_y) + padding

    fig, ax = plt.subplots(figsize=(13, 5), dpi=dpi, constrained_layout=True)
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("auto")
    ax.margins(x=0.01, y=0.03)
    ax.set_title(rf"Agent Trajectory")
    ax.set_xlabel(r"$x$ (m)")
    ax.set_ylabel(r"$y$ (m)")
    ax.grid(True)

    # Optional: draw corridor / safety structure if you want it here
    try:
        draw_parabola_halfspaces(radius, ax, ax.get_xlim(), ax.get_ylim())
    except Exception as e:
        print(f"Warning: draw_parabola_halfspaces failed: {e}")

    # ---- artists ----
    colors = ["r", "g", "b", "m", "c", "y"]
    circles, trails = [], []
    start_markers, end_markers = [], []

    for i in range(n_agents):
        color = colors[i % len(colors)]
        traj = trajectories_full[i]

        # moving agent body
        c = Circle((0, 0), radius, color=color, alpha=0.5)
        ax.add_patch(c)

        # trail
        line, = ax.plot([], [], color=color, linewidth=2, label=f"Agent {i+1}")

        # start marker: black filled dot
        start_pt, = ax.plot(
            traj[0, 0], traj[1, 0],
            marker='o', color='black', markersize=7,
            linestyle='None', zorder=4
        )

        # end marker: black cross
        end_pt, = ax.plot(
            traj[0, T-1], traj[1, T-1],
            marker='x', color='black', markersize=8,
            markeredgewidth=2, linestyle='None', zorder=4
        )

        circles.append(c)
        trails.append(line)
        start_markers.append(start_pt)
        end_markers.append(end_pt)

    ax.legend()

    # ---- frame indexing for playback control ----
    if playback <= 0:
        playback = 1.0

    if np.isclose(playback, 1.0):
        frame_ids = np.arange(T)
    elif playback < 1.0:
        reps = int(np.ceil(1.0 / playback))
        frame_ids = np.repeat(np.arange(T), reps)
    else:
        step = int(np.ceil(playback))
        frame_ids = np.arange(0, T, step)
        if len(frame_ids) == 0 or frame_ids[-1] != T - 1:
            frame_ids = np.append(frame_ids, T - 1)

    def animate(t_idx):
        for i in range(n_agents):
            traj = trajectories_full[i]
            idx = min(t_idx, traj.shape[1] - 1)
            x = float(traj[0, idx])
            y = float(traj[1, idx])

            circles[i].center = (x, y)
            trails[i].set_data(traj[0, :idx + 1], traj[1, :idx + 1])

        return circles + trails + start_markers + end_markers

    ani = animation.FuncAnimation(
        fig,
        animate,
        frames=frame_ids,
        interval=1000 / max(fps, 1),
        blit=True,
        repeat=False
    )

    writer = animation.PillowWriter(fps=fps, metadata=dict(loop=0))
    ani.save(save_path, writer=writer)
    plt.close(fig)

    print(f"[Saved] Agent-state animation: {save_path} "
          f"(frames: {len(frame_ids)}, fps: {fps}, playback={playback})")
# ============================================================
# Core runner: one closed-loop run for given μ, posted weights/goals
# ============================================================
def run_closed_loop_for_mu(mu_mode="opt",
                           mu_fixed=None,
                           posted_design_wts=None,
                           posted_goals=None,
                           tag="mu_run",
                           save_xy_and_dist_plots=False,
                           exp_tag=None,
                           plot_mu_flag=False,           
                           plot_mu_fname=None):
    """
    Run one full closed-loop experiment:
      - Central planner with (mu_mode, mu_fixed), using posted_design_wts & posted_goals
      - Agents solve one-shot OCP tracking the central reference
      - Returns a dict with central & agent metrics, plus plan_output & μ used.
    """
    if exp_tag is None:
        exp_tag = f"{tag}_{datetime.now().strftime('%Y%m%dT%H%M%S')}"
    if posted_design_wts is None:
        posted_design_wts = design_wts_true
    if posted_goals is None:
        posted_goals = goals

    # Q_all, Qf_all, R_all = posted_design_wts

    # Q  = [Q_all[i]  for i in range(agent_no)]
    # Qf = [Qf_all[i] for i in range(agent_no)]
    # R  = [R_all[i]  for i in range(agent_no)]
    # fresh agents with TRUE cost weights
    # agents = [
    #     Agent(
    #         f"agent{i+1}",
    #         DM(x0s[i]),
    #         DM(goals[i]),
    #         F,
    #         [Q[i],
    #          Qf[i],
    #          R[i]],
    #         bounds,
    #         params
    #     )
    #     for i in range(agent_no)
    # ]
    # fresh agents with TRUE cost weights
    agents = [
        Agent(
            f"agent{i+1}",
            DM(x0s[i]),
            DM(goals[i]),
            F,
            [design_wts_true[0][i],
             design_wts_true[1][i],
             design_wts_true[2][i]],
            bounds,
            params
        )
        for i in range(agent_no)
    ]

    # central reference store at t=0 (not heavily used but kept)
    central_ref_t0 = {i: {'x': None, 'y': None, 'epsilon': None}
                      for i in range(len(agents))}
    ref_captured = False

    t   = 0.0
    itr = 1

    # ========= Centralized planning at t=0 =========
    agent_states    = [agent.state for agent in agents]
    agent_histories = [agent.history for agent in agents]

    if (itr - 1) % replan_interval == 0:
        planner = CentralPlanner(
            posted_goals,
            radius,
            nx, nu, K,
            np.round(Tcentral),
            dt,
            design_wts_nom,       # for half-space generation
            posted_design_wts,    # reported weights for VCG + second-stage planning
            bounds,
            F,
            epsilon_i,
            epsilon_min,
            epsilon_max,
            mu_mode=mu_mode,
            mu_fixed=mu_fixed
        )
        plan_output = planner.plan(agent_states, agent_histories, t, save_dir="results", exp_tag=exp_tag)

        print(f"[{tag}] VCG Payments:", {aid: plan_output[aid]['vcg'] for aid in plan_output})

        if not ref_captured:
            for aid in range(len(agents)):
                ref = np.array(plan_output[aid]["traj"])
                central_ref_t0[aid]['x']       = ref[0, :].copy()
                central_ref_t0[aid]['y']       = ref[1, :].copy()
                central_ref_t0[aid]['epsilon'] = plan_output[aid]["epsilon"]
            ref_captured = True
    else:
        # Not used here, but kept for completeness
        plan_output = {
            i: {
                "traj":       planner.last_out_traj[i],
                "control":    planner.last_out_control[i],
                "vcg":        planner.last_vcg_payments[i],
                "vcg_trunc":  planner.last_vcg_trunc[i],
                "epsilon":    planner.last_epsilon[i],
                "spline":     planner.last_coeff[i],
                "time":       planner.last_time_eval[i],
                "residual":   planner.last_residual[i],
                "voronoi":    planner.last_voronoi[i],
                "full_cost":  planner.last_full_cost[i],
                "mu":         planner.last_mu[i],
                "entry_time_windows": planner.last_entry_time_windows[i]
            }
            for i in range(len(agents))
        }
        print(f"[{tag}] VCG Payments (reused):", {aid: plan_output[aid]['vcg'] for aid in plan_output})

    # # Extract μ actually used (for mu_mode="opt")
    # try:
    #     mu_used = float(plan_output[0]["mu"])
        
    # except Exception:
    #     mu_used = mu_fixed
    # ipdb.set_trace()
    # ========= Agent-level one-shot OCP tracking =========
    for agent in agents:
        print(f"[{tag}] {agent.id} current state: {agent.state}")
        if agent.check_goal_reached():
            print(f"[{tag}] {agent.id} already at goal.")
            agent.update_state(agent.state)
            continue

        aid = int(agent.id.replace("agent", "")) - 1
        traj     = plan_output[aid]["traj"]
        control  = plan_output[aid]["control"]
        vcg      = plan_output[aid]["vcg"]
        vcg_tr   = plan_output[aid]["vcg_trunc"]
        epsilon  = plan_output[aid]["epsilon"]
        residual = plan_output[aid]["residual"]
        spline   = plan_output[aid]["spline"]
        voronoi  = plan_output[aid]["voronoi"]
        entry_time = plan_output[aid]["entry_time_windows"]
        x_vals = spline["x_vals"]
        y_vals = spline["y_vals"]
        knots  = spline["knots"]

        print(f"[{tag}] {agent.id} VCG payment: {vcg}")
        print(f"[{tag}] {agent.id} epsilon from VCG: {epsilon}")

        other_splines = [plan_output[j]["spline"]
                         for j in plan_output if j != aid]

        agent.set_epsilon(epsilon)
        agent.set_vcg(vcg, vcg_tr)

        A_list, b_list, time_stamps = voronoi["A"], voronoi["b"], voronoi["time"]
        agent.set_halfspace_constraints(A_list, b_list, time_stamps)
        agent.set_spline(x_vals, y_vals, knots)

        u, X, traj_ref = agent.solve_mpc(
            radius, K, t, dt, Tsim, residual, traj,
            other_splines=other_splines, t_entry=entry_time
        )

        for k in range(X.shape[1]):
            agent.update_state(X[:, k])
        for k in range(u.shape[1]):
            agent.control_history.append(u[:, k])

    ### ======= comparison plot =======
    central_trajs = [np.asarray(plan_output[i]["traj"]) for i in range(len(agents))]
    agent_trajs   = [np.hstack([x.full() for x in agent.history]).squeeze() for agent in agents]
    # ipdb.set_trace()
    
    plot_central_vs_agent(central_trajs, agent_trajs, dt)

    # ========= Agent-level costs, valuations, utilities =========
    agent_costs      = {}
    agent_vals       = {}
    agent_utils      = {}
    agent_payments   = {}

    for i, agent in enumerate(agents):
        traj = np.hstack([x.full() for x in agent.history]).squeeze()  # (4, T)
        u_traj = np.hstack([u.full() for u in agent.control_history]).squeeze()  # (2, T-1)

        Q_i  = design_wts_true[0][i]
        Qf_i = design_wts_true[1][i]
        R_i  = design_wts_true[2][i]

        xg = np.asarray(goals[i]).reshape(-1, 1)

        Xs = traj[:, :-1]
        Us = u_traj
        Es = Xs - xg

        lx = 0.5 * np.sum(Es * (Q_i @ Es), axis=0)
        lu = 0.5 * np.sum(Us * (R_i @ Us), axis=0)

        eT = (traj[:, -1] - xg.ravel())
        terminal = 0.5 * (eT @ Qf_i @ eT)

        cost = float(lx.sum() + lu.sum() + terminal)

        payment_i = float(plan_output[i]['vcg'])

        agent_costs[agent.id]    = cost
        agent_vals[agent.id]     = -cost
        agent_payments[agent.id] = payment_i
        agent_utils[agent.id]    = -cost - payment_i

    # ========= Central-planner costs, valuations, utilities =========
    # central_costs      = {}
    # central_vals       = {}
    # central_utils      = {}
    # for i, agent in enumerate(agents):
    #     cost_central_i = float(plan_output[i]['full_cost'])
    #     val_central_i  = -cost_central_i
    #     pay_i          = float(plan_output[i]['vcg'])

    #     central_costs[agent.id] = cost_central_i
    #     central_vals[agent.id]  = val_central_i
    #     central_utils[agent.id] = val_central_i - pay_i
    # ========= Central-planner costs, valuations, utilities (use TRUE weights) =========
    central_costs = {}
    central_vals  = {}
    central_utils = {}

    for i, agent in enumerate(agents):

        # central planned trajectory (nx, T)
        traj = np.asarray(plan_output[i]["traj"])  # shape (nx, T)
        control = np.asarray(plan_output[i]["control"])  # shape (nu, T-1)
        # Use TRUE cost weights to compute central cost/valuation/utilities
        Q_i  = design_wts_true[0][i]
        Qf_i = design_wts_true[1][i]
        R_i  = design_wts_true[2][i]
        # R_i intentionally ignored (no central controls available)

        xg = np.asarray(goals[i]).reshape(-1, 1)

        # stage states
        Xs = traj[:, :-1]
        Es = Xs - xg

        # stage state cost (no control cost)
        lx = 0.5 * np.sum(Es * (Q_i @ Es), axis=0)

        # control cost
        lu = 0.5 * np.sum(control * (R_i @ control), axis=0)

        # terminal cost
        eT = traj[:, -1] - xg.ravel()
        terminal = 0.5 * (eT @ Qf_i @ eT)

        cost_central = float(lx.sum() + lu.sum() + terminal)

        payment_i = float(plan_output[i]['vcg'])   # payment computed by VCG (from reported types)

        central_costs[agent.id] = cost_central
        central_vals[agent.id]  = -cost_central
        # ipdb.set_trace()
        central_utils[agent.id] = -cost_central - payment_i

    # ---- optional mu+xy vs time plot ----
    if plot_mu_flag:
        try:
            # mu variable lives inside plan_output[0]["mu"] as discussed
            mu_list = plan_output[0].get("mu", None)
            # ipdb.set_trace()
            if mu_list is None:
                print("[run_closed_loop_for_mu] no mu found in plan_output[0], skipping mu plot.")
            else:
                # choose filename
                if plot_mu_fname is None:
                    _fname = f"{exp_tag or tag}_mu_xy_plot.png"
                else:
                    _fname = plot_mu_fname

                # call helper
                plot_mu_and_xy_vs_time(plan_output, mu_list, save_path=_fname, show=False)
        except Exception as e:
            print(f"[run_closed_loop_for_mu] plot_mu failed: {e}")


    print("********************************")
    print(f"[{tag}] Agent costs:       ", agent_costs)
    print(f"[{tag}] Agent valuations:  ", agent_vals)
    print(f"[{tag}] Agent utilities:   ", agent_utils)
    print(f"[{tag}] Agent payments:    ", agent_payments)
    print(f"[{tag}] Central costs:     ", central_costs)
    print(f"[{tag}] Central valuations:", central_vals)
    print(f"[{tag}] Central utilities: ", central_utils)
    print("********************************")

    # ========= Optional XY & distance plots =========
    if save_xy_and_dist_plots:
        # XY trajectories
        plt.figure(figsize=(8, 6))
        for i, agent in enumerate(agents):
            traj = np.hstack([x.full() for x in agent.history]).squeeze()
            x_vals_plot = traj[0]
            y_vals_plot = traj[1]
            plt.plot(x_vals_plot, y_vals_plot,
                     color=colors[i % len(colors)], label=f"{agent.id}")
            plt.scatter(x_vals_plot[0],  y_vals_plot[0],
                        color=colors[i % len(colors)], marker='o')
            plt.scatter(x_vals_plot[-1], y_vals_plot[-1],
                        color=colors[i % len(colors)], marker='x')

        ax = plt.gca()
        draw_parabola_halfspaces(radius, ax, ax.get_xlim(), ax.get_ylim())
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.title(f"Agent Trajectories (X-Y) [{tag}]")
        plt.axis("equal")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"agent_trajectories_xy_{tag}.png", dpi=300)
        plt.close()

        # Pairwise distances
        trajectories = [np.hstack([x.full() for x in agent.history]) for agent in agents]
        T_steps = trajectories[0].shape[1]
        t_eval = np.linspace(0, Tsim, T_steps)

        plt.figure(figsize=(10, 6))
        agent_ids_local = [agent.id for agent in agents]
        for idx, (i, j) in enumerate(combinations(range(agent_no), 2)):
            traj_i = trajectories[i]
            traj_j = trajectories[j]
            distances = np.sqrt(
                (traj_i[0] - traj_j[0])**2 +
                (traj_i[1] - traj_j[1])**2
            )
            min_dist = np.min(distances)
            print(f"[{tag}] Min distance between {agent_ids_local[i]} and {agent_ids_local[j]}: {min_dist:.5f}")
            plt.plot(t_eval, distances,
                     label=f"{agent_ids_local[i]} <-> {agent_ids_local[j]}",
                     color=colors[idx % len(colors)])

        plt.axhline(2 * radius, color='k', linestyle='--',
                    linewidth=1.5, label="Safety threshold (2×radius)")
        plt.xlabel("Time (s)")
        plt.ylabel("Inter-agent Distance")
        plt.title(f"Pairwise Agent Distances Over Time [{tag}]")
        plt.grid(True)
        plt.legend()
        plt.tight_layout()
        plt.savefig(f"agent_pairwise_distances_{tag}.png", dpi=300)
        plt.close()

    # ipdb.set_trace()
    # ========= Return all metrics =========
    mu_used = None
    # ---- collect central planned trajectories (as numpy arrays) ----
    central_trajs = []
    for i in range(agent_no):
        central_trajs.append(np.asarray(plan_output[i]["traj"]))

    central_time = np.asarray(plan_output[0]["time"])

    result = {
        "mu_used": mu_used,
        "agents": agents,
        "plan_output": plan_output,
        "agent_costs": agent_costs,
        "agent_vals": agent_vals,
        "agent_utils": agent_utils,
        "agent_payments": agent_payments,
        "central_costs": central_costs,
        "central_vals": central_vals,
        "central_utils": central_utils,
        "central_trajs": central_trajs,     
        "central_time": central_time        
    }
    # ===== animation of realized agent states =====
    agent_histories = [agent.history for agent in agents]
    animate_agent_states(
        agent_histories=agent_histories,
        radius=radius,
        save_path=f"agent_states_{tag}.gif",
        playback=0.25,
        fps=20,
        dpi=120,
        title=f"Closed-loop Agent States [{tag}]"
    )
    return result

# ============================================================
# E1 – μ sweep (truthful reporting)
# ============================================================
def experiment_E1_mu_sweep():
    mu_values_fixed = [0.3,0.4,0.5, 0.6]

    # Truthful posted weights/goals
    posted_design_wts_truth = design_wts_true
    posted_goals_truth      = goals

    results = {}

    # --- optimized μ run ---
    res_opt = run_closed_loop_for_mu(
        mu_mode="opt",
        mu_fixed=None,
        posted_design_wts=posted_design_wts_truth,
        posted_goals=posted_goals_truth,
        tag="E1_mu_opt",
        save_xy_and_dist_plots=False,
        exp_tag="E1_mu_opt",
        plot_mu_flag=False,           
        plot_mu_fname=None
    )
    mu_opt = res_opt["mu_used"]

    # Store E1-opt in results
    results[("opt", "opt")] = res_opt

    # --- fixed μ runs ---
    for mu in mu_values_fixed:
        res = run_closed_loop_for_mu(
            mu_mode="fixed",
            mu_fixed=mu,
            posted_design_wts=posted_design_wts_truth,
            posted_goals=posted_goals_truth,
            tag=f"E1_mu_{mu:.2f}".replace(".", "p"),
            save_xy_and_dist_plots=False,
            exp_tag=f"E1_mu_{mu:.2f}".replace(".", "p")
        )
        results[("fixed", mu)] = res

    # ---------- common plotting helpers ----------
    mus_plot = list(mu_values_fixed)
    mu_opt_x = 0.5 #float(mu_opt)

    # ========================================================
    # (1) Social valuation & utility (agent-evaluated)
    # ========================================================
    social_vals_agent = []
    social_utils_agent = []
    for mu in mu_values_fixed:
        res = results[("fixed", mu)]
        social_vals_agent.append(float(sum(res["agent_vals"].values())))
        social_utils_agent.append(float(sum(res["agent_utils"].values())))

    social_val_opt_agent  = float(sum(results[("opt", "opt")]["agent_vals"].values()))
    social_util_opt_agent = float(sum(results[("opt", "opt")]["agent_utils"].values()))

    # Social valuation vs μ (agent)
    plt.figure(figsize=(8, 6))
    plt.plot(mus_plot, social_vals_agent, "o-", label="Fixed μ (agent valuation)")
    plt.plot(mu_opt_x, social_val_opt_agent, "s", markersize=8,
             label="μ_opt (agent valuation)")
    plt.xlabel("μ")
    plt.ylabel("Total social valuation (∑ v_i, agent)")
    plt.title("E1: Social valuation vs μ (agent-evaluated)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("E1_social_valuation_agent_vs_mu.png", dpi=300)
    plt.close()

    # Social utility vs μ (agent)
    plt.figure(figsize=(8, 6))
    plt.plot(mus_plot, social_utils_agent, "o-", label="Fixed μ (agent utility)")
    plt.plot(mu_opt_x, social_util_opt_agent, "s", markersize=8,
             label="μ_opt (agent utility)")
    plt.xlabel("μ")
    plt.ylabel("Total social utility (∑ u_i, agent)")
    plt.title("E1: Social utility vs μ (agent-evaluated)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("E1_social_utility_agent_vs_mu.png", dpi=300)
    plt.close()

    # ========================================================
    # (2) Social valuation & utility (central)
    # ========================================================
    social_vals_central = []
    social_utils_central = []
    for mu in mu_values_fixed:
        res = results[("fixed", mu)]
        social_vals_central.append(float(sum(res["central_vals"].values())))
        social_utils_central.append(float(sum(res["central_utils"].values())))

    social_val_opt_central  = float(sum(results[("opt", "opt")]["central_vals"].values()))
    social_util_opt_central = float(sum(results[("opt", "opt")]["central_utils"].values()))

    # Social valuation vs μ (central)
    plt.figure(figsize=(8, 6))
    plt.plot(mus_plot, social_vals_central, "o-",
             label="Fixed μ (central valuation)")
    plt.plot(mu_opt_x, social_val_opt_central, "s", markersize=8,
             label="μ_opt (central valuation)")
    plt.xlabel("μ")
    plt.ylabel("Total social valuation (∑ v_i, central)")
    plt.title("E1: Social valuation vs μ (central)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("E1_social_valuation_central_vs_mu.png", dpi=300)
    plt.close()

    # Social utility vs μ (central)
    plt.figure(figsize=(8, 6))
    plt.plot(mus_plot, social_utils_central, "o-",
             label="Fixed μ (central utility)")
    plt.plot(mu_opt_x, social_util_opt_central, "s", markersize=8,
             label="μ_opt (central utility)")
    plt.xlabel("μ")
    plt.ylabel("Total social utility (∑ u_i, central)")
    plt.title("E1: Social utility vs μ (central)")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("E1_social_utility_central_vs_mu.png", dpi=300)
    plt.close()

    # ========================================================
    # (3) Per-agent utilities vs μ (agent-evaluated)
    # ========================================================
    agent_ids = list(results[("fixed", mu_values_fixed[0])]["agent_utils"].keys())
    fixed_utils_per_agent = {aid: [] for aid in agent_ids}
    opt_utils = results[("opt", "opt")]["agent_utils"]

    for mu in mu_values_fixed:
        res = results[("fixed", mu)]
        for aid in agent_ids:
            fixed_utils_per_agent[aid].append(float(res["agent_utils"][aid]))

    plt.figure(figsize=(8, 6))
    for idx, aid in enumerate(agent_ids):
        plt.plot(mus_plot, fixed_utils_per_agent[aid], "o-",
                 color=colors[idx % len(colors)],
                 label=f"{aid} (fixed μ)")
        plt.scatter(mu_opt_x, float(opt_utils[aid]),
                    marker="s", s=60,
                    color=colors[idx % len(colors)],
                    label=f"{aid} (μ_opt)")
    plt.xlabel("μ")
    plt.ylabel("Agent utility (agent-evaluated)")
    plt.title("E1: Agent utilities vs μ")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1.0), loc="upper left")
    plt.tight_layout()
    plt.savefig("E1_agent_utilities_vs_mu.png", dpi=300)
    plt.close()

    # ========================================================
    # (4) Per-agent payments vs μ  ← NEW
    # ========================================================
    payments_per_agent = {aid: [] for aid in agent_ids}
    opt_payments = results[("opt", "opt")]["agent_payments"]

    for mu in mu_values_fixed:
        res = results[("fixed", mu)]
        for aid in agent_ids:
            payments_per_agent[aid].append(float(res["agent_payments"][aid]))

    plt.figure(figsize=(8, 6))
    for idx, aid in enumerate(agent_ids):
        plt.plot(mus_plot, payments_per_agent[aid], "o-",
                 color=colors[idx % len(colors)],
                 label=f"{aid} payment (fixed μ)")
        plt.scatter(mu_opt_x, float(opt_payments[aid]),
                    marker="s", s=60,
                    color=colors[idx % len(colors)],
                    label=f"{aid} payment (μ_opt)")
    plt.xlabel("μ")
    plt.ylabel("VCG payment p_i")
    plt.title("E1: Agent payments vs μ")
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1.0), loc="upper left")
    plt.tight_layout()
    plt.savefig("E1_agent_payments_vs_mu.png", dpi=300)
    plt.close()

    print("[E1] Done: μ sweep (truthful reporting)")


# ============================================================
# E2 – Truthful vs misreported cost weights (one lying agent)
# ============================================================
def experiment_E2_truth_vs_lie_cost(lying_agent_id=1, misreport_factor=1.0):
    """
    Compare truthful vs lying posted weights for a single agent.
    - Agent cost is always evaluated with TRUE weights.
    - Only posted_design_wts differ.
    """
    # Build posted weights for truthful case (just use true weights)
    posted_design_wts_truth = design_wts_true

    # Build posted weights for lying case
    Q_post_lie  = []
    Qf_post_lie = []
    R_post_lie  = []

    liar_idx = lying_agent_id - 1  # convert to 0-based

    # for i in range(agent_no):
    #     if i == liar_idx:
    #         Q_post_lie.append( design_wts_true[0][i] * misreport_factor )
    #         Qf_post_lie.append(design_wts_true[1][i] * misreport_factor*10)
    #         R_post_lie.append( design_wts_true[2][i] * 0.1)  # keep same R or change if you want
    #     else:
    #         Q_post_lie.append( design_wts_true[0][i] )
    #         Qf_post_lie.append(design_wts_true[1][i])
    #         R_post_lie.append( design_wts_true[2][i] )

    # posted_design_wts_lie = [Q_post_lie, Qf_post_lie, R_post_lie]
    Q_post_lie = []
    Qf_post_lie = []
    R_post_lie = []

    for i in range(agent_no):
        Qi  = design_wts_true[0][i].copy()
        Qfi = design_wts_true[1][i].copy()
        Ri  = design_wts_true[2][i].copy()
        Qi_l  = design_wts_true[0][i].copy()
        Qfi_l = design_wts_true[1][i].copy()
        Ri_l  = design_wts_true[2][i].copy()

        if i == liar_idx:
            Qi_l  = misreport_factor * Qi
            Qfi_l = misreport_factor * Qfi
            Ri_l  = 1 * Ri   # or keep same if desired

        Q_post_lie.append(Qi_l)
        Qf_post_lie.append(Qfi_l)
        R_post_lie.append(Ri_l)

    posted_design_wts_lie = [Q_post_lie, Qf_post_lie, R_post_lie]

    # Use the same goals for both
    posted_goals_truth = goals
    posted_goals_lie   = goals

    # Fix μ for this experiment or use μ_opt from a prior E1 run.
    # Here we’ll just pick a representative fixed μ (e.g., 0.5).
    mu_fixed_E2 = 0.6
    
    # ipdb.set_trace()
    # --- Truthful run ---
    res_truth = run_closed_loop_for_mu(
        mu_mode="opt",
        mu_fixed=None,
        posted_design_wts=posted_design_wts_truth,
        posted_goals=posted_goals_truth,
        tag="E2_truth",
        save_xy_and_dist_plots=False,
        exp_tag="E2_truth",
        plot_mu_flag=True,           
        plot_mu_fname="E2_truth_mu_xy.png"
    )

    # ipdb.set_trace()

    # --- Lying run ---
    res_lie = run_closed_loop_for_mu(
        mu_mode="opt",
        mu_fixed=None,
        posted_design_wts=posted_design_wts_lie,
        posted_goals=posted_goals_lie,
        tag="E2_lie",
        save_xy_and_dist_plots=False,
        exp_tag="E2_lie",
        plot_mu_flag=True,
        plot_mu_fname="E2_lie_mu_xy.png"
    )

    agent_ids = list(res_truth["agent_utils"].keys())

    # ---------- Plots for E2 ----------
    # plot 0: XY trajectories (truth vs lie)
    # ---- plot central planned XY trajectories ----
    plot_truth_vs_lie_xy(
        res_truth["central_trajs"],
        res_lie["central_trajs"],
        save_path="E2_central_plan_truth_vs_lie.png"
    )

    # (1) Utilities (agent-evaluated)
    plt.figure(figsize=(8, 6))
    bar_width = 0.35
    x_idx = np.arange(len(agent_ids))

    utils_truth = [res_truth["agent_utils"][aid] for aid in agent_ids]
    utils_lie   = [res_lie["agent_utils"][aid] for aid in agent_ids]

    plt.bar(x_idx - bar_width/2, utils_truth, width=bar_width,
            label="Truthful")
    plt.bar(x_idx + bar_width/2, utils_lie,   width=bar_width,
            label="Lie")

    plt.xticks(x_idx, agent_ids)
    plt.xlabel("Agent")
    plt.ylabel("Utility (agent-evaluated)")
    plt.title(f"E2: Truth vs Lie utilities (μ={mu_fixed_E2})")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("E2_truth_vs_lie_utilities.png", dpi=300)
    plt.close()

    # (2) Valuations (agent-evaluated)
    vals_truth = [res_truth["agent_vals"][aid] for aid in agent_ids]
    vals_lie   = [res_lie["agent_vals"][aid]   for aid in agent_ids]

    plt.figure(figsize=(8, 6))
    plt.bar(x_idx - bar_width/2, vals_truth, width=bar_width,
            label="Truthful")
    plt.bar(x_idx + bar_width/2, vals_lie,   width=bar_width,
            label="Lie")

    plt.xticks(x_idx, agent_ids)
    plt.xlabel("Agent")
    plt.ylabel("Valuation v_i = -cost_i (agent)")
    plt.title(f"E2: Truth vs Lie valuations (μ={mu_fixed_E2})")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("E2_truth_vs_lie_valuations.png", dpi=300)
    plt.close()

    # (3) Payments
    pay_truth = [res_truth["agent_payments"][aid] for aid in agent_ids]
    pay_lie   = [res_lie["agent_payments"][aid]   for aid in agent_ids]

    plt.figure(figsize=(8, 6))
    plt.bar(x_idx - bar_width/2, pay_truth, width=bar_width,
            label="Truthful")
    plt.bar(x_idx + bar_width/2, pay_lie,   width=bar_width,
            label="Lie")

    plt.xticks(x_idx, agent_ids)
    plt.xlabel("Agent")
    plt.ylabel("VCG payment p_i")
    plt.title(f"E2: Truth vs Lie payments (μ={mu_fixed_E2})")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("E2_truth_vs_lie_payments.png", dpi=300)
    plt.close()

    print("[E2] Done: Truth vs cost misreporting experiment")


# ============================================================
# E3 – Central vs agent cost gap (robustness)
# ============================================================
def experiment_E3_central_vs_agent_gap():
    """
    Compare central planner cost vs realized agent cost for several μ
    (including μ_opt from an internal opt run).
    """
    # First, run an opt μ to get μ_opt:
    res_opt = run_closed_loop_for_mu(
        mu_mode="opt",
        mu_fixed=None,
        posted_design_wts=design_wts_true,
        posted_goals=goals,
        tag="E3_mu_opt",
        save_xy_and_dist_plots=False,
        exp_tag="E3_mu_opt",
        plot_mu_flag=False,           
        plot_mu_fname=None
    )
    mu_opt = res_opt["mu_used"]
    mu_opt=2.0
    # Choose additional μ values to probe
    mu_values = [0.6, 0.7]

    results = {}
    results["opt"] = res_opt

    for mu in mu_values:
        tag = f"E3_mu_{mu:.2f}".replace(".", "p")
        res = run_closed_loop_for_mu(
            mu_mode="fixed",
            mu_fixed=mu,
            posted_design_wts=design_wts_true,
            posted_goals=goals,
            tag=tag,
            save_xy_and_dist_plots=False,
            exp_tag=tag,
            plot_mu_flag=False,           
            plot_mu_fname=None
        )
        results[mu] = res

    # ---------- Plots for E3 ----------

    # (1) Sum of central costs vs sum of agent costs
    mus_plot = mu_values
    sum_central_costs = []
    sum_agent_costs   = []

    for mu in mu_values:
        res = results[mu]
        # sum_central_costs.append(sum(res["central_costs"].values()))
        # sum_agent_costs.append(sum(res["agent_costs"].values()))
        sum_central_costs.append(float(sum(res["central_costs"].values())))
        sum_agent_costs.append(float(sum(res["agent_costs"].values())))


    plt.figure(figsize=(8, 6))
    plt.plot(mus_plot, sum_central_costs, "o-", label="∑ central costs")
    plt.plot(mus_plot, sum_agent_costs,   "s--", label="∑ agent costs")
    plt.xlabel("μ")
    plt.ylabel("Total cost")
    plt.title("E3: Central vs agent total cost vs μ")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("E3_total_central_vs_agent_costs_vs_mu.png", dpi=300)
    plt.close()

    # (2) Per-agent cost gap at μ_opt (if you want that highlight)
    res_mu_opt = results[mu_opt]
    agent_ids = list(res_mu_opt["agent_costs"].keys())
    gaps = []
    central_vals = []
    agent_vals   = []

    for aid in agent_ids:
        central_c = float(res_mu_opt["central_costs"][aid])
        agent_c   = float(res_mu_opt["agent_costs"][aid])
        gaps.append(agent_c - central_c)
        central_vals.append(central_c)
        agent_vals.append(agent_c)

    bar_width = 0.35
    x_idx = np.arange(len(agent_ids))

    plt.figure(figsize=(8, 6))
    plt.bar(x_idx - bar_width/2, central_vals, width=bar_width,
            label="Central cost")
    plt.bar(x_idx + bar_width/2, agent_vals,   width=bar_width,
            label="Agent cost")
    plt.xticks(x_idx, agent_ids)
    plt.xlabel("Agent")
    plt.ylabel("Cost")
    plt.title(f"E3: Central vs agent cost per agent at μ_opt={mu_opt:.3f}")
    plt.legend()
    plt.grid(True, axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig("E3_per_agent_central_vs_agent_cost_mu_opt.png", dpi=300)
    plt.close()

    print("[E3] Done: central vs agent cost gap experiment")


# ============================================================
# Entry point: run all experiments
# ============================================================
if __name__ == "__main__":
    # print("Running E1 (μ sweep, truthful)...")
    # experiment_E1_mu_sweep()

    print("Running E2 (truth vs cost misreporting)...")
    # you can tweak lying_agent_id and misreport_factor if you like
    experiment_E2_truth_vs_lie_cost(lying_agent_id=3, misreport_factor=100.0)

    # print("Running E3 (central vs agent cost gap)...")
    # experiment_E3_central_vs_agent_gap()

    print("[All experiments E1–E3 finished.]")
