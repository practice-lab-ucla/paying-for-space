import numpy as np
from casadi import *
import ipdb

def compute_line_deviation(traj, ref_line):
    # """
    # Sum of squared deviations of a trajectory from a straight line to goal.
    # traj: shape (2, T)
    # goal: shape (4,) or (2,)
    # """
    # goal_pos = goal[:2]
    # x_start = traj[:, 0]
    # x_end = goal_pos
    # line_vec = x_end - x_start
    # line_vec = line_vec / np.linalg.norm(line_vec + 1e-8)

    # error = 0.0
    # for t in range(traj.shape[1]):
    #     pt_vec = traj[:, t] - x_start
    #     proj = np.dot(pt_vec, line_vec) * line_vec
    #     orthogonal = pt_vec - proj
    #     error += np.dot(orthogonal, orthogonal)
    # return error
    """Sum of squared deviation from straight-line trajectory."""
    # return sum(np.linalg.norm(np.array(traj[:2, t]) - ref_line[:, t])**2 for t in range(traj.shape[1]))
    error = 0.0
    # ipdb.set_trace()  # Debugging line
    for t in range(traj.shape[1]):
        diff = np.array(traj[:2, t]) - np.array(ref_line[:, t])
        error += np.sum(diff ** 2)
    return error

# === Obstacle Avoidance Constraint Function ===
def add_obstacle_avoidance_constraint(opti, xk, obs_pos, radius):
    obs_x = obs_pos[0]
    obs_y = obs_pos[1]
    # x1, y1 = xinit_iter[0], xinit_iter[1]
    xcur, ycur = xk[0], xk[1]
    dist_sq = (xcur - obs_x)**2 + (ycur - obs_y)**2
    opti.subject_to(dist_sq >= (radius+1*radius+0.2)**2)
