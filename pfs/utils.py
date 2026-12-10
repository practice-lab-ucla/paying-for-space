"""Small CasADi helpers shared by the planners."""


# === Obstacle Avoidance Constraint Function ===
def add_obstacle_avoidance_constraint(opti, xk, obs_pos, radius):
    obs_x = obs_pos[0]
    obs_y = obs_pos[1]
    xcur, ycur = xk[0], xk[1]
    dist_sq = (xcur - obs_x) ** 2 + (ycur - obs_y) ** 2
    opti.subject_to(dist_sq >= (radius + 1 * radius + 0.2) ** 2)
