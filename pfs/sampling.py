"""Monte Carlo scenario sampler -- verbatim logic from run_experiments_parallel.py (April 2026).

``sample_configs(num_runs, seed)`` reproduces exactly the configurations used in the paper
when called with seed=42 (checked against every archived trial in data/archive_apr2026).
Initial and goal y-positions are drawn inside the corridor at the sampled x
(|y| <= x^2/300 + 0.01 - r - 0.02, capped at 3 m).
"""

import random

import numpy as np

RADIUS = 0.3
PAIR_MIN = 2 * RADIUS + 1e-3
WALL_MARGIN = 0.02


def corridor_y_limit(x, radius=RADIUS, margin=WALL_MARGIN):
    return (x**2) / 300.0 + 0.01 - radius - margin


def sample_points_in_band(agent_no, x_low, x_high, y_cap=None, max_tries=50000):
    for _ in range(max_tries):
        pts, ok = [], True
        for _i in range(agent_no):
            x = random.uniform(x_low, x_high)
            y_lim = corridor_y_limit(x)
            if y_lim <= 0:
                ok = False
                break
            if y_cap is not None:
                y_lim = min(y_lim, y_cap)
            y = random.uniform(-y_lim, y_lim)
            pts.append((x, y))
        if not ok:
            continue
        for i in range(agent_no):
            for j in range(i + 1, agent_no):
                if np.hypot(pts[i][0] - pts[j][0], pts[i][1] - pts[j][1]) <= PAIR_MIN:
                    ok = False
                    break
            if not ok:
                break
        if ok:
            return [
                [x, y, random.uniform(-0.5, 0.5), random.uniform(-0.5, 0.5)]
                for x, y in pts
            ]
    raise RuntimeError("Could not sample a valid set of points after many tries.")


def sample_x0s(agent_no=3):
    return sample_points_in_band(agent_no, x_low=30.0, x_high=50.0, y_cap=3.0)


def sample_goals(agent_no=3):
    return sample_points_in_band(agent_no, x_low=-50.0, x_high=-30.0, y_cap=3.0)


def sample_Q_factor(agent_no=3):
    return [random.uniform(1.0, 50.0) for _ in range(agent_no)]


def sample_lieid():
    return random.choice([1, 2, 3])


def sample_configs(num_runs=120, seed=42):
    random.seed(seed)
    np.random.seed(seed)
    return [
        {
            "run_id": i,
            "x0s": sample_x0s(),
            "goals": sample_goals(),
            "Q_factor": sample_Q_factor(),
            "lieid": sample_lieid(),
        }
        for i in range(num_runs)
    ]
