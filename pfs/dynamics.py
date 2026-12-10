"""Discrete-time point-mass dynamics of each aircraft (state [x, y, vx, vy], input [ax, ay]).
Note: make_dynamics uses mass = 2 in both A and B, i.e. dx/dt = v/2 and dv/dt = u/2."""

import numpy as np
import scipy.linalg
from casadi import DM, MX, Function

# # System dimensions and parameters

# Discrete-time system matrices (point-mass model)


# CasADi dynamics function
def make_dynamics(nx, nu, dt):
    mass = 2.0
    Acont = DM([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]) / mass
    Bcont = DM([[0, 0], [0, 0], [1, 0], [0, 1]]) / mass
    Ad_np = scipy.linalg.expm(np.array(Acont) * dt)
    A = DM(Ad_np)

    I = DM.eye(Acont.size1())
    Bd_np = (I * dt + (Acont * dt**2) / 2 + (Acont**2 * dt**3) / 6) @ Bcont
    B = DM(Bd_np)

    x = MX.sym("x", nx)
    u = MX.sym("u", nu)
    x_next = A @ x + B @ u
    return Function("F", [x, u], [x_next])
