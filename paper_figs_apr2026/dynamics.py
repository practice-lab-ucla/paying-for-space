from casadi import *
import numpy as np
import scipy.linalg

# # System dimensions and parameters
# nu, nx = 2, 4
# dt = 0.1

# Discrete-time system matrices (point-mass model)


# CasADi dynamics function
def make_dynamics(nx,nu,dt):
    mass=2.0
    Acont = DM([[0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]])/mass
    Bcont = DM([[0, 0], [0, 0], [1, 0], [0, 1]])/mass
    Ad_np = scipy.linalg.expm(np.array(Acont) * dt)
    A = DM(Ad_np)

    I = DM.eye(Acont.size1())
    Bd_np = (I * dt + (Acont * dt**2) / 2 + (Acont**2 * dt**3) / 6) @ Bcont
    B = DM(Bd_np)

    x = MX.sym('x', nx)
    u = MX.sym('u', nu)
    x_next = A @ x + B @ u
    return Function('F', [x, u], [x_next])
