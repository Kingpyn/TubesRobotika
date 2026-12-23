"""Acrobot dynamics, energy and linearisation.

Convention (Spong 1995, Tedrake "Underactuated Robotics"):
    q1 : shoulder angle measured from the downward vertical (unactuated)
    q2 : elbow angle relative to link 1 (actuated)
    The upright equilibrium is x* = [pi, 0, 0, 0].

Equations of motion:
    M(q) qdd + C(q, qd) qd + D qd = tau_g(q) + B u + tau_ext,   B = [0, 1]^T

All functions accept batched states of shape (..., 4) so that many trials can
be simulated in parallel with numpy.
"""
import numpy as np

from .config import AcrobotParams

UPRIGHT = np.array([np.pi, 0.0, 0.0, 0.0])


def wrap(a):
    """Wrap an angle to (-pi, pi]."""
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def error_state(x):
    """State error w.r.t. the upright equilibrium with wrapped angles."""
    e = np.array(x, dtype=float, copy=True)
    e[..., 0] = wrap(e[..., 0] - np.pi)
    e[..., 1] = wrap(e[..., 1])
    return e


def _consts(p: AcrobotParams):
    I1 = p.Ic1 + p.m1 * p.lc1 ** 2          # link-1 inertia about the shoulder
    I2 = p.Ic2 + p.m2 * p.lc2 ** 2          # link-2 inertia about the elbow
    return I1, I2


def mass_matrix(q, p: AcrobotParams):
    I1, I2 = _consts(p)
    c2 = np.cos(q[..., 1])
    m11 = I1 + I2 + p.m2 * p.l1 ** 2 + 2.0 * p.m2 * p.l1 * p.lc2 * c2
    m12 = I2 + p.m2 * p.l1 * p.lc2 * c2
    m22 = np.full_like(m11, I2)
    return m11, m12, m22


def bias(x, p: AcrobotParams):
    """h(q, qd) = C(q,qd) qd + D qd - tau_g(q)  (so that  M qdd + h = B u)."""
    q1, q2, dq1, dq2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    s1, s2, s12 = np.sin(q1), np.sin(q2), np.sin(q1 + q2)
    hcor = p.m2 * p.l1 * p.lc2 * s2
    c1 = -2.0 * hcor * dq1 * dq2 - hcor * dq2 ** 2
    c2 = hcor * dq1 ** 2
    g1 = -(p.m1 * p.lc1 + p.m2 * p.l1) * p.g * s1 - p.m2 * p.lc2 * p.g * s12
    g2 = -p.m2 * p.lc2 * p.g * s12
    h1 = c1 + p.b1 * dq1 - g1
    h2 = c2 + p.b2 * dq2 - g2
    return h1, h2


def dynamics(x, u, p: AcrobotParams, tau_ext=0.0):
    """Continuous-time state derivative xdot = f(x, u).

    u      : elbow torque, shape (...)
    tau_ext: external torque on the shoulder (used for push disturbances)
    """
    x = np.asarray(x, dtype=float)
    m11, m12, m22 = mass_matrix(x[..., :2], p)
    h1, h2 = bias(x, p)
    r1 = tau_ext - h1
    r2 = u - h2
    det = m11 * m22 - m12 ** 2
    ddq1 = (m22 * r1 - m12 * r2) / det
    ddq2 = (-m12 * r1 + m11 * r2) / det
    return np.stack([x[..., 2], x[..., 3], ddq1, ddq2], axis=-1)


def rk4_step(x, u, p: AcrobotParams, dt: float, substeps: int = 4, tau_ext=0.0):
    """Integrate one control period with a zero-order-hold input."""
    h = dt / substeps
    for _ in range(substeps):
        k1 = dynamics(x, u, p, tau_ext)
        k2 = dynamics(x + 0.5 * h * k1, u, p, tau_ext)
        k3 = dynamics(x + 0.5 * h * k2, u, p, tau_ext)
        k4 = dynamics(x + h * k3, u, p, tau_ext)
        x = x + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x


def energy(x, p: AcrobotParams):
    """Total mechanical energy E = T + V (V = 0 at the pivot height)."""
    q1, q2, dq1, dq2 = x[..., 0], x[..., 1], x[..., 2], x[..., 3]
    m11, m12, m22 = mass_matrix(x[..., :2], p)
    T = 0.5 * (m11 * dq1 ** 2 + 2 * m12 * dq1 * dq2 + m22 * dq2 ** 2)
    V = -(p.m1 * p.lc1 + p.m2 * p.l1) * p.g * np.cos(q1) - p.m2 * p.lc2 * p.g * np.cos(q1 + q2)
    return T + V


def upright_energy(p: AcrobotParams):
    return energy(UPRIGHT, p)


def tip_position(x, p: AcrobotParams):
    q1, q2 = x[..., 0], x[..., 1]
    elbow = np.stack([p.l1 * np.sin(q1), -p.l1 * np.cos(q1)], axis=-1)
    tip = elbow + np.stack([p.l2 * np.sin(q1 + q2), -p.l2 * np.cos(q1 + q2)], axis=-1)
    return elbow, tip


def linearize(p: AcrobotParams, x0=UPRIGHT, u0=0.0, eps=1e-6):
    """Numerical Jacobians A = df/dx, B = df/du at (x0, u0)."""
    n = 4
    A = np.zeros((n, n))
    for i in range(n):
        dx = np.zeros(n)
        dx[i] = eps
        A[:, i] = (dynamics(x0 + dx, u0, p) - dynamics(x0 - dx, u0, p)) / (2 * eps)
    B = ((dynamics(x0, u0 + eps, p) - dynamics(x0, u0 - eps, p)) / (2 * eps)).reshape(n, 1)
    return A, B


VEL_LIMIT = 50.0   # [rad/s] numerical safety limit, never reached by a sane controller


def plant_step(x, u, p: AcrobotParams, dt: float, substeps: int = 4, tau_ext=0.0):
    """Plant used by every simulation (training and evaluation): RK4 + a
    velocity guard that only prevents numerical blow-up of diverging runs."""
    x = rk4_step(x, u, p, dt, substeps, tau_ext)
    x[..., 2:] = np.clip(x[..., 2:], -VEL_LIMIT, VEL_LIMIT)
    return x
