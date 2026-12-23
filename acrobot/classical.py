"""Classical controller: energy-based swing-up (collocated PFL) + LQR balance.

Swing-up (Spong 1995; implementation as in Drake's AcrobotSpongController):
    E~   = E(x) - E_d                         energy error, E_d = upright energy
    u_e  = -k_e * E~ * qd2                    energy shaping (actuator power = qd2*u)
    y    = -k_p * q2 - k_d * qd2              desired elbow acceleration
    u_p  = M22_bar * y + h2 - M21 * h1 / M11  collocated partial feedback lin.
           with M22_bar = M22 - M21 * M12 / M11
    u    = u_e + u_p
Balance: when the LQR cost-to-go  x~^T S x~  is below `switch_level`,
    u = -K x~,   K = R^-1 B^T S,   S from the continuous-time Riccati equation.
All torques are saturated at +/- u_max.
"""
import numpy as np
from scipy.linalg import solve_continuous_are

from . import dynamics as dyn
from .config import AcrobotParams, ClassicalConfig, SimConfig


def lqr(p: AcrobotParams, cfg: ClassicalConfig):
    A, B = dyn.linearize(p)
    Q = np.diag(cfg.Q)
    R = np.array([[cfg.R]])
    S = solve_continuous_are(A, B, Q, R)
    K = np.linalg.solve(R, B.T @ S)       # shape (1, 4)
    return K, S, A, B


class EnergyLQRController:
    """Hybrid swing-up/balance controller. Works on single or batched states.

    The controller always uses the *nominal* model `p_model`; the robustness
    experiments run it on a plant with different parameters.
    """

    name = "Energy+LQR"

    def __init__(self, p_model: AcrobotParams, cfg: ClassicalConfig, sim: SimConfig):
        self.p = p_model
        self.cfg = cfg
        self.u_max = sim.u_max
        self.K, self.S, self.A, self.B = lqr(p_model, cfg)
        self.Ed = dyn.upright_energy(p_model)

    def lqr_cost(self, x):
        e = dyn.error_state(x)
        return np.einsum("...i,ij,...j->...", e, self.S, e)

    def swing_up(self, x):
        p, c = self.p, self.cfg
        q2 = dyn.wrap(x[..., 1])
        dq2 = x[..., 3]
        E_tilde = dyn.energy(x, p) - self.Ed
        u_e = -c.k_e * E_tilde * dq2
        y = -c.k_p * q2 - c.k_d * dq2
        m11, m12, m22 = dyn.mass_matrix(x[..., :2], p)
        h1, h2 = dyn.bias(x, p)
        u_p = (m22 - m12 * m12 / m11) * y + h2 - m12 * h1 / m11
        return u_e + u_p

    def balance(self, x):
        e = dyn.error_state(x)
        return -(e @ self.K.T)[..., 0]

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        use_lqr = self.lqr_cost(x) < self.cfg.switch_level
        u = np.where(use_lqr, self.balance(x), self.swing_up(x))
        return np.clip(u, -self.u_max, self.u_max)


class LQROnlyController(EnergyLQRController):
    """LQR alone (used for the region-of-attraction comparison)."""

    name = "LQR only"

    def __call__(self, x):
        return np.clip(self.balance(np.asarray(x, dtype=float)), -self.u_max, self.u_max)
