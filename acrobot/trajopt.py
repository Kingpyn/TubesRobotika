"""Reference controller: trajectory optimisation (box-constrained iLQR) + TVLQR.

This is the classical state-of-the-art recipe for acrobot swing-up (offline
optimal trajectory, online time-varying LQR tracking, LQR at the top). It is used
only as a *reference point* for the two controllers compared in the report.

    min  sum_k  dt * (r u_k^2 + x~_k^T Q_run x~_k) + x~_N^T Q_f x~_N
    s.t. x_{k+1} = F(x_k, u_k)   (RK4, same step as the simulator),  |u_k| <= u_plan

The nominal trajectory starts at rest in the hanging position. `u_plan` is smaller
than the actuator limit so that the tracking controller keeps some authority.
"""
import numpy as np

from . import dynamics as dyn

GOAL = dyn.UPRIGHT


def _step(x, u, p, sim):
    return dyn.rk4_step(x, u, p, sim.dt, sim.substeps)


def _simulate(us, x0, p, sim):
    xs = np.zeros((len(us) + 1, 4))
    xs[0] = x0
    for k, u in enumerate(us):
        xs[k + 1] = _step(xs[k], u, p, sim)
    return xs


def jacobians(xs, us, p, sim, eps=1e-5):
    """Discrete Jacobians of the RK4 step along a trajectory (central differences)."""
    n = len(us)
    A, B = np.zeros((n, 4, 4)), np.zeros((n, 4))
    for i in range(4):
        d = np.zeros(4)
        d[i] = eps
        A[:, :, i] = (_step(xs[:n] + d, us, p, sim) - _step(xs[:n] - d, us, p, sim)) / (2 * eps)
    B[:] = (_step(xs[:n], us + eps, p, sim) - _step(xs[:n], us - eps, p, sim)) / (2 * eps)
    return A, B


def ilqr(p, sim, horizon, u0, r=1e-3, q_run=1e-3, q_f=(500.0, 500.0, 50.0, 50.0),
         u_plan=25.0, iters=300, tol=1e-7):
    """Control-limited iLQR (scalar input, so the box QP is solved by clamping)."""
    N = int(round(horizon / sim.dt))
    Qf, Qr = np.diag(q_f), q_run * np.eye(4) * sim.dt
    us = np.clip(np.resize(u0, N), -u_plan, u_plan)
    x0 = np.zeros(4)

    def cost(xs, us):
        e = xs - GOAL
        return (r * sim.dt * np.sum(us ** 2) + np.einsum("ki,ij,kj->", e[:-1], Qr, e[:-1])
                + e[-1] @ Qf @ e[-1])

    xs = _simulate(us, x0, p, sim)
    J, mu = cost(xs, us), 1.0
    for _ in range(iters):
        A, B = jacobians(xs, us, p, sim)
        e = xs - GOAL
        Vx, Vxx = 2 * Qf @ e[-1], 2 * Qf
        ks, Ks, ok = np.zeros(N), np.zeros((N, 4)), True
        for k in range(N - 1, -1, -1):
            a, b = A[k], B[k]
            Qx = 2 * Qr @ e[k] + a.T @ Vx
            Qu = 2 * r * sim.dt * us[k] + b @ Vx
            Qxx = 2 * Qr + a.T @ Vxx @ a
            Quu = 2 * r * sim.dt + b @ Vxx @ b
            Qux = b @ Vxx @ a
            Quu_reg = Quu + mu
            if Quu_reg <= 0:
                ok = False
                break
            du = np.clip(-Qu / Quu_reg, -u_plan - us[k], u_plan - us[k])
            clamped = (du != -Qu / Quu_reg)
            K = np.zeros(4) if clamped else -Qux / Quu_reg
            ks[k], Ks[k] = du, K
            Vx = Qx + K * Quu * du + K * Qu + Qux * du
            Vxx = Qxx + np.outer(K, K) * Quu + np.outer(K, Qux) + np.outer(Qux, K)
            Vxx = 0.5 * (Vxx + Vxx.T)
        improved = False
        if ok:
            for alpha in 0.6 ** np.arange(14):
                xn, un = np.zeros_like(xs), np.zeros(N)
                for k in range(N):
                    un[k] = np.clip(us[k] + alpha * ks[k] + Ks[k] @ (xn[k] - xs[k]), -u_plan, u_plan)
                    xn[k + 1] = _step(xn[k], un[k], p, sim)
                Jn = cost(xn, un)
                if np.isfinite(Jn) and Jn < J:
                    improved = True
                    break
        if improved:
            done = J - Jn < tol * J
            xs, us, J, mu = xn, un, Jn, max(mu * 0.4, 1e-9)
            if done:
                break
        else:
            mu *= 5.0
            if mu > 1e10:
                break
    return xs, us, J


def tvlqr_gains(xs, us, p, sim, S_final, Q, R):
    """Discrete finite-horizon Riccati recursion along (xs, us)."""
    A, B = jacobians(xs, us, p, sim)
    P, Ks = S_final.copy(), np.zeros((len(us), 4))
    for k in range(len(us) - 1, -1, -1):
        a, b = A[k], B[k]
        K = (b @ P @ a) / (R * sim.dt + b @ P @ b)
        P = Q * sim.dt + a.T @ P @ (a - np.outer(b, K))
        P = 0.5 * (P + P.T)
        Ks[k] = K
    return Ks


class TrajOptController:
    """u = u_nom(t) - K(t) (x - x_nom(t)) while t < T, then the shared LQR.

    Time-indexed and open to the start state only through the feedback term. Call
    `reset()` before every rollout.
    """

    name = "TrajOpt+TVLQR"

    def __init__(self, lqr, p, sim, xs, us):
        self.lqr, self.xs, self.us, self.u_max = lqr, xs, us, sim.u_max
        self.K = tvlqr_gains(xs, us, p, sim, lqr.S, np.diag(lqr.cfg.Q), lqr.cfg.R)
        self.k = 0

    def reset(self):
        self.k = 0

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        if self.k < len(self.us):
            u = self.us[self.k] - (x - self.xs[self.k]) @ self.K[self.k]
        else:
            u = self.lqr.balance(x)
        self.k += 1
        return np.clip(u, -self.u_max, self.u_max)
