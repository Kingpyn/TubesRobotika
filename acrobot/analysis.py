"""Mathematical analysis tools.

1. LQR: closed-loop eigenvalues of the linearisation and a sampling-based
   estimate of the region of attraction (ROA) of the saturated LQR, using the
   Lyapunov function V(x) = x~^T S x~  (Tedrake, Underactuated Robotics, Ch. 9).
2. Energy shaping: dE/dt = qd2 * u - b1 qd1^2 - b2 qd2^2  (passivity check),
   and how often a swing-up controller injects/removes energy in the direction
   that reduces |E - E_d| (sign(qd2 * u) = -sign(E - E_d)).
3. Convergence maps over the configuration space.
"""
import numpy as np
import torch

from . import dynamics as dyn


def closed_loop_eigs(A, B, K):
    return np.linalg.eigvals(A - B @ K)


def lyapunov_roa(ctrl, p, S, u_max, n_samples=200_000, rho_max=None, seed=0):
    """Estimate rho such that {x : V(x) < rho} is (empirically) invariant.

    Samples states inside a large ellipsoid V <= rho_max, evaluates
    Vdot = 2 x~^T S f(x, u(x)) with the saturated controller, and returns the
    smallest V among samples with Vdot >= 0 (excluding a tiny ball where
    numerical noise dominates).
    """
    rng = np.random.default_rng(seed)
    L = np.linalg.cholesky(np.linalg.inv(S))
    if rho_max is None:
        rho_max = 20000.0
    # uniform samples in the unit 4-ball, mapped to the ellipsoid
    z = rng.normal(size=(n_samples, 4))
    z /= np.linalg.norm(z, axis=1, keepdims=True)
    r = rng.uniform(0, 1, n_samples) ** 0.25
    e = (z * r[:, None]) @ L.T * np.sqrt(rho_max)
    x = e + dyn.UPRIGHT
    u = np.clip(ctrl(x), -u_max, u_max)
    f = dyn.dynamics(x, u, p)
    V = np.einsum("ni,ij,nj->n", e, S, e)
    Vdot = 2 * np.einsum("ni,ij,nj->n", e, S, f)
    bad = (Vdot >= 0) & (V > 1e-3 * rho_max)
    rho = float(V[bad].min()) if bad.any() else float(rho_max)
    return rho, {"V": V, "Vdot": Vdot}


def convergence_grid(ctrl, p, sim, span=1.0, n=41, T=4.0, exp=None):
    """Grid of initial (q1-pi, q2) with zero velocity; returns convergence mask."""
    from .evaluate import rollout
    from .env import in_upright_box
    g = np.linspace(-span, span, n)
    E1, E2 = np.meshgrid(g, g, indexing="xy")
    x0 = np.zeros((n * n, 4))
    x0[:, 0] = np.pi + E1.ravel()
    x0[:, 1] = E2.ravel()
    tr = rollout(ctrl, x0, p, sim, T)
    hold = int(round(1.0 / sim.dt))
    ok = in_upright_box(tr["X"][-hold:], exp).all(axis=0)
    return g, ok.reshape(n, n)


def energy_rate_check(traj, p):
    """Compare numerical dE/dt with qd2*u - b1 qd1^2 - b2 qd2^2 along a trajectory."""
    X, U, t = traj["X"], traj["U"], traj["t"]
    E = dyn.energy(X, p)
    dt = t[1] - t[0]
    dE_num = np.diff(E, axis=0) / dt
    Xm = 0.5 * (X[1:] + X[:-1])
    dE_model = Xm[..., 3] * U - p.b1 * Xm[..., 2] ** 2 - p.b2 * Xm[..., 3] ** 2
    return dE_num, dE_model


def energy_pumping_agreement(traj, p, classical):
    """Fraction of swing-up time (outside the LQR region) in which the actuator
    power qd2*u has the sign that drives E toward E_d."""
    X, U = traj["X"][:-1], traj["U"]
    Et = dyn.energy(X, p) - dyn.upright_energy(p)
    swing = classical.lqr_cost(X) >= classical.cfg.switch_level
    power = X[..., 3] * U
    active = swing & (np.abs(power) > 1e-3) & (np.abs(Et) > 0.5)
    good = np.sign(power) == -np.sign(Et)
    return float(good[active].mean()) if active.any() else float("nan")


def training_summary(log_dir):
    import json
    logs = sorted(log_dir.glob("train_seed*.json"))
    if not logs:
        return {}
    c = [json.loads(p.read_text()) for p in logs]
    t = np.array([x["train_time_s"] for x in c]) / 60
    steps = np.array([x["steps"][-1] for x in c])
    first = []
    for x in c:   # env steps until the evaluation success first reached 100 %
        s = [st for st, v in zip(x["steps"], x["eval_success"]) if v >= 1.0]
        first.append(s[0] if s else np.nan)
    return {"train_time_min_mean": float(t.mean()), "train_time_min_std": float(t.std()),
            "env_steps": int(steps.max()), "steps_to_first_full_success": [float(v) for v in first]}


@torch.no_grad()
def policy_eval_time(controller, n_calls=2000):
    """Average wall-clock time of one controller call on a single state [us]."""
    import time
    x = (dyn.UPRIGHT + 0.01)[None]
    controller(x)
    t0 = time.perf_counter()
    for _ in range(n_calls):
        controller(x)
    return (time.perf_counter() - t0) / n_calls * 1e6
