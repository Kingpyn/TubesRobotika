"""Batched closed-loop simulation and performance metrics.

A controller is any callable  u = controller(x)  that maps a batch of true
states x (n, 4) to elbow torques u (n,). Sensor noise is added *before* the
controller sees the state; the plant always integrates the true state.
"""
import numpy as np

from . import dynamics as dyn
from .config import AcrobotParams, ExperimentConfig, SimConfig
from .env import in_upright_box, reward


def rollout(controller, x0, p_plant: AcrobotParams, sim: SimConfig, T: float,
            noise_std=0.0, vel_noise_ratio=5.0, push=0.0, push_time=1.0,
            push_duration=0.1, seed=0, exp: ExperimentConfig = None):
    """Simulate n trials in parallel. Returns a dict of arrays (time-major)."""
    rng = np.random.default_rng(seed)
    x = np.array(x0, dtype=float, copy=True)
    n = x.shape[0]
    steps = int(round(T / sim.dt))
    X = np.zeros((steps + 1, n, 4))
    U = np.zeros((steps, n))
    R = np.zeros((steps, n))
    X[0] = x
    for k in range(steps):
        t = k * sim.dt
        y = x.copy()
        if noise_std > 0:
            y[:, :2] += rng.normal(0, noise_std, (n, 2))
            y[:, 2:] += rng.normal(0, noise_std * vel_noise_ratio, (n, 2))
        u = np.clip(np.asarray(controller(y), dtype=float).reshape(n), -sim.u_max, sim.u_max)
        tau = push if (push != 0 and push_time <= t < push_time + push_duration) else 0.0
        x = dyn.plant_step(x, u, p_plant, sim.dt, sim.substeps, tau_ext=tau)
        X[k + 1], U[k] = x, u
        if exp is not None:
            R[k] = reward(x, u / sim.u_max, exp)
    return {"t": np.arange(steps + 1) * sim.dt, "X": X, "U": U, "R": R}


def metrics(traj, sim: SimConfig, exp: ExperimentConfig):
    """Per-trial metrics: success, time to upright, effort, final RMS error."""
    X, U = traj["X"], traj["U"]
    box = in_upright_box(X[1:], exp)                 # (steps, n)
    hold = int(round(exp.hold_time / sim.dt))
    success = box[-hold:].all(axis=0)
    # time after which the state never leaves the upright box again
    rev = box[::-1]
    last_out = np.where(rev.all(axis=0), box.shape[0], np.argmax(~rev, axis=0))
    t_up = (box.shape[0] - last_out) * sim.dt
    t_up = np.where(success, t_up, np.nan)
    effort = (U ** 2).sum(axis=0) * sim.dt           # integral of u^2
    e = dyn.error_state(X[-hold:])
    rms = np.sqrt((e[..., 0] ** 2 + e[..., 1] ** 2).mean(axis=0))
    ret = traj["R"].sum(axis=0)
    return {"success": success, "t_up": t_up, "effort": effort,
            "rms_final": rms, "max_u": np.abs(U).max(axis=0), "return": ret}


def initial_states(n, exp: ExperimentConfig, seed, around=None, noise=None):
    rng = np.random.default_rng(seed)
    base = np.zeros(4) if around is None else np.asarray(around, dtype=float)
    a = exp.init_noise if noise is None else noise
    return base + rng.uniform(-a, a, (n, 4))


def summarize(m):
    """Mean/std summary of a metrics dict (NaNs ignored for t_up)."""
    out = {"success_rate": float(np.mean(m["success"]))}
    for k in ("t_up", "effort", "rms_final", "max_u", "return"):
        v = np.asarray(m[k], dtype=float)
        v = v[np.isfinite(v)]
        out[k + "_mean"] = float(v.mean()) if v.size else float("nan")
        out[k + "_std"] = float(v.std()) if v.size else float("nan")
    return out
