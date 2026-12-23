"""Acrobot swing-up environment for reinforcement learning (no gym dependency).

Design (learned swing-up inside a classical pipeline):
    The SAC agent controls the acrobot outside the LQR capture region
    V(x) = x~^T S x~ < switch_level (the same region and LQR as the classical
    controller). When the state enters the region, the environment hands over
    to the LQR exactly as in deployment. If the LQR brings the robot into the
    upright box, the episode ends as a success (terminal state, +bonus). If the
    state leaves the region again (a bad hand-over), control returns to the
    agent, which pays the cost of the lost time. The agent therefore learns to
    enter the region in states the LQR can actually stabilise.

Observation (6-D):  [cos q1, sin q1, cos q2, sin q2, qd1/10, qd2/10]
Action (1-D)     :  a in [-1, 1],   elbow torque u = a * u_max
Reward           :  r = -scale*( w_q1*e1^2 + w_q2*e2^2 + w_v*(qd1^2+qd2^2) + w_u*a^2 )
                    e1 = wrap(q1 - pi), e2 = wrap(q2).  Every step outside the
                    capture region costs something, so the agent learns to reach
                    it quickly and cheaply; entering the region adds `bonus`.
"""
import numpy as np

from . import dynamics as dyn
from .config import AcrobotParams, ExperimentConfig, SimConfig

REWARD_W = dict(w_q1=1.0, w_q2=0.5, w_v=0.01, w_u=0.01, scale=0.1, bonus=10.0)


def observe(x):
    x = np.asarray(x, dtype=float)
    return np.stack([np.cos(x[..., 0]), np.sin(x[..., 0]),
                     np.cos(x[..., 1]), np.sin(x[..., 1]),
                     x[..., 2] / 10.0, x[..., 3] / 10.0], axis=-1).astype(np.float32)


def in_upright_box(x, exp: ExperimentConfig):
    e = dyn.error_state(x)
    return (np.all(np.abs(e[..., :2]) < exp.upright_angle_tol, axis=-1)
            & np.all(np.abs(e[..., 2:]) < exp.upright_vel_tol, axis=-1))


def step_cost(x, a, w=REWARD_W):
    e = dyn.error_state(x)
    return w["scale"] * (w["w_q1"] * e[..., 0] ** 2 + w["w_q2"] * e[..., 1] ** 2
                         + w["w_v"] * (e[..., 2] ** 2 + e[..., 3] ** 2) + w["w_u"] * np.square(a))


def reward(x, a, exp: ExperimentConfig, w=REWARD_W):
    """Per-step reward used to report returns of any controller."""
    return -step_cost(x, a, w)


class AcrobotEnv:
    obs_dim = 6
    act_dim = 1

    def __init__(self, p: AcrobotParams, sim: SimConfig, exp: ExperimentConfig, lqr,
                 seed=0, random_start_prob=0.0):
        """lqr: an EnergyLQRController; its LQR part and switch level are used."""
        self.p, self.sim, self.exp = p, sim, exp
        self.lqr = lqr
        self.capture = lambda x: lqr.lqr_cost(x) < lqr.cfg.switch_level
        self.random_start_prob = random_start_prob
        self.rng = np.random.default_rng(seed)
        self.max_steps = int(round(sim.episode_time / sim.dt))
        self.x = None
        self.t = 0

    def reset(self):
        while True:
            if self.rng.uniform() < self.random_start_prob:
                # exploring start: any configuration, small velocities
                self.x = np.concatenate([self.rng.uniform(-np.pi, np.pi, 2), self.rng.uniform(-1, 1, 2)])
            else:
                self.x = self.rng.uniform(-self.exp.init_noise, self.exp.init_noise, 4)
            if not self.capture(self.x):
                break
        self.t = 0
        return observe(self.x)

    def step(self, a):
        """Returns obs, reward, terminal (captured), truncated (time limit)."""
        a = float(np.clip(a, -1.0, 1.0))
        sim = self.sim
        self.x = dyn.plant_step(self.x, a * sim.u_max, self.p, sim.dt, sim.substeps)
        self.t += 1
        r = -float(step_cost(self.x, a))
        terminal = False
        # hand-over to the LQR inside the capture region (same rule as deployment)
        while self.capture(self.x) and self.t < self.max_steps:
            if in_upright_box(self.x, self.exp):
                terminal = True
                r += REWARD_W["bonus"]
                break
            u = float(np.clip(self.lqr.balance(self.x), -sim.u_max, sim.u_max))
            self.x = dyn.plant_step(self.x, u, self.p, sim.dt, sim.substeps)
            self.t += 1
            r -= float(step_cost(self.x, u / sim.u_max))
        truncated = (not terminal) and self.t >= self.max_steps
        return observe(self.x), r, terminal, truncated
