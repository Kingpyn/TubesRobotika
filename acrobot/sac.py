"""Soft Actor-Critic (Haarnoja et al., 2018) with automatic entropy tuning.

Architecture
    Actor : obs(6) -> 256 -> 256 -> (mean, log_std) -> tanh-squashed Gaussian
    Critic: two Q networks, (obs, act)(7) -> 256 -> 256 -> 1, plus target copies
Losses
    Q   : E[(Q(s,a) - (r + gamma * (min Q'(s',a') - alpha log pi(a'|s'))))^2]
    pi  : E[alpha log pi(a|s) - min Q(s,a)]
    alpha: E[-alpha (log pi(a|s) + H_target)],  H_target = -act_dim
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SACConfig

LOG_STD_MIN, LOG_STD_MAX = -20.0, 2.0


def mlp(inp, out, hidden):
    return nn.Sequential(nn.Linear(inp, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, out))


class Actor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.net = mlp(obs_dim, 2 * act_dim, hidden)

    def forward(self, obs, deterministic=False, with_logp=True):
        mu, log_std = self.net(obs).chunk(2, dim=-1)
        log_std = log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)
        std = log_std.exp()
        z = mu if deterministic else mu + std * torch.randn_like(mu)
        a = torch.tanh(z)
        if not with_logp:
            return a, None
        logp = (-0.5 * ((z - mu) / std) ** 2 - log_std - 0.5 * np.log(2 * np.pi)).sum(-1)
        logp = logp - (2 * (np.log(2) - z - F.softplus(-2 * z))).sum(-1)   # tanh correction
        return a, logp


class Critic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden):
        super().__init__()
        self.q1 = mlp(obs_dim + act_dim, 1, hidden)
        self.q2 = mlp(obs_dim + act_dim, 1, hidden)

    def forward(self, obs, act):
        oa = torch.cat([obs, act], dim=-1)
        return self.q1(oa).squeeze(-1), self.q2(oa).squeeze(-1)


class ReplayBuffer:
    def __init__(self, obs_dim, act_dim, size, rng):
        self.o = np.zeros((size, obs_dim), np.float32)
        self.a = np.zeros((size, act_dim), np.float32)
        self.r = np.zeros(size, np.float32)
        self.o2 = np.zeros((size, obs_dim), np.float32)
        self.d = np.zeros(size, np.float32)
        self.ptr, self.n, self.size, self.rng = 0, 0, size, rng

    def add(self, o, a, r, o2, d):
        i = self.ptr
        self.o[i], self.a[i], self.r[i], self.o2[i], self.d[i] = o, a, r, o2, d
        self.ptr = (i + 1) % self.size
        self.n = min(self.n + 1, self.size)

    def sample(self, batch):
        idx = self.rng.integers(0, self.n, batch)
        return (torch.as_tensor(self.o[idx]), torch.as_tensor(self.a[idx]),
                torch.as_tensor(self.r[idx]), torch.as_tensor(self.o2[idx]),
                torch.as_tensor(self.d[idx]))


class SACAgent:
    def __init__(self, obs_dim, act_dim, cfg: SACConfig, seed=0):
        torch.manual_seed(seed)
        self.cfg = cfg
        self.actor = Actor(obs_dim, act_dim, cfg.hidden)
        self.critic = Critic(obs_dim, act_dim, cfg.hidden)
        self.critic_targ = copy.deepcopy(self.critic)
        for prm in self.critic_targ.parameters():
            prm.requires_grad_(False)
        self.log_alpha = torch.zeros(1, requires_grad=True)
        self.target_entropy = -float(act_dim)
        self.pi_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.lr)
        self.q_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.lr)
        self.a_opt = torch.optim.Adam([self.log_alpha], lr=cfg.lr)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def act(self, obs, deterministic=False):
        with torch.no_grad():
            a, _ = self.actor(torch.as_tensor(obs, dtype=torch.float32),
                              deterministic=deterministic, with_logp=False)
        return a.numpy()

    def update(self, batch):
        o, a, r, o2, d = batch
        g = self.cfg.gamma
        # d = 1 only for a true terminal state (capture by the LQR region);
        # time-limit truncations are bootstrapped.
        with torch.no_grad():
            a2, logp2 = self.actor(o2)
            q1t, q2t = self.critic_targ(o2, a2)
            target = r + g * (1.0 - d) * (torch.min(q1t, q2t) - self.alpha * logp2)
        q1, q2 = self.critic(o, a)
        q_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self.q_opt.zero_grad()
        q_loss.backward()
        self.q_opt.step()

        for prm in self.critic.parameters():
            prm.requires_grad_(False)
        pi, logp = self.actor(o)
        q1p, q2p = self.critic(o, pi)
        pi_loss = (self.alpha.detach() * logp - torch.min(q1p, q2p)).mean()
        self.pi_opt.zero_grad()
        pi_loss.backward()
        self.pi_opt.step()
        for prm in self.critic.parameters():
            prm.requires_grad_(True)

        a_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.a_opt.zero_grad()
        a_loss.backward()
        self.a_opt.step()

        with torch.no_grad():
            for p, pt in zip(self.critic.parameters(), self.critic_targ.parameters()):
                pt.mul_(1 - self.cfg.tau).add_(self.cfg.tau * p)
        return dict(q_loss=q_loss.item(), pi_loss=pi_loss.item(), alpha=self.alpha.item())

    def save(self, path):
        torch.save({"actor": self.actor.state_dict(), "hidden": self.cfg.hidden}, path)


class SACPolicy:
    """Deterministic SAC actor loaded from a checkpoint; maps states to torques.

    If `balance` (an EnergyLQRController) is given, the LQR takes over inside its
    capture region, exactly as in the classical controller (SAC + LQR).
    """

    name = "SAC+LQR"

    def __init__(self, path, u_max, balance=None, obs_dim=6, act_dim=1):
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        self.actor = Actor(obs_dim, act_dim, ckpt["hidden"])
        self.actor.load_state_dict(ckpt["actor"])
        self.actor.eval()
        self.u_max = u_max
        self.lqr = balance

    def swing_up(self, x):
        from .env import observe
        with torch.no_grad():
            a, _ = self.actor(torch.as_tensor(observe(x)), deterministic=True, with_logp=False)
        return a.numpy()[..., 0].astype(float) * self.u_max

    def __call__(self, x):
        x = np.asarray(x, dtype=float)
        u = self.swing_up(x)
        if self.lqr is not None:
            u = np.where(self.lqr.lqr_cost(x) < self.lqr.cfg.switch_level, self.lqr.balance(x), u)
        return np.clip(u, -self.u_max, self.u_max)


def train(env, eval_fn, cfg: SACConfig, seed, total_steps, save_path, log=print):
    """Train one SAC agent; keeps the checkpoint with the best evaluation score.

    eval_fn(policy_callable) -> (mean_return, success_rate)
    Returns a dict with the learning curve.
    """
    rng = np.random.default_rng(seed)
    agent = SACAgent(env.obs_dim, env.act_dim, cfg, seed)
    buf = ReplayBuffer(env.obs_dim, env.act_dim, cfg.buffer_size, rng)
    o = env.reset()
    ep_ret, ep_returns = 0.0, []
    curve = {"steps": [], "eval_return": [], "eval_success": [], "train_return": [], "wall_time": []}
    best = -np.inf
    t0 = time.time()
    for t in range(1, total_steps + 1):
        a = rng.uniform(-1, 1, env.act_dim).astype(np.float32) if t <= cfg.start_steps else agent.act(o)
        o2, r, terminal, truncated = env.step(a[0])
        buf.add(o, a, r, o2, float(terminal))
        o, ep_ret = o2, ep_ret + r
        if terminal or truncated:
            ep_returns.append(ep_ret)
            o, ep_ret = env.reset(), 0.0
        if t > cfg.start_steps // 2 and buf.n >= cfg.batch_size:
            agent.update(buf.sample(cfg.batch_size))
        if t % cfg.eval_every == 0:
            def policy(obs_batch, _agent=agent):
                return _agent.act(obs_batch, deterministic=True)
            ret, succ = eval_fn(policy)
            curve["steps"].append(t)
            curve["eval_return"].append(float(ret))
            curve["eval_success"].append(float(succ))
            curve["train_return"].append(float(np.mean(ep_returns[-5:])) if ep_returns else float("nan"))
            curve["wall_time"].append(time.time() - t0)
            # select by success first, then by return
            score = succ * 1e6 + ret
            if score >= best:
                best = score
                agent.save(save_path)
            log(f"[seed {seed}] step {t:>7d} | eval return {ret:9.1f} | success {succ*100:5.1f}% "
                f"| alpha {agent.alpha.item():.3f} | {time.time()-t0:6.0f} s")
    curve["train_time_s"] = time.time() - t0
    return curve
