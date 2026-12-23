"""Supplementary analysis (PyTorch-free, about 3-5 minutes).

Uses the trained actors in results/models and never retrains anything.

    S1  LQR closed-loop eigenvalues when the plant mass differs from the model
    S2  predicted success under sensor noise (linear stochastic model) vs. E3
    S3  gain sweep of the classical controller, then E1-E4 with the tuned gains
    S4  hand-over statistics: how often each swing-up enters the LQR region
    S5  reference controller: trajectory optimisation + TVLQR (classical SotA)
    S6  SAC actor without the LQR (does the learned policy balance on its own?)
    S7  convergence maps of every SAC seed and of the tuned classical controller
    S8  effect of the sampling rate on the chattering of the energy law
Outputs: results/supplementary.json, results/supplementary.npz
"""
import json
import sys
import time
import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.linalg import expm, solve_discrete_lyapunov

warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acrobot import dynamics as dyn  # noqa: E402
from acrobot.classical import EnergyLQRController, LQROnlyController  # noqa: E402
from acrobot.config import CLASSICAL, EXP, PARAMS, RESULTS, SIM  # noqa: E402
from acrobot.env import in_upright_box  # noqa: E402
from acrobot.evaluate import initial_states, metrics, rollout, summarize  # noqa: E402
from acrobot.numpy_policy import NumpySACPolicy  # noqa: E402
from acrobot.trajopt import TrajOptController, ilqr  # noqa: E402

N = EXP.n_trials
VAL_SEED = 11          # gain tuning uses initial states that no test scenario uses
SWEEP = dict(k_e=(1.0, 2.0, 5.0, 10.0), pd=((10.0, 2.0), (25.0, 3.5), (50.0, 5.0), (100.0, 10.0)),
             switch=(300.0, 1000.0, 3000.0))


def run(ctrl, seed, T=SIM.episode_time, plant=PARAMS, around=None, noise0=None, sim=SIM, **kw):
    if hasattr(ctrl, "reset"):
        ctrl.reset()
    x0 = initial_states(N, EXP, seed, around=around, noise=noise0)
    tr = rollout(ctrl, x0, plant, sim, T, seed=seed, vel_noise_ratio=EXP.vel_noise_ratio, exp=EXP, **kw)
    return metrics(tr, sim, EXP), tr


def scenarios(ctrl, push=True):
    """E1-E4 with exactly the seeds and settings of run_experiments.py."""
    out = {"E1": summarize(run(ctrl, 1)[0])}
    out["E2"] = {str(s): summarize(run(ctrl, 2, plant=PARAMS.scaled(m2_scale=s))[0]) for s in EXP.m2_scales}
    out["E3"] = {str(s): summarize(run(ctrl, 3, noise_std=s)[0]) for s in EXP.noise_levels}
    if push:
        out["E4"] = {str(p): summarize(run(ctrl, 4, T=EXP.balance_time, around=dyn.UPRIGHT,
                                           noise0=EXP.balance_init_noise, push=p, push_time=EXP.push_time,
                                           push_duration=EXP.push_duration)[0]) for p in EXP.push_torques}
    return out


def zoh(A, B, dt):
    M = np.zeros((5, 5))
    M[:4, :4], M[:4, 4:] = A, B
    E = expm(M * dt)
    return E[:4, :4], E[:4, 4:]


def s0_bounds(c):
    """Closed-form numbers used in the report's analysis section."""
    def mbar(q2):
        m11, m12, m22 = dyn.mass_matrix(np.array([0.0, q2]), PARAMS)
        return float(m22 - m12 ** 2 / m11)

    def e_max(k_e, k_d, dt):      # largest energy error without sample-to-sample sign flips (q2 = 0)
        return mbar(0.0) * (2.0 / dt - k_d) / k_e

    ksk = float((c.K @ np.linalg.inv(c.S) @ c.K.T)[0, 0])
    return {"Mbar22_q2_0": mbar(0.0), "Mbar22_q2_pi": mbar(np.pi),
            "E_max_default_20ms": e_max(CLASSICAL.k_e, CLASSICAL.k_d, 0.02),
            "E_max_default_2ms": e_max(CLASSICAL.k_e, CLASSICAL.k_d, 0.002),
            "E_max_ke2_kd2_20ms": e_max(2.0, 2.0, 0.02),
            "V_no_saturation": SIM.u_max ** 2 / ksk, "eig_S": np.linalg.eigvalsh(c.S).tolist()}


def s1_mismatch_eigs(c):
    def spectrum(s):
        A, B = dyn.linearize(PARAMS.scaled(m2_scale=s))
        Ad, Bd = zoh(A, B, SIM.dt)
        return (float(np.linalg.eigvals(A - B @ c.K).real.max()),
                float(np.abs(np.linalg.eigvals(Ad - Bd @ c.K)).max()))

    def bisect(lo, hi):      # discrete-time stability boundary, spectral radius = 1
        f = lambda s: spectrum(s)[1] - 1.0
        flo = f(lo)
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if np.sign(f(mid)) == np.sign(flo):
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    grid = np.linspace(0.5, 2.1, 161)
    return {"scale": grid.tolist(), "max_real": [spectrum(s)[0] for s in grid],
            "spectral_radius": [spectrum(s)[1] for s in grid],
            "stable_range": [bisect(0.5, 1.0), bisect(1.0, 2.1)],
            "at_tested": {str(s): spectrum(s) for s in EXP.m2_scales}}


def s2_noise_prediction(c, n_mc=20_000):
    """x+ = (Ad - Bd K) x - Bd K n,  n ~ N(0, sigma^2 I): stationary covariance and
    probability that x stays in the success box for the last hold_time seconds."""
    Ad, Bd = zoh(c.A, c.B, SIM.dt)
    Acl, G = Ad - Bd @ c.K, Bd @ c.K
    P = solve_discrete_lyapunov(Acl, G @ G.T)
    hold = int(round(EXP.hold_time / SIM.dt))
    L = np.linalg.cholesky(P + 1e-15 * np.eye(4))
    rng, pred = np.random.default_rng(0), {}
    for sg in EXP.noise_levels:
        x = sg * rng.normal(size=(n_mc, 4)) @ L.T
        ok = np.ones(n_mc, bool)
        for _ in range(hold):
            x = x @ Acl.T - sg * rng.normal(size=(n_mc, 4)) @ G.T
            ok &= (np.abs(x[:, :2]) < EXP.upright_angle_tol).all(1) & (np.abs(x[:, 2:]) < EXP.upright_vel_tol).all(1)
        pred[str(sg)] = float(ok.mean())
    return {"std_per_unit_sigma": np.sqrt(np.diag(P)).tolist(), "torque_std_per_unit_sigma":
            float(np.sqrt((c.K @ P @ c.K.T + c.K @ c.K.T)[0, 0])), "predicted_success": pred}


def s3_sweep():
    rows = []
    for ke in SWEEP["k_e"]:
        for kp, kd in SWEEP["pd"]:
            for sw in SWEEP["switch"]:
                cfg = replace(CLASSICAL, k_e=ke, k_p=kp, k_d=kd, switch_level=sw)
                m = summarize(run(EnergyLQRController(PARAMS, cfg, SIM), VAL_SEED)[0])
                rows.append(dict(k_e=ke, k_p=kp, k_d=kd, switch=sw, success=m["success_rate"],
                                 t_up=m["t_up_mean"], effort=m["effort_mean"]))
    # highest success, then lowest effort
    best = sorted(rows, key=lambda r: (-r["success"], r["effort"]))[0]
    return rows, best


def s4_handover(ctrl, lqr, level):
    m, tr = run(ctrl, 1)
    X, U = tr["X"], tr["U"]
    inside = lqr.lqr_cost(X) < level
    entries = (inside[1:] & ~inside[:-1]).sum(0)
    first = inside.argmax(0)
    idx = np.arange(X.shape[1])
    e = dyn.error_state(X[first, idx])
    # first hand-over succeeds if the state never leaves the region again
    first_ok = np.array([inside[first[i]:, i].all() for i in idx])
    # last entry = first sample after which the state stays inside for good
    n = inside.shape[0]
    last = np.where(inside.all(0), 0, n - np.argmax(~inside[::-1], axis=0))
    away = np.array([(~inside[first[i]:last[i], i]).sum() for i in idx]) * SIM.dt
    settle = m["t_up"] - last * SIM.dt
    outside = ~inside[:-1]
    flips = (np.sign(U[1:]) * np.sign(U[:-1]) < 0) & outside[1:] & outside[:-1]
    return {"entries_mean": float(entries.mean()), "first_entry_success": float(first_ok.mean()),
            "t_first_entry_mean": float(first.mean() * SIM.dt), "t_up_mean": float(np.nanmean(m["t_up"])),
            "time_away_median": float(np.median(away)), "trials_away_over_1s": int((away > 1.0).sum()),
            "t_last_entry_mean": float(np.mean(last[m["success"]]) * SIM.dt),
            "settling_after_last_entry_mean": float(np.nanmean(settle)),
            "abs_q2_at_entry_median": float(np.median(np.abs(e[:, 1]))),
            "V_at_entry_median": float(np.median(lqr.lqr_cost(X[first, idx]))),
            "torque_sign_flips_per_s": float(flips.sum() / (outside.sum() * SIM.dt)),
            "saturated_fraction": float((np.abs(U[outside]) > 0.999 * SIM.u_max).mean())}


def main():
    np.seterr(all="ignore")
    t0 = time.time()
    c = EnergyLQRController(PARAMS, CLASSICAL, SIM)
    sacs = {int(p.stem.replace("sac_seed", "")): NumpySACPolicy(p, SIM.u_max, c)
            for p in sorted((RESULTS / "models").glob("sac_seed*.pt"))}
    out, arr = {}, {}

    out["S0_bounds"] = s0_bounds(c)
    print("S1 eigenvalues under mass mismatch")
    out["S1_mismatch"] = s1_mismatch_eigs(c)
    print("   stable for m2 scale in", np.round(out["S1_mismatch"]["stable_range"], 3))

    print("S2 noise prediction")
    out["S2_noise"] = s2_noise_prediction(c)
    print("  ", out["S2_noise"])

    print("S3 gain sweep")
    rows, best = s3_sweep()
    tuned = EnergyLQRController(PARAMS, replace(CLASSICAL, k_e=best["k_e"], k_p=best["k_p"], k_d=best["k_d"],
                                                switch_level=best["switch"]), SIM)
    out["S3_sweep"], out["S3_best"], out["S3_tuned"] = rows, best, scenarios(tuned)
    print("   best:", best)

    print("S4 hand-over statistics")
    out["S4_handover"] = {"classical": s4_handover(c, c, CLASSICAL.switch_level),
                          "tuned": s4_handover(tuned, c, best["switch"]),
                          "sac": {s: s4_handover(p, c, CLASSICAL.switch_level) for s, p in sacs.items()}}

    print("S5 trajectory optimisation + TVLQR reference")
    H, cand = 3.0, []
    for s in range(4):
        rng = np.random.default_rng(s)
        t = np.arange(int(H / SIM.dt)) * SIM.dt
        u0 = rng.uniform(3, 15) * np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t + rng.uniform(0, 2 * np.pi))
        cand.append(ilqr(PARAMS, SIM, H, u0))
        print(f"   start {s}: cost {cand[-1][2]:.3f}, effort {np.sum(cand[-1][1]**2)*SIM.dt:.0f}")
    xs, us, J = min(cand, key=lambda r: r[2])
    ref = TrajOptController(c, PARAMS, SIM, xs, us)
    out["S5_trajopt"] = scenarios(ref, push=False)
    out["S5_trajopt"]["plan"] = {"horizon": H, "cost": float(J), "effort": float(np.sum(us ** 2) * SIM.dt),
                                 "peak_torque": float(np.abs(us).max())}
    arr["trajopt_x"], arr["trajopt_u"] = xs, us
    lqr_only = LQROnlyController(PARAMS, CLASSICAL, SIM)
    out["S5_lqr_only_push"] = {str(p): summarize(run(
        lqr_only, 4, T=EXP.balance_time, around=dyn.UPRIGHT, noise0=EXP.balance_init_noise, push=p,
        push_time=EXP.push_time, push_duration=EXP.push_duration)[0]) for p in EXP.push_torques}

    print("S6 SAC actor without the LQR")
    out["S6_sac_no_lqr"] = {}
    for s, p in sacs.items():
        m, tr = run(NumpySACPolicy(RESULTS / "models" / f"sac_seed{s}.pt", SIM.u_max, None), 1)
        out["S6_sac_no_lqr"][s] = {"success_rate": float(m["success"].mean()), "ever_in_upright_box":
                                   float(in_upright_box(tr["X"], EXP).any(0).mean()), "ever_in_capture_region":
                                   float((c.lqr_cost(tr["X"]) < CLASSICAL.switch_level).any(0).mean())}

    print("S7 convergence maps")
    g = np.linspace(-np.pi, np.pi, 41)
    E1, E2 = np.meshgrid(g, g, indexing="xy")
    x0 = np.zeros((g.size ** 2, 4))
    x0[:, 0], x0[:, 1] = np.pi + E1.ravel(), E2.ravel()

    def cmap(ctrl):
        if hasattr(ctrl, "reset"):
            ctrl.reset()
        X = rollout(ctrl, x0, PARAMS, SIM, SIM.episode_time)["X"]
        return in_upright_box(X[-int(round(1.0 / SIM.dt)):], EXP).all(0).reshape(g.size, g.size)

    maps = {"classical": cmap(c), "tuned": cmap(tuned), "trajopt": cmap(ref)}
    maps.update({f"sac{s}": cmap(p) for s, p in sacs.items()})
    out["S7_converged_fraction"] = {k: float(v.mean()) for k, v in maps.items()}
    arr.update({f"map_{k}": v for k, v in maps.items()}, grid=g)

    print("S8 sampling rate of the energy law")
    out["S8_sampling"] = {}
    for dt in (0.02, 0.01, 0.005, 0.002):
        sim = replace(SIM, dt=dt, substeps=max(1, int(round(dt / 0.005))))   # RK4 step <= 5 ms
        m, tr = run(c, 1, sim=sim)
        r = summarize(m)
        out["S8_sampling"][str(dt)] = {k: r[k] for k in ("success_rate", "t_up_mean", "effort_mean")}

    (RESULTS / "supplementary.json").write_text(json.dumps(out, indent=1))
    np.savez_compressed(RESULTS / "supplementary.npz", **arr)
    print(f"saved results/supplementary.json ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
