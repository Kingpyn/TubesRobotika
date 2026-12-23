"""Run every evaluation experiment for both controllers under identical scenarios.

Experiments
    E1 nominal swing-up            (n_trials random initial states near the bottom)
    E2 model mismatch              (plant m2 scaled, controllers keep nominal model)
    E3 sensor noise                (Gaussian noise on measured angles and velocities)
    E4 push recovery               (impulse torque on the passive shoulder while balancing)
    E5 computation time            (one controller call on one state)
    A  analysis                    (LQR eigenvalues/ROA, energy rate, energy pumping, maps)
Outputs
    results/experiments.json, results/tables/*.csv, results/tables/*.tex,
    results/trajectories.npz
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import warnings

import numpy as np
import torch

torch.set_num_threads(1)
warnings.filterwarnings("ignore", category=RuntimeWarning)
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acrobot import analysis as an  # noqa: E402
from acrobot import dynamics as dyn  # noqa: E402
from acrobot.classical import EnergyLQRController, LQROnlyController  # noqa: E402
from acrobot.config import CLASSICAL, EXP, FAST, PARAMS, RESULTS, SIM  # noqa: E402
from acrobot.evaluate import initial_states, metrics, rollout, summarize  # noqa: E402
from acrobot.sac import SACPolicy  # noqa: E402


def load_sac(classical):
    paths = sorted((RESULTS / "models").glob("sac_seed*.pt"))
    if not paths:
        raise SystemExit("No SAC models in results/models. Run scripts/train_sac.py first.")
    return {int(p.stem.replace("sac_seed", "")): SACPolicy(p, SIM.u_max, balance=classical) for p in paths}


def run_scenario(ctrl, n, seed, T, p_plant=PARAMS, around=None, init_noise=None, **kw):
    x0 = initial_states(n, EXP, seed, around=around, noise=init_noise)
    tr = rollout(ctrl, x0, p_plant, SIM, T, seed=seed, vel_noise_ratio=EXP.vel_noise_ratio, exp=EXP, **kw)
    return metrics(tr, SIM, EXP), tr


def eval_both(classical, sacs, n, seed, T, **kw):
    """Returns {'classical': summary, 'sac': {'per_seed': [...], 'mean': .., 'std': ..}}."""
    mc, _ = run_scenario(classical, n, seed, T, **kw)
    res = {"classical": summarize(mc), "sac_per_seed": {}}
    for s, pol in sacs.items():
        ms, _ = run_scenario(pol, n, seed, T, **kw)
        res["sac_per_seed"][s] = summarize(ms)
    keys = res["classical"].keys()
    per = list(res["sac_per_seed"].values())
    res["sac_mean"] = {k: float(np.nanmean([d[k] for d in per])) for k in keys}
    res["sac_std"] = {k: float(np.nanstd([d[k] for d in per])) for k in keys}
    return res


def fmt(m, s=None, d=2):
    if not np.isfinite(m):
        return "--"
    return f"{m:.{d}f}" if s is None else f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    a = ap.parse_args(argv)
    n = FAST.n_trials if a.fast else EXP.n_trials
    T = SIM.episode_time
    np.seterr(all="ignore")
    (RESULTS / "tables").mkdir(parents=True, exist_ok=True)

    classical = EnergyLQRController(PARAMS, CLASSICAL, SIM)
    lqr_only = LQROnlyController(PARAMS, CLASSICAL, SIM)
    sacs = load_sac(classical)
    print(f"Loaded SAC seeds: {list(sacs)} | trials per scenario: {n}")
    out = {"n_trials": n, "sac_seeds": list(sacs)}

    # ---------- E1 nominal ----------
    print("E1 nominal swing-up ...")
    out["E1_nominal"] = eval_both(classical, sacs, n, 1, T)

    # ---------- E2 model mismatch ----------
    print("E2 model mismatch ...")
    out["E2_mismatch"] = {}
    for s in EXP.m2_scales:
        out["E2_mismatch"][str(s)] = eval_both(classical, sacs, n, 2, T, p_plant=PARAMS.scaled(m2_scale=s))

    # ---------- E3 sensor noise ----------
    print("E3 sensor noise ...")
    out["E3_noise"] = {}
    for sd in EXP.noise_levels:
        out["E3_noise"][str(sd)] = eval_both(classical, sacs, n, 3, T, noise_std=sd)

    # ---------- E4 push recovery (start balanced) ----------
    print("E4 push recovery ...")
    out["E4_push"] = {}
    for tau in EXP.push_torques:
        out["E4_push"][str(tau)] = eval_both(
            classical, sacs, n, 4, EXP.balance_time, around=dyn.UPRIGHT, init_noise=EXP.balance_init_noise,
            push=tau, push_time=EXP.push_time, push_duration=EXP.push_duration)

    # ---------- E5 computation time ----------
    print("E5 computation time ...")
    out["E5_time_us"] = {"classical": an.policy_eval_time(classical),
                         "sac": float(np.mean([an.policy_eval_time(p) for p in sacs.values()]))}

    # ---------- Analysis ----------
    print("Analysis (eigenvalues, ROA, energy rate, energy pumping) ...")
    eig = an.closed_loop_eigs(classical.A, classical.B, classical.K)
    rho, _ = an.lyapunov_roa(lqr_only, PARAMS, classical.S, SIM.u_max)
    ana = {"A": classical.A.tolist(), "B": classical.B.ravel().tolist(),
           "K_lqr": classical.K.ravel().tolist(),
           "eig_lqr_real": eig.real.tolist(), "eig_lqr_imag": eig.imag.tolist(),
           "roa_rho": rho, "switch_level": CLASSICAL.switch_level,
           "open_loop_eig": np.linalg.eigvals(classical.A).real.tolist()}
    # does the learned swing-up pump energy like the classical law? (E1 states)
    x0e = initial_states(n, EXP, 1)
    ana["energy_pumping_agreement"] = {}
    for s, pol in sacs.items():
        tr = rollout(pol, x0e, PARAMS, SIM, T)
        ana["energy_pumping_agreement"][s] = an.energy_pumping_agreement(tr, PARAMS, classical)
    tr = rollout(classical, x0e, PARAMS, SIM, T)
    ana["energy_pumping_agreement_classical"] = an.energy_pumping_agreement(tr, PARAMS, classical)
    out["analysis"] = ana
    out["training"] = an.training_summary(RESULTS / "logs")

    # representative trajectories + energy-rate check + convergence grids
    x0 = initial_states(1, EXP, seed=7)
    best_seed = max(sacs, key=lambda s: (out["E1_nominal"]["sac_per_seed"][s]["success_rate"],
                                         out["E1_nominal"]["sac_per_seed"][s]["return_mean"]))
    out["best_sac_seed"] = best_seed
    tr_c = rollout(classical, x0, PARAMS, SIM, T, exp=EXP)
    tr_s = rollout(sacs[best_seed], x0, PARAMS, SIM, T, exp=EXP)
    dE_num, dE_mod = an.energy_rate_check(tr_c, PARAMS)
    out["analysis"]["energy_rate_max_abs_error"] = float(np.max(np.abs(dE_num - dE_mod)))
    out["analysis"]["energy_rate_scale"] = float(np.max(np.abs(dE_num)))
    print("Convergence maps (this takes a few minutes) ...")
    gsz = 21 if a.fast else 41
    g, ok_lqr = an.convergence_grid(lqr_only, PARAMS, SIM, span=1.0, n=gsz, T=4.0, exp=EXP)
    gg, ok_hyb = an.convergence_grid(classical, PARAMS, SIM, span=np.pi, n=gsz, T=T, exp=EXP)
    _, ok_sac = an.convergence_grid(sacs[best_seed], PARAMS, SIM, span=np.pi, n=gsz, T=T, exp=EXP)
    np.savez_compressed(RESULTS / "trajectories.npz",
                        t=tr_c["t"], X_classical=tr_c["X"][:, 0], U_classical=tr_c["U"][:, 0],
                        X_sac=tr_s["X"][:, 0], U_sac=tr_s["U"][:, 0],
                        E_classical=dyn.energy(tr_c["X"][:, 0], PARAMS),
                        E_sac=dyn.energy(tr_s["X"][:, 0], PARAMS), E_d=dyn.upright_energy(PARAMS),
                        grid=g, ok_lqr=ok_lqr, grid_global=gg, ok_sac=ok_sac, ok_hybrid=ok_hyb,
                        S=classical.S, rho=rho, switch_level=CLASSICAL.switch_level)
    out["analysis"]["grid_converged_fraction"] = {
        "lqr_only_local": float(ok_lqr.mean()), "sac_lqr_global": float(ok_sac.mean()),
        "energy_lqr_global": float(ok_hyb.mean())}

    with open(RESULTS / "experiments.json", "w") as f:
        json.dump(out, f, indent=1)
    write_tables(out)
    print_summary(out)


def write_tables(out):
    tdir = RESULTS / "tables"
    e1 = out["E1_nominal"]
    rows = [("Success rate [%]", "success_rate", 100, 1), ("Time to upright [s]", "t_up_mean", 1, 2),
            ("Control effort $\\int u^2 dt$ [N$^2$m$^2$s]", "effort_mean", 1, 0),
            ("Final RMS error [rad]", "rms_final_mean", 1, 3), ("Peak torque [N m]", "max_u_mean", 1, 1)]
    with open(tdir / "nominal.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "classical", "sac_mean", "sac_std"])
        for name, k, sc, _ in rows:
            w.writerow([name, e1["classical"][k] * sc, e1["sac_mean"][k] * sc, e1["sac_std"][k] * sc])
        w.writerow(["compute time per call [us]", out["E5_time_us"]["classical"], out["E5_time_us"]["sac"], ""])
    tex = ["\\begin{tabular}{lcc}", "\\hline", "Metric & Energy+LQR & SAC+LQR (mean $\\pm$ std over seeds) \\\\", "\\hline"]
    for name, k, sc, d in rows:
        tex.append(f"{name} & {fmt(e1['classical'][k]*sc, d=d)} & {fmt(e1['sac_mean'][k]*sc, e1['sac_std'][k]*sc, d)} \\\\")
    tex.append(f"Compute time per step [$\\mu$s] & {out['E5_time_us']['classical']:.0f} & {out['E5_time_us']['sac']:.0f} \\\\")
    tex += ["\\hline", "\\end{tabular}"]
    (tdir / "nominal.tex").write_text("\n".join(tex))

    for key, label, fname in [("E2_mismatch", "$m_2$ scale", "mismatch"),
                              ("E3_noise", "$\\sigma$ [rad, rad/s]", "noise"),
                              ("E4_push", "push [N m]", "push")]:
        with open(tdir / f"{fname}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([fname, "classical_success", "sac_success_mean", "sac_success_std",
                        "classical_t_up", "sac_t_up_mean", "sac_t_up_std"])
            for lvl, r in out[key].items():
                w.writerow([lvl, r["classical"]["success_rate"], r["sac_mean"]["success_rate"],
                            r["sac_std"]["success_rate"], r["classical"]["t_up_mean"],
                            r["sac_mean"]["t_up_mean"], r["sac_std"]["t_up_mean"]])
        tex = ["\\begin{tabular}{lcccc}", "\\hline",
               f"& \\multicolumn{{2}}{{c}}{{Success [\\%]}} & \\multicolumn{{2}}{{c}}{{Time to upright [s]}} \\\\",
               f"{label} & Energy+LQR & SAC+LQR & Energy+LQR & SAC+LQR \\\\", "\\hline"]
        for lvl, r in out[key].items():
            c, m, sd = r["classical"], r["sac_mean"], r["sac_std"]
            tex.append(f"{lvl} & {100*c['success_rate']:.0f} & {100*m['success_rate']:.0f} $\\pm$ {100*sd['success_rate']:.0f} "
                       f"& {fmt(c['t_up_mean'])} & {fmt(m['t_up_mean'], sd['t_up_mean'])} \\\\")
        tex += ["\\hline", "\\end{tabular}"]
        (tdir / f"{fname}.tex").write_text("\n".join(tex))


def print_summary(out):
    e1 = out["E1_nominal"]
    lines = ["", "==== SUMMARY ====",
             f"Nominal success: Energy+LQR {100*e1['classical']['success_rate']:.0f}% | "
             f"SAC+LQR {100*e1['sac_mean']['success_rate']:.0f} +/- {100*e1['sac_std']['success_rate']:.0f}%",
             f"Time to upright: Energy+LQR {e1['classical']['t_up_mean']:.2f} s | SAC+LQR {e1['sac_mean']['t_up_mean']:.2f} s",
             f"Effort: Energy+LQR {e1['classical']['effort_mean']:.0f} | SAC+LQR {e1['sac_mean']['effort_mean']:.0f}",
             f"Compute time/call: Energy+LQR {out['E5_time_us']['classical']:.0f} us | SAC+LQR {out['E5_time_us']['sac']:.0f} us",
             f"LQR ROA estimate rho = {out['analysis']['roa_rho']:.1f} (switch level {out['analysis']['switch_level']})",
             "Global convergence map (any q1,q2, zero velocity): Energy+LQR "
             f"{100*out['analysis']['grid_converged_fraction']['energy_lqr_global']:.0f}% | SAC+LQR "
             f"{100*out['analysis']['grid_converged_fraction']['sac_lqr_global']:.0f}%",
             f"SAC training time per seed: {out['training'].get('train_time_min_mean', float('nan')):.1f} min"]
    txt = "\n".join(lines)
    print(txt)
    (RESULTS / "summary.txt").write_text(txt)


if __name__ == "__main__":
    main()
