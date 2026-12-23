"""Create every figure of the report from results/experiments.json,
results/trajectories.npz and results/logs/train_seed*.json.

Figures are saved as PDF (for LaTeX) and PNG (for slides) in results/figures/.
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acrobot import dynamics as dyn  # noqa: E402
from acrobot.config import EXP, PARAMS, RESULTS, SIM  # noqa: E402

C_CL = "#1f5fa8"   # classical: blue
C_RL = "#d1495b"   # SAC: red
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "figure.dpi": 150, "savefig.bbox": "tight", "axes.grid": True,
                     "grid.alpha": 0.3, "font.family": "serif"})
COL_W = 3.45   # IEEE single-column width [in]


def save(fig, name):
    out = RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png", dpi=200)
    plt.close(fig)
    print("saved", out / f"{name}.pdf")


def fig_schematic():
    fig, ax = plt.subplots(figsize=(COL_W * 0.6, COL_W * 0.75))
    q = np.array([2.5, 0.9, 0, 0])
    (ex, ey), (tx, ty) = dyn.tip_position(q, PARAMS)
    ax.plot([-0.5, 0.5], [0, 0], "k", lw=2)
    ax.plot([0, ex], [0, ey], color="#444", lw=5, solid_capstyle="round")
    ax.plot([ex, tx], [ey, ty], color="#888", lw=5, solid_capstyle="round")
    ax.plot(0, 0, "ko", ms=6)
    ax.plot(ex, ey, "o", color=C_RL, ms=7)
    ax.plot([0, 0], [0, -1.0], "k--", lw=0.8)
    ax.plot([ex, ex + 0.9 * np.sin(q[0])], [ey, ey - 0.9 * np.cos(q[0])], "k--", lw=0.8)
    ax.annotate("$q_1$ (passive joint)", (0.1, -0.75), fontsize=7)
    ax.annotate("$q_2$, torque $u$\n(actuated joint)", (ex + 0.15, ey - 0.45), fontsize=7, color=C_RL)
    ax.annotate("link 1: $m_1, l_1$", (0.5, 0.05), fontsize=7)
    ax.annotate("link 2: $m_2, l_2$", ((ex + tx) / 2 - 1.6, (ey + ty) / 2 + 0.3), fontsize=7)
    ax.annotate("upright goal\n$x^*=[\\pi,0,0,0]$", (-1.4, 2.6), fontsize=7)
    ax.plot([0, 0], [0, 3], ":", color="green", lw=1)
    ax.set_xlim(-1.6, 2.6)
    ax.set_ylim(-1.3, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig1_schematic")


def fig_time_response(tr):
    t = tr["t"]
    fig, axs = plt.subplots(4, 1, figsize=(COL_W, 4.2), sharex=True)
    for name, c, X, U, E in [("Energy+LQR", C_CL, tr["X_classical"], tr["U_classical"], tr["E_classical"]),
                             ("SAC+LQR", C_RL, tr["X_sac"], tr["U_sac"], tr["E_sac"])]:
        e = dyn.error_state(X)
        axs[0].plot(t, e[:, 0], c, lw=1, label=name)
        axs[1].plot(t, e[:, 1], c, lw=1)
        axs[2].plot(t[:-1], U, c, lw=0.8)
        axs[3].plot(t, E - tr["E_d"], c, lw=1)
    axs[0].set_ylabel("$q_1-\\pi$ [rad]")
    axs[1].set_ylabel("$q_2$ [rad]")
    axs[2].set_ylabel("$u$ [N m]")
    axs[3].set_ylabel("$E-E_d$ [J]")
    axs[3].set_xlabel("time [s]")
    axs[0].legend(loc="upper right", ncol=2)
    save(fig, "fig2_time_response")


def fig_training():
    logs = sorted((RESULTS / "logs").glob("train_seed*.json"))
    if not logs:
        return
    curves = [json.loads(p.read_text()) for p in logs]
    L = min(len(c["steps"]) for c in curves)
    steps = np.array(curves[0]["steps"][:L]) / 1e3
    R = np.array([c["eval_return"][:L] for c in curves])
    S = np.array([c["eval_success"][:L] for c in curves]) * 100
    fig, axs = plt.subplots(1, 2, figsize=(COL_W * 2, 1.9))
    for ax, Y, lab in [(axs[0], R, "evaluation return"), (axs[1], S, "evaluation success [%]")]:
        for y in Y:
            ax.plot(steps, y, color=C_RL, lw=0.5, alpha=0.35)
        m, s = Y.mean(0), Y.std(0)
        ax.plot(steps, m, color=C_RL, lw=1.5, label=f"mean of {len(Y)} seeds")
        ax.fill_between(steps, m - s, m + s, color=C_RL, alpha=0.2, label="$\\pm$1 std")
        ax.set_xlabel("environment steps [$\\times 10^3$]")
        ax.set_ylabel(lab)
    axs[0].legend(loc="lower right")
    save(fig, "fig3_training_curves")


def fig_robustness(res):
    fig, axs = plt.subplots(1, 3, figsize=(COL_W * 2, 1.9))
    for ax, key, xl in [(axs[0], "E2_mismatch", "plant $m_2$ / nominal $m_2$"),
                        (axs[1], "E3_noise", "noise std $\\sigma$ [rad, rad/s]"),
                        (axs[2], "E4_push", "push torque on shoulder [N m]")]:
        lv = np.array([float(k) for k in res[key]])
        c = np.array([v["classical"]["success_rate"] for v in res[key].values()]) * 100
        m = np.array([v["sac_mean"]["success_rate"] for v in res[key].values()]) * 100
        s = np.array([v["sac_std"]["success_rate"] for v in res[key].values()]) * 100
        ax.plot(lv, c, "o-", color=C_CL, ms=3, lw=1.2, label="Energy+LQR")
        ax.plot(lv, m, "s-", color=C_RL, ms=3, lw=1.2, label="SAC+LQR (mean)")
        ax.fill_between(lv, np.clip(m - s, 0, 100), np.clip(m + s, 0, 100), color=C_RL, alpha=0.2)
        ax.set_xlabel(xl)
        ax.set_ylim(-5, 105)
    axs[0].set_ylabel("success rate [%]")
    axs[0].legend(loc="lower left")
    save(fig, "fig4_robustness")


def fig_roa(tr):
    """(a) LQR-only convergence near the top with the Lyapunov ROA estimate,
    (b)-(c) global convergence maps of both swing-up controllers."""
    from matplotlib.colors import ListedColormap
    cmap = ListedColormap(["#eeeeee", "#2e8b57"])
    S, rho = tr["S"], float(tr["rho"])
    fig, axs = plt.subplots(1, 3, figsize=(COL_W * 2, 2.2))
    panels = [(axs[0], tr["grid"], tr["ok_lqr"], "(a) LQR only, near upright"),
              (axs[1], tr["grid_global"], tr["ok_hybrid"], "(b) Energy+LQR, global"),
              (axs[2], tr["grid_global"], tr["ok_sac"], "(c) SAC+LQR, global")]
    for ax, g, ok, title in panels:
        ax.imshow(ok.astype(float), origin="lower", extent=[g[0], g[-1], g[0], g[-1]], aspect="auto",
                  cmap=cmap, vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{title}: {100*ok.mean():.0f}%")
        ax.set_xlabel("$q_1-\\pi$ [rad]")
        ax.set_xlim(g[0], g[-1])
        ax.set_ylim(g[0], g[-1])
        ax.grid(False)
    # Lyapunov ROA estimate (slice with zero velocities) on panel (a)
    th = np.linspace(0, 2 * np.pi, 200)
    w, V = np.linalg.eigh(S[:2, :2])
    ell = V @ np.vstack([np.cos(th) * np.sqrt(rho / w[0]), np.sin(th) * np.sqrt(rho / w[1])])
    axs[0].plot(ell[0], ell[1], "k--", lw=0.8, label="$V(x)=\\rho$")
    sw = float(tr["switch_level"]) if "switch_level" in tr else None
    if sw:
        ell2 = V @ np.vstack([np.cos(th) * np.sqrt(sw / w[0]), np.sin(th) * np.sqrt(sw / w[1])])
        axs[0].plot(ell2[0], ell2[1], ":", color=C_RL, lw=1, label="switch $V=1000$")
    axs[0].legend(loc="lower left", fontsize=6)
    axs[0].set_ylabel("$q_2$ [rad]   ($\\dot q_1=\\dot q_2=0$)")
    save(fig, "fig5_region_of_attraction")


def fig_nominal_bars(res):
    e1 = res["E1_nominal"]
    keys = [("success_rate", "success [%]", 100), ("t_up_mean", "time to upright [s]", 1),
            ("effort_mean", "effort $\\int u^2dt$", 1), ("rms_final_mean", "final RMS err. [rad]", 1)]
    fig, axs = plt.subplots(1, 4, figsize=(COL_W * 2, 1.7))
    for ax, (k, lab, sc) in zip(axs, keys):
        kstd = k.replace("_mean", "_std") if k.endswith("_mean") else k
        cl, cl_s = e1["classical"][k] * sc, (e1["classical"].get(kstd, 0) * sc if kstd != k else 0)
        rl, rl_s = e1["sac_mean"][k] * sc, e1["sac_std"][k] * sc
        ax.bar([0, 1], [cl, rl], yerr=[cl_s, rl_s], color=[C_CL, C_RL], capsize=3, width=0.6)
        ax.set_xticks([0, 1], ["Energy\n+LQR", "SAC\n+LQR"])
        ax.set_title(lab)
    save(fig, "fig6_nominal_metrics")


def main():
    res = json.loads((RESULTS / "experiments.json").read_text())
    tr = dict(np.load(RESULTS / "trajectories.npz"))
    fig_schematic()
    fig_time_response(tr)
    fig_training()
    fig_robustness(res)
    fig_roa(tr)
    fig_nominal_bars(res)


if __name__ == "__main__":
    main()
