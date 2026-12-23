"""Figures of the IEEE report (vector PDF, 7-8 pt text, readable in greyscale).

Reads results/experiments.json, results/trajectories.npz, results/logs and the
output of run_supplementary.py. Writes report/figures/*.pdf (and .png previews).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from acrobot import dynamics as dyn  # noqa: E402
from acrobot.classical import EnergyLQRController  # noqa: E402
from acrobot.config import CLASSICAL, EXP, PARAMS, RESULTS, SIM  # noqa: E402
from acrobot.evaluate import initial_states, rollout  # noqa: E402
from acrobot.trajopt import TrajOptController  # noqa: E402

OUT = ROOT / "report" / "figures"
BLUE, ORANGE, AQUA, INK, MUTED = "#1f6fd0", "#e8601c", "#009e80", "#191919", "#666666"
COL, FULL = 3.45, 7.1
# hue = method family; marker and dash separate the two gain sets of the energy law
STYLE = {"classical": dict(color=BLUE, marker="o", ls="-", label="Energy+LQR"),
         "tuned": dict(color=BLUE, marker="o", ls=(0, (3, 1.5)), mfc="white", label="Energy+LQR (tuned)"),
         "sac": dict(color=ORANGE, marker="s", ls="-", label="SAC+LQR (5 seeds)"),
         "trajopt": dict(color=AQUA, marker="^", ls=(0, (1, 1)), label="TrajOpt+TVLQR")}
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["TeX Gyre Termes", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK, "ytick.labelcolor": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#e4e4e4", "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.3, "lines.markersize": 3.6, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png", dpi=220)
    plt.close(fig)
    print("saved", name)


def schematic():
    fig, ax = plt.subplots(figsize=(COL * 0.62, COL * 0.62))
    q = np.array([2.55, 0.75, 0, 0])
    (ex, ey), (tx, ty) = dyn.tip_position(q, PARAMS)
    ax.plot([-0.55, 0.55], [0, 0], color=INK, lw=2)
    for x in np.linspace(-0.5, 0.5, 8):
        ax.plot([x, x - 0.13], [0, -0.16], color=MUTED, lw=0.6)
    ax.plot([0, ex], [0, ey], color="#4a4a4a", lw=6, solid_capstyle="round")
    ax.plot([ex, tx], [ey, ty], color="#9a9a9a", lw=6, solid_capstyle="round")
    ax.plot(0, 0, "o", color="white", mec=INK, ms=6)
    ax.plot(ex, ey, "o", color=ORANGE, mec=INK, mew=0.6, ms=8)
    ax.plot([0, 0], [-0.2, -1.05], "--", color=MUTED, lw=0.8)
    ax.plot([ex, ex + 0.95 * np.sin(q[0])], [ey, ey - 0.95 * np.cos(q[0])], "--", color=MUTED, lw=0.8)
    a = np.linspace(0, q[0], 60)
    ax.plot(0.62 * np.sin(a), -0.62 * np.cos(a), color=INK, lw=0.8)
    ax.annotate("", (0.62 * np.sin(a[-1]), -0.62 * np.cos(a[-1])), (0.62 * np.sin(a[-4]), -0.62 * np.cos(a[-4])),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
    a = np.linspace(q[0], q[0] + q[1], 30)
    ax.plot(ex + 0.72 * np.sin(a), ey - 0.72 * np.cos(a), color=INK, lw=0.8)
    ax.annotate("", (ex + 0.72 * np.sin(a[-1]), ey - 0.72 * np.cos(a[-1])),
                (ex + 0.72 * np.sin(a[-4]), ey - 0.72 * np.cos(a[-4])),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8, mutation_scale=7))
    ax.text(0.68, -0.3, "$q_1$ (no motor)", fontsize=8)
    ax.text(ex + 0.42, ey + 0.72, "$q_2$", fontsize=8)
    ax.text(ex + 0.2, ey - 0.12, "motor torque $u$", fontsize=8, color=INK)
    ax.text(-0.18, 0.42, "$m_1,\\,l_1$", fontsize=8, ha="right")
    ax.text((ex + tx) / 2 - 0.2, (ey + ty) / 2, "$m_2,\\,l_2$", fontsize=8, ha="right")
    ax.annotate("", (-1.25, 0.15), (-1.25, 1.0), arrowprops=dict(arrowstyle="-|>", color=MUTED, lw=0.8, mutation_scale=8))
    ax.text(-1.2, 0.55, "$g$", fontsize=8)
    ax.set(xlim=(-1.5, 2.2), ylim=(-1.15, 2.95), aspect="equal")
    ax.axis("off")
    save(fig, "schematic")


def time_response(tr, sup):
    lqr = EnergyLQRController(PARAMS, CLASSICAL, SIM)
    ref = TrajOptController(lqr, PARAMS, SIM, sup["trajopt_x"], sup["trajopt_u"])
    r = rollout(ref, initial_states(1, EXP, seed=7), PARAMS, SIM, SIM.episode_time)
    data = [("classical", tr["X_classical"], tr["U_classical"]), ("sac", tr["X_sac"], tr["U_sac"]),
            ("trajopt", r["X"][:, 0], r["U"][:, 0])]
    t, n = tr["t"], 251
    fig, axs = plt.subplots(4, 1, figsize=(COL, 3.75), sharex=True, gridspec_kw=dict(hspace=0.16))
    for key, X, U in data:
        st = {k: v for k, v in STYLE[key].items() if k in ("color", "ls")}
        lab = STYLE[key]["label"].replace(" (5 seeds)", " (seed 4)")
        unwrap = np.unwrap(X[:n, 1])
        # height of the tip relative to the shoulder: no wrap-around jumps
        tip = dyn.tip_position(X[:n], PARAMS)[1][:, 1]
        axs[0].plot(t[:n], tip, lw=1.2, label=lab, **st)
        axs[1].plot(t[:n], unwrap, lw=1.2, **st)
        axs[2].plot(t[:n], U[:n], lw=0.8, color=st["color"], ls="-")
        axs[3].plot(t[:n], dyn.energy(X[:n], PARAMS) - dyn.upright_energy(PARAMS), lw=1.2, **st)
    axs[0].axhline(3, color=MUTED, lw=0.6, ls=":")
    for ax, l in zip(axs, ("tip height [m]", "$q_2$ [rad]", "$u$ [N m]", "$E-E_d$ [J]")):
        ax.set_ylabel(l)
    fig.align_ylabels(axs)
    axs[3].set_xlabel("time [s]")
    axs[3].set_xlim(0, 5)
    axs[0].legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=3, columnspacing=1.0, handlelength=1.8)
    save(fig, "time_response")


def training():
    c = [json.loads(p.read_text()) for p in sorted((RESULTS / "logs").glob("train_seed*.json"))]
    x = np.array(c[0]["steps"]) / 1e3
    R, S = np.array([k["eval_return"] for k in c]), 100 * np.array([k["eval_success"] for k in c])
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.45), gridspec_kw=dict(wspace=0.42))
    for ax, Y, l in ((axs[0], R, "evaluation return"), (axs[1], S, "evaluation success [%]")):
        ax.fill_between(x, Y.min(0), Y.max(0), color=ORANGE, alpha=0.2, lw=0, label="min to max")
        ax.plot(x, Y.mean(0), color=ORANGE, label="mean of 5 seeds")
        ax.set(xlabel="agent steps [$10^3$]", ylabel=l, xlim=(0, 150), xticks=(0, 50, 100, 150))
    axs[1].set_ylim(-3, 103)
    h, lab = axs[0].get_legend_handles_labels()
    axs[1].legend(h[::-1], lab[::-1], loc="lower right")
    save(fig, "training")


def robustness(res, sup):
    panels = [("E2_mismatch", "E2", "(a) mass ratio $m_2^{\\rm plant}/m_2^{\\rm model}$"),
              ("E3_noise", "E3", "(b) sensor noise $\\sigma$ [$10^{-3}$ rad, rad/s]"),
              ("E4_push", "E4", "(c) shoulder push [N m]")]
    fig, axs = plt.subplots(1, 3, figsize=(FULL, 1.95), sharey=True, gridspec_kw=dict(wspace=0.08))
    for ax, (k1, k2, xl) in zip(axs, panels):
        lv = np.array([float(k) for k in res[k1]]) * (1e3 if k2 == "E3" else 1)
        per = np.array([[s["success_rate"] for s in v["sac_per_seed"].values()] for v in res[k1].values()]) * 100
        ax.fill_between(lv, per.min(1), per.max(1), color=ORANGE, alpha=0.2, lw=0)
        ax.plot(lv, [100 * v["classical"]["success_rate"] for v in res[k1].values()], **STYLE["classical"], zorder=3)
        ax.plot(lv, [100 * v["success_rate"] for v in sup["S3_tuned"][k2].values()], **STYLE["tuned"], zorder=4)
        ax.plot(lv, per.mean(1), **STYLE["sac"], zorder=5)
        if k2 in sup["S5_trajopt"]:
            y = [100 * v["success_rate"] for v in sup["S5_trajopt"][k2].values()]
        else:       # a time-indexed plan cannot restart: only its final LQR is left
            y = [100 * v["success_rate"] for v in sup["S5_lqr_only_push"].values()]
        ax.plot(lv, y, **STYLE["trajopt"], zorder=2)
        ax.set_xlabel(xl)
        ax.set_ylim(-4, 104)
    lo = sup["S1_mismatch"]["stable_range"][0]
    axs[0].axvspan(0.56, lo, color="#dddddd", lw=0, zorder=0)
    axs[0].text(0.93, 4, "grey: LQR loop unstable\n(ratio below 0.65)", fontsize=7, color=INK, va="bottom")
    axs[0].set(xlim=(0.56, 1.44), xticks=(0.6, 0.8, 1.0, 1.2, 1.4))
    pred = sup["S2_noise"]["predicted_success"]
    axs[1].plot([1e3 * float(k) for k in pred], [100 * v for v in pred.values()], color=INK, lw=0.9, ls="-.",
                zorder=6, label="linear prediction")
    axs[0].set_ylabel("success rate [%]")
    h = [Line2D([], [], **{k: v for k, v in STYLE[s].items()}) for s in ("classical", "tuned", "sac", "trajopt")]
    h.append(Line2D([], [], color=INK, lw=0.9, ls="-.", label="linear prediction"))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.9), ncol=5, columnspacing=1.6, handlelength=2.4)
    save(fig, "robustness")


def maps(tr, res, sup, supz):
    cm = ListedColormap(["#f1f1f1", "#3a3a3a"])
    S, rho, sw = tr["S"], float(tr["rho"]), float(tr["switch_level"])
    g, gg = tr["grid"], tr["grid_global"]
    fr = sup["S7_converged_fraction"]
    P = [(g, tr["ok_lqr"], "(a) LQR alone, zoom", res["analysis"]["grid_converged_fraction"]["lqr_only_local"]),
         (gg, tr["ok_hybrid"], "(b) Energy+LQR", res["analysis"]["grid_converged_fraction"]["energy_lqr_global"]),
         (gg, supz["map_tuned"], "(c) Energy+LQR, tuned", fr["tuned"]),
         (gg, supz["map_sac2"], "(d) SAC+LQR, worst", fr["sac2"]),
         (gg, supz["map_trajopt"], "(e) TrajOpt+TVLQR", fr["trajopt"])]
    fig, axs = plt.subplots(1, 5, figsize=(FULL, 1.6), gridspec_kw=dict(wspace=0.32))
    for i, (ax, (gr, ok, ttl, f)) in enumerate(zip(axs, P)):
        d = (gr[1] - gr[0]) / 2
        ax.imshow(ok.astype(float), origin="lower", extent=[gr[0] - d, gr[-1] + d] * 2, aspect="auto", cmap=cm,
                  vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(f"{ttl}\n{100 * f:.0f}% converge", fontsize=7)
        ax.set_xlabel("$q_1-\\pi$ [rad]", labelpad=1)
        ax.set(xlim=(gr[0], gr[-1]), ylim=(gr[0], gr[-1]))
        ax.grid(False)
        if i:
            ax.set_xticks((-3, 0, 3))
            ax.set_yticks((-3, 0, 3))
    th = np.linspace(0, 2 * np.pi, 400)
    w, V = np.linalg.eigh(S[:2, :2])
    for lev, c, ls, lab in ((rho, ORANGE, "-", "$V=68$"), (sw, BLUE, "-", "$V=1000$")):
        e = V @ np.vstack([np.cos(th) * np.sqrt(lev / w[0]), np.sin(th) * np.sqrt(lev / w[1])])
        axs[0].plot(e[0], e[1], ls=ls, color=c, lw=1, label=lab)
    axs[0].legend(loc="lower left", fontsize=6.5, handlelength=1, borderpad=0.1, labelspacing=0.2,
                  frameon=True, facecolor="white", edgecolor="none", framealpha=0.9)
    axs[0].set_ylabel("$q_2$ [rad]", labelpad=1)
    axs[0].set(xticks=(-1, 0, 1), yticks=(-1, 0, 1))
    save(fig, "maps")


def eigen_sampling(sup):
    s1, s8 = sup["S1_mismatch"], sup["S8_sampling"]
    fig, axs = plt.subplots(1, 2, figsize=(COL, 1.5), gridspec_kw=dict(wspace=0.5))
    ax = axs[0]
    ax.axhspan(1, 1.12, color="#dddddd", lw=0)
    ax.plot(s1["scale"], s1["spectral_radius"], color=INK)
    t = s1["at_tested"]
    ax.plot([float(k) for k in t], [v[1] for v in t.values()], "o", color=INK, mfc="white", ms=4)
    ax.text(1.0, 1.045, "unstable", fontsize=7, color=INK)
    ax.set(xlabel="mass ratio", ylabel="spectral radius", ylim=(0.94, 1.1), xlim=(0.5, 2.0),
           xticks=(0.5, 1.0, 1.5, 2.0))
    ax.set_title("(a) LQR loop, wrong mass", fontsize=7.5)
    ax = axs[1]
    dt = np.array([float(k) for k in s8]) * 1e3
    ax.plot(dt, [v["effort_mean"] for v in s8.values()], **STYLE["classical"])
    ax.set(xlabel="control period [ms]", ylabel="effort [N$^2$m$^2$s]", ylim=(0, 3300), xlim=(0, 21), xticks=(2, 5, 10, 20))
    ax.set_title("(b) Energy+LQR, faster loop", fontsize=7.5)
    save(fig, "eigen_sampling")


def main():
    res = json.loads((RESULTS / "experiments.json").read_text())
    sup = json.loads((RESULTS / "supplementary.json").read_text())
    tr, supz = dict(np.load(RESULTS / "trajectories.npz")), dict(np.load(RESULTS / "supplementary.npz"))
    schematic()
    time_response(tr, supz)
    training()
    robustness(res, sup)
    maps(tr, res, sup, supz)
    eigen_sampling(sup)


if __name__ == "__main__":
    main()
