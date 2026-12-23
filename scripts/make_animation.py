"""Side-by-side animation of both controllers (for the YouTube video).

Output: results/videos/acrobot_comparison.mp4  (GIF if ffmpeg is unavailable)
        results/videos/push_recovery.mp4       (balance + push disturbance)
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import animation  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acrobot import dynamics as dyn  # noqa: E402
from acrobot.classical import EnergyLQRController  # noqa: E402
from acrobot.config import CLASSICAL, EXP, PARAMS, RESULTS, SIM  # noqa: E402
from acrobot.evaluate import initial_states, rollout  # noqa: E402
from acrobot.sac import SACPolicy  # noqa: E402

FPS = 25


def writer():
    try:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        return animation.FFMpegWriter(fps=FPS, bitrate=2400), ".mp4"
    except Exception:  # pragma: no cover
        return animation.PillowWriter(fps=FPS), ".gif"


def animate(trajs, titles, colors, fname, suptitle, push_info=None):
    t = trajs[0]["t"]
    stride = max(1, int(round(1.0 / (FPS * SIM.dt))))
    frames = range(0, len(t), stride)
    L = PARAMS.l1 + PARAMS.l2
    fig, axs = plt.subplots(1, len(trajs), figsize=(4.2 * len(trajs), 4.6))
    axs = np.atleast_1d(axs)
    arts = []
    for ax, title, c in zip(axs, titles, colors):
        ax.set_xlim(-L - 0.3, L + 0.3)
        ax.set_ylim(-L - 0.3, L + 0.3)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(title, fontsize=13, color=c, fontweight="bold")
        ax.plot([0, 0], [0, L], ":", color="green", lw=1)
        l1, = ax.plot([], [], "-", color="#333", lw=6, solid_capstyle="round")
        l2, = ax.plot([], [], "-", color=c, lw=6, solid_capstyle="round")
        trail, = ax.plot([], [], "-", color=c, lw=0.8, alpha=0.4)
        ax.plot(0, 0, "ko", ms=7)
        txt = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=10, family="monospace")
        arts.append((l1, l2, trail, txt))
    fig.suptitle(suptitle, fontsize=12)
    tips = [dyn.tip_position(tr["X"][:, 0], PARAMS) for tr in trajs]

    def update(k):
        out = []
        for (l1, l2, trail, txt), tr, (el, tp) in zip(arts, trajs, tips):
            l1.set_data([0, el[k, 0]], [0, el[k, 1]])
            l2.set_data([el[k, 0], tp[k, 0]], [el[k, 1], tp[k, 1]])
            k0 = max(0, k - 75)
            trail.set_data(tp[k0:k + 1, 0], tp[k0:k + 1, 1])
            u = tr["U"][min(k, len(tr["U"]) - 1), 0]
            s = f"t = {t[k]:5.2f} s\nu = {u:6.1f} N m"
            if push_info and push_info[0] <= t[k] < push_info[0] + 0.6:
                s += "\nPUSH!"
            txt.set_text(s)
            out += [l1, l2, trail, txt]
        return out

    ani = animation.FuncAnimation(fig, update, frames=frames, blit=True)
    w, ext = writer()
    out = RESULTS / "videos" / (fname + ext)
    out.parent.mkdir(parents=True, exist_ok=True)
    ani.save(out, writer=w)
    plt.close(fig)
    print("saved", out)


def main():
    classical = EnergyLQRController(PARAMS, CLASSICAL, SIM)
    res = json.loads((RESULTS / "experiments.json").read_text())
    best = res["best_sac_seed"]
    sac = SACPolicy(RESULTS / "models" / f"sac_seed{best}.pt", SIM.u_max, balance=classical)
    x0 = initial_states(1, EXP, seed=7)
    trs = [rollout(c, x0, PARAMS, SIM, SIM.episode_time) for c in (classical, sac)]
    animate(trs, ["Energy-based + LQR", f"SAC + LQR (seed {best})"], ["#1f5fa8", "#d1495b"],
            "acrobot_comparison", "Acrobot swing-up: classical vs deep RL")
    x0b = initial_states(1, EXP, seed=8, around=dyn.UPRIGHT, noise=EXP.balance_init_noise)
    push = 6.0
    trs = [rollout(c, x0b, PARAMS, SIM, EXP.balance_time, push=push, push_time=EXP.push_time,
                   push_duration=EXP.push_duration) for c in (classical, sac)]
    animate(trs, ["Energy-based + LQR", f"SAC + LQR (seed {best})"], ["#1f5fa8", "#d1495b"],
            "push_recovery", f"Push recovery: {push:.0f} N m impulse on the passive shoulder",
            push_info=(EXP.push_time,))


if __name__ == "__main__":
    main()
