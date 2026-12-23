"""Build the project video (1080p, 30 fps, captions burnt in, no audio).

    python video/make_video.py              # full render -> video/acrobot_video.mp4
    python video/make_video.py --stills DIR # one still per caption, for checking

Needs numpy, matplotlib, pillow, opencv-python and ffmpeg. All numbers and motions
come from results/ (experiments.json, supplementary.json, models).
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
np.seterr(all="ignore")

from acrobot import dynamics as dyn  # noqa: E402
from acrobot.classical import EnergyLQRController  # noqa: E402
from acrobot.config import CLASSICAL, EXP, PARAMS, RESULTS, SIM  # noqa: E402
from acrobot.evaluate import initial_states, rollout  # noqa: E402
from acrobot.numpy_policy import NumpySACPolicy  # noqa: E402

W, H, FPS, CAP_Y = 1920, 1080, 30, 924
BG, INK, MUTED, RULE = "#fbfaf7", "#191919", "#5f5f5f", "#dcdad4"
BLUE, ORANGE, AQUA = "#1f6fd0", "#e8601c", "#009e80"
FONT_DIR = Path("/usr/share/fonts/opentype/inter")
WPS = 2.45                               # words per second for the captions


def font(size, weight="Regular"):
    for f in (FONT_DIR / f"Inter-{weight}.otf", "arialbd.ttf" if "Bold" in weight else "arial.ttf",
              "DejaVuSans-Bold.ttf" if "Bold" in weight else "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(str(f), size)
        except OSError:
            continue
    return ImageFont.load_default(size)


_known = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
plt.rcParams.update({"font.family": [f for f in ("Inter", "Arial", "DejaVu Sans") if f in _known], "font.size": 21, "axes.labelsize": 22,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
                     "axes.linewidth": 1.4, "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK,
                     "ytick.labelcolor": INK, "axes.labelcolor": INK, "axes.grid": True, "grid.color": "#e6e4de",
                     "grid.linewidth": 1.2, "axes.axisbelow": True, "lines.linewidth": 4, "lines.markersize": 11,
                     "legend.frameon": False, "legend.fontsize": 20, "figure.facecolor": BG, "axes.facecolor": BG})


# ---------------------------------------------------------------- drawing helpers
def canvas(title=None):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    if title:
        d.text((96, 64), title, font=font(52, "SemiBold"), fill=INK)
    return im, d


def wrap(text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = f"{cur} {w}".strip()
        if f.getlength(t) <= width:
            cur = t
        else:
            lines.append(cur)
            cur = w
    return lines + [cur]


def para(d, xy, text, size=36, weight="Regular", fill=INK, width=800, gap=1.35):
    f, (x, y) = font(size, weight), xy
    for ln in wrap(text, f, width):
        d.text((x, y), ln, font=f, fill=fill)
        y += int(size * gap)
    return y


def paste_fig(im, fig, xy):
    fig.canvas.draw()
    a = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    im.paste(Image.fromarray(a), xy)
    plt.close(fig)


def fig_px(w, h, **kw):
    return plt.subplots(figsize=(w / 100, h / 100), dpi=100, **kw)


def caption(im, text):
    d = ImageDraw.Draw(im)
    d.rectangle((0, CAP_Y, W, H), fill=INK)
    f = font(37, "Medium")
    lines = wrap(text, f, 1640)
    assert len(lines) <= 2, f"caption too long: {text}"
    if len(lines) == 2:                 # break where the two lines are closest in length
        w = text.split()
        cut = min(range(1, len(w)), key=lambda i: abs(f.getlength(" ".join(w[:i])) - f.getlength(" ".join(w[i:]))))
        lines = [" ".join(w[:cut]), " ".join(w[cut:])]
    y = CAP_Y + (H - CAP_Y - 50 * len(lines)) // 2
    for ln in lines:
        d.text(((W - f.getlength(ln)) / 2, y), ln, font=f, fill="white")
        y += 50
    return im


def bgr(im):
    return cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)


def hex_bgr(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (4, 2, 0))


class Panel:
    """Draws an acrobot into a frame; (cx, cy) is the shoulder, s = px per metre."""

    def __init__(self, cx, cy, s, color):
        self.cx, self.cy, self.s, self.color = cx, cy, s, hex_bgr(color)

    def px(self, p):
        return (int(round((self.cx + self.s * p[0]) * 16)), int(round((self.cy - self.s * p[1]) * 16)))

    def draw(self, img, X, k, trail=45):
        elbow, tip = dyn.tip_position(X, PARAMS)
        o, e, t = self.px((0, 0)), self.px(elbow[k]), self.px(tip[k])
        pts = np.array([self.px(p) for p in tip[max(0, k - trail):k + 1]], np.int32)
        if len(pts) > 1:
            light = tuple(int(0.45 * c + 0.55 * 250) for c in self.color)
            cv2.polylines(img, [pts.reshape(-1, 1, 2)], False, light, 4, cv2.LINE_AA, 4)
        w = max(8, int(self.s * 0.13))
        g = (o[0] // 16, o[1] // 16)
        cv2.line(img, (g[0] - 70, g[1]), (g[0] + 70, g[1]), hex_bgr(MUTED), 4, cv2.LINE_AA)
        cv2.line(img, o, e, (60, 60, 60), w, cv2.LINE_AA, 4)
        cv2.line(img, e, t, self.color, w, cv2.LINE_AA, 4)
        cv2.circle(img, o, int(w * 0.75) * 16, (255, 255, 255), -1, cv2.LINE_AA, 4)
        cv2.circle(img, o, int(w * 0.75) * 16, (25, 25, 25), 4, cv2.LINE_AA, 4)
        cv2.circle(img, e, int(w * 0.85) * 16, (25, 25, 25), -1, cv2.LINE_AA, 4)


TEXT_CACHE = {}


def put_text(img, xy, text, size, fill=INK, weight="SemiBold", back=BG, pad=0):
    """Small changing labels: PIL text rendered once per string, then copied in."""
    key = (text, size, fill, weight, back)
    if key not in TEXT_CACHE:
        f = font(size, weight)
        im = Image.new("RGB", (int(f.getlength(text)) + 2 * pad + 4, int(size * 1.3) + 2 * pad), back)
        ImageDraw.Draw(im).text((pad + 1, pad), text, font=f, fill=fill)
        TEXT_CACHE[key] = bgr(im)
    t = TEXT_CACHE[key]
    x, y = xy
    img[y:y + t.shape[0], x:x + t.shape[1]] = t


# ---------------------------------------------------------------- data
class Data:
    def __init__(self):
        self.res = json.loads((RESULTS / "experiments.json").read_text())
        self.sup = json.loads((RESULTS / "supplementary.json").read_text())
        self.maps = dict(np.load(RESULTS / "supplementary.npz"))
        self.c = EnergyLQRController(PARAMS, CLASSICAL, SIM)
        self.sac = NumpySACPolicy(RESULTS / "models" / "sac_seed4.pt", SIM.u_max, self.c)
        x0 = initial_states(EXP.n_trials, EXP, 1)[8:9]      # a trial with the median time to upright
        self.nom = [rollout(k, x0, PARAMS, SIM, 8.0) for k in (self.c, self.sac)]
        xb = initial_states(EXP.n_trials, EXP, 4, around=dyn.UPRIGHT, noise=EXP.balance_init_noise)[:1]
        self.push = [rollout(k, xb, PARAMS, SIM, 10.0, push=16.0, push_time=1.0, push_duration=0.1)
                     for k in (self.c, self.sac)]


def style(ax, xl=None, yl=None):
    if xl:
        ax.set_xlabel(xl, labelpad=8)
    if yl:
        ax.set_ylabel(yl, labelpad=8)


# ---------------------------------------------------------------- scenes
# scene(data) -> list of (caption, base image, animate(img, t_seg, t_scene) or None, minimum seconds)
def loop_arm(panel, X, speed, start=0.0, t_end=5.0):
    def f(img, t_seg, t):
        k = int(((start + t * speed) % t_end) / SIM.dt)
        panel.draw(img, X, k)
    return f


def s_title(D):
    im, d = canvas()
    y = para(d, (96, 170), "Swinging up and balancing an acrobot", 76, "Bold", width=1000, gap=1.2)
    y = para(d, (96, y + 24), "Energy-based control with LQR vs. soft actor-critic", 42, "Medium", MUTED, 960)
    y = para(d, (96, y + 60), "Dahayu Aqila Suseno, Miftah Fauzaan Maryono, Nashwa Rahmadian Prastika, Davin Gunawan",
             32, width=860)
    para(d, (96, y + 24), "EL4033 Robotics, Institut Teknologi Bandung, 2026", 32, fill=MUTED, width=900)
    return [("Our project compares classical control and deep reinforcement learning on one task: "
             "swinging up and balancing an acrobot.", im, loop_arm(Panel(1470, 470, 128, ORANGE), D.nom[1]["X"][:, 0], 0.5), 0)]


def s_problem(D):
    facts = [("One motor, two joints", "The shoulder turns freely. Only the elbow is driven."),
             ("From hanging to upright", "At most 40 N m at the elbow. The controller runs at 50 Hz."),
             ("Two unstable directions, one input", "Without control, the upright arm falls in both joints.")]
    caps = ["The acrobot is a two-link arm. The shoulder is free, and only the elbow has a motor.",
            "The task is to swing from hanging to upright and stay there, with at most 40 newton metres.",
            "Upright is unstable in two directions, and we have only one input."]
    arm = loop_arm(Panel(470, 520, 118, ORANGE), D.nom[1]["X"][:, 0], 0.4)
    out = []
    for n in range(3):
        im, d = canvas("The problem")
        for i, (a, b) in enumerate(facts[:n + 1]):
            y = 230 + 215 * i
            d.text((980, y), a, font=font(44, "SemiBold"), fill=INK)
            para(d, (980, y + 66), b, 34, fill=MUTED, width=800)
        out.append((caps[n], im, arm, 0))
    return out


def box(d, xy, title, sub, fill, outline, on=True):
    d.rounded_rectangle(xy, 14, fill=fill if on else BG, outline=outline if on else RULE, width=4)
    x0, y0, x1, y1 = xy
    f1, f2 = font(36, "SemiBold"), font(28)
    c = INK if on else "#a5a29b"
    d.text(((x0 + x1 - f1.getlength(title)) / 2, (y0 + y1) / 2 - 46), title, font=f1, fill=c)
    d.text(((x0 + x1 - f2.getlength(sub)) / 2, (y0 + y1) / 2 + 8), sub, font=f2, fill=MUTED if on else "#a5a29b")


def arrow(d, pts, fill=INK):
    d.line(pts, fill=fill, width=5, joint="curve")
    (xa, ya), (xb, yb) = pts[-2:]
    v = np.array([xb - xa, yb - ya], float)
    v /= np.linalg.norm(v)
    n, tip = np.array([-v[1], v[0]]), np.array([xb, yb]) + 4 * v
    d.polygon([tuple(tip), tuple(tip - 24 * v + 12 * n), tuple(tip - 24 * v - 12 * n)], fill=fill)


def s_structure(D):
    caps = ["Both controllers share one structure. Far from the goal, a swing-up law acts. "
            "Near the goal, the same LQR balances the arm.",
            "The classical swing-up regulates the energy and straightens the elbow with partial feedback linearisation.",
            "The learned swing-up is a soft actor-critic policy: a small neural network that maps the state to a torque.",
            "So any difference in the results comes from the swing-up."]
    out = []
    for n in range(4):
        im, d = canvas("Two swing-up laws, one balancing controller")
        e_on, s_on, l_on = n in (0, 1, 3), n in (0, 2, 3), n in (0, 3)
        d.text((150, 190), "far from the goal: one of the two", font=font(28), fill=MUTED)
        box(d, (150, 235, 800, 385), "Energy shaping + PFL", "classical", "#e6effa", BLUE, e_on)
        box(d, (150, 410, 800, 560), "SAC actor network", "learned", "#fdebe1", ORANGE, s_on)
        d.text((150, 655), "near the goal", font=font(28), fill=MUTED)
        box(d, (150, 700, 800, 850), "LQR", "shared by both controllers", "#ecebe6", INK, l_on)
        box(d, (1010, 445, 1330, 605), "Switch", "on distance to goal", "#ffffff", INK)
        box(d, (1500, 445, 1790, 605), "Acrobot", "elbow torque", "#ffffff", INK)
        arrow(d, [(800, 397), (1170, 397), (1170, 440)])
        arrow(d, [(800, 775), (1170, 775), (1170, 610)])
        arrow(d, [(1330, 525), (1495, 525)])
        d.line([(1645, 605), (1645, 890), (90, 890), (90, 775)], fill=MUTED, width=4)
        arrow(d, [(90, 890), (90, 775), (145, 775)], MUTED)
        arrow(d, [(90, 890), (90, 397), (145, 397)], MUTED)
        d.text((1250, 845), "state, 50 times per second", font=font(28), fill=MUTED)
        if n == 1:
            para(d, (1010, 215), "torque = -5 (E - E_goal) x elbow speed + PFL term".replace("E_goal", "E*")
                 .replace(" x ", " \u00d7 ").replace("-5", "\u22125").replace(" - ", " \u2212 "), 32, "Medium", BLUE, 800)
        if n == 2:
            para(d, (1010, 215), "6 inputs \u2192 256 \u2192 256 \u2192 torque", 32, "Medium", "#b8470f", 800)
        out.append((caps[n], im, None, 0))
    return out


def s_training(D):
    logs = [json.loads(p.read_text()) for p in sorted((RESULTS / "logs").glob("train_seed*.json"))]
    x, Y = np.array(logs[0]["steps"]) / 1e3, 100 * np.array([c["eval_success"] for c in logs])
    caps = ["We trained five seeds for 150,000 steps each, about one hour per seed on a laptop.",
            "The reward charges for every step away from upright, so the policy also learns to hand over well to the LQR."]
    out = []
    for n in range(2):
        im, d = canvas("Training the learned swing-up")
        fig, ax = fig_px(1060, 700)
        ax.fill_between(x, Y.min(0), Y.max(0), color=ORANGE, alpha=0.2, lw=0, label="range over seeds")
        ax.plot(x, Y.mean(0), color=ORANGE, label="mean of 5 seeds")
        ax.set(xlim=(0, 150), ylim=(-2, 103))
        style(ax, "agent steps [thousand]", "validation success [%]")
        ax.legend(loc="lower right")
        fig.tight_layout()
        paste_fig(im, fig, (80, 180))
        items = [("5 seeds", "independent training runs"), ("59 min", "per seed, laptop CPU"),
                 ("10,000 to 20,000", "steps until the first 100% validation")] if n == 0 else \
                [("Each step costs", "angle error, speed, and torque"), ("Reaching upright pays", "a bonus of 10"),
                 ("A failed hand-over costs time", "so good arrival states are rewarded")]
        for i, (a, b) in enumerate(items):
            d.text((1230, 230 + 200 * i), a, font=font(44, "SemiBold"), fill=INK)
            d.text((1230, 292 + 200 * i), b, font=font(30), fill=MUTED)
        out.append((caps[n], im, None, 0))
    return out


def duel(D, trs, title, t0, t1, speed, caps, extra=None):
    im, d = canvas(title)
    cols = [(500, BLUE, "Energy+LQR"), (1420, ORANGE, "SAC+LQR")]
    for cx, c, name in cols:
        d.text((cx - 380, 170), name, font=font(40, "SemiBold"), fill=INK)
        d.rectangle((cx - 380, 224, cx - 260, 230), fill=c)
        d.text((cx - 380, 742), "elbow torque, \u00b140 N m", font=font(24), fill=MUTED)
        d.line((cx - 380, 838, cx + 380, 838), fill=RULE, width=2)
    base = bgr(im)
    panels = [Panel(cx, 480, 82, c) for cx, c, _ in cols]
    V = [D.c.lqr_cost(tr["X"][:, 0]) < CLASSICAL.switch_level for tr in trs]
    k0, k1 = int(t0 / SIM.dt), int(t1 / SIM.dt)
    P = []
    for (cx, c, _), tr in zip(cols, trs):
        u = tr["U"][k0:k1, 0]
        xs = cx - 380 + 760 * np.arange(len(u)) / len(u)
        P.append((np.stack([xs, 838 - u * 1.55], 1) * 16).astype(np.int32))

    def f(img, t_seg, t):
        k = min(k0 + int(t * speed / SIM.dt), k1 - 1)
        for (cx, c, _), p, tr, inside, pl in zip(cols, P, trs, V, panels):
            pl.draw(img, tr["X"][:, 0], k)
            j = max(2, k - k0 + 1)
            cv2.polylines(img, [p[:j].reshape(-1, 1, 2)], False, hex_bgr(c), 3, cv2.LINE_AA, 4)
            on = inside[k]
            put_text(img, (cx + 170, 172), " LQR active " if on else " swing-up ", 28,
                     "white" if on else INK, "SemiBold", INK if on else "#e4e2dc", 8)
        put_text(img, (1640, 78), f"t = {k * SIM.dt:4.1f} s", 38, INK, "Medium")
        if extra:
            extra(img, k * SIM.dt, panels)
    return [(cp, base, f, m) for cp, m in caps]


def s_swing(D):
    return duel(D, D.nom, "Swing-up from the same state, at 40% speed", 0, 5.0, 0.4,
                [("Both start from the same state, shown at 40 percent speed.", 4.6),
                 ("The classical arm enters the LQR region, slips out, and enters again. "
                  "The learned one stays in after its first entry.", 8.4)])


def s_nominal(D):
    e, sup = D.res["E1_nominal"], D.sup
    caps = ["Over 50 initial states, the classical controller succeeds in 98 percent and SAC in 100 percent. "
            "That difference is not significant.",
            "SAC is faster, 3.1 against 4.5 seconds, and uses 72 percent less effort."]
    panels = [("Success [%]", 100 * e["classical"]["success_rate"], 100 * e["sac_mean"]["success_rate"], "{:.0f}", 112),
              ("Time to upright [s]", e["classical"]["t_up_mean"], e["sac_mean"]["t_up_mean"], "{:.2f}", 5.2),
              ("Control effort [N\u00b2m\u00b2s]", e["classical"]["effort_mean"], e["sac_mean"]["effort_mean"], "{:.0f}", 3450)]
    out = []
    for n in range(2):
        im, d = canvas("Nominal results, 50 initial states")
        for i, (t, a, b, fm, top) in enumerate(panels[:1] if n == 0 else panels):
            fig, ax = fig_px(560, 680)
            ax.bar([0, 1], [a, b], color=[BLUE, ORANGE], width=0.56)
            for x, v in ((0, a), (1, b)):
                ax.text(x, v + top * 0.015, fm.format(v), ha="center", fontsize=30, fontweight="semibold", color=INK)
            ax.set(ylim=(0, top), xticks=(0, 1), xlim=(-0.5, 1.5), yticks=[])
            ax.set_xticklabels(["Energy+LQR", "SAC+LQR"], fontsize=23)
            ax.spines["left"].set_visible(False)
            ax.set_title(t, fontsize=27, loc="left", pad=16, color=INK)
            fig.tight_layout()
            paste_fig(im, fig, (90 + 590 * i, 190))
        out.append((caps[n], im, None, 0))
    return out


def s_why(D):
    h, s8 = D.sup["S4_handover"], D.sup["S8_sampling"]
    sac = {k: np.mean([v[k] for v in h["sac"].values()]) for k in ("t_first_entry_mean", "settling_after_last_entry_mean", "t_up_mean")}
    caps = ["Both reach the LQR region after 1.8 seconds. With the published gains, the arm always slips out again "
            "at least once. With SAC, it never does.",
            "The effort gap has another cause. At 50 hertz the energy law chatters. At 500 hertz, "
            "its effort drops close to the SAC level."]
    im, d = canvas("Where the time goes")
    fig, ax = fig_px(1740, 640)
    c = h["classical"]
    rows = [(1, "Energy+LQR", BLUE, c["t_first_entry_mean"], c["t_last_entry_mean"], c["settling_after_last_entry_mean"],
             D.res["E1_nominal"]["classical"]["t_up_mean"]),
            (0, "SAC+LQR", ORANGE, sac["t_first_entry_mean"], sac["t_first_entry_mean"], sac["settling_after_last_entry_mean"],
             D.res["E1_nominal"]["sac_mean"]["t_up_mean"])]
    for y, name, col, a, b, s, total in rows:
        ax.barh(y, a - 0.015, height=0.42, color=col)
        ax.text(a / 2, y, f"swing-up\n{a:.2f} s", ha="center", va="center", color="white", fontsize=25, fontweight="semibold")
        if b > a + 0.01:
            ax.barh(y, b - a - 0.015, left=a, height=0.42, color="#b9d2f0")
            ax.text((a + b) / 2, y, f"in and out\n{b - a:.2f} s", ha="center", va="center", fontsize=25, color=INK)
        ax.barh(y, s, left=b, height=0.42, color="#4a4a4a")
        ax.text(b + s / 2, y, f"LQR settles\n{s:.2f} s", ha="center", va="center", color="white", fontsize=25, fontweight="semibold")
        ax.text(b + s + 0.05, y, f"{total:.2f} s", va="center", fontsize=30, fontweight="semibold", color=INK)
    ax.set(yticks=(0, 1), xlim=(0, 5), ylim=(-0.5, 1.5))
    ax.set_yticklabels(["SAC+LQR", "Energy+LQR"], fontsize=26)
    ax.grid(False, axis="y")
    style(ax, "time [s], mean of the nominal trials")
    fig.tight_layout()
    paste_fig(im, fig, (90, 200))
    im2, d2 = canvas("Where the effort goes")
    fig, ax = fig_px(1740, 660)
    hz, v = [1 / float(k) for k in s8], [r["effort_mean"] for r in s8.values()]
    ax.bar(range(4), v, color=BLUE, width=0.55)
    for i, z in enumerate(v):
        ax.text(i, z + 50, f"{z:.0f}", ha="center", fontsize=28, fontweight="semibold", color=INK)
    r = D.res["E1_nominal"]["sac_mean"]["effort_mean"]
    ax.axhline(r, color=ORANGE, lw=4, ls=(0, (4, 2)))
    ax.text(-0.42, r + 60, f"SAC at 50 Hz: {r:.0f}", fontsize=25, color=INK, ha="left",
            bbox=dict(facecolor=BG, edgecolor="none", pad=3))
    ax.set(xticks=range(4), xlim=(-1.45, 3.5), ylim=(0, 3400))
    ax.texts[-1].set_position((-1.4, r + 60))
    ax.set_xticklabels([f"{z:.0f} Hz" for z in hz], fontsize=26)
    style(ax, "control rate of the energy law, same gains", "effort [N\u00b2m\u00b2s]")
    fig.tight_layout()
    paste_fig(im2, fig, (90, 190))
    return [(caps[0], im, None, 0), (caps[1], im2, None, 0)]


def s_robust(D):
    caps = ["With a wrong link mass, SAC looks far more robust than the published gains. After we retuned the "
            "classical gains, most of that gap disappeared.",
            "Below 65 percent of the nominal mass, every controller fails, because the shared LQR itself is unstable there.",
            "Sensor noise also breaks all controllers at the same level, close to what linear analysis predicts."]
    R, Sx = D.res, D.sup
    sr = lambda k, w: [100 * v[w]["success_rate"] for v in R[k].values()]  # noqa: E731
    out = []
    for n in range(3):
        im, d = canvas("Robustness")
        two = n == 2
        fig, axs = fig_px(1760 if two else 1240, 700, ncols=2 if two else 1, sharey=True, squeeze=False)
        ax = axs[0, 0]
        x = [float(k) for k in R["E2_mismatch"]]
        if n >= 1:
            ax.axvspan(0.55, Sx["S1_mismatch"]["stable_range"][0], color="#d9d7d0", lw=0)
            ax.text(0.665, 3, "grey: LQR unstable", fontsize=20, color=INK)
        ax.plot(x, [100 * v["success_rate"] for v in Sx["S3_tuned"]["E2"].values()], "o--", color=BLUE, mfc=BG, mew=3, label="Energy+LQR, retuned")
        ax.plot(x, sr("E2_mismatch", "classical"), "o-", color=BLUE, label="Energy+LQR, published gains")
        ax.plot(x, sr("E2_mismatch", "sac_mean"), "s-", color=ORANGE, label="SAC+LQR, mean of 5 seeds")
        ax.set(xlim=(0.55, 1.45), ylim=(-3, 104), xticks=x)
        style(ax, "real mass of link 2 / assumed mass", "success [%]")
        if two:
            ax = axs[0, 1]
            z = [1e3 * float(k) for k in R["E3_noise"]]
            ax.plot(z, [100 * v["success_rate"] for v in Sx["S3_tuned"]["E3"].values()], "o--", color=BLUE, mfc=BG, mew=3)
            ax.plot(z, sr("E3_noise", "classical"), "o-", color=BLUE)
            ax.plot(z, sr("E3_noise", "sac_mean"), "s-", color=ORANGE)
            ax.plot(z, [100 * v for v in Sx["S2_noise"]["predicted_success"].values()], "-.", color=INK, lw=3, label="linear prediction")
            ax.legend(loc="lower left")
            style(ax, "sensor noise [0.001 rad, rad/s]")
        fig.tight_layout(w_pad=4)
        paste_fig(im, fig, (80, 190))
        leg = [("Energy+LQR, published gains", BLUE, True), ("Energy+LQR, retuned", BLUE, False), ("SAC+LQR, mean of 5 seeds", ORANGE, True)]
        for i, (t, col, solid) in enumerate(leg):
            if two:
                X, Y = 560 + [0, 500, 890][i], 142
                f = font(25)
            else:
                X, Y = 1370, 330 + 90 * i
                f = font(30)
            d.line((X, Y + 2, X + 44, Y + 2), fill=col, width=6)
            if solid:
                d.ellipse((X + 12, Y - 8, X + 32, Y + 12), fill=col) if col == BLUE else d.rectangle((X + 13, Y - 7, X + 31, Y + 11), fill=col)
            else:
                d.rectangle((X + 16, Y - 2, X + 28, Y + 6), fill=BG)
                d.ellipse((X + 12, Y - 8, X + 32, Y + 12), fill=BG, outline=col, width=4)
            d.text((X + 58, Y - f.size * 0.6), t, font=f, fill=INK)
        out.append((caps[n], im, None, 0))
    return out


def s_push(D):
    def extra(img, t, panels):
        if 1.0 <= t < 1.7:
            for p in panels:
                cv2.arrowedLine(img, (p.cx - 250, p.cy), (p.cx - 90, p.cy), (25, 25, 25), 9, cv2.LINE_AA, tipLength=0.28)
                put_text(img, (p.cx - 330, p.cy - 62), "push, 16 N m", 30)
    return duel(D, D.push, "A hard push while balancing, at real speed", 0.3, 9.0, 1.0,
                [("After a push of 16 newton metres, the LQR alone fails in 94 percent of the trials. "
                  "Both controllers swing the arm up again.", 9.0)], extra)


def s_maps(D):
    R, f = D.res["analysis"]["grid_converged_fraction"], D.sup["S7_converged_fraction"]
    tr = np.load(RESULTS / "trajectories.npz")
    P = [("Energy+LQR", tr["ok_hybrid"], f"{100 * R['energy_lqr_global']:.0f}%", D.res["E1_nominal"]["classical"]["effort_mean"], BLUE),
         ("SAC+LQR (worst seed)", D.maps["map_sac2"], f"{100 * f['sac2']:.0f}%", D.res["E1_nominal"]["sac_mean"]["effort_mean"], ORANGE),
         ("Trajectory optimisation", D.maps["map_trajopt"], f"{100 * f['trajopt']:.0f}%", D.sup["S5_trajopt"]["E1"]["effort_mean"], AQUA)]
    caps = ["From arbitrary starting positions, the energy law reaches the goal in 86 percent of cases, and SAC in 97 to 100 percent.",
            "Trajectory optimisation, the classical state of the art, needs ten times less effort than SAC, "
            "but works from only 21 percent of the positions."]
    out = []
    for n in range(2):
        im, d = canvas("Which starting positions reach the goal?")
        for i, (name, ok, pct, eff, col) in enumerate(P[:2] if n == 0 else P):
            X = 96 + 600 * i
            d.text((X, 160), name, font=font(34, "SemiBold"), fill=INK)
            d.rectangle((X, 208, X + 90, 213), fill=col)
            fig, ax = fig_px(540, 500)
            ax.imshow(ok.astype(float), origin="lower", extent=[-np.pi, np.pi] * 2, cmap=ListedColormap(["#ebe9e3", "#3a3a3a"]),
                      vmin=0, vmax=1, interpolation="nearest", aspect="auto")
            ax.grid(False)
            ax.set(xticks=(-3, 0, 3), yticks=(-3, 0, 3))
            style(ax, "shoulder from upright [rad]", "elbow [rad]")
            fig.tight_layout()
            paste_fig(im, fig, (X - 20, 228))
            d.text((X, 748), f"{pct} converge", font=font(38, "SemiBold"), fill=INK)
            d.text((X, 802), f"nominal effort {eff:.0f}", font=font(29), fill=MUTED)
        d.text((96, 868), "dark: the arm ends upright", font=font(26), fill=MUTED)
        out.append((caps[n], im, None, 0))
    return out


def s_conclusion(D):
    rows = [("Energy+LQR", BLUE, "Good model, fast control loop, little training budget", "Gains need tuning; it chatters at 50 Hz"),
            ("SAC+LQR", ORANGE, "Recovery from any position and after large pushes", "One hour of training per seed, no guarantee"),
            ("Trajectory optimisation", AQUA, "Known start position, energy matters", "Cannot restart after a fall")]
    caps = ["The learned policy wins at the hand-over, because its reward covers it and the energy law ignores it.",
            "Use the energy law with a good model and a fast loop, SAC when the robot must recover from anywhere, "
            "and trajectory optimisation for a known start.",
            "Our study is simulation only. In published hardware tests, SAC controllers failed to transfer, "
            "so hardware is the next step."]
    out = []
    for n in range(3):
        im, d = canvas(["What decides the comparison", "When to use which", "Limits and next step"][n])
        if n == 0:
            para(d, (96, 240), "Same time to first reach the LQR region: 1.8 s", 44, "SemiBold", width=1600)
            para(d, (96, 310), "The learned swing-up is not quicker at lifting the arm.", 34, fill=MUTED, width=1500)
            para(d, (96, 430), "First hand-over held: 0 of 50 trials against 250 of 250", 44, "SemiBold", width=1600)
            para(d, (96, 500), "Published classical gains against five SAC policies, nominal case.", 34, fill=MUTED, width=1500)
            para(d, (96, 620), "Retuned classical gains hold it too, and then need 4.1 s against 3.1 s", 44, "SemiBold", width=1700)
            para(d, (96, 690), "They hand over farther from the goal, so the LQR takes longer.", 34, fill=MUTED, width=1500)
        elif n == 1:
            d.text((640, 180), "Best for", font=font(30, "SemiBold"), fill=MUTED)
            d.text((1260, 180), "Price", font=font(30, "SemiBold"), fill=MUTED)
            for i, (a, col, b, c) in enumerate(rows):
                y = 250 + 205 * i
                d.line((96, y - 14, 1824, y - 14), fill=RULE, width=3)
                d.rectangle((96, y + 14, 108, y + 134), fill=col)
                para(d, (136, y + 14), a, 38, "SemiBold", width=460)
                para(d, (640, y + 14), b, 34, width=540)
                para(d, (1260, y + 14), c, 34, width=550)
        else:
            para(d, (96, 240), "Simulation only", 44, "SemiBold", width=1600)
            para(d, (96, 310), "Ideal motor, no delay, full state measurement, generous torque limit.", 34, fill=MUTED, width=1600)
            para(d, (96, 430), "Published acrobot hardware tests", 44, "SemiBold", width=1600)
            para(d, (96, 500), "In the 2023 and 2024 AI Olympics, SAC-based controllers rarely or never swung the real robot up. "
                 "The trajectory-tracking baseline did.", 34, fill=MUTED, width=1600)
            para(d, (96, 660), "Next", 44, "SemiBold", width=1600)
            para(d, (96, 730), "Randomise mass and friction during training, certify the hand-over region, test on hardware.",
                 34, fill=MUTED, width=1600)
        out.append((caps[n], im, None, 0))
    return out


def s_end(D):
    im, d = canvas()
    para(d, (96, 250), "Code, report, and references", 64, "Bold", width=1600)
    para(d, (96, 350), "Links are in the video description.", 38, fill=MUTED, width=1500)
    para(d, (96, 520), "Use of generative AI", 44, "SemiBold", width=1600)
    para(d, (96, 590), "Code, analysis, animations, captions, and script were produced with Claude (Anthropic). "
         "The full declaration is in the report.", 34, fill=MUTED, width=1500)
    return [("Thank you for watching. The code, the report, and our declaration of AI use are linked below.", im, None, 0)]


SCENES = [s_title, s_problem, s_structure, s_training, s_swing, s_nominal, s_why, s_robust, s_push, s_maps, s_conclusion, s_end]


def seconds(text, least):
    return max(least, round(len(text.split()) / WPS + 0.7, 1))


def prepare(D):
    out = []
    for sc in SCENES:
        segs = []
        for cap, base, anim, least in sc(D):
            im = Image.fromarray(cv2.cvtColor(base, cv2.COLOR_BGR2RGB)) if isinstance(base, np.ndarray) else base.copy()
            segs.append((cap, bgr(caption(im, cap)), anim, seconds(cap, least)))
        out.append((sc.__name__, segs))
    return out


def frames(segs):
    """Yield the frames of one scene; captions and reveals cross-fade in 0.25 s."""
    t_scene, prev, fade = 0.0, None, int(0.25 * FPS)
    for cap, base, anim, dur in segs:
        n = int(round(dur * FPS))
        for i in range(n):
            if prev is not None and i < fade:
                img = cv2.addWeighted(base, (i + 1) / (fade + 1), prev, 1 - (i + 1) / (fade + 1), 0)
            else:
                img = base.copy() if anim else base
            if anim:
                anim(img, i / FPS, t_scene + i / FPS)
            yield img
        prev, t_scene = base, t_scene + n / FPS


def encode(name, segs, out):
    tmp = out.with_name(out.stem + ".part.mp4")
    p = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", str(FPS),
                          "-i", "-", "-c:v", "libx264", "-crf", "18", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                          "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
                          "-vf", "scale=out_color_matrix=bt709:out_range=tv", str(tmp)], stdin=subprocess.PIPE)
    for f in frames(segs):
        p.stdin.write(f.tobytes())
    p.stdin.close()
    if p.wait():
        raise SystemExit(f"ffmpeg failed on {name}")
    tmp.rename(out)


def stamp(t):
    ms = int(round(t * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    D = Data()
    scenes = prepare(D)
    total = sum(s[3] for _, segs in scenes for s in segs)
    print(f"total {total:.1f} s = {int(total // 60)}:{total % 60:04.1f}")
    if a.stills:
        out = Path(a.stills)
        out.mkdir(parents=True, exist_ok=True)
        for name, segs in scenes:
            t = 0.0
            for i, (cap, base, anim, dur) in enumerate(segs):
                img = base.copy()
                if anim:
                    anim(img, dur * 0.6, t + dur * 0.6)
                cv2.imwrite(str(out / f"{name}_{i}.jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
                t += dur
        return
    here = Path(__file__).parent
    build = here / "build"
    build.mkdir(exist_ok=True)
    srt, t, n, script = [], 0.0, 1, []
    for k, (name, segs) in enumerate(scenes):
        f = build / f"{k:02d}_{name}.mp4"
        if not a.only or name in a.only:
            encode(name, segs, f)
            print("rendered", f.name, flush=True)
        for cap, _, _, dur in segs:
            srt.append(f"{n}\n{stamp(t)} --> {stamp(t + dur - 0.05)}\n{cap}\n")
            script.append((t, t + dur, name, cap))
            t, n = t + dur, n + 1
    (here / "captions.srt").write_text("\n".join(srt), encoding="utf-8")
    (build / "script.json").write_text(json.dumps(script))
    lst = build / "list.txt"
    lst.write_text("".join(f"file '{k:02d}_{name}.mp4'\n" for k, (name, _) in enumerate(scenes)))
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-c", "copy",
                    "-movflags", "+faststart", str(here / "acrobot_video.mp4")], check=True)
    print("saved video/acrobot_video.mp4")


if __name__ == "__main__":
    main()
