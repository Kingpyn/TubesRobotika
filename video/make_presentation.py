"""Project video with the four presenters (1080p, 30 fps).

    python video/make_presentation.py --stills DIR   # check frames
    python video/make_presentation.py                # full render

Needs the recordings (RAW) and the word timings made by forced alignment of the
script with each recording (video/raw/<name>.words.json). Faces are only cropped
and scaled; nothing about the presenters is altered.
"""
import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw

import make_video as mv
from make_video import (AQUA, BG, BLUE, FPS, H, INK, MUTED, ORANGE, RULE, W, Panel, arrow, bgr, box, canvas,
                        fig_px, font, hex_bgr, para, paste_fig, put_text, style, wrap)
from acrobot import dynamics as dyn
from acrobot.config import CLASSICAL, PARAMS, RESULTS, SIM
from acrobot.evaluate import rollout

HERE = Path(__file__).parent
RAW = HERE / "raw"
CAP_Y = 940
SIDE = (1464, 150, 384, 560)            # face column: x, y, w, h
FULL = (0, 0, W, CAP_Y)
SRC_W, SRC_H = 1024, 576
PEOPLE = {"Dahayu": ("Dahayu Aqila Suseno", "13223030", "Problem and model", 632),
          "Miftah": ("Miftah Fauzaan Maryono", "13223041", "Classical control", 548),
          "Nashwa": ("Nashwa Rahmadian Prastika", "13223085", "Deep reinforcement learning", 548),
          "Davin": ("Davin Gunawan", "13223092", "Experiments and results", 536)}
# captions: "|" splits the chunks; digits replace spoken numbers on screen
SCRIPT = {
    "Dahayu": ["Hello, I'm Dahayu.|Our project is about the acrobot, a robot arm with two links.|The shoulder turns freely, and only the elbow has a motor.",
               "The task is to swing the arm from hanging to upright, and keep it there.|The motor torque is limited to forty newton metres.",
               "This is hard, because there are two joints but only one motor,|and the upright position is unstable.",
               "We compare a classical controller with a deep learning controller.|Near the top, both use the same balancing controller, called LQR,|so we compare only the swing-up."],
    "Miftah": ["Hi, I'm Miftah.|The classical controller works with energy.|It pumps energy into the arm until there is just enough to reach the top,|and it pulls the elbow straight.|Near the top, the LQR takes over.",
               "Our analysis found two limits.|First, this controller reacts too strongly for a fifty hertz loop,|so the motor torque chatters.|At five hundred hertz, its effort drops by about two thirds.",
               "Second, the LQR itself becomes unstable|when the second link has less than sixty-five percent of the expected mass.|No swing-up method can fix that.|Next, Nashwa will explain the learned controller."],
    "Nashwa": ["Hi, I'm Nashwa.|The second controller replaces the energy method with a neural network,|trained with soft actor-critic, or SAC.|It reads the angles and speeds of both joints,|and outputs the motor torque.",
               "It learns by trial and error in simulation.|Every step away from upright costs points,|and reaching the top gives a bonus.|We trained five networks, about one hour each on a laptop.",
               "The network does not lift the arm faster.|Both arms reach the LQR region after one point eight seconds.|But the classical arm always slips out again,|and the learned one never does.|Davin will show the results."],
    "Davin": ["Hi, I'm Davin. We tested fifty starting states.|The classical controller succeeded in ninety-eight percent of the trials,|and SAC in one hundred percent.|SAC was also faster, three point one seconds against four point five.",
              "With a wrong link mass, SAC looked much more robust.|But after we retuned the classical gains, most of that gap disappeared.|Strong sensor noise breaks both at the same level.",
              "Trajectory optimisation, the classical state of the art,|needs ten times less effort than SAC,|but works from only twenty-one percent of the starting positions.",
              "So SAC is better when the robot must recover from anywhere.|The classical controller is simpler and needs no training.|Our study is simulation only, so the next step is real hardware.|Thank you for watching."]}
DIGITS = [("forty newton metres", "40 N m"), ("five hundred hertz", "500 Hz"), ("fifty hertz", "50 Hz"),
          ("sixty-five percent", "65%"), ("one point eight seconds", "1.8 seconds"), ("ninety-eight percent", "98%"),
          ("one hundred percent", "100%"), ("three point one seconds against four point five", "3.1 seconds against 4.5"),
          ("twenty-one percent", "21%"), ("fifty starting", "50 starting")]


def norm(t):
    t = t.lower().replace("-", " ")
    return re.sub(r"[^a-z' ]", " ", t).split()


def ease(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


# ---------------------------------------------------------------- speech timing
class Para:
    """One paragraph of one presenter: source interval, caption chunks, word lookup."""

    def __init__(self, who, k, words, last, limit):
        self.who, self.k, self.words = who, k, words
        self.t0 = max(0.0, words[0][1] - 0.25)
        self.t1 = min(limit, words[-1][2] + (0.45 if last else 0.30))
        self.dur = round((self.t1 - self.t0) * FPS) / FPS
        self.caps, i = [], 0
        for ch in SCRIPT[who][k].split("|"):
            n = len(norm(ch))
            for a, b in DIGITS:
                ch = ch.replace(a, b)
            self.caps.append((words[i][1] - self.t0 - 0.08, ch))
            i += n
        assert i == len(words), (who, k, i, len(words))

    def at(self, phrase):
        p, w = norm(phrase), [x[0] for x in self.words]
        for i in range(len(w) - len(p) + 1):
            if w[i:i + len(p)] == p:
                return self.words[i][1] - self.t0
        raise KeyError(phrase)


def load_paras():
    out = []
    for who, ps in SCRIPT.items():
        d = json.loads((RAW / f"{who}.words.json").read_text())
        w, i = d["words"], 0
        for k, p in enumerate(ps):
            n = len(norm(p.replace("|", " ")))
            out.append(Para(who, k, w[i:i + n], k == len(ps) - 1, d["duration"]))
            i += n
        assert i == len(w), (who, i, len(w))
    return out


# ---------------------------------------------------------------- graphics
# each returns (states, anim): states = [(t_on, image)], anim(img, t) or None
def cv(title):
    im, d = canvas()
    d.text((72, 56), title, font=font(46, "SemiBold"), fill=INK)
    return im, d


def chip(d, xy, text, on=True, col=INK, size=32):
    f = font(size, "SemiBold")
    w = f.getlength(text)
    d.rounded_rectangle((xy[0], xy[1], xy[0] + w + 44, xy[1] + size + 28), 12, fill=col if on else BG, outline=col if on else RULE, width=3)
    d.text((xy[0] + 22, xy[1] + 12), text, font=f, fill="white" if on else "#a5a29b")


def g_robot(D, P):
    X = D.nom[1]["X"][:, 0]
    pan = Panel(480, 520, 118, ORANGE)
    a, b = P.at("The shoulder"), P.at("only the elbow")
    st = []
    for n, t in enumerate((0, a, b)):
        im, d = cv("The acrobot")
        for i, (h, s) in enumerate((("Two links", "one arm, two joints"), ("Free shoulder", "it only swings"), ("Motor at the elbow", "the only actuator"))[:n + 1]):
            d.text((900, 220 + 200 * i), h, font=font(44, "SemiBold"), fill=INK)
            d.text((900, 280 + 200 * i), s, font=font(32), fill=MUTED)
        st.append((t, im))

    def anim(img, t):
        k = int((0.4 * t) % 7.5 / SIM.dt)
        pan.draw(img, X, k)
        e, _ = dyn.tip_position(X, PARAMS)
        if t >= b:
            o = pan.px(e[k])
            cv2.circle(img, o, int(34 + 6 * np.sin(6 * t)) * 16, hex_bgr(INK), 5, cv2.LINE_AA, 4)
        elif t >= a:
            cv2.circle(img, pan.px((0, 0)), int(34 + 6 * np.sin(6 * t)) * 16, hex_bgr(INK), 5, cv2.LINE_AA, 4)
    return st, anim


def ghost(img, pan, tip_y):
    e, t = pan.px((0, tip_y / 3)), pan.px((0, tip_y))
    for i in range(0, 20, 2):
        p = [pan.px((0, tip_y * (i + j) / 20)) for j in (0, 1)]
        cv2.line(img, p[0], p[1], (190, 187, 180), 8, cv2.LINE_AA, 4)


def g_task(D, P):
    X = D.nom[1]["X"][:, 0]
    pan = Panel(480, 520, 118, ORANGE)
    s, q = P.at("swing the arm"), P.at("The motor torque")
    st = []
    for n, t in enumerate((0, q)):
        im, d = cv("The task")
        d.text((900, 220), "Hanging to upright", font=font(44, "SemiBold"), fill=INK)
        d.text((900, 280), "then stay balanced", font=font(32), fill=MUTED)
        if n:
            d.text((900, 440), "At most 40 N m", font=font(44, "SemiBold"), fill=INK)
            d.text((900, 500), "of torque at the elbow", font=font(32), fill=MUTED)
        st.append((t, im))

    def anim(img, t):
        ghost(img, pan, 3.0)
        pan.draw(img, X, min(int(max(0.0, t - s) * 0.6 / SIM.dt), len(X) - 1))
    return st, anim


def g_hard(D, P):
    x0 = dyn.UPRIGHT + np.array([0.02, 0.0, 0.0, 0.0])
    X = rollout(lambda x: np.zeros(len(x)), x0[None], PARAMS, SIM, 6.0)["X"][:, 0]
    pan = Panel(480, 520, 118, "#7a7a7a")
    a, b = P.at("two joints"), P.at("the upright")
    st = []
    for n, t in enumerate((0, a, b)):
        im, d = cv("Why it is hard")
        for i, (h, s) in enumerate((("Two joints, one motor", "the arm is underactuated"), ("Upright is unstable", "without control it falls"))[:n]):
            d.text((900, 220 + 220 * i), h, font=font(44, "SemiBold"), fill=INK)
            d.text((900, 280 + 220 * i), s, font=font(32), fill=MUTED)
        st.append((t, im))

    def anim(img, t):
        pan.draw(img, X, min(int(max(0.0, t - b + 0.9) / SIM.dt), len(X) - 1))
    return st, anim


def diagram(title, e_on, s_on, l_on, note=None):
    im, d = cv(title)
    d.text((132, 168), "far from the goal: one of the two", font=font(28), fill=MUTED)
    box(d, (132, 212, 660, 352), "Energy + PFL", "classical", "#e6effa", BLUE, e_on)
    box(d, (132, 378, 660, 518), "SAC network", "learned", "#fdebe1", ORANGE, s_on)
    d.text((132, 600), "near the goal", font=font(28), fill=MUTED)
    box(d, (132, 644, 660, 784), "LQR", "same for both", "#ecebe6", INK, l_on)
    box(d, (800, 418, 1040, 558), "Switch", "near the goal?", "#ffffff", INK)
    box(d, (1150, 418, 1390, 558), "Acrobot", "elbow torque", "#ffffff", INK)
    arrow(d, [(660, 365), (920, 365), (920, 413)])
    arrow(d, [(660, 714), (920, 714), (920, 563)])
    arrow(d, [(1040, 488), (1145, 488)])
    d.line([(1270, 558), (1270, 850), (84, 850), (84, 714)], fill=MUTED, width=4)
    arrow(d, [(84, 850), (84, 714), (127, 714)], MUTED)
    arrow(d, [(84, 850), (84, 365), (127, 365)], MUTED)
    d.text((880, 806), "state, 50 times per second", font=font(27), fill=MUTED)
    if note:
        para(d, (800, 212), *note)
    return im


def g_structure(D, P):
    t = "Two swing-up laws, one balancing controller"
    return [(0, diagram(t, True, False, False)), (P.at("a deep learning"), diagram(t, True, True, False)),
            (P.at("Near the top"), diagram(t, False, False, True)), (P.at("so we compare"), diagram(t, True, True, False))], None


def g_energy(D, P):
    tr = D.nom[0]
    X = tr["X"][:, 0]
    E = dyn.energy(X, PARAMS) - dyn.upright_energy(PARAMS)
    inside = D.c.lqr_cost(X) < CLASSICAL.switch_level
    a, l = P.at("It pumps"), P.at("Near the top")
    im, d = cv("Classical swing-up: control the energy")
    x0, x1, y0, y1 = 790, 1390, 250, 800
    yv = lambda e: y1 - (e + 55) / 75 * (y1 - y0)  # noqa: E731
    d.text((x0, 172), "energy in the arm, relative to the goal [J]", font=font(27), fill=MUTED)
    for e in (-50, -25, 0):
        d.line((x0, yv(e), x1, yv(e)), fill=RULE if e else INK, width=2 if e else 4)
        d.text((x0 - 62, yv(e) - 17), f"{e}".replace("-", "\u2212"), font=font(26), fill=MUTED)
    d.text((x0 + 250, yv(0) + 16), "enough to reach the top", font=font(29, "SemiBold"), fill=INK)
    d.text((x0, 822), "time", font=font(26), fill=MUTED)
    T = 4.6
    k1 = int(T / SIM.dt)
    xs = x0 + (x1 - x0) * np.arange(k1) / k1
    line = (np.stack([xs, yv(E[:k1])], 1) * 16).astype(np.int32)
    pan = Panel(390, 520, 92, BLUE)
    first = int(inside.argmax()) * SIM.dt
    tmap = lambda t: np.interp(t, [0, a, l, P.dur], [0, 0, first, T])  # noqa: E731

    def anim(img, t):
        k = min(int(tmap(t) / SIM.dt), k1 - 1)
        pan.draw(img, X, k)
        cv2.polylines(img, [line[:max(2, k + 1)].reshape(-1, 1, 2)], False, hex_bgr(BLUE), 6, cv2.LINE_AA, 4)
        on = t >= l
        put_text(img, (290, 160), " LQR " if on else " energy control ", 30, "white" if on else INK, "SemiBold", INK if on else "#dfe9f6", 8)
    return [(0, im)], anim


def g_chatter(D, P):
    u = D.nom[0]["U"][:, 0]
    a, b, c = P.at("First"), P.at("so the motor"), P.at("At five")
    im0, d = cv("What the analysis shows")
    para(d, (72, 230), "Two limits", 72, "Bold", width=1200)
    para(d, (72, 350), "found with a sampled model of the loop and the linearised arm", 34, fill=MUTED, width=1200)
    im, d = cv("Limit 1: the 50 Hz control loop")
    x0, x1, ym, s = 150, 1390, 500, 7.0
    for v in (-40, 0, 40):
        d.line((x0, ym - v * s, x1, ym - v * s), fill=RULE, width=3)
        d.text((72, ym - v * s - 17), f"{v}".replace("-", "\u2212"), font=font(26), fill=MUTED)
    d.text((72, 150), "motor torque [N m], first 2 seconds of a swing-up", font=font(29), fill=MUTED)
    n = 100
    t2 = np.repeat(np.arange(n + 1), 2)[1:-1]
    line = (np.stack([x0 + (x1 - x0) * t2 / n, ym - np.repeat(u[:n], 2) * s], 1) * 16).astype(np.int32)
    s8 = D.sup["S8_sampling"]
    im2, _ = cv("Limit 1: the 50 Hz control loop")
    fig, ax = fig_px(1300, 760)
    v = [s8["0.02"]["effort_mean"], s8["0.002"]["effort_mean"]]
    ax.bar([0, 1], v, color=[BLUE, BLUE], width=0.5)
    for i, z in enumerate(v):
        ax.text(i, z + 45, f"{z:.0f}", ha="center", fontsize=36, fontweight="semibold", color=INK)
    ax.set(xticks=(0, 1), xlim=(-0.6, 1.6), ylim=(0, 3400), yticks=[])
    ax.set_xticklabels(["50 Hz", "500 Hz"], fontsize=30)
    ax.spines["left"].set_visible(False)
    ax.set_title("control effort, same gains [N\u00b2m\u00b2s]", fontsize=25, loc="left", color=MUTED, pad=18)
    fig.tight_layout()
    paste_fig(im2, fig, (72, 140))

    def anim(img, t):
        if a <= t < c:
            k = int(np.interp(t, [a, b + 1.2], [2, len(line)]))
            cv2.polylines(img, [line[:k].reshape(-1, 1, 2)], False, hex_bgr(BLUE), 4, cv2.LINE_AA, 4)
    return [(0, im0), (a, im), (c, im2)], anim


def mass_chart(D, title, tuned, grey, size=(1310, 760)):
    im, _ = cv(title)
    fig, ax = fig_px(*size)
    R = D.res["E2_mismatch"]
    x = [float(k) for k in R]
    if grey:
        ax.axvspan(0.55, D.sup["S1_mismatch"]["stable_range"][0], color="#d3d0c8", lw=0)
        ax.text(0.75, 5, "below 65%:\nLQR unstable", fontsize=26, color=INK, va="bottom", fontweight="semibold")
    ax.plot(x, [100 * v["classical"]["success_rate"] for v in R.values()], "o-", color=BLUE, lw=5, ms=13, label="Energy+LQR")
    if tuned:
        ax.plot(x, [100 * v["success_rate"] for v in D.sup["S3_tuned"]["E2"].values()], "o--", color=BLUE, mfc=BG, mew=3.5, lw=5, ms=13, label="Energy+LQR, retuned")
    ax.plot(x, [100 * v["sac_mean"]["success_rate"] for v in R.values()], "s-", color=ORANGE, lw=5, ms=13, label="SAC+LQR")
    ax.set(xlim=(0.55, 1.45), ylim=(-3, 104), xticks=x)
    ax.tick_params(labelsize=25)
    ax.set_xlabel("real mass of link 2 / expected mass", fontsize=26, labelpad=10)
    ax.set_ylabel("success [%]", fontsize=26)
    ax.legend(loc="lower right", fontsize=25, bbox_to_anchor=(1.0, 0.03))
    fig.tight_layout()
    paste_fig(im, fig, (64, 140))
    return im


def g_lqr_limit(D, P):
    t = "Limit 2: the shared LQR"
    im0, d = cv(t)
    para(d, (72, 230), "The balancing controller is designed for one mass", 56, "Bold", width=1250)
    para(d, (72, 400), "With a much lighter link, its own feedback makes the upright position unstable.", 36, fill=MUTED, width=1200)
    return [(0, im0), (P.at("less than"), mass_chart(D, t, False, True))], None


def g_network(D, P):
    r, o = P.at("It reads"), P.at("and outputs")
    ins = ["shoulder angle", "elbow angle", "shoulder speed", "elbow speed"]

    def draw(n):
        im, d = cv("Learned swing-up: soft actor-critic")
        L = [[(470, 250 + 150 * i) for i in range(4)], [(690, 205 + 108 * i) for i in range(6)],
             [(910, 205 + 108 * i) for i in range(6)], [(1130, 475)]]
        for A, B in zip(L[:-1], L[1:]):
            for p in A:
                for q in B:
                    d.line((*p, *q), fill="#dedbd3", width=2)
        for i, col in enumerate(L):
            on = (i in (1, 2)) or (i == 0 and n >= 1) or (i == 3 and n >= 2)
            for (x, y) in col:
                d.ellipse((x - 23, y - 23, x + 23, y + 23), fill=ORANGE if on else "#efeee9", outline=ORANGE if on else "#bdbab2", width=3)
        f = font(31, "SemiBold")
        for s, (x, y) in zip(ins, L[0]):
            d.text((x - 45 - f.getlength(s), y - 20), s, font=f, fill=INK if n >= 1 else "#a5a29b")
        d.text((1172, 455), "motor torque", font=f, fill=INK if n >= 2 else "#a5a29b")
        d.text((666, 800), "two layers of 256 units", font=font(29), fill=MUTED)
        return im
    return [(0, draw(0)), (r, draw(1)), (o, draw(2))], None


def g_training(D, P):
    logs = [json.loads(p.read_text()) for p in sorted((RESULTS / "logs").glob("train_seed*.json"))]
    x, Y = np.array(logs[0]["steps"]) / 1e3, 100 * np.array([c["eval_success"] for c in logs])
    c, b, f5 = P.at("Every step"), P.at("and reaching"), P.at("We trained")
    st = []
    for n, t in enumerate((0, c, b)):
        im, d = cv("Learning by trial and error")
        rows = [("Try a torque", "in the simulator, 50 times per second", INK), ("Not upright", "costs points at every step", INK), ("Upright", "gives a bonus", INK)]
        for i, (h, s, col) in enumerate(rows[:n + 1]):
            d.text((160, 230 + 205 * i), h, font=font(56, "Bold"), fill=col)
            d.text((160, 306 + 205 * i), s, font=font(35), fill=MUTED)
            d.rectangle((112, 238 + 205 * i, 122, 350 + 205 * i), fill=ORANGE)
        st.append((t, im))
    im, d = cv("Five networks, about one hour each")
    fig, ax = fig_px(1310, 760)
    ax.set(xlim=(0, 150), ylim=(-3, 104))
    ax.fill_between(x, Y.min(0), Y.max(0), color=ORANGE, alpha=0.2, lw=0, label="range over the 5 networks")
    ax.plot(x, Y.mean(0), color=ORANGE, lw=6, label="mean")
    ax.tick_params(labelsize=25)
    ax.set_xlabel("training steps [thousand]", fontsize=26, labelpad=10)
    ax.set_ylabel("success in validation [%]", fontsize=26)
    ax.legend(loc="lower right", fontsize=25)
    fig.tight_layout()
    paste_fig(im, fig, (64, 140))
    st.append((f5, im))
    return st, None


def g_duel(D, P):
    im, d = cv("The hand-over to the LQR")
    cols = [(390, BLUE, "Energy+LQR"), (1060, ORANGE, "SAC+LQR")]
    trs = D.nom
    ins = [D.c.lqr_cost(tr["X"][:, 0]) < CLASSICAL.switch_level for tr in trs]
    i0 = int(ins[0].argmax())
    out = i0 + int((~ins[0][i0:]).argmax())
    back = out + int(ins[0][out:].argmax())
    dt = SIM.dt
    r, one, but, sl, nev = P.at("Both arms"), P.at("one point"), P.at("But the"), P.at("slips out"), P.at("and the learned")
    tmap = lambda t: np.interp(t, [0, one, sl, nev, P.dur], [0, i0 * dt, out * dt, back * dt, 5.0])  # noqa: E731
    T, bw = 5.0, 560
    for cx, c, name in cols:
        d.text((cx - 280, 150), name, font=font(40, "SemiBold"), fill=INK)
        d.rectangle((cx - 280, 204, cx - 160, 210), fill=c)
        d.text((cx - 280, 762), "in the LQR region", font=font(27), fill=MUTED)
        d.rounded_rectangle((cx - 280, 806, cx - 280 + bw, 850), 6, fill="#e9e7e1")
        d.text((cx - 280, 858), "0 s", font=font(24), fill=MUTED)
        d.text((cx - 280 + bw - 40, 858), "5 s", font=font(24), fill=MUTED)
    pans = [Panel(cx, 485, 84, c) for cx, c, _ in cols]

    def anim(img, t):
        s = tmap(t)
        k = min(int(s / dt), len(trs[0]["X"]) - 1)
        for (cx, c, _), pan, tr, inside in zip(cols, pans, trs, ins):
            pan.draw(img, tr["X"][:, 0], k)
            on = bool(inside[k])
            put_text(img, (cx + 60, 152), " LQR active " if on else " swing-up ", 28, "white" if on else INK, "SemiBold", INK if on else "#e4e2dc", 8)
            xa = cx - 280
            for j in range(min(k + 1, int(T / dt))):
                if inside[j]:
                    cv2.rectangle(img, (int(xa + bw * j * dt / T), 808), (int(xa + bw * (j + 1) * dt / T), 848), hex_bgr(c), -1)
            q = int(xa + bw * min(s, T) / T)
            cv2.line(img, (q, 798), (q, 858), hex_bgr(INK), 4, cv2.LINE_AA)
        put_text(img, (1230, 66), f"t = {s:4.2f} s", 34, INK, "Medium")
    return [(0, im)], anim


def bars(im, xy, size, title, vals, fmt, top, labels=("Energy+LQR", "SAC+LQR"), cols=(BLUE, ORANGE)):
    fig, ax = fig_px(*size)
    ax.bar(range(len(vals)), vals, color=cols, width=0.56)
    for i, v in enumerate(vals):
        ax.text(i, v + top * 0.015, fmt.format(v), ha="center", fontsize=36, fontweight="semibold", color=INK)
    ax.set(ylim=(0, top), xticks=range(len(vals)), xlim=(-0.6, len(vals) - 0.4), yticks=[])
    ax.set_xticklabels(labels, fontsize=26)
    ax.spines["left"].set_visible(False)
    ax.set_title(title, fontsize=28, loc="left", pad=18, color=INK)
    fig.tight_layout()
    paste_fig(im, fig, xy)


def g_nominal(D, P):
    e = D.res["E1_nominal"]
    st = []
    for n, t in enumerate((0, P.at("SAC was"))):
        im, _ = cv("Results from 50 starting states")
        bars(im, (64, 150), (640, 740), "Success [%]", [100 * e["classical"]["success_rate"], 100 * e["sac_mean"]["success_rate"]], "{:.0f}", 114)
        if n:
            bars(im, (740, 150), (640, 740), "Time to upright [s]", [e["classical"]["t_up_mean"], e["sac_mean"]["t_up_mean"]], "{:.1f}", 5.2)
        st.append((t, im))
    return st, None


def g_robust(D, P):
    im, _ = cv("Sensor noise")
    fig, ax = fig_px(1310, 760)
    R, S3 = D.res["E3_noise"], D.sup["S3_tuned"]["E3"]
    z = [1e3 * float(k) for k in R]
    ax.plot(z, [100 * v["classical"]["success_rate"] for v in R.values()], "o-", color=BLUE, lw=9, ms=17, label="Energy+LQR")
    ax.plot(z, [100 * v["sac_mean"]["success_rate"] for v in R.values()], "s-", color=ORANGE, lw=4, ms=10, label="SAC+LQR")
    ax.set(xlim=(-0.4, 10.4), ylim=(-3, 106))
    ax.tick_params(labelsize=25)
    ax.set_xlabel("sensor noise [0.001 rad, rad/s]", fontsize=26, labelpad=10)
    ax.set_ylabel("success [%]", fontsize=26)
    ax.legend(loc="lower left", fontsize=25)
    fig.tight_layout()
    paste_fig(im, fig, (64, 140))
    t = "Wrong link mass"
    return [(0, mass_chart(D, t, False, False)), (P.at("But after"), mass_chart(D, t, True, False)), (P.at("Strong"), im)], None


def g_sota(D, P):
    f, tr = D.sup["S7_converged_fraction"], None
    e = [D.res["E1_nominal"]["sac_mean"]["effort_mean"], D.sup["S5_trajopt"]["E1"]["effort_mean"]]
    im0, d = cv("The classical state of the art")
    para(d, (72, 230), "Trajectory optimisation", 72, "Bold", width=1250)
    para(d, (72, 345), "Plan the best motion offline, then track it with feedback.", 38, fill=MUTED, width=1250)
    im1, _ = cv("Trajectory optimisation: effort")
    bars(im1, (64, 150), (1310, 740), "control effort, nominal swing-up [N\u00b2m\u00b2s]", e, "{:.0f}", 950, ("SAC+LQR", "Trajectory optimisation"), (ORANGE, AQUA))
    im2, d = cv("Which starting positions reach the goal?")
    for i, (name, key, col, lab) in enumerate((("SAC+LQR", "sac2", ORANGE, f"{100 * f['sac2']:.0f}% (worst network)"),
                                               ("Trajectory optimisation", "trajopt", AQUA, f"{100 * f['trajopt']:.0f}%"))):
        X = 72 + 670 * i
        d.text((X, 150), name, font=font(36, "SemiBold"), fill=INK)
        d.rectangle((X, 200, X + 110, 206), fill=col)
        fig, ax = fig_px(640, 560)
        ax.imshow(D.maps[f"map_{key}"].astype(float), origin="lower", extent=[-np.pi, np.pi] * 2,
                  cmap=mv.ListedColormap(["#ebe9e3", "#3a3a3a"]), vmin=0, vmax=1, interpolation="nearest", aspect="auto")
        ax.grid(False)
        ax.set(xticks=(-3, 0, 3), yticks=(-3, 0, 3))
        style(ax, "shoulder from upright [rad]", "elbow [rad]")
        fig.tight_layout()
        paste_fig(im2, fig, (X - 16, 220))
        d.text((X, 792), lab, font=font(42, "SemiBold"), fill=INK)
    d.text((72, 856), "dark: the arm ends upright", font=font(27), fill=MUTED)
    return [(0, im0), (P.at("needs ten"), im1), (P.at("but works"), im2)], None


def g_summary(D, P):
    rows = [("SAC+LQR", ORANGE, "when the robot must recover from anywhere"),
            ("Energy+LQR", BLUE, "simpler, and it needs no training")]
    st = []
    for n, t in enumerate((0, P.at("The classical"), P.at("Our study"))):
        im, d = cv("What we conclude")
        for i, (h, col, s) in enumerate(rows[:n + 1]):
            y = 200 + 200 * i
            d.rectangle((72, y, 84, y + 136), fill=col)
            d.text((122, y), h, font=font(56, "Bold"), fill=INK)
            d.text((122, y + 82), s, font=font(37), fill=MUTED)
        if n == 2:
            d.line((72, 620, 1390, 620), fill=RULE, width=3)
            d.text((72, 660), "Simulation only", font=font(50, "Bold"), fill=INK)
            d.text((72, 734), "next step: test on real hardware", font=font(37), fill=MUTED)
        st.append((t, im))
    return st, None


GRAPHICS = {"Dahayu": [g_robot, g_task, g_hard, g_structure], "Miftah": [g_energy, g_chatter, g_lqr_limit],
            "Nashwa": [g_network, g_training, g_duel], "Davin": [g_nominal, g_robust, g_sota, g_summary]}
# phrase at which the presenter moves from full screen to the side (first paragraph)
TO_SIDE = {"Dahayu": "a robot arm", "Miftah": "It pumps", "Nashwa": "trained with", "Davin": "The classical"}


# ---------------------------------------------------------------- composition
def caption_strip(text):
    im = Image.new("RGB", (W, H - CAP_Y), INK)
    d, f = ImageDraw.Draw(im), font(42, "Medium")
    ln = wrap(text, f, 1760)
    if len(ln) == 2:
        w = text.split()
        c = min(range(1, len(w)), key=lambda i: abs(f.getlength(" ".join(w[:i])) - f.getlength(" ".join(w[i:]))))
        ln = [" ".join(w[:c]), " ".join(w[c:])]
    y = (H - CAP_Y - 54 * len(ln)) / 2 - 2
    for s in ln:
        d.text(((W - f.getlength(s)) / 2, y), s, font=f, fill="white")
        y += 54
    return bgr(im)


def lower_third(who):
    name, nim, role, _ = PEOPLE[who]
    f1, f2 = font(46, "Bold"), font(31, "Medium")
    w = int(max(f1.getlength(name), f2.getlength(f"{nim}  \u00b7  {role}"))) + 90
    im = Image.new("RGB", (w, 138), BG)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 12, 138), fill=ORANGE)
    d.text((42, 18), name, font=f1, fill=INK)
    d.text((42, 82), f"{nim}  \u00b7  {role}", font=f2, fill=MUTED)
    return bgr(im)


def side_label(img, who):
    name, _, role, _ = PEOPLE[who]
    x, y = SIDE[0], SIDE[1] + SIDE[3] + 18
    f = 30 if font(30, "SemiBold").getlength(name) <= SIDE[2] else 27
    put_text(img, (x, y), name, f, INK, "SemiBold")
    put_text(img, (x, y + 42), role, 25, MUTED, "Regular")


MASK = None


def put_face(img, face, who, a):
    """a = 1 full screen, a = 0 side column; only crop and scale."""
    global MASK
    dst = [int(round(f * a + s * (1 - a))) for f, s in zip(FULL, SIDE)]
    x, y, w, h = dst
    ws = SRC_H * SIDE[2] / SIDE[3]
    sw = SRC_W * a + ws * (1 - a)
    sh = sw * h / w
    if sh > SRC_H:
        sw, sh = SRC_H * w / h, SRC_H
    cx = np.clip((SRC_W / 2) * a + PEOPLE[who][3] * (1 - a), sw / 2, SRC_W - sw / 2)
    M = np.array([[sw / w, 0, cx - sw / 2], [0, sh / h, 0]], np.float32)
    out = cv2.warpAffine(face, M, (w, h), flags=cv2.INTER_CUBIC | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)
    if a == 0:
        if MASK is None:
            m = Image.new("L", (w * 4, h * 4), 0)
            ImageDraw.Draw(m).rounded_rectangle((0, 0, w * 4 - 1, h * 4 - 1), 72, fill=255)
            m = np.asarray(m.resize((w, h), Image.LANCZOS))
            MASK = cv2.merge([m, m, m]).astype(np.uint16)
        roi = img[y:y + h, x:x + w]
        img[y:y + h, x:x + w] = ((out.astype(np.uint16) * MASK + roi.astype(np.uint16) * (255 - MASK)) // 255).astype(np.uint8)
    else:
        img[y:y + h, x:x + w] = out


class Segment:
    def __init__(self, D, P):
        self.P = P
        self.states, self.anim = GRAPHICS[P.who][P.k](D, P)
        self.states = [(t, bgr(im)) for t, im in self.states]
        for _, im in self.states:
            side_label(im, P.who)
        self.caps = [(t, caption_strip(c)) for t, c in P.caps]
        self.lt = lower_third(P.who)
        self.side_at = P.at(TO_SIDE[P.who]) - 0.25 if P.k == 0 else None
        self.full_at = P.at("Thank you") - 0.55 if P.who == "Davin" and P.k == 3 else None

    def amount(self, t):
        if self.side_at is not None:
            return 1 - ease((t - self.side_at) / 0.6)
        if self.full_at is not None:
            return ease((t - self.full_at) / 0.6)
        return 0.0

    def frame(self, t, face):
        a = float(self.amount(t))
        i = max(j for j, (s, _) in enumerate(self.states) if t >= s or j == 0)
        img = self.states[i][1]
        q = (t - self.states[i][0]) / 0.25
        if i and q < 1:
            img = cv2.addWeighted(img, q, self.states[i - 1][1], 1 - q, 0)
        else:
            img = img.copy()
        if self.anim and a < 1:
            self.anim(img, t)
        put_face(img, face, self.P.who, a)
        if a > 0.75:
            z = min(1.0, (a - 0.75) * 4) * (ease(t / 0.4) if self.side_at is not None else 1)
            if self.full_at is None:
                h, w = self.lt.shape[:2]
                roi = img[760:760 + h, 72:72 + w]
                cv2.addWeighted(self.lt, float(z), roi, 1 - float(z), 0, roi)
        j = max((j for j, (s, _) in enumerate(self.caps) if t >= s), default=0)
        img[CAP_Y:] = self.caps[j][1]
        return img


def face_stream(who, t0, n):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-ss", f"{t0:.3f}", "-i", str(RAW / f"{who}.mp4"), "-an", "-vf", f"fps={FPS}",
                          "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], stdout=subprocess.PIPE)
    last = None
    for _ in range(n):
        b = p.stdout.read(SRC_W * SRC_H * 3)
        if len(b) == SRC_W * SRC_H * 3:
            last = np.frombuffer(b, np.uint8).reshape(SRC_H, SRC_W, 3)
        yield last
    p.stdout.close()
    p.kill()
    p.wait()


def title_card(D):
    im, d = canvas()
    y = para(d, (96, 190), "Swinging up and balancing an acrobot", 78, "Bold", width=1040, gap=1.2)
    y = para(d, (96, y + 26), "Energy-based control with LQR vs. soft actor-critic", 42, "Medium", MUTED, 960)
    y += 70
    for n, nim, _, _ in PEOPLE.values():
        d.text((96, y), n, font=font(33, "Medium"), fill=INK)
        d.text((640, y), nim, font=font(33), fill=MUTED)
        y += 50
    d.text((96, y + 34), "EL4033 Robotics, Institut Teknologi Bandung, 2026", font=font(31), fill=MUTED)
    base, X, pan = bgr(im), D.nom[1]["X"][:, 0], Panel(1480, 540, 132, ORANGE)

    def f(t):
        img = base.copy()
        pan.draw(img, X, min(int(t * 0.85 / SIM.dt), len(X) - 1))
        return img
    return f


def end_card():
    im, d = canvas()
    para(d, (96, 300), "Use of generative AI", 64, "Bold", width=1600)
    para(d, (96, 420), "Code, supplementary analysis, graphics, script, and video editing were produced with Claude (Anthropic). "
         "The presenters recorded their own parts. The full declaration is in the report.", 38, fill=MUTED, width=1600, gap=1.45)
    b = bgr(im)
    return lambda t: b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stills")
    a = ap.parse_args()
    D, paras = mv.Data(), load_paras()
    segs = [Segment(D, p) for p in paras]
    TITLE, END = 3.6, 5.0
    total = TITLE + sum(s.P.dur for s in segs) + END
    print(f"total {total:.1f} s = {int(total // 60)}:{total % 60:04.1f}")
    if a.stills:
        out = Path(a.stills)
        out.mkdir(parents=True, exist_ok=True)
        q = [cv2.IMWRITE_JPEG_QUALITY, 90]
        cv2.imwrite(str(out / "00_title.jpg"), title_card(D)(3.0), q)
        cv2.imwrite(str(out / "99_end.jpg"), end_card()(0), q)
        for i, s in enumerate(segs):
            ts = sorted({1.0} | {min(t + 1.6, s.P.dur - 0.1) for t, _ in s.states})
            if s.full_at:
                ts.append(s.P.dur - 0.3)
            for t in ts:
                face = next(face_stream(s.P.who, s.P.t0 + t, 1))
                cv2.imwrite(str(out / f"{i + 1:02d}_{s.P.who}{s.P.k + 1}_{t:04.1f}.jpg"), s.frame(t, face), q)
        return
    build = HERE / "build_presentation"
    build.mkdir(exist_ok=True)
    # audio: cut from the cleaned tracks with short fades, silence under the cards
    sr, aud = 48000, [np.zeros(int(TITLE * 48000), np.float32)]
    tracks = {w: np.frombuffer((RAW / f"{w}.f32").read_bytes(), np.float32) for w in SCRIPT}
    for s in segs:
        n = int(round(s.P.dur * sr))
        x = tracks[s.P.who][int(round(s.P.t0 * sr)):][:n]
        x = np.pad(x, (0, n - len(x))).copy()
        k = int(0.06 * sr)
        x[:k] *= np.linspace(0, 1, k)
        x[-k:] *= np.linspace(1, 0, k)
        aud.append(x)
    aud.append(np.zeros(int(END * sr), np.float32))
    np.concatenate(aud).astype(np.float32).tofile(build / "audio.f32")
    tmp = build / "video.part.mp4"
    enc = subprocess.Popen(["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-",
                            "-f", "f32le", "-ar", str(sr), "-ac", "1", "-i", str(build / "audio.f32"),
                            "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p", "-c:v", "libx264", "-crf", "19", "-preset", "veryfast",
                            "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                            "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    prev = None

    def emit(gen, n, fade):
        nonlocal prev
        old = prev
        for i, img in enumerate(gen):
            if old is not None and i < fade:
                img = cv2.addWeighted(img, (i + 1) / (fade + 1), old, 1 - (i + 1) / (fade + 1), 0)
            enc.stdin.write(cv2.cvtColor(img, cv2.COLOR_BGR2RGB).tobytes())
            prev = img
        return n

    tc, ec = title_card(D), end_card()
    emit((tc(i / FPS) for i in range(int(round(TITLE * FPS)))), 0, 0)
    srt, t, n = [], TITLE, 1
    for s in segs:
        m = int(round(s.P.dur * FPS))
        emit((s.frame(i / FPS, f) for i, f in enumerate(face_stream(s.P.who, s.P.t0, m))), m, 9 if s.P.k == 0 else 5)
        for (a0, c), (a1, _) in zip(s.P.caps, s.P.caps[1:] + [(s.P.dur, "")]):
            srt.append(f"{n}\n{mv.stamp(t + max(a0, 0))} --> {mv.stamp(t + a1 - 0.03)}\n{c}\n")
            n += 1
        t += s.P.dur
        print("done", s.P.who, s.P.k + 1, f"{t:.1f}", flush=True)
    emit((ec(0) for _ in range(int(round(END * FPS)))), 0, 9)
    enc.stdin.close()
    if enc.wait():
        raise SystemExit("ffmpeg failed")
    tmp.rename(HERE / "acrobot_presentation.mp4")
    (HERE / "presentation.srt").write_text("\n".join(srt), encoding="utf-8")


if __name__ == "__main__":
    main()
