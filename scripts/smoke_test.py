"""Quick installation check (~1-2 minutes). Run this first.

Checks: package imports, dynamics (energy conservation without input/friction),
LQR design, classical swing-up on a few trials, a tiny SAC training run, and
that figures can be saved.
"""
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def step(msg):
    print(f"[ .. ] {msg}", flush=True)


def ok(msg):
    print(f"[ OK ] {msg}", flush=True)


def main():
    t0 = time.time()
    step("importing packages")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import scipy
    import torch
    ok(f"python {sys.version.split()[0]}, numpy {np.__version__}, scipy {scipy.__version__}, "
       f"torch {torch.__version__}, matplotlib {matplotlib.__version__}")

    from acrobot import dynamics as dyn
    from acrobot.classical import EnergyLQRController
    from acrobot.config import CLASSICAL, EXP, PARAMS, SAC, SIM
    from acrobot.env import AcrobotEnv
    from acrobot.evaluate import initial_states, metrics, rollout
    from acrobot.sac import SACPolicy, train

    step("energy conservation of the simulator (no friction, no input)")
    p0 = replace(PARAMS, b1=0.0, b2=0.0)
    x = np.array([1.0, -0.5, 0.0, 0.0])
    E0 = dyn.energy(x, p0)
    for _ in range(500):
        x = dyn.rk4_step(x, 0.0, p0, SIM.dt, SIM.substeps)
    drift = abs(dyn.energy(x, p0) - E0)
    assert drift < 1e-3, f"energy drift too large: {drift}"
    ok(f"energy drift after 10 s = {drift:.2e} J")

    step("LQR design at the upright equilibrium")
    c = EnergyLQRController(PARAMS, CLASSICAL, SIM)
    eig = np.linalg.eigvals(c.A - c.B @ c.K)
    assert np.all(eig.real < 0)
    ok(f"K = {np.round(c.K.ravel(), 1)}, closed-loop eigenvalues stable")

    step("classical swing-up on 10 trials")
    tr = rollout(c, initial_states(10, EXP, 0), PARAMS, SIM, SIM.episode_time)
    m = metrics(tr, SIM, EXP)
    ok(f"success {100*m['success'].mean():.0f}% (expected around 80-100%)")

    step("tiny SAC training run (3000 steps, only checks that training works)")
    tiny = replace(SAC, start_steps=500, eval_every=1500)
    env = AcrobotEnv(PARAMS, SIM, EXP, c, seed=0)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "tiny.pt"
        curve = train(env, lambda pol: (0.0, 0.0), tiny, 0, 3000, path, log=lambda s: None)
        pol = SACPolicy(path, SIM.u_max, balance=c)
        u = pol(np.zeros((2, 4)))
        assert u.shape == (2,)
        ok(f"SAC trained {3000} steps in {curve['train_time_s']:.1f} s "
           f"(~{curve['train_time_s']/3000*1e3:.1f} ms/step)")
        est = curve["train_time_s"] / 3000 * SAC.total_steps / 60
        print(f"       -> full training estimate: about {est:.0f} min per seed "
              f"(seeds run in parallel)")

    step("saving a figure")
    with tempfile.TemporaryDirectory() as d:
        fig, ax = plt.subplots()
        ax.plot([0, 1], [0, 1])
        fig.savefig(Path(d) / "x.pdf")
        plt.close(fig)
    ok("matplotlib can write PDF")

    try:
        import imageio_ffmpeg
        imageio_ffmpeg.get_ffmpeg_exe()
        ok("ffmpeg available (animations will be MP4)")
    except Exception:
        print("[WARN] imageio-ffmpeg not found: animations will be saved as GIF")

    print(f"\nALL CHECKS PASSED in {time.time()-t0:.0f} s. Next: python run_all.py")


if __name__ == "__main__":
    main()
