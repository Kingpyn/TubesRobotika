"""Train SAC agents (one per seed, in parallel processes).

Usage:
    python scripts/train_sac.py                 # full: 5 seeds x 150k steps
    python scripts/train_sac.py --fast          # quick: 3 seeds x 60k steps
    python scripts/train_sac.py --seeds 0 1 --steps 50000 --workers 2
Outputs:
    results/models/sac_seed<k>.pt       best checkpoint of each seed
    results/logs/train_seed<k>.json     learning curve of each seed
    results/logs/train_seed<k>.log      text log
"""
import argparse
import json
import multiprocessing as mp
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from acrobot.config import EXP, FAST, PARAMS, RESULTS, SAC, SIM  # noqa: E402


def _train_one(args):
    seed, steps = args
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from acrobot.classical import EnergyLQRController
    from acrobot.config import CLASSICAL
    from acrobot.env import AcrobotEnv, observe
    from acrobot.evaluate import initial_states, metrics, rollout
    from acrobot.sac import train

    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    (RESULTS / "logs").mkdir(parents=True, exist_ok=True)
    log_path = RESULTS / "logs" / f"train_seed{seed}.log"
    logf = open(log_path, "w")

    def log(msg):
        print(msg, flush=True)
        logf.write(msg + "\n")
        logf.flush()

    lqr = EnergyLQRController(PARAMS, CLASSICAL, SIM)      # only its LQR part is used
    capture = lambda x: lqr.lqr_cost(x) < CLASSICAL.switch_level  # noqa: E731
    env = AcrobotEnv(PARAMS, SIM, EXP, lqr, seed=seed, random_start_prob=SAC.random_start_prob)
    x0 = initial_states(SAC.eval_episodes, EXP, seed=10_000 + seed)

    def eval_fn(policy):
        def ctrl(x):   # SAC outside the capture region, LQR inside (same as deployment)
            u = policy(observe(x))[..., 0] * SIM.u_max
            return np.where(capture(x), lqr.balance(x), u)
        tr = rollout(ctrl, x0, PARAMS, SIM, SIM.episode_time, exp=EXP)
        m = metrics(tr, SIM, EXP)
        return float(np.mean(m["return"])), float(np.mean(m["success"]))

    curve = train(env, eval_fn, SAC, seed, steps,
                  RESULTS / "models" / f"sac_seed{seed}.pt", log=log)
    curve["seed"] = seed
    with open(RESULTS / "logs" / f"train_seed{seed}.json", "w") as f:
        json.dump(curve, f, indent=1)
    logf.close()
    return seed, curve["train_time_s"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fast", action="store_true", help="3 seeds x 60k steps")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None,
                    help="parallel processes (default: number of seeds, max CPU cores - 1)")
    a = ap.parse_args(argv)
    seeds = a.seeds if a.seeds else list(FAST.seeds if a.fast else SAC.seeds)
    steps = a.steps if a.steps else (FAST.total_steps if a.fast else SAC.total_steps)
    workers = a.workers or max(1, min(len(seeds), (os.cpu_count() or 2) - 1))
    print(f"Training SAC: seeds={seeds}, steps={steps}, parallel workers={workers}")
    jobs = [(s, steps) for s in seeds]
    if workers == 1:
        out = [_train_one(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as pool:
            out = pool.map(_train_one, jobs)
    for seed, t in out:
        print(f"seed {seed}: finished in {t/60:.1f} min")


if __name__ == "__main__":
    main()
