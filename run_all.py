"""Run the whole study with one command.

    python run_all.py            # full study (5 seeds x 150k steps, 50 trials per test)
    python run_all.py --fast     # quicker version (3 seeds x 60k steps, 20 trials)
    python run_all.py --skip-training   # reuse models already in results/models

Steps: train SAC -> experiments -> supplementary analysis -> figures -> animations -> results.zip
"""
import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PY = sys.executable


def run(args, title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70, flush=True)
    t0 = time.time()
    r = subprocess.run([PY] + args, cwd=ROOT)
    if r.returncode != 0:
        print(f"\nFAILED: {title}. See the error above and the troubleshooting table in README.md.")
        sys.exit(r.returncode)
    print(f"-- done in {(time.time()-t0)/60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--skip-training", action="store_true")
    a = ap.parse_args()
    fast = ["--fast"] if a.fast else []
    t0 = time.time()
    if not a.skip_training:
        run(["scripts/train_sac.py"] + fast, "1/5  Training SAC (longest step)")
    run(["scripts/run_experiments.py"] + fast, "2/5  Experiments E1-E5 + analysis")
    run(["scripts/run_supplementary.py"], "3/5  Supplementary analysis (gain sweep, TrajOpt reference, ...)")
    run(["scripts/make_figures.py"], "4/5  Figures")
    run(["scripts/make_report_figures.py"], "4/5  Report figures")
    run(["scripts/make_animation.py"], "5/5  Animations")
    zip_path = shutil.make_archive(str(ROOT / "results"), "zip", ROOT, "results")
    print("\n" + "=" * 70)
    print(f"ALL DONE in {(time.time()-t0)/60:.1f} min")
    print(f"Results archive: {zip_path}")
    print((ROOT / "results" / "summary.txt").read_text())


if __name__ == "__main__":
    main()
