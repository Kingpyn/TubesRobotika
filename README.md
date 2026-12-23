# Acrobot Swing-Up and Balance: Energy-Based Control + LQR vs. Soft Actor-Critic

EL4033 Robotics project (2026/2027-I). This repository compares a **classical** controller
and a **deep-reinforcement-learning** controller on the same problem: swinging a two-link
**underactuated acrobot** (only the elbow has a motor) from the hanging position to the
upright position and balancing it there, with a torque limit.

| | Classical | Deep learning |
|---|---|---|
| Swing-up | Energy shaping + collocated partial feedback linearisation (Spong, 1995), default gains of the Drake simulator | Soft Actor-Critic policy (Haarnoja et al., 2018), trained in the nominal simulator |
| Balance | LQR inside the capture region x̃ᵀSx̃ < 1000 | the same LQR and the same switching rule |
| Needs a model? | Yes, for the swing-up law and the LQR | A simulator for training (150k steps per seed); the LQR uses the linearised model |
| Guarantees | LQR locally exponentially stable, sampled ROA estimate; no proof for the saturated, sampled swing-up law | LQR as on the left; none for the learned swing-up |

The deep-learning approach is *a learned policy inside a classical pipeline*. Sharing the
balancing stage keeps the comparison on the swing-up strategy.

Two further controllers serve as controls on the comparison: the classical law with
**retuned gains** (48-point grid search) and a **trajectory-optimisation + TVLQR**
reference that represents the classical state of the art.

### Main results

| Nominal swing-up, 50 initial states | Energy+LQR | Energy+LQR (tuned) | SAC+LQR (5 seeds) | TrajOpt+TVLQR |
|---|---|---|---|---|
| Success | 98% | 100% | 100 ± 0% | 100% |
| Time to upright | 4.50 s | 4.08 s | 3.09 ± 0.21 s | 2.96 s |
| Control effort ∫u²dt | 2984 | 1410 | 837 ± 39 | 81 |
| Success at m2 × 0.8 / × 1.4 | 40% / 68% | 100% / 86% | 100% / 97.6% | 100% / 86% |
| Converging start configurations | 86% | 80% | 97 to 100% | 21% |

![Robustness](report/figures/robustness.png)

**Group members:** Dahayu Aqila Suseno (13223030), Miftah Fauzaan Maryono (13223041),
Nashwa Rahmadian Prastika (13223085), Davin Gunawan (13223092).

Report: [`report/main.pdf`](report/main.pdf) · Video: https://youtu.be/BHJCWPIHWZk

---

## 1. Environment setup (Windows 11, also works on Linux/macOS)

Requirements: **Python 3.10–3.13** (64-bit) and about 1.5 GB of free disk space
(PyTorch). No GPU, ROS, Gazebo or MATLAB is needed.

```bat
:: 1) open "Command Prompt" in this folder (type cmd in the Explorer address bar)
python --version

:: 2) create and activate a virtual environment
python -m venv venv
venv\Scripts\activate

:: 3) install the dependencies (CPU-only PyTorch is enough)
pip install -r requirements.txt
```

On Linux/macOS use `source venv/bin/activate` instead of `venv\Scripts\activate`.

**Fastest way on Windows:** double-click `RUN_ME.bat`. It creates the virtual environment,
installs the packages, runs the smoke test and then the complete study.

## 2. Running (manually)

```bat
python scripts\smoke_test.py      :: 1-2 min, checks that everything works
python run_all.py                 :: the complete study
```

`run_all.py` runs five steps and finally creates `results.zip`:

| Step | Script | Time |
|---|---|---|
| 1. Train SAC, 5 seeds in parallel | `scripts/train_sac.py` | about 1 h (59 min per seed on our laptop) |
| 2. Experiments E1-E5 + analysis | `scripts/run_experiments.py` | 3-6 min |
| 3. Supplementary analysis S1-S8 | `scripts/run_supplementary.py` | 2-5 min |
| 4. Figures (PDF + PNG) | `scripts/make_figures.py`, `scripts/make_report_figures.py` | < 1 min |
| 5. Animations (MP4) | `scripts/make_animation.py` | 1-2 min |

**Reproduce the paper without training.** The trained actors and all results are in this
repository. `python run_all.py --skip-training` repeats every experiment from them.
`python scripts/run_supplementary.py` alone needs no PyTorch.

Options:

* `python run_all.py --fast` — 3 seeds × 60k steps and 20 trials per test (about 3× faster)
* `python run_all.py --skip-training` — reuse the models in `results/models/`
* `python scripts/train_sac.py --seeds 0 1 --steps 50000 --workers 2` — custom training

Keep the laptop plugged in and stop it from sleeping during training
(Settings → System → Power → Screen and sleep → *Never*).

## 3. Outputs (`results/`)

| File | Content |
|---|---|
| `summary.txt` | headline numbers |
| `experiments.json` | every metric of every experiment (per seed) |
| `supplementary.json`, `supplementary.npz` | results of S1-S8 below |
| `tables/*.tex`, `tables/*.csv` | tables ready for the LaTeX report |
| `figures/fig1..fig6.{pdf,png}` | schematic, time response, training curves, robustness, region of attraction, nominal metrics |
| `videos/*.mp4` | side-by-side animations for the video |
| `models/sac_seed*.pt` | trained SAC actors |
| `logs/train_seed*.{json,log}` | learning curves |

## 4. Problem and experiments

* **Robot:** acrobot with parameters from Tedrake's *Underactuated Robotics* / Drake
  (m1 = m2 = 1 kg, l1 = 1 m, l2 = 2 m, lc1 = 0.5 m, lc2 = 1 m, I1 = 0.083, I2 = 0.33 kg m², b1 = b2 = 0.1 N m s).
* **Task:** from x0 ≈ [0, 0, 0, 0] (hanging) reach x* = [π, 0, 0, 0] within 15 s and stay there.
  Torque limit |u| ≤ 40 N m, control rate 50 Hz, RK4 simulation (4 substeps).
* **Success:** |q1 − π|, |q2| < 0.2 rad and |q̇1|, |q̇2| < 1 rad/s during the last 2 s.
* **Metrics:** success rate, time to upright, control effort ∫u²dt, final RMS angle error,
  peak torque, computation time per control step.

| ID | Scenario | Variable |
|---|---|---|
| E1 | nominal swing-up | 50 random initial states |
| E2 | model mismatch (controllers keep the nominal model) | m2 × {0.6, 0.8, 1.0, 1.2, 1.4} |
| E3 | Gaussian sensor noise on angles and velocities | σ ∈ {0, 0.002, 0.004, 0.006, 0.008, 0.01} (rad, rad/s) |
| E4 | push on the passive shoulder while balancing (0.1 s, start within ±0.02 of upright) | {0, 4, 8, 12, 16, 20} N m, 12 s horizon so a fallen robot can swing up again |
| E5 | computation time | one call on one state |
| A | analysis | LQR eigenvalues, Lyapunov ROA estimate, energy-rate identity, energy-pumping agreement of SAC, convergence maps |

Supplementary analysis (`scripts/run_supplementary.py`):

| ID | Question |
|---|---|
| S0, S1 | for which plant masses does the nominal LQR stay stable? |
| S2 | which success rate under noise does the linear stochastic model predict? |
| S3 | how good is the classical law after a gain sweep? (tuned on separate initial states, then E1-E4) |
| S4 | how often is the first entry into the LQR region held, and where does the time go? |
| S5 | how do both controllers compare with trajectory optimisation + TVLQR? |
| S6 | does the SAC actor balance without the LQR? |
| S7 | convergence maps of all SAC seeds and of the reference controllers |
| S8 | how does the effort of the energy law depend on the control rate? |

SAC is reported as **mean ± std over seeds**; the classical controller is deterministic,
so its spread comes from the random initial states.

## 5. Code structure

```
acrobot/
  config.py        all parameters (robot, simulation, gains, SAC, experiments)
  dynamics.py      equations of motion, energy, RK4 integrator, linearisation
  classical.py     energy-shaping swing-up + PFL + LQR, LQR-only controller
  trajopt.py       reference controller: control-limited iLQR + TVLQR
  env.py           RL environment: observation, reward, LQR hand-over, exploring starts
  sac.py           SAC networks, replay buffer, training loop, deterministic policy
  numpy_policy.py  runs a trained actor without PyTorch
  evaluate.py      batched closed-loop simulation and metrics
  analysis.py      eigenvalues, Lyapunov ROA estimate, energy checks, grids
scripts/
  smoke_test.py          installation check
  train_sac.py           parallel SAC training (one process per seed)
  run_experiments.py     E1-E5 + analysis -> results/experiments.json, tables
  run_supplementary.py   S0-S8 -> results/supplementary.json
  make_figures.py        figures in results/figures
  make_report_figures.py figures in report/figures
  make_animation.py      MP4 animations in results/videos
report/            LaTeX source (IEEEtran) and PDF of the report
video/             make_presentation.py builds the project video from the members' recordings
                   (not in the repository); make_video.py holds the shared graphics
results/           trained actors, logs, tables, figures, animations
run_all.py         runs everything and zips results/
RUN_ME.bat         Windows one-click: venv + install + smoke test + run_all
```

**Configuration.** Every parameter is in `acrobot/config.py`: robot (`AcrobotParams`),
simulation (`SimConfig`), classical gains (`ClassicalConfig`), SAC (`SACConfig`), and test
scenarios (`ExperimentConfig`). Reward weights are in `acrobot/env.py` (`REWARD_W`).

**Report.** `cd report && latexmk -pdf main.tex`, or upload the folder to Overleaf. The
links are set in `report/fields.tex`.

**Video.** `python video/clean_audio.py` and then `python video/make_presentation.py` build the
project video. They need ffmpeg, `pip install opencv-python pillow`, and the four recordings in
`video/raw/`, which are not published here.

## 6. Reproducibility

Every random number generator is seeded (training seeds 0-4; fixed seeds for the test
initial states and noise), so the same software versions give the same tables. Different
CPUs may still give slightly different SAC results because of floating-point differences
in PyTorch. We repeated E1-E4 on a second machine: the SAC averages changed by at most
0.4 points and the default classical controller by at most 4 points (its swing-up is
sensitive to rounding).

## 7. Troubleshooting

| Problem | Fix |
|---|---|
| `python` is not recognised | reinstall Python and tick *Add python.exe to PATH* |
| `pip install torch` fails | use Python 3.10–3.13 64-bit, then `pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| training is too slow | `python run_all.py --fast` |
| animation saved as GIF | `pip install imageio-ffmpeg` and run `python scripts\make_animation.py` again |
| laptop went to sleep | `python run_all.py` again (finished seeds can be kept with `--skip-training` only if all 5 models exist) |

## 8. References

1. M. W. Spong, "The swing up control problem for the Acrobot," *IEEE Control Systems Magazine*, 15(1), 49-55, 1995.
2. R. Tedrake, *Underactuated Robotics*, course notes, MIT, 2024 (acrobot model, PFL, LQR, ROA estimation).
3. R. Tedrake and the Drake Development Team, *Drake: Model-based design and verification for robotics*, 2019 (robot parameters and default gains).
4. T. Haarnoja et al., "Soft actor-critic algorithms and applications," arXiv:1812.05905, 2018.
5. Y. Tassa, N. Mansard, and E. Todorov, "Control-limited differential dynamic programming," *ICRA*, 1168-1175, 2014.
6. F. Wiebe et al., "Open source dual-purpose acrobot and pendubot platform: Benchmarking control algorithms for underactuated robotics," *IEEE Robotics & Automation Magazine*, 31(2), 113-124, 2024.

The full list is in the report.

## 9. Use of generative AI

The code in this repository, the supplementary analysis, the figures, and the video were
produced with the help of Claude (Anthropic). SAC training and experiments E1-E5 were run by
the group. See the GenAI declaration in the report for details.
