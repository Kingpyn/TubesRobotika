"""Central configuration for every experiment.

All numbers that appear in the report (physical parameters, controller gains,
SAC hyper-parameters, experiment settings) are defined here so the whole study
can be reproduced or modified from a single file.
"""
from dataclasses import dataclass, field, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


@dataclass(frozen=True)
class AcrobotParams:
    """Physical parameters of the two-link acrobot.

    Values follow the acrobot model of Tedrake's "Underactuated Robotics"
    course notes and the Drake simulator (Spong, 1995 structure).
    """
    m1: float = 1.0      # mass of link 1 [kg]
    m2: float = 1.0      # mass of link 2 [kg]
    l1: float = 1.0      # length of link 1 [m]
    l2: float = 2.0      # length of link 2 [m]
    lc1: float = 0.5     # distance pivot -> COM of link 1 [m]
    lc2: float = 1.0     # distance elbow -> COM of link 2 [m]
    Ic1: float = 0.083   # inertia of link 1 about its COM [kg m^2]
    Ic2: float = 0.33    # inertia of link 2 about its COM [kg m^2]
    b1: float = 0.1      # viscous friction at the shoulder [N m s/rad]
    b2: float = 0.1      # viscous friction at the elbow [N m s/rad]
    g: float = 9.81      # gravity [m/s^2]

    def scaled(self, m2_scale: float = 1.0, m1_scale: float = 1.0) -> "AcrobotParams":
        """Return parameters with scaled link masses (inertias scale too)."""
        return replace(self, m1=self.m1 * m1_scale, Ic1=self.Ic1 * m1_scale,
                       m2=self.m2 * m2_scale, Ic2=self.Ic2 * m2_scale)


@dataclass(frozen=True)
class SimConfig:
    dt: float = 0.02          # control period [s] (50 Hz)
    substeps: int = 4         # RK4 integration steps per control period
    u_max: float = 40.0       # actuator torque limit at the elbow [N m]
    episode_time: float = 15.0  # swing-up episode length [s]


@dataclass(frozen=True)
class ClassicalConfig:
    """Energy-based swing-up with partial feedback linearisation + LQR."""
    k_e: float = 5.0     # energy-shaping gain
    k_p: float = 50.0    # PD stiffness on q2 (through PFL)
    k_d: float = 5.0     # PD damping on q2dot (through PFL)
    Q: tuple = (10.0, 10.0, 1.0, 1.0)  # LQR state weights
    R: float = 1.0                     # LQR input weight
    switch_level: float = 1000.0       # switch to LQR when x^T S x < this level


@dataclass(frozen=True)
class SACConfig:
    total_steps: int = 150_000
    start_steps: int = 5_000       # uniform random actions at the start
    batch_size: int = 256
    hidden: int = 256
    lr: float = 3e-4
    gamma: float = 0.99
    tau: float = 0.005
    buffer_size: int = 150_000
    eval_every: int = 5_000
    eval_episodes: int = 10
    seeds: tuple = (0, 1, 2, 3, 4)
    # "Exploring starts" (training only; evaluation always starts at the bottom):
    # fraction of training episodes that start from a uniformly random state.
    random_start_prob: float = 0.3


@dataclass(frozen=True)
class ExperimentConfig:
    n_trials: int = 50                      # random initial states per test
    init_noise: float = 0.1                 # initial-state perturbation [rad, rad/s]
    m2_scales: tuple = (0.6, 0.8, 1.0, 1.2, 1.4)
    noise_levels: tuple = (0.0, 0.002, 0.004, 0.006, 0.008, 0.01)   # angle noise std [rad]
    vel_noise_ratio: float = 1.0            # velocity noise std = ratio * angle std [rad/s]
    push_torques: tuple = (0.0, 4.0, 8.0, 12.0, 16.0, 20.0)  # impulse on joint 1 [N m]
    push_time: float = 1.0
    push_duration: float = 0.1
    balance_time: float = 12.0   # long enough to swing up again after a fall
    balance_init_noise: float = 0.02        # initial perturbation for the push test
    # success = stay inside this upright box for the last `hold_time` seconds
    upright_angle_tol: float = 0.2          # [rad]
    upright_vel_tol: float = 1.0            # [rad/s]
    hold_time: float = 2.0


@dataclass(frozen=True)
class FastMode:
    """Smaller settings used by `--fast` (for slow laptops or a quick check)."""
    total_steps: int = 60_000
    seeds: tuple = (0, 1, 2)
    n_trials: int = 20


PARAMS = AcrobotParams()
SIM = SimConfig()
CLASSICAL = ClassicalConfig()
SAC = SACConfig()
EXP = ExperimentConfig()
FAST = FastMode()
