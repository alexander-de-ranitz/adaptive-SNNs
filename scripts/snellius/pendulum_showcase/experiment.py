"""Pendulum showcase: the network at the start of learning vs after training, and the trained network without its
exploration noise (see run.py for the stages). A single process, so run.py is called directly instead of through
launch.py."""

from dataclasses import dataclass, replace

from adaptive_snn.simulation_configs.pendulum import PendulumParams

# Training run: seed 20202 (cfg_1), delta_V = 2^-11, of pendulum_main_run_final_fresh_seeds_20261104_083430
TRAINING_RUN = (
    "results/pendulum_main_run_final_20261104_083430/results/"  # Folder name on Snellius (fresh_seeds locally)
    "GatedLIFNetwork_delta_V_-11_pendulum_AC_cfg_1_lr_1000.0_noise_floor_2e-08_key_seed_20202_chunk_2.npz"
)
# Params of the training run. Its seed also sets the network structure, so it must match.
TRAINED_NETWORK = replace(PendulumParams(), seed=20202, lr=1000.0, noise_floor=2e-8)
ONSET_STATE = "results/pendulum_showcase_20261113_181816/results/learning_onset_state.npz"  # From the first showcase


@dataclass(frozen=True)
class Settings:
    run_duration: float  # Duration of the runs of each condition
    n_repeats: int  # Repeats per condition, in one batch
    repeat_seed: int

    rebalance_duration: float
    # Start of the balance rate schedule of the training warm-up
    rebalance_start_rate: float
    balance_save_interval: float

    grid_size: int  # States per dimension of the policy sweep
    sweep_duration: float
    # Transient (s) before the rates have settled to the held state
    sweep_discard: float
    sweep_batch: int


SETTINGS = Settings(
    run_duration=30.0,
    n_repeats=6,
    repeat_seed=0,
    rebalance_duration=30.0,
    rebalance_start_rate=15.0,
    balance_save_interval=10e-3,
    grid_size=21,
    sweep_duration=0.8,
    sweep_discard=0.3,
    sweep_batch=147,
)
