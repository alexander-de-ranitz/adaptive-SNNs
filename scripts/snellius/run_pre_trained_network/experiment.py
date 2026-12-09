from dataclasses import dataclass, replace

from adaptive_snn.simulation_configs.pendulum import PendulumParams, without_plasticity

# Final state of the training run: seed 20202 (cfg_1), delta_V = 2^-11, of
# pendulum_main_run_final_fresh_seeds_20261104_083430
PRE_TRAINED_STATE = (
    "results/pendulum_main_run_final_20261104_083430/results/"  # Folder name on Snellius (fresh_seeds locally)
    "GatedLIFNetwork_delta_V_-11_pendulum_AC_cfg_1_lr_1000.0_noise_floor_2e-08_key_seed_20202_chunk_2.npz"
)
# Params of the training run, without plasticity. Its seed also sets the network structure, so it must match.
PARAMS = without_plasticity(
    replace(PendulumParams(), seed=20202, lr=1000.0, noise_floor=2e-8)
)


@dataclass(frozen=True)
class Settings:
    """Run of a trained network (PRE_TRAINED_STATE) on the pendulum task, with all plasticity (actor, critic and
    I-balance) switched off. A single run, so run.py is called directly instead of through launch.py."""

    t_start: float  # End time of the training run, so the input spike keys continue from there
    duration: float


SETTINGS = Settings(t_start=3000.0, duration=10.0)
