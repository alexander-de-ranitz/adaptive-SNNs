"""Run the trained network of the pendulum showcase on the pendulum task, with all plasticity (actor, critic and
I-balance) switched off. A single run, so run.py is called directly instead of through launch.py."""

from dataclasses import dataclass

from adaptive_snn.simulation_configs.pendulum import without_plasticity
from scripts.snellius.pendulum_showcase.experiment import TRAINED_NETWORK, TRAINING_RUN

PRE_TRAINED_STATE = TRAINING_RUN
PARAMS = without_plasticity(TRAINED_NETWORK)


@dataclass(frozen=True)
class Settings:
    t_start: float  # End time of the training run, so the input spike keys continue from there
    duration: float


SETTINGS = Settings(t_start=3000.0, duration=10.0)
