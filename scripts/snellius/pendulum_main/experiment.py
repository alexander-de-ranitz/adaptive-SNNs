from dataclasses import dataclass, replace

from jax import numpy as jnp

from adaptive_snn.simulation_configs.pendulum import PendulumParams

RUN_MODULE = "scripts.snellius.pendulum_main.run"


@dataclass(frozen=True)
class Settings:
    """Main pendulum experiment: training of the actor-critic network on the pendulum task, for the ungated rule and
    the gated rule (with per-neuron centering). Every variant is trained for each of the seeds, in one batch."""

    seeds: tuple[int, ...]  # Trained in one batch
    chunk_times: tuple[float, ...]  # Training is run in chunks, each saved separately
    saves_per_second: float  # Rate at which the summary statistics are saved


SETTINGS = Settings(
    seeds=(10101, 20202, 30303, 40404, 50505),
    chunk_times=(0.0, 1000.0, 2000.0, 3000.0),
    saves_per_second=5.0,
)

# Learning rates per delta_V exponent, from the stability tests with noise_floor 20e-9
lr_map = {
    None: 707,  # 1414 unstable, 1000 stable
    -9: 707,  # 1414 unstable, 1000 stable
    -11: 1000,  # 2000 unstable, 1414 stable
    -13: 1000,  # 2000 unstable,1414 stable
    jnp.inf: 125,  # 250 unstable, 176 stable
}

# lr_map_lower_noise = {
#     None: 707,  # 707 stable
#     -9: 707,  #
#     -11: 707,  # 1000 unstable, 707 stable
#     -13: 1000,  #
#     jnp.inf: 125,  # 250 unstable, 176 stable
# }

LR_SCALE = 0.5  # Multiplies the learning rates in lr_map

BASE = PendulumParams()


def variant(delta_V_exponent: float | None) -> PendulumParams:
    return replace(
        BASE,
        delta_V_exponent=delta_V_exponent,
        lr=lr_map[delta_V_exponent] * LR_SCALE,
    )


def variant_name(params: PendulumParams) -> str:
    model = (
        "EligibilityLIFNetwork"
        if params.delta_V_exponent is None
        else "GatedLIFNetwork"
    )
    return f"{model}_delta_V_{params.delta_V_exponent}_pendulum_AC"


VARIANTS = {variant_name(p): p for p in [variant(None), variant(-11)]}
