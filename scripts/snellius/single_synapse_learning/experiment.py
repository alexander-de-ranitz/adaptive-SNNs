from dataclasses import dataclass, replace

from adaptive_snn.simulation_configs.single_synapse import SingleSynapseParams

RUN_MODULE = "scripts.snellius.single_synapse_learning.run"


@dataclass(frozen=True)
class Settings:
    """Single synapse learning: the weight updates of every learning rule (see run.py) for a twin pair of neurons, of
    which only one is perturbed. Every job simulates n_trials trials in parallel, which serve as each other's external
    noise. Independent jobs (seeds) act as independent networks."""

    n_trials: int  # Trials simulated in parallel
    t1: float  # End time of the simulation
    start_save: float  # Time from which to accumulate weight updates
    # The simulation is run in chunks of this length to reduce memory usage
    chunk_length: float
    trial_window_length: float  # Weight updates are summed over windows of this length


SETTINGS = Settings(
    n_trials=1000,
    t1=150.0,
    start_save=50.0,
    chunk_length=0.25,
    trial_window_length=10.0,
)

# Perturbed neuron and its unperturbed twin (balancing disabled, such that the twin cannot drift away)
BASE = SingleSynapseParams(twin=True, tau_eligibility=0.01)


def variant(seed: int, noise_level: float, w: float) -> SingleSynapseParams:
    """The background E synapse and the synapse to be learned both have weight w."""
    return replace(
        BASE,
        seed=seed,
        noise_floor=noise_level,
        background_weight=w,
        learned_weight=w,
    )


def variant_name(params: SingleSynapseParams, iteration: int) -> str:
    return (
        f"noise_{(params.noise_floor * 1e9):.3f}_"
        + f"w_{params.background_weight:.4f}_"
        + f"seed_{params.seed}_iter_{iteration}"
    )


def _variants():
    seed = 1234
    for i in range(24):
        seed += 4321
        params = variant(seed, noise_level=1e-9, w=1.0)
        yield "batched_" + variant_name(params, i), params


VARIANTS = dict(_variants())
