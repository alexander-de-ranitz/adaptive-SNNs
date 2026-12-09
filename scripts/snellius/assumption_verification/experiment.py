from dataclasses import dataclass, replace

from adaptive_snn.simulation_configs.single_synapse import SingleSynapseParams

RUN_MODULE = "scripts.snellius.assumption_verification.run"


@dataclass(frozen=True)
class Settings:
    """Perturbation response: the effect of conductance pulses on the spiking and voltage of a neuron (see run.py), from
    which dy(t)/dg and dV(t)/dg are estimated. Every variant (seed) runs n_sims simulations in parallel."""

    n_sims: int  # Simulations run in parallel
    n_epochs: int  # Pulses per neuron per simulation
    warmup_time: float  # The network is warmed up (I weights balanced) for this long before the pulses


SETTINGS = Settings(n_sims=500, n_epochs=70, warmup_time=100.0)

# The number of neurons is set by run.py: a reference neuron plus one per pulse amplitude. The target balance is used
# during the warm-up only; the I weights are frozen while the pulses are applied.
BASE = SingleSynapseParams(
    background_weight=1.0, learned_weight=1.0, noise_floor=0.0, balance=0.01
)

FIRST_ITER = 0
N_JOBS = 72 * 3


def _variants():
    for i in range(FIRST_ITER, FIRST_ITER + N_JOBS):
        seed = 1234 + 4321 * (i + 1)
        yield f"perturbation_response_seed_{seed}_iter_{i}", replace(BASE, seed=seed)


VARIANTS = dict(_variants())
