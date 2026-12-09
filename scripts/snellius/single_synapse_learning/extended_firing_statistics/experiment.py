from dataclasses import dataclass

from adaptive_snn.simulation_configs.single_synapse import SingleSynapseParams

RUN_MODULE = "scripts.snellius.single_synapse_learning.extended_firing_statistics.run"


@dataclass(frozen=True)
class Settings:
    """Firing statistics (rate, CV of the ISIs, voltage, E/I balance and conductances) of a single unconnected LIF
    neuron of the single synapse task, over perturbation sizes, target balances and background weights."""

    t1: float  # End time of the simulation
    start_save: float  # Time from which to compute the firing statistics
    chunk_length: float  # The simulation is run, and statistics are stored, in chunks of this length


SETTINGS = Settings(t1=2500.0, start_save=500.0, chunk_length=100.0)


def _variants():
    seed = 1234 * 5432
    for i in range(1):
        seed += 123 * 321
        for noise_level in [1e-9, 5e-9, 25e-9]:
            for balance in [0.0, 0.0005, 0.001, 0.0025, 0.005, 0.01, 0.025, 0.05]:
                for w in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0]:
                    # Background E synapse of weight w (and I synapse 8 times larger), synapse to be learned at 0
                    params = SingleSynapseParams(
                        seed=seed,
                        noise_floor=noise_level,
                        balance=balance,
                        background_weight=w,
                        learned_weight=0.0,
                    )
                    name = (
                        f"noise_{(noise_level * 1e9):.3f}_"
                        + f"w_{w:.4f}_"
                        + f"b_{balance:.5f}_"
                        + f"seed_{seed}_iter_{i}"
                    )
                    yield name, params


VARIANTS = dict(_variants())
