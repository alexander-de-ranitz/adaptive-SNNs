"""Same experiment as single_synapse_learning, over a wider range of perturbation sizes and synaptic weights."""

from scripts.snellius.single_synapse_learning import experiment as base

RUN_MODULE = base.RUN_MODULE
SETTINGS = base.SETTINGS

N_SEEDS = 4  # Independent networks (of n_trials parallel trials each) per parameter combination


def _variants():
    seed = 1234 * 5432
    for i in range(N_SEEDS):
        seed += 123 * 321
        for noise_level in [1e-9, 5e-9, 25e-9]:
            for w in [0.5, 1.0, 2.5, 5.0, 10.0, 25.0]:
                params = base.variant(seed, noise_level, w)
                yield base.variant_name(params, i), params


VARIANTS = dict(_variants())
