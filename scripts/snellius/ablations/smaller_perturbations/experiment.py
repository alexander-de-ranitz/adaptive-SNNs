from dataclasses import replace

from scripts.snellius.pendulum_main import experiment as main

RUN_MODULE = main.RUN_MODULE
SETTINGS = main.SETTINGS

NOISE_FLOOR = 5e-9
# The learning rates of pendulum_main were selected with a noise floor of 20e-9. With smaller perturbations the updates
# are noisier, so the learning rates are scaled down by this factor
LR_FACTOR = 0.5

# Longer run to compensate for the smaller perturbations and lower lr
SETTINGS = replace(SETTINGS, chunk_times=(0.0, 1000.0, 2000.0, 3000.0))

# Ablation of pendulum_main with smaller exploration perturbations: a noise floor of 5e-9 instead of 20e-9, and half the
# learning rates. Same variants and seeds as pendulum_main.
VARIANTS = {
    name.replace("_pendulum_AC", "_smaller_perturbations_pendulum_AC"): replace(
        params, noise_floor=NOISE_FLOOR, lr=LR_FACTOR * params.lr
    )
    for name, params in main.VARIANTS.items()
}
