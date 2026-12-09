from dataclasses import replace

from scripts.snellius.pendulum_main import experiment as main

RUN_MODULE = main.RUN_MODULE
SETTINGS = main.SETTINGS

# Time constant (s) of the running mean of the RPE that is subtracted from the actor's RPE
TAU_ACTOR_RPE_MEAN = 10.0

# Ablation of pendulum_main in which the actor learns from a zero-mean RPE: the RPE minus its running mean. The critic
# learns from the uncentered RPE. Same variants, seeds and learning rates as pendulum_main.
VARIANTS = {
    name.replace("_pendulum_AC", "_zero_mean_RPE_pendulum_AC"): replace(
        params, tau_actor_RPE_mean=TAU_ACTOR_RPE_MEAN
    )
    for name, params in main.VARIANTS.items()
}
