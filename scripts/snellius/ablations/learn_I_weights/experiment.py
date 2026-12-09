from dataclasses import replace

from scripts.snellius.pendulum_main import experiment as main

RUN_MODULE = main.RUN_MODULE
SETTINGS = main.SETTINGS

# Ablation of pendulum_main in which the I weights are learned as well as the E weights, with independent perturbations
# of the I conductances. The E/I balancing is switched off at the end of its decay (100 s), as in no_balancing, so that
# the I weights only change by learning. Same variants, seeds and learning rates as pendulum_main.
VARIANTS = {
    name.replace("_pendulum_AC", "_learn_I_weights_pendulum_AC"): replace(
        params, learn_I_weights=True, final_balance_rate=0.0
    )
    for name, params in main.VARIANTS.items()
}
