from dataclasses import replace

from scripts.snellius.pendulum_main import experiment as main

RUN_MODULE = main.RUN_MODULE
SETTINGS = main.SETTINGS

# Ablation of pendulum_main without E/I balancing while the actor learns: the final balance rate is zero, so the
# balancing stops at the end of its decay (balance_rate_decay_time, 100 s), before the actor warmup ends. Same variants,
# seeds and learning rates as pendulum_main.
VARIANTS = {
    name.replace("_pendulum_AC", "_no_balancing_pendulum_AC"): replace(
        params, final_balance_rate=0.0
    )
    for name, params in main.VARIANTS.items()
}
