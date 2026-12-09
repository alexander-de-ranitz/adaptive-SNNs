from dataclasses import replace

from scripts.snellius.pendulum_main import experiment as main

RUN_MODULE = main.RUN_MODULE
SETTINGS = main.SETTINGS

# Ablation of pendulum_main without centering of the gated eligibility, with the same seeds, learning rates and gating
# steepnesses. The ungated rule is not centered in pendulum_main already, so only the gated rules are run.
VARIANTS = {
    name.replace("GatedLIFNetwork_", "GatedLIFNetwork_uncentered_"): replace(
        params, centering="none"
    )
    for name, params in main.VARIANTS.items()
    if params.delta_V_exponent is not None
}
