import sys
from pathlib import Path

from jax import numpy as jnp

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from scripts.snellius._templates.launch import build_jobs, parse_output_dir, submit

MODULE_PATH = "scripts.snellius.pendulum_main.run"

lr_map = {
    None: 707,  # 1414 unstable, 1000 stable
    -9: 707,  # 1414 unstable, 1000 stable
    -11: 1000,  # 2000 unstable, 1414 stable
    -13: 1000,  # 2000 unstable,1414 stable
    jnp.inf: 125,  # 250 unstable, 176 stable
}


# Centering variants of the gated rules to run. The ungated rule (delta_V_exponent None) is only run with "neuron",
# where it is uncentered. The default only runs the per-synapse centered variants, to compare with earlier runs of
# the per-neuron centered and ungated rules (same seeds and learning rates). Add "neuron" to rerun those as well.
CENTERINGS = ["synapse"]
MODEL_NAMES = {"neuron": "GatedLIFNetwork", "synapse": "SynapseCenteredGatedLIFNetwork"}


def param_grid():
    for delta_V_exponent in [None, -9, -11, -13, jnp.inf]:
        for centering in CENTERINGS:
            if delta_V_exponent is None:
                if centering != "neuron":
                    continue
                model = "EligibilityLIFNetwork"
            else:
                model = MODEL_NAMES[centering]
            lr = lr_map[delta_V_exponent]
            name = f"{model}_delta_V_{delta_V_exponent}_pendulum_AC"
            yield (
                name,
                {
                    "--delta_V_exponent": delta_V_exponent,
                    "--lr": lr,
                    "--centering": centering,
                },
            )


def main():
    log_dir, results_dir = parse_output_dir()
    jobs = build_jobs(
        MODULE_PATH, param_grid(), log_dir, results_dir, gpu=True, num_cores=16
    )
    submit(jobs, gpu=True)


if __name__ == "__main__":
    main()
