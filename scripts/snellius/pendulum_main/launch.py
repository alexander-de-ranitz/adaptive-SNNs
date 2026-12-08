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

# lr_map_lower_noise = {
#     None: 707,  # 707 stable
#     -9: 707,  #
#     -11: 707,  # 1000 unstable, 707 stable
#     -13: 1000,  #
#     jnp.inf: 125,  # 250 unstable, 176 stable
# }


DELTA_V_EXPONENTS = [None, -11]
LR_SCALE = 0.5  # Multiplies the learning rates in lr_map


def param_grid():
    # The gated rules use per-neuron centering; the ungated rule (delta_V_exponent None) is not centered
    for delta_V_exponent in DELTA_V_EXPONENTS:
        if delta_V_exponent is None:
            model = "EligibilityLIFNetwork"
        else:
            model = "GatedLIFNetwork"
        lr = lr_map[delta_V_exponent] * LR_SCALE
        name = f"{model}_delta_V_{delta_V_exponent}_pendulum_AC"
        yield (
            name,
            {
                "--delta_V_exponent": delta_V_exponent,
                "--lr": lr,
                "--centering": "neuron",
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
