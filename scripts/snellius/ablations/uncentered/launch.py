import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from scripts.snellius._templates.launch import build_jobs, parse_output_dir, submit
from scripts.snellius.pendulum_main.launch import DELTA_V_EXPONENTS, LR_SCALE, lr_map

# Same experiment as pendulum_main (same seeds, learning rates and gating steepnesses), but without centering the
# gated eligibility. The ungated rule is not centered in pendulum_main already, so only the gated rules are run.
MODULE_PATH = "scripts.snellius.pendulum_main.run"


def param_grid():
    for delta_V_exponent in DELTA_V_EXPONENTS:
        if delta_V_exponent is None:
            continue
        lr = lr_map[delta_V_exponent] * LR_SCALE
        name = f"GatedLIFNetwork_uncentered_delta_V_{delta_V_exponent}_pendulum_AC"
        yield (
            name,
            {
                "--delta_V_exponent": delta_V_exponent,
                "--lr": lr,
                "--centering": "none",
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
