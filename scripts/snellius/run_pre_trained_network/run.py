"""Run a pre-trained network on the pendulum task with all plasticity (actor, critic and I-balance) switched off.

The network is initialised from the final state of a training run; its params and the settings are in experiment.py.
"""

import jax

jax.config.update("jax_enable_x64", True)

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # To import the experiment

from diffrax import SaveAt

from adaptive_snn.simulation_configs.pendulum import (
    build_pendulum_config,
    trace_save_fn,
)
from adaptive_snn.utils.results import load_final_state, save_results
from adaptive_snn.utils.runner import run_simulation
from scripts.snellius.run_pre_trained_network.experiment import (
    PARAMS,
    PRE_TRAINED_STATE,
    SETTINGS,
)


def main():
    print(f"Jax is using device: {jax.devices()[0]}")

    parser = argparse.ArgumentParser(
        description="Run a pre-trained network on the pendulum task without learning"
    )
    parser.add_argument("--output_dir", type=str, default="results/default_folder")
    args = parser.parse_args()

    cfg = build_pendulum_config(
        PARAMS, t0=SETTINGS.t_start, t1=SETTINGS.t_start + SETTINGS.duration
    )
    cfg.settings = SETTINGS
    cfg.save_at = SaveAt(t0=True, steps=True, fn=trace_save_fn)
    cfg.save_file = str(
        Path(args.output_dir) / "results" / Path(PRE_TRAINED_STATE).stem
    )

    # run_simulation restores the saved state on the model (see restore_state)
    y0 = load_final_state(PRE_TRAINED_STATE)
    sol, _ = run_simulation(cfg, y0=y0)
    save_results(cfg, sol)


if __name__ == "__main__":
    main()
