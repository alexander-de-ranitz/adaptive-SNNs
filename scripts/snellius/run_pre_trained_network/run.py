"""Run a pre-trained network on the pendulum task with all plasticity (actor, critic and I-balance) switched off.

The network is initialised from the final state of a training run; its params and the settings are in experiment.py.
"""

import jax

jax.config.update("jax_enable_x64", True)

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # To import the experiment

import equinox as eqx
from diffrax import SaveAt
from jax import numpy as jnp
from jaxtyping import Array

from adaptive_snn.models.agent_env_system import SystemState
from adaptive_snn.simulation_configs.pendulum import build_pendulum_config
from adaptive_snn.utils.runner import load_final_state, run_simulation
from scripts.snellius.run_pre_trained_network.experiment import (
    PARAMS,
    PRE_TRAINED_STATE,
    SETTINGS,
)


class PendulumRecord(eqx.Module):
    pendulum_state: Array  # (angle, angular velocity, time in episode)
    spikes: Array
    control_signal: Array
    critic_value: Array


def save_fn(t, x: SystemState, args):
    return PendulumRecord(
        pendulum_state=x.environment_state,
        spikes=x.agent_state.network_state.S.astype(jnp.bool_),
        control_signal=x.agent_output,
        critic_value=x.agent_state.reward_predictor_state.value,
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
    cfg.save_at = SaveAt(steps=True, fn=save_fn)
    cfg.save_file = str(
        Path(args.output_dir) / "results" / Path(PRE_TRAINED_STATE).stem
    )

    # The state was stored as float32; cast back to float64 to match the model's state
    y0 = jax.tree.map(
        lambda arr: jnp.asarray(arr, dtype=jnp.float64),
        load_final_state(PRE_TRAINED_STATE),
    )
    run_simulation(cfg, save_results=True, overwrite=True, named_result=True, y0=y0)


if __name__ == "__main__":
    main()
