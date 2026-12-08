"""Run a pre-trained network on the pendulum task with all plasticity (actor, critic and I-balance) switched off.

The network is set up as in scripts/snellius/pendulum_main/run.py and initialised from the final state of a training
run.
"""

import jax

jax.config.update("jax_enable_x64", True)

import argparse
from pathlib import Path

import equinox as eqx
from diffrax import SaveAt
from jax import numpy as jnp
from jax import random as jr
from jaxtyping import Array

from adaptive_snn.models.agent_env_system import SystemState
from adaptive_snn.models.networks import GatedLIFNetwork
from adaptive_snn.simulation_configs.pendulum_AC_config import create_pendulum_AC_config
from adaptive_snn.utils.runner import load_final_state, run_simulation

PRE_TRAINED_STATE = (
    "results/pendulum_main_run_final_20261104_083430/results/"  # Folder name on Snellius
    "GatedLIFNetwork_delta_V_-11_pendulum_AC_cfg_1_lr_1000.0_noise_floor_2e-08_key_seed_20202_chunk_2.npz"
)
KEY_SEED = 20202  # Must match the training run: the key also sets the network structure
T_START = (
    3000.0  # End time of the training run, so the input spike keys continue from there
)
DURATION = 10.0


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

    cfg = create_pendulum_AC_config(
        N_neurons=1000,
        model_cls=GatedLIFNetwork,
        encoding_grid_shape=(16, 16),
        key=jr.PRNGKey(KEY_SEED),
        initial_angle_range=(-5 * jnp.pi / 180, 5 * jnp.pi / 180),
        initial_angular_velocity_range=(-10 * jnp.pi / 180, 10 * jnp.pi / 180),
        max_allowed_angle=30 * jnp.pi / 180,
        max_allowed_angular_velocity=90 * jnp.pi / 180,
        max_episode_time=2.0,
    )
    cfg.noise_floor = jnp.asarray(2e-8)
    cfg.base_network_kwargs["tau_spike_filter"] = jnp.asarray(100e-3)
    cfg.reward_predictor_kwargs["tau_filtered_input"] = 0.1
    cfg.delta_V = jnp.power(jnp.float64(2), jnp.float64(-11))
    cfg.tau_charge = jnp.asarray(1.0)

    # No learning: actor, critic and I-balance plasticity are all off
    cfg.lr = jnp.asarray(0.0)
    cfg.critic_lr = jnp.asarray(0.0)
    cfg.get_balance_rate = lambda t, state, args: jnp.asarray(0.0)

    cfg.t0 = T_START
    cfg.t1 = T_START + DURATION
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
