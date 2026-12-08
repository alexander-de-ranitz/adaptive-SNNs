"""Train the pendulum network of one variant of an experiment, for all seeds of its settings in one batch.

Used by pendulum_main and its ablations: python -m scripts.snellius.pendulum_main.run --experiment <module> --variant
<name>. The settings must have seeds, chunk_times and saves_per_second (see pendulum_main/experiment.py).
"""

import re

import jax

jax.config.update("jax_enable_x64", True)

import time
from dataclasses import replace

import equinox as eqx
from diffrax import SaveAt
from jax import numpy as jnp
from jaxtyping import Array

from adaptive_snn.models.agent_env_system import SystemState
from adaptive_snn.simulation_configs.pendulum import (
    PendulumParams,
    build_pendulum_config,
)
from adaptive_snn.utils.runner import run_batched_simulation
from scripts.snellius._templates.experiment import load_variant, run_parser


class PendulumSavedState(eqx.Module):
    mean_V: Array
    mean_RPE: Array
    var_RPE: Array
    mean_reward: Array
    mean_balance: Array
    var_balance: Array
    agent_output: Array
    mean_filtered_spikes_L: Array
    mean_filtered_spikes_R: Array
    mean_filtered_spikes_H: Array
    var_filtered_spikes_L: Array
    var_filtered_spikes_R: Array
    var_filtered_spikes_H: Array
    mean_W_actor_input: Array
    mean_W_actor_recurrent: Array
    var_W_actor_input: Array
    var_W_actor_recurrent: Array
    mean_W_critic: Array
    var_W_critic: Array
    W_input_L_minus_R_map: (
        Array  # (grid) mean input weight of left minus right output population
    )
    W_input_H_map: Array  # (grid) mean input weight of the hidden population
    episode_count: Array
    episode_length_sum: Array
    mean_eligibility_input: (
        Array  # Mean eligibility of the input synapses; non-zero values cause drift
    )


def make_save_fn(params: PendulumParams):
    N_neurons = params.N_neurons
    encoding_grid_shape = params.encoding_grid_shape

    def save_fn(t, x: SystemState, args):
        total_charge = jnp.abs(x.agent_state.network_state.charge_in) + jnp.abs(
            x.agent_state.network_state.charge_out
        )
        balance = jnp.where(
            (x.agent_state.network_state.charge_in != 0.0)
            & (x.agent_state.network_state.charge_out != 0.0),
            (
                x.agent_state.network_state.charge_in
                + x.agent_state.network_state.charge_out
            )
            / total_charge,
            jnp.nan,
        )
        mean_balance = jnp.nanmean(balance)
        var_balance = jnp.nanvar(balance)
        W_input = x.agent_state.network_state.W[:, N_neurons:]

        # Compute the mean weight for each input neuron to the left, right, and hidden populations
        # This gives a rough idea of the state -> output mapping per population that is learned by the network
        pop_map = lambda rows: jnp.nanmean(W_input[rows], axis=0).reshape(
            encoding_grid_shape
        )
        W_input_L_minus_R_map = pop_map(slice(0, N_neurons // 10)) - pop_map(
            slice(N_neurons // 10, N_neurons // 5)
        )
        W_input_H_map = pop_map(slice(N_neurons // 5, N_neurons))

        return PendulumSavedState(
            mean_RPE=x.agent_state.mean_RPE,
            var_RPE=x.agent_state.var_RPE,
            mean_reward=x.analytics.mean_reward,
            mean_balance=mean_balance,
            var_balance=var_balance,
            agent_output=x.agent_output,
            mean_V=jnp.mean(x.agent_state.network_state.V),
            mean_filtered_spikes_L=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[
                    0 : int(N_neurons / 10)
                ]
            ),
            mean_filtered_spikes_R=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[
                    int(N_neurons / 10) : int(N_neurons / 5)
                ]
            ),
            mean_filtered_spikes_H=jnp.mean(
                x.agent_state.network_state.filtered_spike_trains[int(N_neurons / 5) :]
            ),
            var_filtered_spikes_L=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[
                    0 : int(N_neurons / 10)
                ]
            ),
            var_filtered_spikes_R=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[
                    int(N_neurons / 10) : int(N_neurons / 5)
                ]
            ),
            var_filtered_spikes_H=jnp.var(
                x.agent_state.network_state.filtered_spike_trains[int(N_neurons / 5) :]
            ),
            mean_W_actor_input=jnp.nanmean(
                x.agent_state.network_state.W[:, N_neurons:]
            ),
            mean_W_actor_recurrent=jnp.nanmean(
                x.agent_state.network_state.W[:, :N_neurons]
            ),
            var_W_actor_input=jnp.nanvar(x.agent_state.network_state.W[:, N_neurons:]),
            var_W_actor_recurrent=jnp.nanvar(
                x.agent_state.network_state.W[:, :N_neurons]
            ),
            mean_W_critic=jnp.nanmean(x.agent_state.reward_predictor_state.weights),
            var_W_critic=jnp.nanvar(x.agent_state.reward_predictor_state.weights),
            W_input_L_minus_R_map=W_input_L_minus_R_map,
            W_input_H_map=W_input_H_map,
            episode_count=x.analytics.episode_count,
            episode_length_sum=x.analytics.episode_length_sum,
            mean_eligibility_input=jnp.mean(
                x.agent_state.network_state.features.eligibility[:, N_neurons:]
            ),
        )

    return save_fn


def train(params: PendulumParams, settings, output_file: str):
    """Train params for every seed in settings.seeds, in one batch. Results are saved per seed and chunk to
    <output_file>_cfg_<i>_lr_<lr>_noise_floor_<noise_floor>_key_seed_<seed>_chunk_<chunk>.npz"""
    save_fn = make_save_fn(params)
    configs = []
    for i, seed in enumerate(settings.seeds):
        seed_params = replace(params, seed=seed)
        cfg = build_pendulum_config(seed_params, t1=settings.chunk_times[-1])
        cfg.settings = settings
        cfg.save_file = (
            output_file
            + f"_cfg_{i}_lr_{seed_params.lr}_noise_floor_{seed_params.noise_floor}_key_seed_{seed}"
        )
        configs.append(cfg)

    start_time = time.time()
    chunk_times = settings.chunk_times
    N_chunks = len(chunk_times) - 1
    t_prev = chunk_times[0]
    y0s = None

    print(
        f"Starting simulation with {len(configs)} parallel runs in {N_chunks} chunks."
    )
    for chunk in range(N_chunks):
        chunk_t0 = t_prev
        chunk_t1 = chunk_times[chunk + 1]  # (chunk + 1) * (full_t1) / N_chunks
        for cfg in configs:
            cfg.t0 = chunk_t0
            cfg.t1 = chunk_t1
            cfg.save_at = SaveAt(
                ts=jnp.linspace(
                    cfg.t0, cfg.t1, int(settings.saves_per_second * (cfg.t1 - cfg.t0))
                ),
                fn=save_fn,
            )
            if re.search(r"_chunk_\d+$", cfg.save_file):
                cfg.save_file = re.sub(r"_chunk_\d+$", f"_chunk_{chunk}", cfg.save_file)
            else:
                cfg.save_file = cfg.save_file + f"_chunk_{chunk}"
        t_prev = chunk_t1
        start_chunk = time.time()
        sol, models = run_batched_simulation(
            configs,
            save_results=True,
            return_final_state=True,
            named_result=True,
            y0s=y0s,
        )
        end_chunk = time.time()
        print(
            f"Simulation ({chunk + 1}/{N_chunks}) took {end_chunk - start_chunk:.2f} seconds."
        )

        final_states = sol.ys[1]
        y0s = [
            jax.tree.map(lambda arr: arr[i], final_states) for i in range(len(configs))
        ]

    end_time = time.time()
    print(f"Total simulation time: {end_time - start_time:.2f} seconds.")


def main():
    print(f"Jax is using device: {jax.devices()[0]}")
    parser = run_parser("Train the pendulum network of one variant of an experiment")
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Smoke test: 100 neurons, 2 seeds, two chunks of 0.4 s",
    )
    args = parser.parse_args()
    _, params, settings = load_variant(args)
    if args.smoke:
        params = replace(params, N_neurons=100)
        settings = replace(
            settings, seeds=settings.seeds[:2], chunk_times=(0.0, 0.4, 0.8)
        )
    train(params, settings, args.output_file)


if __name__ == "__main__":
    main()
