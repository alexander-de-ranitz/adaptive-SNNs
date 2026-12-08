"""Data for the pendulum showcase: the network at the start of learning vs after training, and the trained network
without its exploration noise. The training run, its params and the settings are in experiment.py.

Networks (frozen: actor, critic and I-balance plasticity off):
    onset: the start of learning (t = 300 s)
    final: the end of training (t = 3000 s)
    final_rebalanced: final, after its I weights rebalanced to the noiseless input (stage rebalance)

Stages:
    rebalance: run final for 30 s with the noise off and a high, decaying balance rate (as in the training warm-up).
    run_<condition>: 30 s of n_repeats repeats, in one batch. Episodes have no time limit: an episode ends only when the
        pendulum falls, after which it resets to a random near-upright state. Repeat r has the same input spikes, noise,
        resets and initial state in every condition.
    sweep_<condition>: policy sweep. The pendulum is held at each state of a grid and the network's torque, rates and
        critic value are recorded.
Conditions: onset, final, final_noise_off, final_noise_off_rebalanced.
"""

import jax

jax.config.update("jax_enable_x64", True)

import argparse
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))  # To import the experiment

import diffrax as dfx
import equinox as eqx
import numpy as np
from diffrax import SaveAt
from jax import numpy as jnp
from jax import random as jr
from jaxtyping import Array

from adaptive_snn.models.agent_env_system import SystemState
from adaptive_snn.simulation_configs.pendulum import (
    PendulumParams,
    build_pendulum_config,
    without_plasticity,
)
from adaptive_snn.solver import solve_ODE_batched
from adaptive_snn.utils.metadata import write_info
from adaptive_snn.utils.runner import load_final_state, run_simulation, setup_simulation
from adaptive_snn.utils.save_helper import save_named_result
from scripts.snellius.pendulum_showcase.experiment import (
    ONSET_STATE,
    SETTINGS,
    TRAINED_NETWORK,
    TRAINING_RUN,
)

N_NEURONS = TRAINED_NETWORK.N_neurons
LEARNING_ONSET = TRAINED_NETWORK.actor_warmup_time

CONDITIONS = {  # condition: (network, noise on)
    "onset": ("onset", True),
    "final": ("final", True),
    "final_noise_off": ("final", False),
    "final_noise_off_rebalanced": ("final_rebalanced", False),
}
STAGES = (  # Most important first
    ["rebalance"]
    + [
        f"run_{c}"
        for c in ["final", "onset", "final_noise_off_rebalanced", "final_noise_off"]
    ]
    + [
        f"sweep_{c}"
        for c in ["final", "onset", "final_noise_off_rebalanced", "final_noise_off"]
    ]
)


class RunRecord(eqx.Module):
    pendulum_state: Array  # (angle, angular velocity, time in episode)
    control_signal: Array
    critic_value: Array
    RPE: Array
    reward: Array
    rate_L: Array  # Mean filtered spike train of the left / right output populations and the hidden population
    rate_R: Array
    rate_H: Array
    spikes: Array


class BalanceRecord(eqx.Module):
    pendulum_state: Array
    mean_balance: (
        Array  # Mean and variance over neurons of the E/I balance, as in pendulum_main
    )
    var_balance: Array


class SweepRecord(eqx.Module):
    control_signal: Array
    filtered_spikes: Array
    critic_value: Array


def make_params(N_neurons=N_NEURONS, noise=True, training=False) -> PendulumParams:
    """The params of the training run; with training=False, all plasticity is off and episodes have no time limit.
    noise=False switches the exploration noise off."""
    params = replace(TRAINED_NETWORK, N_neurons=N_neurons, noise=noise)
    if not training:
        params = without_plasticity(replace(params, max_episode_time=jnp.inf))
    return params


def make_config(t1, N_neurons=N_NEURONS, noise=True, training=False):
    cfg = build_pendulum_config(make_params(N_neurons, noise, training), t1=t1)
    cfg.settings = SETTINGS
    return cfg


def make_repeats(n, seed=SETTINGS.repeat_seed):
    """Keys (n, 3, 2) for the (noise, input spikes, environment resets) of each repeat, and initial pendulum states
    (n, 3), drawn uniformly from the initial-state range of training."""
    keys = jr.split(jr.PRNGKey(seed), n * 4).reshape(n, 4, 2)
    u = jax.vmap(lambda k: jr.uniform(k, (2,), minval=-1.0, maxval=1.0))(keys[:, 3])
    env_states = jnp.stack(
        [
            u[:, 0] * TRAINED_NETWORK.init_angle,
            u[:, 1] * TRAINED_NETWORK.init_angular_velocity,
            jnp.zeros(n),
        ],
        axis=1,
    )
    return keys[:, :3], env_states


def rebuild_state(model, state, env_state, zero_perturbations=False):
    """The state on the model's own structure and dtypes (saved states are float32 and carry stale pytree metadata),
    with the environment state replaced by env_state."""
    template = model.initial
    leaves = [
        jnp.asarray(l, t.dtype)
        for l, t in zip(jax.tree.leaves(state), jax.tree.leaves(template))
    ]
    y0 = jax.tree.unflatten(jax.tree.structure(template), leaves)
    y0 = eqx.tree_at(
        lambda s: s.environment_state, y0, jnp.asarray(env_state, jnp.float64)
    )
    if (
        zero_perturbations
    ):  # Without noise, the perturbations would otherwise decay from their last value
        y0 = eqx.tree_at(
            lambda s: s.agent_state.network_state.perturbations,
            y0,
            jnp.zeros_like(y0.agent_state.network_state.perturbations),
        )
    return y0


def simulate(cfg, y0s, env_states, t1, save_at, repeat_keys=None):
    """Simulate copies of the model of cfg from each state in y0s, with the environment state replaced by env_states.
    With repeat_keys (n, 3, 2), run i uses repeat_keys[i] for its noise, input spikes and environment resets; without,
    all runs share the keys of cfg (and thus the input spikes and noise)."""
    model, args, key = setup_simulation(cfg)
    noise_off = not bool(jnp.all(cfg.use_noise))
    y0s = [
        rebuild_state(model, y0, env, zero_perturbations=noise_off)
        for y0, env in zip(y0s, env_states)
    ]
    if repeat_keys is None:
        models, run_args, keys = [model] * len(y0s), [args] * len(y0s), [key] * len(y0s)
    else:
        models = [
            eqx.tree_at(lambda m: m.environment.key, model, k[2]) for k in repeat_keys
        ]
        run_args = [args | {"spike_key": k[1]} for k in repeat_keys]
        keys = [k[0] for k in repeat_keys]
    return solve_ODE_batched(
        models=models,
        solver=dfx.EulerHeun(),
        t0=0.0,
        t1=t1,
        dt0=cfg.dt,
        y0s=y0s,
        save_at=save_at,
        args=run_args,
        keys=keys,
    )


def learning_onset_state(results_dir, N_neurons=N_NEURONS):
    """Network state at the start of learning, from re-running the training warm-up (the actor does not learn
    before LEARNING_ONSET, but the I weights are balanced and the critic learns). Only needed without ONSET_STATE."""
    cfg = make_config(LEARNING_ONSET, N_neurons, training=True)
    cfg.save_at = SaveAt(t1=True, fn=lambda t, x, args: x.analytics)
    cfg.save_file = str(results_dir / "learning_onset_state")
    run_simulation(
        cfg,
        save_results=True,
        named_result=True,
        return_final_state=True,
        overwrite=True,
    )
    return load_final_state(cfg.normalized_save_file())


def balance_record(t, x: SystemState, args):
    network_state = x.agent_state.network_state
    charge_in, charge_out = network_state.charge_in, network_state.charge_out
    balance = jnp.where(
        (charge_in != 0.0) & (charge_out != 0.0),
        (charge_in + charge_out) / (jnp.abs(charge_in) + jnp.abs(charge_out)),
        jnp.nan,
    )
    return BalanceRecord(
        pendulum_state=x.environment_state,
        mean_balance=jnp.nanmean(balance),
        var_balance=jnp.nanvar(balance),
    )


def rebalance(
    state, results_dir, N_neurons=N_NEURONS, duration=SETTINGS.rebalance_duration
):
    """Let the I weights rebalance to the noiseless input: run with the noise off and a balance rate decaying linearly
    from SETTINGS.rebalance_start_rate to 0 over duration, the pendulum running as usual (but the actor and critic frozen).
    Saves the balance over time and the final state to rebalanced_state.npz, and returns the final state."""
    cfg = make_config(duration, N_neurons, noise=False)
    cfg.get_balance_rate = lambda t, s, args: jnp.maximum(
        SETTINGS.rebalance_start_rate * (1 - t / duration), 0.0
    )
    cfg.save_at = SaveAt(
        ts=jnp.arange(0.0, duration, SETTINGS.balance_save_interval),
        fn=balance_record,
    )
    cfg.save_file = str(results_dir / "rebalanced_state")
    model, _, _ = setup_simulation(cfg)
    y0 = rebuild_state(model, state, jnp.zeros(3), zero_perturbations=True)
    run_simulation(
        cfg,
        save_results=True,
        named_result=True,
        return_final_state=True,
        overwrite=True,
        y0=y0,
    )
    return load_final_state(cfg.normalized_save_file())


def run_condition(
    name,
    state,
    noise,
    results_dir,
    N_neurons=N_NEURONS,
    duration=SETTINGS.run_duration,
    n_repeats=SETTINGS.n_repeats,
):
    """Run n_repeats repeats of one network for duration; saves run_<name>.npz with a leading repeat axis. Spikes are
    bit-packed along the neuron axis: np.unpackbits(spikes, axis=-1, count=N_neurons).astype(bool)."""
    cfg = make_config(duration, N_neurons, noise=noise)
    repeat_keys, env_states = make_repeats(n_repeats)
    L, R = (
        N_neurons // 10,
        N_neurons // 5,
    )  # The first 20% of neurons are the left / right output populations

    def save_fn(t, x: SystemState, args):
        rates = x.agent_state.network_state.filtered_spike_trains
        return RunRecord(
            pendulum_state=x.environment_state,
            control_signal=x.agent_output,
            critic_value=x.agent_state.reward_predictor_state.value,
            RPE=x.agent_state.RPE,
            reward=x.reward_signal,
            rate_L=rates[:L].mean(),
            rate_R=rates[L:R].mean(),
            rate_H=rates[R:].mean(),
            spikes=x.agent_state.network_state.S.astype(jnp.bool_),
        )

    sol = simulate(
        cfg,
        [state] * n_repeats,
        env_states,
        duration,
        SaveAt(steps=True, fn=save_fn),
        repeat_keys,
    )
    ys = jax.tree.map(np.asarray, sol.ys)
    ys = eqx.tree_at(lambda r: r.spikes, ys, np.packbits(ys.spikes, axis=-1))
    write_info(results_dir / f"run_{name}.npz", params=cfg.params, settings=SETTINGS)
    save_named_result(
        results_dir / f"run_{name}.npz",
        ys,
        ts=np.asarray(sol.ts[0]),
        initial_env_states=np.asarray(env_states),
        N_neurons=np.asarray(N_neurons),
        noise=np.asarray(noise),
    )


def run_policy_sweep(
    name,
    state,
    noise,
    results_dir,
    N_neurons=N_NEURONS,
    grid_size=SETTINGS.grid_size,
    duration=SETTINGS.sweep_duration,
    discard=SETTINGS.sweep_discard,
    batch_size=SETTINGS.sweep_batch,
):
    """Hold the pendulum at each state of a grid and record the torque, critic value and mean rate of each neuron;
    saves policy_sweep_<name>.npz. All states share the input spike and noise keys."""
    cfg = make_config(duration, N_neurons, noise=noise)
    cfg.env_warmup_fn = lambda t, env_state, args: jnp.asarray(
        True
    )  # Hold the pendulum at its initial state
    cfg.episode_end_fn = lambda t, x, args: jnp.asarray(False)
    max_angle, max_velocity = cfg.params.max_angle, cfg.params.max_angular_velocity
    angles = np.linspace(-max_angle, max_angle, grid_size)
    velocities = np.linspace(-max_velocity, max_velocity, grid_size)
    grid = np.array([[a, v, 0.0] for a in angles for v in velocities])

    save_at = SaveAt(
        ts=jnp.arange(discard, duration + 1e-9, 5e-3),
        fn=lambda t, x, args: SweepRecord(
            control_signal=x.agent_output,
            filtered_spikes=x.agent_state.network_state.filtered_spike_trains,
            critic_value=x.agent_state.reward_predictor_state.value,
        ),
    )
    torque, values, rates = [], [], []
    for b in range(0, len(grid), batch_size):
        batch = grid[b : b + batch_size]
        ys = simulate(cfg, [state] * len(batch), batch, duration, save_at).ys
        torque.append(np.asarray(ys.control_signal[..., 0]))
        values.append(np.asarray(ys.critic_value[..., 0]))
        rates.append(np.asarray(ys.filtered_spikes).mean(axis=1))
    shape = (grid_size, grid_size)
    write_info(
        results_dir / f"policy_sweep_{name}.npz", params=cfg.params, settings=SETTINGS
    )
    np.savez(
        results_dir / f"policy_sweep_{name}.npz",
        angles=angles,
        velocities=velocities,
        torque=np.concatenate(torque).reshape(*shape, -1),  # (angle, velocity, time)
        critic_value=np.concatenate(values).reshape(
            *shape, -1
        ),  # (angle, velocity, time)
        mean_rates=np.concatenate(rates)
        .reshape(*shape, -1)
        .astype(np.float32),  # (angle, velocity, neuron)
        noise=np.asarray(noise),
    )


def main(argv=None):
    print(f"Jax is using device: {jax.devices()[0]}")
    parser = argparse.ArgumentParser(
        description="Simulate the pendulum showcase experiments"
    )
    parser.add_argument("--output_dir", type=str, default="results/default_folder")
    parser.add_argument(
        "--stages",
        nargs="+",
        choices=STAGES,
        default=STAGES,
        help="Stages to run, e.g. to redo failed ones",
    )
    parser.add_argument(
        "--onset_state",
        type=str,
        default=ONSET_STATE,
        help='learning_onset_state.npz of an earlier job; "" re-runs the training warm-up instead',
    )
    parser.add_argument(
        "--final_state",
        type=str,
        default=TRAINING_RUN,
        help="Final chunk of the training run",
    )
    parser.add_argument(
        "--rebalanced_state",
        type=str,
        default=None,
        help="rebalanced_state.npz of an earlier job; by default the output of this job's rebalance stage",
    )
    args = parser.parse_args(argv)
    results_dir = Path(args.output_dir) / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    loaders = {
        "onset": lambda: load_final_state(args.onset_state)
        if args.onset_state
        else learning_onset_state(results_dir),
        "final": lambda: load_final_state(args.final_state),
        "final_rebalanced": lambda: load_final_state(
            args.rebalanced_state or results_dir / "rebalanced_state.npz"
        ),
    }
    states = {}

    def get_state(name):
        if name not in states:
            states[name] = loaders[name]()
        return states[name]

    # A failed stage is logged and skipped, so that the remaining stages still run
    failed = []
    for stage in [s for s in STAGES if s in args.stages]:
        start = time.time()
        try:
            if stage == "rebalance":
                states["final_rebalanced"] = rebalance(get_state("final"), results_dir)
            else:
                kind, condition = stage.split("_", 1)
                network, noise = CONDITIONS[condition]
                run = run_condition if kind == "run" else run_policy_sweep
                run(condition, get_state(network), noise, results_dir)
            print(f"{stage}: {time.time() - start:.0f} s")
        except Exception:
            traceback.print_exc()
            failed.append(stage)
    if failed:
        print(f"Failed stages: {' '.join(failed)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
