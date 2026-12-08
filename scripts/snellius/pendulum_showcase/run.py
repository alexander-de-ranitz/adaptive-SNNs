"""Data for the pendulum showcase: the network at the start of learning vs after training, and the trained network
without its exploration noise. Training run: seed 20202 (cfg_1), delta_V = 2^-11, of
pendulum_main_run_final_fresh_seeds_20261104_083430.

Networks (frozen: actor, critic and I-balance plasticity off):
    onset: the start of learning (t = 300 s)
    final: the end of training (t = 3000 s)
    final_rebalanced: final, after its I weights rebalanced to the noiseless input (stage rebalance)

Stages:
    rebalance: run final for 30 s with the noise off and a high, decaying balance rate (as in the training warm-up).
    run_<condition>: 30 s of N_REPEATS repeats, in one batch. Episodes have no time limit: an episode ends only when the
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
from pathlib import Path

import diffrax as dfx
import equinox as eqx
import numpy as np
from diffrax import SaveAt
from jax import numpy as jnp
from jax import random as jr
from jaxtyping import Array

from adaptive_snn.models.agent_env_system import SystemState
from adaptive_snn.models.networks import GatedLIFNetwork
from adaptive_snn.simulation_configs.pendulum_AC_config import create_pendulum_AC_config
from adaptive_snn.solver import solve_ODE_batched
from adaptive_snn.utils.runner import load_final_state, run_simulation, setup_simulation
from adaptive_snn.utils.save_helper import save_named_result

TRAINING_RUN = (
    "results/pendulum_main_run_final_20261104_083430/results/"  # Folder name on Snellius (fresh_seeds locally)
    "GatedLIFNetwork_delta_V_-11_pendulum_AC_cfg_1_lr_1000.0_noise_floor_2e-08_key_seed_20202_chunk_2.npz"
)
ONSET_STATE = "results/pendulum_showcase_20261113_181816/results/learning_onset_state.npz"  # From the first showcase
KEY_SEED = 20202  # Must match the training run: the key also sets the network structure
N_NEURONS = 1000
LEARNING_ONSET = 300.0  # actor_warmup_time of the training run
MAX_ANGLE, MAX_VELOCITY = 30 * jnp.pi / 180, 90 * jnp.pi / 180
INIT_ANGLE, INIT_VELOCITY = (
    5 * jnp.pi / 180,
    10 * jnp.pi / 180,
)  # Initial states are drawn from +- these values

RUN_DURATION = 30.0
N_REPEATS = 6
REPEAT_SEED = 0

REBALANCE_DURATION = 30.0
REBALANCE_START_RATE = (
    15.0  # Start of the balance rate schedule of the training warm-up
)
BALANCE_SAVE_INTERVAL = 10e-3

GRID_SIZE = 21  # States per dimension of the policy sweep
SWEEP_DURATION = 0.8
SWEEP_DISCARD = 0.3  # Transient (s) before the rates have settled to the held state
SWEEP_BATCH = 147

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


def make_config(N_neurons=N_NEURONS, noise=True, training=False):
    """The config of the training run; with training=False, all plasticity is off and episodes have no time limit.
    noise=False switches the exploration noise off."""
    cfg = create_pendulum_AC_config(
        N_neurons=N_neurons,
        model_cls=GatedLIFNetwork,
        encoding_grid_shape=(16, 16),
        key=jr.PRNGKey(KEY_SEED),
        initial_angle_range=(-INIT_ANGLE, INIT_ANGLE),
        initial_angular_velocity_range=(-INIT_VELOCITY, INIT_VELOCITY),
        max_allowed_angle=MAX_ANGLE,
        max_allowed_angular_velocity=MAX_VELOCITY,
        max_episode_time=2.0 if training else jnp.inf,
    )
    cfg.noise_floor = jnp.asarray(2e-8)
    cfg.use_noise = jnp.array([noise])
    cfg.base_network_kwargs["tau_spike_filter"] = jnp.asarray(100e-3)
    cfg.reward_predictor_kwargs["tau_filtered_input"] = 0.1
    cfg.delta_V = jnp.power(jnp.float64(2), jnp.float64(-11))
    cfg.tau_charge = jnp.asarray(1.0)
    if training:
        cfg.lr = jnp.asarray(1000.0)
        cfg.critic_lr = 0.05
        cfg.additional_args["balance_rate"] = jnp.asarray(0.1)
        cfg.get_balance_rate = lambda t, state, args: jnp.max(
            jnp.array([15 - t * 15 / 100, args["balance_rate"]])
        )
    else:
        cfg.lr = jnp.asarray(0.0)
        cfg.critic_lr = jnp.asarray(0.0)
        cfg.get_balance_rate = lambda t, state, args: jnp.asarray(0.0)
    return cfg


def make_repeats(n, seed=REPEAT_SEED):
    """Keys (n, 3, 2) for the (noise, input spikes, environment resets) of each repeat, and initial pendulum states
    (n, 3), drawn uniformly from the initial-state range of training."""
    keys = jr.split(jr.PRNGKey(seed), n * 4).reshape(n, 4, 2)
    u = jax.vmap(lambda k: jr.uniform(k, (2,), minval=-1.0, maxval=1.0))(keys[:, 3])
    env_states = jnp.stack(
        [u[:, 0] * INIT_ANGLE, u[:, 1] * INIT_VELOCITY, jnp.zeros(n)], axis=1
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
    cfg = make_config(N_neurons, training=True)
    cfg.t0, cfg.t1 = 0.0, LEARNING_ONSET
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


def rebalance(state, results_dir, N_neurons=N_NEURONS, duration=REBALANCE_DURATION):
    """Let the I weights rebalance to the noiseless input: run with the noise off and a balance rate decaying linearly
    from REBALANCE_START_RATE to 0 over duration, the pendulum running as usual (but the actor and critic frozen).
    Saves the balance over time and the final state to rebalanced_state.npz, and returns the final state."""
    cfg = make_config(N_neurons, noise=False)
    cfg.get_balance_rate = lambda t, s, args: jnp.maximum(
        REBALANCE_START_RATE * (1 - t / duration), 0.0
    )
    cfg.t0, cfg.t1 = 0.0, duration
    cfg.save_at = SaveAt(
        ts=jnp.arange(0.0, duration, BALANCE_SAVE_INTERVAL), fn=balance_record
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
    duration=RUN_DURATION,
    n_repeats=N_REPEATS,
):
    """Run n_repeats repeats of one network for duration; saves run_<name>.npz with a leading repeat axis. Spikes are
    bit-packed along the neuron axis: np.unpackbits(spikes, axis=-1, count=N_neurons).astype(bool)."""
    cfg = make_config(N_neurons, noise=noise)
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
    grid_size=GRID_SIZE,
    duration=SWEEP_DURATION,
    discard=SWEEP_DISCARD,
    batch_size=SWEEP_BATCH,
):
    """Hold the pendulum at each state of a grid and record the torque, critic value and mean rate of each neuron;
    saves policy_sweep_<name>.npz. All states share the input spike and noise keys."""
    cfg = make_config(N_neurons, noise=noise)
    cfg.env_warmup_fn = lambda t, env_state, args: jnp.asarray(
        True
    )  # Hold the pendulum at its initial state
    cfg.episode_end_fn = lambda t, x, args: jnp.asarray(False)
    angles = np.linspace(-MAX_ANGLE, MAX_ANGLE, grid_size)
    velocities = np.linspace(-MAX_VELOCITY, MAX_VELOCITY, grid_size)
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
