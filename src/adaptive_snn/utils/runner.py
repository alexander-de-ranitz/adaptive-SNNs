from collections.abc import Callable, Iterator
from dataclasses import dataclass

import diffrax as dfx
import jax
import jax.random as jr
from diffrax import SaveAt
from jax import numpy as jnp
from jaxtyping import PyTree

from adaptive_snn.models import AgentEnvSystem
from adaptive_snn.solver import solve_ODE, solve_ODE_batched, stack_pytrees
from adaptive_snn.utils.config import SimulationConfig

jax.config.update("jax_enable_x64", True)


def setup_simulation(
    config: SimulationConfig,
) -> tuple[AgentEnvSystem, PyTree, jr.PRNGKey]:
    """Set up the model, initial state, and key for a simulation based on the config.

    returns:
        model: The AgentEnvSystem model to be simulated.
        args: A dictionary of arguments to be passed to the model during simulation.
        simulation_key: A JAX PRNGKey for random number generation during the simulation."""
    if isinstance(config.key, int):
        key = jr.PRNGKey(config.key)
    else:
        key = config.key

    key, network_key, simulation_key = jr.split(key, 3)

    neuron_model = config.network_cls(
        N_neurons=config.N_neurons,
        N_inputs=config.N_inputs,
        connection_prob_E=config.connection_prob_E,
        connection_prob_I=config.connection_prob_I,
        dt=config.dt,
        initial_weight_matrix=config.initial_weight_matrix,
        initial_input_weight=config.initial_input_weight,
        initial_rec_weight=config.initial_rec_weight,
        fully_connected_input=config.fully_connected_input,
        input_types=config.input_types,
        fraction_excitatory_input=config.fraction_excitatory_input,
        fraction_excitatory_recurrent=config.fraction_excitatory_recurrent,
        rec_weight_std=config.rec_weight_std,
        mean_synaptic_delay=config.mean_synaptic_delay,
        min_noise_std=config.noise_floor,
        input_weight_std=config.input_weight_std,
        key=network_key,
        learn_I_weights=config.learn_I_weights,
        **config.base_network_kwargs,
    )

    agent = config.agent_cls(
        neuron_model=neuron_model,
        reward_prediction_model=config.reward_prediction_model(
            **config.reward_predictor_kwargs
        ),
    )

    model = config.agent_env_system_cls(
        agent=agent,
        environment=config.environment_model(**config.environment_kwargs),
        agent_output_shape=config.network_output_shape,
    )

    args = {
        "get_learning_rate": lambda t, x, args: jnp.where(
            t < args["actor_warmup_time"], 0.0, args["lr"]
        ),
        "get_critic_lr": (
            config.get_critic_lr
            if config.get_critic_lr is not None
            else lambda t, x, args: jnp.where(
                t < args["critic_warmup_time"], 0.0, args["critic_lr"]
            )
        ),
        "network_output_fn": config.network_output_fn,
        "reward_fn": config.reward_fn,
        "input_spike_fn": config.input_spike_fn,
        "get_desired_balance": lambda t, x, args: jnp.array([args["balance"]]),
        "lr": jnp.asarray(config.lr),
        "critic_lr": jnp.asarray(config.critic_lr),
        "actor_warmup_time": jnp.asarray(config.actor_warmup_time),
        "critic_warmup_time": jnp.asarray(config.critic_warmup_time),
        "balance": jnp.asarray(config.balance),
        "noise_scale_hyperparam": jnp.asarray(config.noise_scaling_factor),
    }
    args.update(config.additional_args)

    for field_name in (
        "use_noise",
        "delta_V",
        "critic_input_fn",
        "get_balance_rate",
        "env_warmup_fn",
        "episode_end_fn",
        "RPE_fn",
        "tau_charge",
    ):
        value = getattr(config, field_name)
        if value is not None:
            args[field_name] = value

    return model, args, simulation_key


def restore_state(model: AgentEnvSystem, state: PyTree) -> PyTree:
    """A state (e.g. from load_final_state, or the final state of an earlier simulation) on the pytree structure and
    dtypes of model.initial. Saved states are downcast to float32 and carry stale pytree metadata; without restoring,
    simulating from them fails ("cond branch outputs must have the same pytree structure").
    """
    template = model.initial
    leaves, template_leaves = jax.tree.leaves(state), jax.tree.leaves(template)
    if len(leaves) != len(template_leaves):
        raise ValueError(
            f"State has {len(leaves)} leaves, but the model's state has {len(template_leaves)}"
        )

    def cast(leaf, like):
        if getattr(leaf, "dtype", None) == like.dtype:
            return jnp.asarray(leaf)
        # Convert directly to the target dtype: converting a float32 jax array would flush its denormals to zero
        return jnp.asarray(leaf, dtype=like.dtype)

    return jax.tree.unflatten(
        jax.tree.structure(template), list(map(cast, leaves, template_leaves))
    )


@dataclass
class _Simulation:
    """The simulation of a config, or of a list of configs in one batch (stacked along a leading batch dimension), from
    its current state y."""

    model: AgentEnvSystem
    args: dict
    key: jax.Array
    y: PyTree
    dt: float
    batched: bool

    def solve(self, t0, t1, save_at: SaveAt, return_final_state: bool):
        solver = dfx.EulerHeun()
        if self.batched:
            return solve_ODE_batched(
                models=self.model,
                solver=solver,
                t0=t0,
                t1=t1,
                dt0=self.dt,
                y0s=self.y,
                save_at=save_at,
                return_final_state=return_final_state,
                args=self.args,
                keys=self.key,
            )
        return solve_ODE(
            self.model,
            solver,
            t0,
            t1,
            self.dt,
            self.y,
            save_at=save_at,
            return_final_state=return_final_state,
            args=self.args,
            key=self.key,
        )


def _prepare(
    configs: SimulationConfig | list[SimulationConfig],
    y0s: PyTree | list[PyTree] | None,
) -> tuple[_Simulation, AgentEnvSystem | list[AgentEnvSystem]]:
    """Set up the simulation of a config (with initial state y0s), or of a list of configs in one batch (with a list of
    initial states y0s). Returns the simulation and the (list of) model(s)."""
    batched = isinstance(configs, (list, tuple))
    config_list = list(configs) if batched else [configs]
    dt = config_list[0].dt
    assert all(config.dt == dt for config in config_list), (
        "All configs must have the same dt"
    )

    models, args, keys = map(
        list, zip(*(setup_simulation(config) for config in config_list))
    )
    if y0s is None:
        ys = [model.initial for model in models]
    else:
        ys = [
            restore_state(model, y0)
            for model, y0 in zip(models, y0s if batched else [y0s])
        ]
    if batched:
        # Stacked once: re-stacking the models, args and states every chunk (simulate_in_chunks) makes the host memory
        # grow steadily
        simulation = _Simulation(
            stack_pytrees(models),
            stack_pytrees(args),
            jnp.stack(keys),
            stack_pytrees(ys),
            dt,
            batched,
        )
        return simulation, models
    return _Simulation(models[0], args[0], keys[0], ys[0], dt, batched), models[0]


def run_simulation(
    config: SimulationConfig,
    y0: PyTree | None = None,
    return_final_state: bool = False,
) -> tuple[dfx.Solution, AgentEnvSystem]:
    """Simulate a config from y0 (e.g. from load_final_state; by default the model's initial state).

    Returns the solution and the model. With return_final_state, sol.ys = (saved states, final state). To save the
    result, see results.save_results.
    """
    simulation, model = _prepare(config, y0)
    sol = simulation.solve(config.t0, config.t1, config.save_at, return_final_state)
    return sol, model


def run_batched_simulation(
    configs: list[SimulationConfig],
    y0s: list[PyTree] | None = None,
    return_final_state: bool = False,
) -> tuple[dfx.Solution, list[AgentEnvSystem]]:
    """Simulate a list of configs in one batch, from the states y0s (by default the models' initial states).

    The solution carries a leading batch dimension; see run_simulation for the rest.

    Only array values in the simulations' args are batched. Non-array values (e.g. callables) are taken from the first
    config, so values that differ per simulation (e.g. most hyperparameters) must be arrays (jnp.asarray). All configs
    must give identically shaped states, and have the same time interval and SaveAt.
    """
    assert all(
        config.t0 == configs[0].t0 and config.t1 == configs[0].t1 for config in configs
    ), "All configs must have the same time interval for batched simulation."
    simulation, models = _prepare(configs, y0s)
    sols = simulation.solve(
        configs[0].t0, configs[0].t1, configs[0].save_at, return_final_state
    )
    return sols, models


def simulate_in_chunks(
    configs: SimulationConfig | list[SimulationConfig],
    chunk_times,
    make_save_at: Callable[[float, float], SaveAt],
    y0s: PyTree | list[PyTree] | None = None,
) -> Iterator[tuple[int, dfx.Solution]]:
    """Simulate from chunk_times[0] to chunk_times[-1] in chunks, yielding (chunk index, solution) after every chunk.

    The simulation is set up once, and the final state of every chunk is the initial state of the next. A list of
    configs is simulated in one batch (see run_batched_simulation), and its solutions carry a leading batch dimension.

    Args:
        configs: A config, or a list of configs to simulate in one batch.
        chunk_times: Boundaries of the chunks, e.g. (0.0, 1000.0, 2000.0).
        make_save_at: Returns the SaveAt of the chunk from t0 to t1 (floats).
        y0s: Initial state (a list of states for a list of configs), e.g. from load_final_state. By default, the
            models' initial states.

    Yields:
        (chunk, sol), where sol.ys = (saved states, final state). Before every chunk, the t0, t1 and save_at of the
        configs are set to those of the chunk, such that the info files written for the chunk describe it.
    """
    config_list = list(configs) if isinstance(configs, (list, tuple)) else [configs]
    simulation, _ = _prepare(configs, y0s)
    for chunk, (t0, t1) in enumerate(zip(chunk_times[:-1], chunk_times[1:])):
        t0, t1 = float(t0), float(t1)
        save_at = make_save_at(t0, t1)
        for config in config_list:
            config.t0, config.t1, config.save_at = t0, t1, save_at
        sol = simulation.solve(t0, t1, save_at, return_final_state=True)
        simulation.y = sol.ys[1]
        yield chunk, sol
