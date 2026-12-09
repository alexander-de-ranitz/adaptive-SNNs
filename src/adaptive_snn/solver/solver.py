from functools import partial

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
from diffrax import RESULTS, Euler, SaveAt, Solution, SubSaveAt
from jaxtyping import Array, PyTree

jax.config.update(
    "jax_enable_x64", True
)  # Use float64 for better numerical accuracy in the solver
default_float = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32

# Default args for simulate_noisy_SNN, can be overridden by user-provided args
# provided here for convenience, such that you only need to specify the args relevant to the experiment
# note that is important that these are saved outside of the function definition to avoid recompilation on each call
DEFAULT_ARGS = {
    "get_learning_rate": lambda t, x, args: 0.0,
    "input_spike_fn": lambda t, x, args: jnp.zeros(
        shape=(
            x.W.shape[0],
            x.W.shape[1] - x.W.shape[0],
        )  # shape = (n_neurons, n_inputs)
    ),
    "get_desired_balance": lambda t, x, args: 0.0,
}


def solve_ODE(
    model,
    solver: Euler,
    t0: float,
    t1: float,
    dt0: float,
    y0: PyTree,
    save_at: SaveAt,
    return_final_state: bool = False,
    args: PyTree = None,
    key: jr.PRNGKey = jr.PRNGKey(0),
):
    """
    Fixed-step Euler simulation of a (noisy) SNN model with selective state saving.

    Given a model, a solver, an initial state, and a time interval, simulates the model
    from `t0` to `t1` using fixed step size `dt0`. The state is saved as specified in SaveAt (see https://docs.kidger.site/diffrax/api/saveat/).
    Note that this solver might not interpret the SaveAt object indentically to diffrax. In particular, only a single SubSaveAt is currently supported in save_at.subs.
    Furthermore, the function `fn` in SaveAt is assumed to produce an output shape that is constant over time, i.e., the output shape does not depend on `t` or `y`.

    Notes:
      - Final interval may be shorter than `dt0` if (t1 - t0) is not an integer multiple of dt0.

    Args:
        model: Provides `terms(key)` and `update(t, y, args)`.
        solver: A diffrax solver implementing `.step(...)`.
        t0, t1: Simulation interval.
        dt0: Nominal step size.
        y0: Initial PyTree state.
        save_at: SaveAt object specifying when to save states.
        return_final_state: If True, returns the final state of the simulation in addition to the saved states.
                sol.ys will be a tuple of (saved_states, final_state) in this case. If False, sol.ys will just be the saved states.
        args: Extra args passed to solver/model (PyTree or None).
        key: Optional PRNG key. If None, a default key is used.

    Returns:
        diffrax.Solution with (ts, ys) containing saved times and states.
    """
    # Args are the default args, overridden by any user-provided args
    args = {**DEFAULT_ARGS, **(args or {})}

    # Compute number of steps and save indices/times based on save_at
    n_steps_flt = (t1 - t0) / dt0
    # If n_steps_flt is very close to an integer, round down to avoid floating point issues
    if n_steps_flt - jnp.floor(n_steps_flt) < 1e-6:
        n_steps = jnp.floor(n_steps_flt).astype(int)
    else:
        n_steps = jnp.ceil(n_steps_flt).astype(int)
    save_indices, save_times = compute_save_indices(save_at, t0, t1, dt0, n_steps)
    n_saves = save_indices.shape[0]

    # Preallocate storage for results
    save_fn = save_at.subs.fn
    y0_to_save = save_fn(0.0, y0, args)
    ys = jax.tree_util.tree_map(
        lambda x: jnp.empty((n_saves, *x.shape), x.dtype), y0_to_save
    )

    terms = model.terms(key)

    y_final, ys = run_simulation(
        t0, t1, n_steps, dt0, y0, ys, save_indices, save_fn, terms, args, model, solver
    )

    # If no states were saved, return the final state
    if ys is None:
        ys = y_final
    return Solution(
        t0=t0,
        t1=t1,
        ts=save_times,
        ys=ys if not return_final_state else (ys, y_final),
        interpolation=None,
        stats=None,
        result=RESULTS.successful,
        solver_state=None,
        controller_state=None,
        made_jump=None,
        event_mask=None,
    )


def stack_pytrees(pytrees):
    """Stack array leaves across a sequence of pytrees with identical structure.

    If `pytrees` is not a list or tuple, it is assumed to be stacked already and returned as is.

    Non-array leaves (callables, Python ints/floats, etc.) cannot be stacked, so they
    are only valid if identical across all pytrees (the value from the first element
    is used for them). Callables are exempted from this check, since they are commonly
    distinct closures that are nonetheless intended to behave identically; comparing
    them for equality would compare object identity, not behavior.

    Raises:
        ValueError: if a non-array, non-callable leaf differs across the pytrees.
            This is almost always a bug: the differing per-run values (e.g. a plain
            Python float set per-config) are silently discarded in favor of the first
            pytree's value unless they are wrapped in jnp.asarray(...) so they can be
            stacked into a proper batch dimension.
    """
    if isinstance(pytrees, (list, tuple)):

        def merge(*xs):
            if eqx.is_array(xs[0]):
                return jnp.stack(xs)
            if callable(xs[0]):
                return xs[0]
            if any(x != xs[0] for x in xs[1:]):
                raise ValueError(
                    "Cannot batch pytrees: found differing non-array leaf values "
                    f"{xs} that cannot be stacked. If these values are meant to "
                    "differ per run, wrap them in jnp.asarray(...) so they can be "
                    "stacked into a batch dimension. If they are meant to be shared, "
                    "make them identical across all configs."
                )
            return xs[0]

        return jax.tree.map(merge, *pytrees)
    else:
        return pytrees


def solve_ODE_batched(
    models,
    solver: Euler,
    t0: float,
    t1: float,
    dt0: float,
    y0s: PyTree,
    save_at: SaveAt,
    return_final_state: bool = False,
    args: list[PyTree] = None,
    keys: Array | PyTree = jr.PRNGKey(0),
) -> Array:
    """
    Batched version of solve_ODE, which runs multiple simulations in parallel.

    Models, initial states, args, and keys are stacked along a leading batch dimension.
    Each of them can also be passed already stacked (see `stack_pytrees`), which avoids re-stacking
    on every call. When calling this repeatedly (e.g. per chunk of a long simulation), stacking once
    before the first call is more efficient than stacking on every call.

    Args:
        models: Sequence of models, or stacked models.
        solver: A diffrax solver implementing `.step(...)`.
        t0, t1: Simulation interval.
        dt0: step size.
        y0s: Initial PyTree states, one per simulation, or stacked states.
        save_at: SaveAt object specifying when to save states. Shared across all simulations.
        args: List of args dicts, one per simulation (PyTree or None), or stacked args.
        keys: Sequence of PRNG keys, one per simulation, or a stacked key array.
    Returns:
        diffrax.Solution with (ts, ys) carrying a leading batch dimension.
    """
    stacked_models = stack_pytrees(models)
    stacked_y0s = stack_pytrees(y0s)
    stacked_keys = keys if eqx.is_array(keys) else jnp.stack(keys)
    stacked_args = stack_pytrees(args) if args is not None else None

    @eqx.filter_vmap
    def run_in_parallel(model, y0, key, args):
        return solve_ODE(
            model=model,
            solver=solver,
            t0=t0,
            t1=t1,
            dt0=dt0,
            y0=y0,
            save_at=save_at,
            return_final_state=return_final_state,
            args=args,
            key=key,
        )

    return run_in_parallel(stacked_models, stacked_y0s, stacked_keys, stacked_args)


@eqx.filter_jit
def save_state(args, save_fn, carry, t):
    """Helper to save the state at the specified index."""
    y, ys, save_index = carry
    ys = jax.tree_util.tree_map(
        lambda arr, v: arr.at[save_index].set(v), ys, save_fn(t, y, args)
    )
    return (y, ys, save_index + 1)


@eqx.filter_jit
def step(i, carry, t0, t1, dt, solver, terms, args, save_indices, model, save_fn):
    """Inner loop of the simulation. Takes one step and saves if needed."""
    y, ys, save_index = carry

    t0_64 = jnp.asarray(t0, dtype=jnp.float64)
    dt_64 = jnp.asarray(dt, dtype=jnp.float64)
    t1_64 = jnp.asarray(t1, dtype=jnp.float64)

    t_start = t0_64 + i * dt_64
    t_end = t0_64 + (i + 1) * dt_64
    t_end = jnp.minimum(t_end, t1_64)  # Ensure we don't go past t1

    y = model.pre_step_update(t_start, y, args)
    y, _, _, _, _ = solver.step(terms, t_start, t_end, y, args, None, False)
    y = model.update(t_end, y, args)

    # Is save_index in save_indices? If so, save, else do nothing
    y, ys, save_index = jax.lax.cond(
        save_indices.size > 0
        and save_indices[save_index]
        == i
        + 1,  # Check if we need to save at this step (+1 because this is after the step)
        lambda c: save_state(args=args, save_fn=save_fn, carry=c, t=t_end),
        lambda c: c,
        (y, ys, save_index),
    )

    return (y, ys, save_index)


@eqx.filter_jit()
def run_simulation(
    t0, t1, n_steps, dt0, y0, ys, save_indices, save_fn, terms, args, model, solver
):
    """Runs the simulation loop."""

    # Partially apply all fixed arguments to the step function
    step_partial = partial(
        step,
        t0=t0,
        t1=t1,
        dt=dt0,
        solver=solver,
        terms=terms,
        args=args,
        save_indices=save_indices,
        model=model,
        save_fn=save_fn,
    )

    # Save the initial state if needed
    y0, ys, save_index = jax.lax.cond(
        save_indices.size > 0
        and save_indices[0] == 0,  # Check if we need to save at the initial time
        lambda c: save_state(args=args, save_fn=save_fn, carry=c, t=t0),
        lambda c: c,
        (y0, ys, 0),
    )

    # Loop over all intervals
    y_final, ys, save_index = jax.lax.fori_loop(
        0, n_steps, step_partial, (y0, ys, save_index)
    )

    return y_final, ys


def compute_save_indices(save_at: SaveAt, t0, t1, dt, nsteps) -> tuple[Array, Array]:
    """Computes the indices at which to save the state, based on the SaveAt object.

    Setting t0=True or t1=True will always include the initial and final times. Setting steps=True
    will save every step. Setting ts to an array of times will cause the state to be saved at the closest available timepoint to the desired save time.

    Note that the way SaveAt is interpreted here may differ from how diffrax interprets it.

    Args:
        save_at: SaveAt object specifying when to save states.
        t0: Start time of the simulation.
        t1: End time of the simulation.
        dt: Time step size.
        nsteps: Number of steps in the simulation.

    Returns:
        tuple of (save_indices, save_times), where save_indices is an array of indices at which to save, and save_times is an array of the corresponding times.
    """
    if not isinstance(save_at.subs, SubSaveAt):
        raise NotImplementedError(
            "simulate_noisy_SNN currently only supports a single SubSaveAt in save_at.subs."
        )
    if save_at.subs.steps:
        if save_at.subs.ts is not None:
            raise ValueError(
                "Both steps=True and ts specified in save_at.subs; only one of these can be used."
            )

        save_indices = jnp.arange(1, nsteps + 1)
        save_times = jnp.clip(t0 + save_indices * dt, t0, t1)
    else:
        if save_at.subs.ts is not None:
            save_indices = jnp.unique(jnp.rint((save_at.subs.ts - t0) / dt).astype(int))
            if jnp.any(save_indices < 0) or jnp.any(save_indices > nsteps):
                raise ValueError(
                    "Some save_at.subs.ts values are outside the simulation interval [t0, t1]."
                )
            if len(save_indices) < len(save_at.subs.ts):
                raise ValueError(
                    "Some save_at.subs.ts values are too close together to be resolved with the given dt."
                )
            save_times = jnp.clip(t0 + save_indices * dt, t0, t1)
        else:
            save_indices = jnp.array([], dtype=int)
            save_times = jnp.array([], dtype=default_float)
    if save_at.subs.t0:
        if save_indices.size == 0 or save_indices[0] != 0:
            save_indices = jnp.insert(save_indices, 0, 0)
            save_times = jnp.insert(save_times, 0, t0)
    if save_at.subs.t1:
        if save_indices.size == 0 or save_indices[-1] != nsteps:
            save_indices = jnp.append(save_indices, nsteps)
            save_times = jnp.append(save_times, t1)
    return save_indices, save_times
