import diffrax as dfx
import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffrax import SaveAt

from adaptive_snn.simulation_configs.single_synapse import (
    SingleSynapseParams,
    build_single_synapse_config,
)
from adaptive_snn.solver import solve_ODE
from adaptive_snn.utils.runner import (
    restore_state,
    setup_simulation,
    simulate_in_chunks,
)

DT = 1e-4


def _config(seed=0):
    return build_single_synapse_config(
        SingleSynapseParams(seed=seed, learned_weight=1.0, balance=0.01),
        t1=1.0,
    )


def _save_V(t0, t1):
    return SaveAt(
        t0=True, steps=True, fn=lambda t, x, args: x.agent_state.network_state.V
    )


def test_chunks_continue_where_the_previous_chunk_ended():
    """Every chunk starts from the final state of the previous one, and the first chunk equals a single run.

    A chunked run is not identical to a single run over the whole time: the noise increments are drawn from the exact
    step times (diffrax's UnsafeBrownianPath), which are computed from the chunk start and so differ in rounding.
    """
    cfg = _config()
    sols = [sol for _, sol in simulate_in_chunks(cfg, [0.0, 0.01, 0.02], _save_V)]
    # The first saved V of a chunk is its initial state, which must be the last saved V of the previous chunk
    assert jnp.array_equal(sols[1].ys[0][0], sols[0].ys[0][-1])
    assert jnp.array_equal(sols[0].ys[0][-1], sols[0].ys[1].agent_state.network_state.V)

    model, args, key = setup_simulation(_config())
    single = solve_ODE(
        model,
        dfx.EulerHeun(),
        0.0,
        0.01,
        DT,
        model.initial,
        save_at=_save_V(0.0, 0.01),
        args=args,
        key=key,
    )
    assert jnp.array_equal(sols[0].ys[0], single.ys)


def test_batched_chunks_match_individual_runs():
    configs = [_config(seed) for seed in (1, 2)]
    times = [0.0, 0.005, 0.01]
    (_, batched), *_ = list(simulate_in_chunks(configs, times, _save_V))[-1:]
    for i, seed in enumerate((1, 2)):
        (_, single), *_ = list(simulate_in_chunks(_config(seed), times, _save_V))[-1:]
        assert jnp.allclose(batched.ys[0][i], single.ys[0], rtol=0, atol=1e-12)


def test_configs_describe_their_chunk():
    cfg = _config()
    seen = []
    for chunk, sol in simulate_in_chunks(cfg, [0.0, 0.002, 0.004], _save_V):
        seen.append((chunk, cfg.t0, cfg.t1))
        assert sol.ts[0] == pytest.approx(cfg.t0) and sol.ts[-1] == pytest.approx(
            cfg.t1
        )
    assert seen == [(0, 0.0, 0.002), (1, 0.002, 0.004)]


def test_restore_state_fixes_dtypes_and_keeps_denormals():
    model, _, _ = setup_simulation(_config())
    template = model.initial
    # Saved states are float32; include a float32 denormal, which must survive the cast to float64
    saved = jax.tree.map(lambda x: np.asarray(x, dtype=np.float32), template)
    denormal = np.float32(1e-40)
    saved.agent_state.network_state.V[0] = denormal

    restored = restore_state(model, saved)
    assert jax.tree.structure(restored) == jax.tree.structure(template)
    for leaf, like in zip(jax.tree.leaves(restored), jax.tree.leaves(template)):
        assert leaf.dtype == like.dtype
    assert restored.agent_state.network_state.V[0] == np.float64(denormal) != 0.0


def test_restore_state_rejects_states_of_other_models():
    model, _, _ = setup_simulation(_config())
    with pytest.raises(ValueError, match="leaves"):
        restore_state(model, jax.tree.leaves(model.initial)[:-1])


def test_chunks_start_from_given_state():
    cfg = _config()
    model, _, _ = setup_simulation(cfg)
    shifted_V = model.initial.agent_state.network_state.V + 1e-3
    y0 = eqx.tree_at(lambda s: s.agent_state.network_state.V, model.initial, shifted_V)
    save_initial_V = lambda t0, t1: SaveAt(t0=True, fn=_save_V(t0, t1).subs.fn)
    ((_, sol),) = simulate_in_chunks(cfg, [0.0, DT], save_initial_V, y0)
    assert jnp.array_equal(sol.ys[0][0], shifted_V)


def test_new_times_do_not_recompile():
    # The times are traced, not static: a simulation over another interval reuses the compiled simulation loop
    from adaptive_snn.solver.solver import _integrate

    model, args, key = setup_simulation(_config())
    save_at = _save_V(0.0, 0.0)
    solve = lambda t0, t1: solve_ODE(
        model, dfx.EulerHeun(), t0, t1, DT, model.initial, save_at, args=args, key=key
    )
    solve(0.0, 0.002)
    n_compiled = _integrate._cached._cache_size()
    solve(0.002, 0.004)
    solve(0.013, 0.015)
    assert _integrate._cached._cache_size() == n_compiled
