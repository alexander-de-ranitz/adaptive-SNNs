import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from diffrax import SaveAt
from test_simulation import _minimal_sim_config

from adaptive_snn.utils.results import (
    load_final_state,
    load_result,
    save_part_of_state,
    save_result,
    save_results,
)
from adaptive_snn.utils.runner import (
    restore_state,
    run_batched_simulation,
    run_simulation,
)


class _Summary(eqx.Module):
    mean_V: jnp.ndarray


def _mean_V(t, x, args):
    return _Summary(mean_V=jnp.mean(x.agent_state.network_state.V))


def _config(tmp_path, name, save_fn=_mean_V):
    cfg = _minimal_sim_config()
    cfg.t1 = cfg.t0 + 5 * cfg.dt
    cfg.save_at = SaveAt(ts=jnp.linspace(cfg.t0, cfg.t1, 3), fn=save_fn)
    cfg.save_file = str(tmp_path / name)
    return cfg


def test_save_and_load(tmp_path):
    cfg = _config(tmp_path, "out")
    sol, _ = run_simulation(cfg)
    save_results(cfg, sol)

    out = load_result(tmp_path / "out.npz")
    assert set(out) == {"mean_V", "ts"}
    assert out["mean_V"].dtype == np.float32  # Downcast
    np.testing.assert_allclose(out["mean_V"], sol.ys.mean_V, rtol=1e-6)
    assert out["ts"].dtype == np.float64  # Kept at full precision
    np.testing.assert_array_equal(out["ts"], sol.ts)
    assert (tmp_path / "out_info.json").exists()
    assert load_final_state(tmp_path / "out.npz") is None


@pytest.mark.parametrize(
    "save_fn, names",
    [
        (
            lambda t, x, args: save_part_of_state(x, V=True, S=True),
            {"agent_state.network_state.V", "agent_state.network_state.S"},
        ),
        (lambda t, x, args: {"V": x.agent_state.network_state.V}, {"V"}),
        (lambda t, x, args: (x.agent_state.network_state.V,), {"0"}),
    ],
)
def test_records_are_named_by_their_path(tmp_path, save_fn, names):
    cfg = _config(tmp_path, "out", save_fn)
    sol, _ = run_simulation(cfg)
    save_results(cfg, sol)
    assert set(load_result(tmp_path / "out.npz")) == names | {"ts"}


def test_unnamed_and_reserved_records_are_rejected(tmp_path):
    ts = jnp.zeros(3)
    with pytest.raises(ValueError, match="must name its arrays"):
        save_result(tmp_path / "a", jnp.zeros(3), ts)
    with pytest.raises(ValueError, match="reserved"):
        save_result(tmp_path / "b", {"ts": jnp.zeros(3)}, ts)


def test_final_state_round_trip(tmp_path):
    cfg = _config(tmp_path, "out")
    sol, model = run_simulation(cfg, return_final_state=True)
    save_results(cfg, sol, final_state=True)

    assert set(load_result(tmp_path / "out.npz")) == {"mean_V", "ts"}
    restored = restore_state(model, load_final_state(tmp_path / "out.npz"))
    for leaf, saved in zip(jax.tree.leaves(restored), jax.tree.leaves(sol.ys[1])):
        assert leaf.dtype == saved.dtype
        np.testing.assert_allclose(leaf, saved, rtol=1e-6)


def test_batched_save(tmp_path):
    configs = [_config(tmp_path, f"batched{i}") for i in range(2)]
    configs[1].key = 1
    sols, _ = run_batched_simulation(configs, return_final_state=True)
    save_results(configs, sols, final_state=True)

    for i in range(2):
        path = tmp_path / f"batched{i}.npz"
        np.testing.assert_allclose(
            load_result(path)["mean_V"], sols.ys[0].mean_V[i], rtol=1e-6
        )
        assert load_final_state(path) is not None


def test_load_rejects_other_files(tmp_path):
    np.savez(tmp_path / "other.npz", ys=np.zeros(3))
    with pytest.raises(ValueError, match="not a result file"):
        load_result(tmp_path / "other.npz")
