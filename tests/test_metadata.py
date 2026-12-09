import json

import jax.numpy as jnp
import jax.random as jr
import numpy as np

from adaptive_snn.simulation_configs.pendulum import (
    PendulumParams,
    build_pendulum_config,
)
from adaptive_snn.simulation_configs.single_synapse import (
    SingleSynapseParams,
    build_single_synapse_config,
)
from adaptive_snn.utils.config import SimulationConfig
from adaptive_snn.utils.metadata import collect_metadata, load_params, to_jsonable


def test_to_jsonable_converts_config_values():
    assert to_jsonable(jnp.asarray(0.5)) == 0.5
    assert to_jsonable(jnp.inf) == float("inf")
    assert to_jsonable((1, jnp.asarray([1, 2]))) == [1, [1, 2]]
    assert to_jsonable(jr.PRNGKey(0)) == [0, 0]
    assert to_jsonable(jr.key(0)) == [0, 0]
    assert to_jsonable({"a": np.float64(2.0)}) == {"a": 2.0}
    assert to_jsonable(SimulationConfig) == "adaptive_snn.utils.config.SimulationConfig"
    summary = to_jsonable(jnp.ones(100, dtype=bool))
    assert summary["shape"] == [100] and summary["mean"] == 1.0
    assert "lambda" in to_jsonable(lambda x: x)


def test_metadata_records_git_state():
    git = collect_metadata()["git"]
    assert git["source"] == "git"
    assert len(git["commit"]) == 40
    assert all(not f.startswith(" ") for f in git["dirty_files"])


def test_print_to_file_writes_json(tmp_path):
    config = SimulationConfig(
        save_file=str(tmp_path / "result"),
        lr=jnp.asarray(3.0),
        additional_args={"flag": jnp.asarray(True)},
        environment_kwargs={"key": jr.PRNGKey(1), "max_episode_time": 2.0},
    )
    config.print_to_file()
    data = json.loads((tmp_path / "result_info.json").read_text())
    assert set(data) == {"metadata", "params", "settings", "config"}
    assert "params" not in data["config"] and "settings" not in data["config"]
    assert data["config"]["lr"] == 3.0
    assert data["config"]["additional_args"] == {"flag": True}
    assert data["config"]["environment_kwargs"]["max_episode_time"] == 2.0


def test_params_round_trip_through_info_file(tmp_path):
    for params, config in [
        (
            PendulumParams(N_neurons=10, delta_V_exponent=jnp.inf, seed=3),
            lambda p: build_pendulum_config(p, t1=1.0),
        ),
        (
            SingleSynapseParams(twin=True, balance_rate=2.0),
            lambda p: build_single_synapse_config(p, t1=1.0),
        ),
    ]:
        cfg = config(params)
        cfg.save_file = str(tmp_path / type(params).__name__)
        cfg.print_to_file()
        loaded = load_params(type(params), cfg.normalized_save_file())
        # NaN != NaN, so compare the JSON forms
        assert json.dumps(to_jsonable(loaded)) == json.dumps(to_jsonable(params))
        assert (
            type(
                loaded.rates if hasattr(loaded, "rates") else loaded.encoding_grid_shape
            )
            is tuple
        )
