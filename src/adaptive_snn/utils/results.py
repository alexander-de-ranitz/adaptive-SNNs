import dataclasses
from pathlib import Path

import jax
import numpy as np
from jaxtyping import PyTree

from adaptive_snn.utils.config import SimulationConfig

FIELDS = "_fields"
RESERVED = {FIELDS, "ts", "final_state", "final_state_tree_def"}


def save_part_of_state(state, **to_save):
    """Copy of a (nested) dataclass state with only the attributes in to_save (given as True) kept; all others are set to
    None.

    to_save can name attributes at any level of the nested dataclass. A kept attribute that is itself a dataclass is kept
    as a whole; to keep only some of its attributes, name those instead.
    """
    saved_state = {}
    for field in dataclasses.fields(state):
        value = getattr(state, field.name)
        if to_save.get(field.name, False):
            saved_state[field.name] = value
        elif dataclasses.is_dataclass(value):
            # Keep the type of the nested state
            saved_state[field.name] = save_part_of_state(value, **to_save)
        else:
            saved_state[field.name] = None
    return type(state)(**saved_state)


def _key_name(key) -> str:
    # GetAttrKey (dataclass field), DictKey, SequenceKey (tuple element) or FlattenedIndexKey
    for attr in ("name", "key", "idx"):
        if hasattr(key, attr):
            return str(getattr(key, attr))
    return str(key)


def _named_leaves(record: PyTree) -> dict[str, jax.Array]:
    named = {
        ".".join(map(_key_name, path)): leaf
        for path, leaf in jax.tree_util.tree_flatten_with_path(record)[0]
    }
    if "" in named:
        raise ValueError(
            "The saved record must name its arrays: let the SaveAt fn return a dataclass, dict or tuple, not a bare "
            "array."
        )
    reserved = RESERVED & named.keys()
    if reserved:
        raise ValueError(f"The record uses reserved names: {sorted(reserved)}")
    return named


def _to_numpy(leaf, downcast_to_float32: bool) -> np.ndarray:
    arr = np.asarray(jax.device_get(leaf))
    if downcast_to_float32 and arr.dtype.kind == "f" and arr.itemsize > 4:
        arr = arr.astype(np.float32)
    return arr


def save_result(
    path,
    record: PyTree,
    ts,
    final_state: PyTree | None = None,
    downcast_to_float32: bool = True,
):
    """Save a record (the output of the SaveAt fn) with its save times ts and, optionally, the final state of the
    simulation, to continue from it later (see load_final_state).

    The record is saved as one named array per leaf, named by its path in the record: "mean_RPE" for a field of a flat
    dataclass, "agent_state.network_state.V" for a nested state (e.g. from save_part_of_state), "V" for a dict entry
    and "0" for the first element of a tuple.

    Floating point arrays of the record and the final state are downcast to float32 to save space, if specified; ts
    is kept at full precision.
    """
    fields = {
        name: _to_numpy(leaf, downcast_to_float32)
        for name, leaf in _named_leaves(record).items()
    }
    extra = {}
    if final_state is not None:
        leaves, treedef = jax.tree.flatten(final_state)
        # Object arrays, since the leaves differ in shape
        values = np.empty(len(leaves), dtype=object)
        for i, leaf in enumerate(leaves):
            values[i] = _to_numpy(leaf, downcast_to_float32)
        tree = np.empty(1, dtype=object)
        tree[0] = treedef
        extra = {"final_state": values, "final_state_tree_def": tree}
    np.savez(
        path,
        **{FIELDS: np.array(list(fields))},
        **fields,
        ts=np.asarray(jax.device_get(ts)),
        **extra,
    )


def save_results(
    configs: SimulationConfig | list[SimulationConfig],
    sols,
    final_state: bool = False,
    downcast_to_float32: bool = True,
):
    """Save the result of every config to its save_file, with an info file (see SimulationConfig.print_to_file).

    Args:
        configs: The config of a simulation (run_simulation) or a list of configs, simulated in one batch
            (run_batched_simulation, simulate_in_chunks).
        sols: The solution of the simulation, with a leading batch dimension for a list of configs.
        final_state: Whether sols.ys is (record, final state), i.e. the simulation returned its final state, which is
            then saved alongside the record.
        downcast_to_float32: See save_result.
    """
    batched = isinstance(configs, (list, tuple))
    for i, config in enumerate(configs if batched else [configs]):
        ys, ts = (
            jax.tree.map(lambda x: x[i], (sols.ys, sols.ts))
            if batched
            else (sols.ys, sols.ts)
        )
        record, state = ys if final_state else (ys, None)
        config.ensure_output_directory()
        config.print_to_file()
        save_result(
            config.normalized_save_file(),
            record,
            ts,
            final_state=state,
            downcast_to_float32=downcast_to_float32,
        )


def load_result(path) -> dict[str, np.ndarray]:
    """The record (by name, see save_result) and the save times ("ts") of a result file."""
    with np.load(Path(path)) as data:
        if FIELDS not in data.files:
            raise ValueError(
                f"{path} is not a result file (no '{FIELDS}' entry); it might be in the old pickled format."
            )
        out = {str(name): data[name] for name in data[FIELDS]}
        out["ts"] = data["ts"]
        return out


def load_final_state(path) -> PyTree | None:
    """The final state saved in a result file, or None if it has none. Restore it on a model before simulating from it
    (see runner.restore_state)."""
    with np.load(Path(path), allow_pickle=True) as data:
        if "final_state" not in data.files:
            return None
        values, tree = data["final_state"], data["final_state_tree_def"]
        return jax.tree.unflatten(tree.item(), list(values))
