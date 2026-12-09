import dataclasses
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jax
import numpy as np
from jaxtyping import PyTree

from adaptive_snn.utils.config import SimulationConfig
from adaptive_snn.utils.metadata import info_file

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


def load_result(path, fields: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """The record (by name, see save_result) and the save times ("ts") of a result file; only the given fields of the
    record, if specified."""
    with np.load(Path(path)) as data:
        if FIELDS not in data.files:
            raise ValueError(
                f"{path} is not a result file (no '{FIELDS}' entry); it might be in the old pickled format."
            )
        names = [str(name) for name in data[FIELDS]] if fields is None else fields
        out = {name: data[name] for name in names}
        out["ts"] = data["ts"]
        return out


@dataclass
class Run:
    """A simulation saved in one or more result files (chunks), with the params and settings of its info files."""

    params: dict[str, Any]
    settings: dict[str, Any] | None
    files: list[Path]  # In time order

    def load(self, fields: Iterable[str] | None = None) -> dict[str, np.ndarray]:
        """The record (see load_result) of all chunks, concatenated in time. A chunk that starts with the final save of
        the previous chunk (e.g. with SaveAt(ts=linspace(t0, t1, n))) has that duplicate dropped."""
        chunks = [load_result(file, fields) for file in self.files]
        kept = [chunks[0]["ts"] > -np.inf]
        for previous, chunk in zip(chunks[:-1], chunks[1:]):
            kept.append(chunk["ts"] > previous["ts"][-1])
        return {
            name: np.concatenate(
                [chunk[name][keep] for chunk, keep in zip(chunks, kept)]
            )
            for name in chunks[0]
        }


def find_runs(directory) -> list[Run]:
    """The runs of the result files in directory, by their info files (see SimulationConfig.print_to_file): result files
    with the same params and settings are the chunks of one run, ordered by the start time (t0) of their config.

    Only the info files are read, such that runs can be selected by their params before their records are loaded.
    """
    chunks = {}
    for file in sorted(Path(directory).glob("*.npz")):
        info = json.loads(info_file(file).read_text())
        key = json.dumps([info["params"], info["settings"]], sort_keys=True)
        chunks.setdefault(key, []).append((info["config"]["t0"], file, info))
    runs = []
    for run_chunks in chunks.values():
        run_chunks.sort(key=lambda chunk: chunk[0])
        t0s = [t0 for t0, _, _ in run_chunks]
        if len(set(t0s)) < len(t0s):
            raise ValueError(
                f"Result files with the same params and start time in {directory}: "
                f"{[file.name for _, file, _ in run_chunks]}"
            )
        info = run_chunks[0][2]
        runs.append(
            Run(info["params"], info["settings"], [file for _, file, _ in run_chunks])
        )
    return runs


def load_final_state(path) -> PyTree | None:
    """The final state saved in a result file, or None if it has none. Restore it on a model before simulating from it
    (see runner.restore_state)."""
    with np.load(Path(path), allow_pickle=True) as data:
        if "final_state" not in data.files:
            return None
        values, tree = data["final_state"], data["final_state_tree_def"]
        return jax.tree.unflatten(tree.item(), list(values))
