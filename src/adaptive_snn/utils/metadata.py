from __future__ import annotations

import dataclasses
import functools
import inspect
import json
import os
import re
import socket
import sys
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import jax
import numpy as np

from adaptive_snn.utils.git_state import read_git_state

GIT_STATE_FILE = ".git_state.json"
MAX_LISTED_ARRAY_SIZE = 16  # Larger arrays are summarized instead of listed


def _find_repo_root() -> Path | None:
    """First directory, from the working directory or this file upwards, that holds .git or GIT_STATE_FILE."""
    for start in (Path.cwd(), Path(__file__).resolve().parent):
        for directory in (start, *start.parents):
            if (directory / ".git").exists() or (directory / GIT_STATE_FILE).exists():
                return directory
    return None


@functools.cache
def git_state() -> dict[str, Any]:
    """Git state of the code, read from the repository or else from GIT_STATE_FILE. Never raises, since it may be
    called after a long simulation."""
    try:
        root = _find_repo_root()
        if root is None:
            return {"source": None}
        if (root / ".git").exists():
            return {"source": "git", **read_git_state(root)}
        with open(root / GIT_STATE_FILE, encoding="utf-8") as f:
            return {"source": GIT_STATE_FILE, **json.load(f)}
    except Exception as e:
        return {"source": None, "error": repr(e)}


def collect_metadata() -> dict[str, Any]:
    """Metadata of the current process: git state, command line, job, host and time."""
    return {
        "git": git_state(),
        "argv": sys.argv,
        "job_name": os.environ.get("JOB_NAME"),
        "notes": os.environ.get("NOTES"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "host": socket.gethostname(),
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }


def callable_source(fn: Any) -> str:
    """Source of a callable, or its repr if the source is unavailable."""
    try:
        return inspect.getsource(fn).strip()
    except (OSError, TypeError) as e:
        return f"{fn!r} (source unavailable: {e})"


def _array_to_jsonable(value: Any) -> Any:
    if jax.dtypes.issubdtype(value.dtype, jax.dtypes.prng_key):
        value = jax.random.key_data(value)
    value = np.asarray(value)
    if value.size <= MAX_LISTED_ARRAY_SIZE:
        return value.tolist()
    summary: dict[str, Any] = {"shape": list(value.shape), "dtype": str(value.dtype)}
    if value.dtype == bool or np.issubdtype(value.dtype, np.number):
        numeric = value.astype(float)
        summary.update(
            min=float(np.nanmin(numeric)),
            max=float(np.nanmax(numeric)),
            mean=float(np.nanmean(numeric)),
        )
    return summary


def to_jsonable(value: Any) -> Any:
    """Convert a config value to JSON: arrays are listed (or summarized if large), dataclasses become dicts, classes
    are given by their qualified name, and callables by their source code. Anything else falls back to its repr."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (np.ndarray, jax.Array)):
        return _array_to_jsonable(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    if dataclasses.is_dataclass(value):
        return {
            f.name: to_jsonable(getattr(value, f.name))
            for f in dataclasses.fields(value)
        }
    if callable(value):
        return callable_source(value)
    return repr(value)


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.write("\n")


def info_file(result_file: str | Path) -> Path:
    """The info file of a result file: <result file without .npz>_info.json."""
    return Path(re.sub(r"\.npz$", "", str(result_file)) + "_info.json")


def write_info(
    result_file: str | Path,
    *,
    params: Any = None,
    settings: Any = None,
    config: dict[str, Any] | None = None,
) -> None:
    """Write the info file of result_file. Never raises (a traceback is printed instead), since it may be called after
    a long simulation."""
    try:
        info = {
            "metadata": collect_metadata(),
            "params": to_jsonable(params),
            "settings": to_jsonable(settings),
        }
        if config is not None:
            info["config"] = config
        write_json(info_file(result_file), info)
    except Exception:
        traceback.print_exc()


def load_params(cls: type, path: str | Path) -> Any:
    """Params of type cls, read from an info file (or from the info file of a result file)."""
    path = Path(path)
    if not path.name.endswith("_info.json"):
        path = info_file(path)
    with open(path, encoding="utf-8") as f:
        values = json.load(f)["params"]
    # JSON has no tuples, so convert lists back for fields with a tuple default
    defaults = {f.name: f.default for f in dataclasses.fields(cls)}
    return cls(
        **{
            k: tuple(v) if isinstance(defaults.get(k), tuple) else v
            for k, v in values.items()
        }
    )
