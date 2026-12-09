import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


def _git(root: Path, *cmd: str) -> str:
    return subprocess.run(
        ["git", *cmd], cwd=root, capture_output=True, text=True, check=True
    ).stdout.rstrip("\n")


def read_git_state(root: Path) -> dict[str, Any]:
    """Commit, and whether (and which) files differ from it, of the repository at root; saved in the metadata of
    results. Standard library only, such that scripts/sync_to_snellius.sh can run this file directly (python3
    src/adaptive_snn/utils/git_state.py <output file>) to record the git state of code that is synced without its .git
    directory."""
    # Porcelain lines are "XY <path>"; the leading status columns may be spaces, so the output is not stripped
    dirty_files = [
        line[3:] for line in _git(root, "status", "--porcelain").splitlines()
    ]
    return {
        "commit": _git(root, "rev-parse", "HEAD"),
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "recorded_at": datetime.now().isoformat(timespec="seconds"),
    }


if __name__ == "__main__":
    # Used by scripts/sync_to_snellius.sh
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        json.dump(read_git_state(Path.cwd()), f, indent=2)
        f.write("\n")
