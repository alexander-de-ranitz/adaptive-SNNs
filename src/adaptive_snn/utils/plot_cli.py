import argparse
from pathlib import Path


def run_dir(path: Path) -> Path:
    """The results folder (results/<name>) of path, which may also be its results/ subfolder holding the result files."""
    if path.name == "results" and not (path / "results").is_dir():
        return path.parent
    return path


def data_dir(results_dir: Path) -> Path:
    """The folder holding the result files of a results folder (results/<name>/results)."""
    path = run_dir(results_dir) / "results"
    if not path.is_dir():
        raise SystemExit(f"No result files folder {path}")
    return path


def figures_dir_for(results_dir: Path) -> Path:
    """The default figures folder of a results folder: its path with the last "results" component replaced by "figures",
    e.g. results/_old/<name> -> figures/_old/<name>. Paths without such a component map to figures/<name>."""
    results_dir = run_dir(results_dir)
    parts = results_dir.parts
    if "results" not in parts:
        return Path("figures") / results_dir.name
    i = len(parts) - 1 - parts[::-1].index("results")
    return Path(*parts[:i], "figures", *parts[i + 1 :])


def add_output_args(parser: argparse.ArgumentParser, default_out_dir: Path | None):
    """Add -o/--out_dir and --show to the parser of a plotting script."""
    parser.add_argument(
        "-o",
        "--out_dir",
        type=Path,
        default=default_out_dir,
        help="folder to write the figures to"
        + (
            f" (default: {default_out_dir})"
            if default_out_dir is not None
            else " (default: figures/<name> for results/<name>)"
        ),
    )
    parser.add_argument(
        "--show", action="store_true", help="also show the figures after saving them"
    )


def results_parser(**kwargs) -> argparse.ArgumentParser:
    """Parser of a plotting script that plots results folders: one or more results folders (results/<name>), an
    optional output folder (-o/--out_dir) and --show. Keyword arguments are passed to ArgumentParser."""
    parser = argparse.ArgumentParser(**kwargs)
    parser.add_argument(
        "results_dirs",
        type=Path,
        nargs="+",
        metavar="results_dir",
        help="results folder, e.g. results/<name>, whose results/ subfolder holds the result files",
    )
    add_output_args(parser, default_out_dir=None)
    return parser


def single_out_dir(args: argparse.Namespace) -> Path:
    """The output folder of args (see results_parser) when all its results folders go into one set of figures: the
    given --out_dir, else the default of the (single) results folder. The folder is created."""
    if args.out_dir is None and len(args.results_dirs) > 1:
        raise SystemExit("--out_dir is required with more than one results_dir")
    out_dir = args.out_dir or figures_dir_for(args.results_dirs[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def data_and_out_dirs(args: argparse.Namespace) -> list[tuple[Path, Path]]:
    """(data folder, output folder) per results folder of args (see results_parser), each plotted on its own. The
    output folders are created."""
    if args.out_dir is not None and len(args.results_dirs) > 1:
        raise SystemExit("--out_dir can only be given with a single results_dir")
    dirs = [
        (data_dir(results_dir), args.out_dir or figures_dir_for(results_dir))
        for results_dir in args.results_dirs
    ]
    for _, out_dir in dirs:
        out_dir.mkdir(parents=True, exist_ok=True)
    return dirs
