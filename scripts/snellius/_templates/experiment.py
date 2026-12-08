"""Shared structure of the experiments run through scripts/snellius/_templates/launch.py.

An experiment is a module (scripts/snellius/<experiment>/experiment.py) that defines:
    RUN_MODULE  module run once per variant, as
                python -m <RUN_MODULE> --experiment <experiment module> --variant <name> --output_file <path>
    SETTINGS    settings shared by all variants (a dataclass instance), e.g. durations and seeds
    VARIANTS    {name: params}, the task parameters of every variant (dataclass instances)
"""

import argparse
import importlib
from types import ModuleType
from typing import Any


def run_parser(description: str) -> argparse.ArgumentParser:
    """Parser of the arguments that launch.py passes to every run; a run module may add its own."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        help="Module of the experiment, e.g. scripts.snellius.pendulum_main.experiment",
    )
    parser.add_argument(
        "--variant", type=str, required=True, help="Name of the variant to run"
    )
    parser.add_argument(
        "--output_file",
        type=str,
        default="results/default_folder/results/result",
        help="Path of the results (without extension)",
    )
    return parser


def load_variant(args: argparse.Namespace) -> tuple[ModuleType, Any, Any]:
    """The experiment module, and the params and settings of the variant selected by the parsed run arguments."""
    experiment = importlib.import_module(args.experiment)
    if args.variant not in experiment.VARIANTS:
        raise KeyError(
            f"Unknown variant {args.variant!r}; {args.experiment} has: {', '.join(experiment.VARIANTS)}"
        )
    return experiment, experiment.VARIANTS[args.variant], experiment.SETTINGS
