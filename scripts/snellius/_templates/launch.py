"""Launch every variant of an experiment as a qcg-pilotjob job (see scripts/snellius/_templates/experiment.py).

    python scripts/snellius/_templates/launch.py --output_dir <dir> --experiment <experiment module> [--gpu] [--num_cores N]
        [--variants <regex> ...]

The metadata of the launch, the experiment settings and the params of every variant are written to
<output_dir>/run_info.json; the results and logs go to <output_dir>/results and <output_dir>/logs.
"""

import argparse
import importlib
import os
import re
import shlex
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(
    0, str(REPO_ROOT)
)  # To import the experiment modules (scripts.snellius...)

import jax

# Importing an experiment imports the models, which create jax arrays and thereby start a JAX backend. This process only
# builds and submits the jobs, and stays alive while they run: on a GPU, its backend would preallocate most of the memory
# of a GPU that a job runs on. Set in the config rather than in the environment (JAX_PLATFORMS), which the jobs inherit.
jax.config.update("jax_platforms", "cpu")

from qcg.pilotjob.api.job import Jobs
from qcg.pilotjob.api.manager import LocalManager

from adaptive_snn.utils.metadata import collect_metadata, to_jsonable, write_json

# Server args needed for GPU sweeps driven through SLURM/qcg-pilotjob.
_GPU_SERVER_ARGS = [
    "--net",
    "--disable-nl",
    "--resources",
    "slurm",
    "--envschema",
    "slurm",
]


def _bash_script(module_path: str, cmd_args: list[str], pin_core: bool = False) -> str:
    python = shlex.quote(sys.executable)
    command = f"{python} -u -m {shlex.quote(module_path)} " + " ".join(
        shlex.quote(arg) for arg in cmd_args
    )
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        f'export PYTHONPATH={shlex.quote(str(REPO_ROOT))}:"${{PYTHONPATH:-}}"',
    ]
    if pin_core:
        # A JAX CPU process keeps a second core busy without speeding up, which slows down
        # the other parallel jobs. Pin each job to a free core of the job's own allocation:
        # the core is claimed with a lock held open (fd 9) for the lifetime of the process.
        lines += [
            f"cores=$({python} -c 'import os; print(*sorted(os.sched_getaffinity(0)))')",
            "for core in $cores; do",
            '    exec 9>"${TMPDIR:-/tmp}/core_lock_${SLURM_JOB_ID:-local}_${core}"',
            "    if flock -n 9; then",
            f'        exec taskset -c "$core" {command}',
            "    fi",
            "done",
            'echo "No free core found, running unpinned" >&2',
        ]
    lines.append(f"exec {command}")
    return "\n".join(lines)


def build_jobs(
    run_module: str,
    experiment_module: str,
    variants: list[str],
    log_dir: Path,
    results_dir: Path,
    gpu: bool = False,
    num_cores: int = 1,
    smoke: bool = False,
) -> Jobs:
    """Build one job per variant, which runs run_module with --experiment, --variant and
    --output_file <results_dir>/<variant> (and --smoke if smoke). Set gpu=True to add a GPU to the allocation."""
    jobs = Jobs()
    for name in variants:
        cmd_args = [
            "--experiment",
            experiment_module,
            "--variant",
            name,
            "--output_file",
            str(results_dir / name),
        ]
        if smoke:
            cmd_args.append("--smoke")
        script = _bash_script(run_module, cmd_args, pin_core=not gpu and num_cores == 1)
        stdout = str(log_dir / f"job.out.{name}")
        stderr = str(log_dir / f"job.err.{name}")

        if gpu:
            jobs.add_std(
                name=name,
                execution={
                    "script": script,
                    "stdout": stdout,
                    "stderr": stderr,
                    "wd": str(REPO_ROOT),
                },
                resources={
                    "numNodes": 1,
                    "numCores": {"exact": num_cores},
                    "nodeCrs": {"gpu": 1},
                },
            )
        else:
            jobs.add(
                name=name,
                script=script,
                stdout=stdout,
                stderr=stderr,
                wd=str(REPO_ROOT),
                numCores=num_cores,
                iteration=1,
            )
    return jobs


def select_variants(variants: dict, patterns: list[str] | None) -> dict:
    """The variants whose name contains a match of one of the regular expressions in patterns (all variants if patterns
    is None). Raises an error if a pattern matches no variant, to catch typos."""
    if patterns is None:
        return dict(variants)
    for pattern in patterns:
        if not any(re.search(pattern, name) for name in variants):
            raise ValueError(
                f"Pattern {pattern!r} matches no variant; the variants are: {', '.join(variants)}"
            )
    return {
        name: params
        for name, params in variants.items()
        if any(re.search(pattern, name) for pattern in patterns)
    }


def submit(jobs: Jobs, *, gpu: bool = False) -> None:
    """Submit ``jobs`` to a local qcg-pilotjob manager and wait for completion."""
    if gpu:
        server_args = _GPU_SERVER_ARGS
    elif "SLURM_NTASKS" in os.environ:
        # In a shared (partial-node) Slurm job, qcg's Slurm resource parser pins jobs with taskset
        # to cores numbered from 0 on the whole node, most of which lie outside the job's cpuset
        # ("taskset: failed to set pid ...'s affinity"). Declare the slots explicitly instead,
        # which disables binding and leaves core placement to Slurm's cgroup.
        server_args = ["--nodes", os.environ["SLURM_NTASKS"]]
    else:
        server_args = []
    manager = LocalManager(server_args=server_args)

    print(f"Submitting {len(jobs.jobs())} jobs to the local manager...", flush=True)
    try:
        manager.submit(jobs)
        manager.wait4all()
        manager.finish()
    except Exception as e:
        print(f"ERROR during job submission or execution: {repr(e)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="Launch the variants of an experiment")
    parser.add_argument("--output_dir", type=str, default="results/default_folder/")
    parser.add_argument(
        "--experiment",
        type=str,
        required=True,
        help="Module of the experiment, e.g. scripts.snellius.pendulum_main.experiment",
    )
    parser.add_argument("--gpu", action="store_true", help="Give every job a GPU")
    parser.add_argument("--num_cores", type=int, default=1, help="Cores per job")
    parser.add_argument(
        "--variants",
        type=str,
        nargs="+",
        default=None,
        help="Only launch the variants whose name contains one of these regular expressions (re.search), e.g. "
        "delta_V_-11_. By default, all variants are launched",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="Only print the names of the selected variants, as lines 'VARIANT <name>', and exit (used by "
        "submit_gpu.sh)",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Pass --smoke on to the run module: a short test run of every variant",
    )
    args = parser.parse_args()

    experiment = importlib.import_module(args.experiment)
    variants = select_variants(experiment.VARIANTS, args.variants)
    if args.list:
        for name in variants:
            print(f"VARIANT {name}")
        return
    print(f"Launching {len(variants)} variant(s): {', '.join(variants)}", flush=True)
    output_dir = Path(args.output_dir)
    log_dir, results_dir = output_dir / "logs", output_dir / "results"
    log_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    write_json(
        output_dir / "run_info.json",
        {
            "metadata": collect_metadata(),
            "experiment": args.experiment,
            "run_module": experiment.RUN_MODULE,
            "settings": to_jsonable(experiment.SETTINGS),
            "variants": to_jsonable(variants),
            "smoke": args.smoke,
        },
    )
    jobs = build_jobs(
        experiment.RUN_MODULE,
        args.experiment,
        list(variants),
        log_dir,
        results_dir,
        gpu=args.gpu,
        num_cores=args.num_cores,
        smoke=args.smoke,
    )
    submit(jobs, gpu=args.gpu)


if __name__ == "__main__":
    main()
