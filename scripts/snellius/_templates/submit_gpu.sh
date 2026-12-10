#!/bin/bash
# Submits the job.sh of a GPU experiment (one GPU per variant, see launch.py --gpu) with one GPU per variant, overriding
# the --gpus and --ntasks of its #SBATCH header:
#
#     scripts/snellius/_templates/submit_gpu.sh [--smoke] <path to job.sh> [<regex> ...]
#
# Only the variants whose name contains a match of one of the regular expressions are run (all variants if none are
# given), e.g. delta_V_-11_ for the gated rule with delta_V = 2^-11. The experiment is the experiment.py next to job.sh.
# Every variant gets --num_cores (from the LAUNCH_ARGS of job.sh) tasks.
#
# The job is submitted to every partition in PARTITIONS, with the same job name and a --comment that identifies this
# submission. The copy that starts first runs, and cancels the others (see job_template.sh).
#
# --smoke submits a short test of the full pipeline instead (100 neurons, 2 seeds, 0.8 s, see run.py --smoke), with a
# time limit of SMOKE_TIME_LIMIT minutes and results in results/smoke_<JOB_NAME>_<time>. The smoke test runs in every
# partition (to test each), as the job smoke_<experiment>_<partition> (so that the scancel of job.sh does not cancel the
# pending real job, nor the smoke test in the other partition).

set -euo pipefail

PARTITIONS=(gpu_h100 gpu_a100)
MAX_GPUS_PER_NODE=4  # Both on gpu_h100 and gpu_a100 nodes
SMOKE_TIME_LIMIT=20  # minutes

SMOKE=false
if [[ "${1:-}" == "--smoke" ]]; then
    SMOKE=true
    shift
fi
if [[ $# -lt 1 ]]; then
    echo "Usage: $0 [--smoke] <path to job.sh> [<regex> ...]" >&2
    exit 1
fi
if [[ ! -f "$1" ]]; then
    echo "No such job script: $1" >&2
    exit 1
fi
JOB_SCRIPT="$(realpath "$1")"
shift

REPO_DIR="$(realpath "$(dirname "${BASH_SOURCE[0]}")/../../..")"
EXPERIMENT_DIR="$(dirname "$JOB_SCRIPT")"
if [[ ! -f "$EXPERIMENT_DIR/experiment.py" ]]; then
    echo "No experiment.py next to $JOB_SCRIPT" >&2
    exit 1
fi
EXPERIMENT_PATH="$(realpath --relative-to="$REPO_DIR" "$EXPERIMENT_DIR")"
EXPERIMENT="$(tr / . <<< "$EXPERIMENT_PATH").experiment"

LAUNCH_ARGS_LINE="$(grep -E '^export LAUNCH_ARGS=' "$JOB_SCRIPT" || true)"
if ! grep -qE -- '--gpu( |"|$)' <<< "$LAUNCH_ARGS_LINE"; then
    echo "$JOB_SCRIPT does not launch its variants with --gpu" >&2
    exit 1
fi
if ! grep -qF -- "--experiment $EXPERIMENT " <<< "$LAUNCH_ARGS_LINE "; then
    echo "The LAUNCH_ARGS of $JOB_SCRIPT do not launch $EXPERIMENT" >&2
    exit 1
fi
if ! grep -q "^source .*job_template.sh" "$JOB_SCRIPT"; then
    echo "$JOB_SCRIPT does not source job_template.sh, which cancels the copies in the other partitions" >&2
    exit 1
fi
CORES_PER_VARIANT="$(grep -oP -- '--num_cores \K[0-9]+' <<< "$LAUNCH_ARGS_LINE" || echo 1)"

if [[ -z "${VIRTUAL_ENV:-}" ]]; then
    source "$REPO_DIR/scripts/snellius/_templates/env.sh"
fi

variant_args=()
if [[ $# -gt 0 ]]; then
    variant_args=(--variants "$@")
fi
# Only the lines "VARIANT <name>" are the variants, such that other output cannot change the number of GPUs
VARIANT_NAMES="$(cd "$REPO_DIR" && JAX_PLATFORMS=cpu python "$REPO_DIR/scripts/snellius/_templates/launch.py" \
    --experiment "$EXPERIMENT" --list "${variant_args[@]}" | sed -n 's/^VARIANT //p')"
N_VARIANTS="$(grep -c . <<< "$VARIANT_NAMES" || true)"

if [[ "$N_VARIANTS" -lt 1 ]]; then
    echo "No variants selected" >&2
    exit 1
fi
if [[ "$N_VARIANTS" -gt "$MAX_GPUS_PER_NODE" ]]; then
    echo "$N_VARIANTS variants, but a node has only $MAX_GPUS_PER_NODE GPUs; select fewer variants" >&2
    exit 1
fi

N_TASKS=$((N_VARIANTS * CORES_PER_VARIANT))
sbatch_args=(--gpus="$N_VARIANTS" --ntasks="$N_TASKS")
job_args=()
if [[ "$SMOKE" == true ]]; then
    sbatch_args+=(--time="$SMOKE_TIME_LIMIT")
    job_args+=(--smoke)
else
    # Identifies the copies of this submission (see job_template.sh)
    sbatch_args+=(--comment="submit_gpu_$(date +%Y%m%d_%H%M%S)_$$")
fi
job_args+=("$@")

echo "Experiment $EXPERIMENT: $N_VARIANTS variant(s), $N_VARIANTS GPU(s), $N_TASKS tasks$([[ "$SMOKE" == true ]] && echo ", SMOKE TEST")"
sed 's/^/    /' <<< "$VARIANT_NAMES"

# The variant patterns (and --smoke) are passed on as arguments of job.sh (see job_template.sh)
for partition in "${PARTITIONS[@]}"; do
    partition_args=(--partition="$partition")
    if [[ "$SMOKE" == true ]]; then
        partition_args+=(--job-name="smoke_$(basename "$EXPERIMENT_PATH")_$partition")
    fi
    echo "sbatch ${partition_args[*]} ${sbatch_args[*]} $JOB_SCRIPT ${job_args[*]}"
    sbatch "${partition_args[@]}" "${sbatch_args[@]}" "$JOB_SCRIPT" "${job_args[@]}"
done
