#!/bin/bash
# Submits the job.sh of a GPU experiment (one GPU per variant, see launch.py --gpu) with one GPU per variants,
# overriding the --gpus and --ntasks of its #SBATCH header:
#
#     scripts/snellius/_templates/submit_gpu.sh <path to job.sh> [<regex> ...]
#
# Only the variants whose name contains a match of one of the regular expressions are run (all variants if none are
# given), e.g. delta_V_-11_ for the gated rule with delta_V = 2^-11. The experiment is the experiment.py next to job.sh.
# Every variant gets --num_cores (from the LAUNCH_ARGS of job.sh) tasks.

set -euo pipefail

MAX_GPUS_PER_NODE=4  # gpu_h100 nodes

if [[ $# -lt 1 ]]; then
    sed -n '2,9p' "$0" | sed 's/^# \{0,1\}//'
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
EXPERIMENT="$(realpath --relative-to="$REPO_DIR" "$EXPERIMENT_DIR" | tr / .).experiment"

LAUNCH_ARGS_LINE="$(grep -E '^export LAUNCH_ARGS=' "$JOB_SCRIPT" || true)"
if ! grep -qE -- '--gpu( |"|$)' <<< "$LAUNCH_ARGS_LINE"; then
    echo "$JOB_SCRIPT does not launch its variants with --gpu" >&2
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
VARIANT_NAMES="$(cd "$REPO_DIR" && JAX_PLATFORMS=cpu python "$REPO_DIR/scripts/snellius/_templates/launch.py" \
    --experiment "$EXPERIMENT" --list "${variant_args[@]}")"
N_VARIANTS="$(wc -l <<< "$VARIANT_NAMES")"

if [[ "$N_VARIANTS" -gt "$MAX_GPUS_PER_NODE" ]]; then
    echo "$N_VARIANTS variants, but a node has only $MAX_GPUS_PER_NODE GPUs; select fewer variants" >&2
    exit 1
fi

echo "Experiment $EXPERIMENT: $N_VARIANTS variant(s), $N_VARIANTS GPU(s), $((N_VARIANTS * CORES_PER_VARIANT)) tasks"
echo "$VARIANT_NAMES" | sed 's/^/    /'

# The variant patterns are passed on to the job (job_template.sh) through the environment
VARIANTS="$*" sbatch --gpus="$N_VARIANTS" --ntasks="$((N_VARIANTS * CORES_PER_VARIANT))" "$JOB_SCRIPT"
