#!/bin/bash
# Shared Snellius job template. Each experiment's job.sh should set its own #SBATCH
# header, set the variables below, then source this file.
#
# The arguments of job.sh (e.g. sbatch job.sh delta_V_-11_, see submit_gpu.sh) are regular expressions that select the
# variants to run: they are passed on to LAUNCH_SCRIPT as --variants (see launch.py). Without arguments, all variants run.
# If the first argument is --smoke, LAUNCH_SCRIPT is passed --smoke (a short test run of every variant), and the results
# directory is results/smoke_<RESULT_PREFIX>_<partition>_<start time>.
#
# All output is written straight to $REPO_DIR/results/<RESULT_PREFIX>_<start time>, so the
# results and logs saved before a job is killed (e.g. by the time limit) are kept.
#
# Required:
#   JOB_NAME       label used for the results directory
#   LAUNCH_SCRIPT  path, relative to the repo root, invoked with --output_dir <results directory>
#   JAX_PLATFORM   "cpu" or "cuda"
# Optional:
#   REPO_DIR       repo checkout on the cluster (default: $HOME/adaptive_SNNs)
#   RESULT_PREFIX  results directory prefix (default: $JOB_NAME)
#   LAUNCH_ARGS    extra arguments passed on to LAUNCH_SCRIPT
#   NOTES          free-text description of the run, saved in run_info.json and every _info.json
#   CUDA_VISIBLE_DEVICES  with JAX_PLATFORM "cuda", by default all GPUs of the allocation (0, ..., SLURM_GPUS_ON_NODE - 1)

set -uo pipefail

# submit_gpu.sh submits a job to two partitions, with a --comment that identifies the submission. The copy that
# starts first cancels the pending copy. Copies that started at about the same time all keep running after that, so
# after a short wait, only the running copy with the lowest job ID continues.
if [[ -n "${SLURM_JOB_ID:-}" ]]; then
    JOB_COMMENT="$(squeue -h -j "$SLURM_JOB_ID" -o %k 2>/dev/null || true)"
    if [[ "$JOB_COMMENT" == submit_gpu_* ]]; then
        other_copies() {  # "<job ID> <state>" of the other jobs of this submission
            squeue -h -u "$USER" -o "%i %T %k" | awk -v c="$JOB_COMMENT" -v self="$SLURM_JOB_ID" '$3 == c && $1 != self {print $1, $2}'
        }
        other_copies | awk '$2 == "PENDING" {print $1}' | xargs -r scancel --state=PENDING
        sleep 20
        if other_copies | awk -v self="$SLURM_JOB_ID" '($2 == "RUNNING" || $2 == "CONFIGURING") && $1 + 0 < self + 0' | grep -q .; then
            echo "A copy of this job ($JOB_COMMENT) in another partition is already running; exiting."
            exit 0
        fi
        echo "This copy of the job ($JOB_COMMENT) runs; the copies in other partitions are cancelled or exit."
    fi
fi

REPO_DIR="${REPO_DIR:-$HOME/adaptive_SNNs}"
RESULT_PREFIX="${RESULT_PREFIX:-$JOB_NAME}"

# The arguments of job.sh: this file is sourced, so "$@" are the arguments of job.sh
smoke_args=()
if [[ "${1:-}" == "--smoke" ]]; then
    smoke_args=(--smoke)
    # The smoke test runs in every partition (see submit_gpu.sh): the partition keeps their results directories apart
    RESULT_PREFIX="smoke_${RESULT_PREFIX}_${SLURM_JOB_PARTITION:-local}"
    shift
fi
variant_args=()
if [[ $# -gt 0 ]]; then
    variant_args=(--variants "$@")
fi

OUTPUT_DIR="$REPO_DIR/results/${RESULT_PREFIX}_$(date +%Y%m%d_%H%M%S)"

echo "Starting job $JOB_NAME on $(hostname) at $(date +%Y%m%d_%H%M%S)"
echo "Smoke test: $([[ ${#smoke_args[@]} -gt 0 ]] && echo yes || echo no)"
echo "Variant patterns: ${*:-(all variants)}"
echo "Output directory: $OUTPUT_DIR"
echo "Loading modules..."
source "$REPO_DIR/scripts/snellius/_templates/env.sh"
cd "$REPO_DIR"

mkdir -p "$OUTPUT_DIR/logs" "$OUTPUT_DIR/results"

# Prevent BLAS/OpenMP oversubscription when running many parallel Python jobs.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export JAX_ENABLE_X64=1  # 64-bit precision matters for numerical stability here
export JAX_PLATFORMS="$JAX_PLATFORM"
if [[ "$JAX_PLATFORM" == "cuda" && -z "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    export CUDA_VISIBLE_DEVICES="$(seq -s, 0 $((${SLURM_GPUS_ON_NODE:-1} - 1)))"
fi
echo "CUDA_VISIBLE_DEVICES: ${CUDA_VISIBLE_DEVICES:-}"

echo "Running simulations at $(date)..."
# LAUNCH_ARGS is word-split on purpose, so it can hold several arguments
python -u "$REPO_DIR/$LAUNCH_SCRIPT" --output_dir "$OUTPUT_DIR" ${LAUNCH_ARGS:-} "${smoke_args[@]}" "${variant_args[@]}"
echo "Simulations completed at $(date)."
