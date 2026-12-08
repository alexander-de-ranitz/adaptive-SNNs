#!/bin/bash
#SBATCH -J pendulum_showcase
#SBATCH -t 120
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mail-user=alexanderderanitz@gmail.com
#SBATCH --mail-type=START,END,FAIL

REPO_DIR="${REPO_DIR:-$HOME/adaptive_SNNs}"

export JOB_NAME="pendulum_showcase"
# A single process, so run.py is called directly instead of through a launch.py
export LAUNCH_SCRIPT="scripts/snellius/pendulum_showcase/run.py"
export JAX_PLATFORM="cuda"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
# To redo failed stages, pass arguments at submission, e.g.:
#   LAUNCH_ARGS="--stages sweep_final_noise_off_rebalanced --rebalanced_state results/<earlier job>/results/rebalanced_state.npz" sbatch job.sh
export LAUNCH_ARGS="${LAUNCH_ARGS:-}"

source "$REPO_DIR/scripts/snellius/_templates/job_template.sh"
