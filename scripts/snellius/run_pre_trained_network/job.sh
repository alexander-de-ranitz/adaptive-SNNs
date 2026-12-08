#!/bin/bash
#SBATCH -J run_pre_trained_network
#SBATCH -t 30
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --gpus=1
#SBATCH --mail-user=alexanderderanitz@gmail.com
#SBATCH --mail-type=START,END,FAIL

REPO_DIR="${REPO_DIR:-$HOME/adaptive_SNNs}"

export JOB_NAME="run_pre_trained_network"
# A single run, so run.py is called directly instead of through a launch.py
export LAUNCH_SCRIPT="scripts/snellius/run_pre_trained_network/run.py"
export JAX_PLATFORM="cuda"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"

source "$REPO_DIR/scripts/snellius/_templates/job_template.sh"
