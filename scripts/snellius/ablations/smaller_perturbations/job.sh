#!/bin/bash
#SBATCH -J pendulum_ablation_smaller_perturbations
#SBATCH -t 800
#SBATCH -p gpu_h100
#SBATCH -N 1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --gpus=2
#SBATCH --mail-user=alexanderderanitz@gmail.com
#SBATCH --mail-type=START,END,FAIL

REPO_DIR="${REPO_DIR:-$HOME/adaptive_SNNs}"

scancel -u "$USER" --name="$SLURM_JOB_NAME" --state=PENDING

export JOB_NAME="pendulum_ablation_smaller_perturbations"
export LAUNCH_SCRIPT="scripts/snellius/_templates/launch.py"
export LAUNCH_ARGS="--experiment scripts.snellius.ablations.smaller_perturbations.experiment --gpu --num_cores 16"
export JAX_PLATFORM="cuda"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

source "$REPO_DIR/scripts/snellius/_templates/job_template.sh"
