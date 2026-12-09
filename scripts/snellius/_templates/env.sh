#!/bin/bash
# Loads the modules and the virtual environment of the experiments on Snellius. Sourced by job_template.sh (in the job)
# and submit_gpu.sh (on the login node).
module load 2025
module load Python/3.13.1-GCCcore-14.2.0

source ~/venvs/adaptive_snns/bin/activate
