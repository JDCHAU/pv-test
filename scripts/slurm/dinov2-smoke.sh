#!/usr/bin/env bash
#SBATCH --job-name=dino-smoke
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:20:00
#SBATCH --output=dino-smoke-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/slurm/dinov2-env.sh"
srun --ntasks=1 --gpus-per-task=1 python -m scripts.dino_dispatch binding
options=()
if [[ ${PV_PROFILE:-0} == 1 ]]; then options+=(--profile); fi
for method in ${PV_METHOD:-probe finetune supcon}; do
    srun --ntasks=1 --gpus-per-task=1 python -m scripts.dinov2 smoke \
        --source "${PV_SOURCE:-combined}" --method "$method" "${options[@]}" \
        --weights "$PV_WEIGHTS" --run-dir "$PV_WORK/smoke/$SLURM_JOB_ID/$method"
done
