#!/usr/bin/env bash
#SBATCH --job-name=dino-node
#SBATCH --partition=gpu-shared
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=3G
#SBATCH --time=04:00:00
#SBATCH --output=dino-node-%j.out

set -euo pipefail
source "$SLURM_SUBMIT_DIR/scripts/slurm/dinov2-env.sh"
: "${PV_MANIFEST:?set PV_MANIFEST to the path of the run CSV}"
: "${PV_MANIFEST_SHA256:?set PV_MANIFEST_SHA256 to the SHA-256 hash of the run CSV}"
: "${PV_CONFIG:?set PV_CONFIG to the path of the JSON configuration file}"
: "${PV_CONFIG_SHA256:?set PV_CONFIG_SHA256 to the SHA-256 hash of the configuration file}"
: "${PV_OUTPUT:?set PV_OUTPUT to the directory for training and evaluation runs}"
: "${PV_OFFSET:?set the first manifest row (zero based)}"
ranks=${SLURM_NTASKS:?set the number of tasks in the allocation}
step=(srun --ntasks="$ranks" --gpus-per-task=1 --gpu-bind=single:1)
bindings=$("${step[@]}" --kill-on-bad-exit=1 python -m scripts.dino_dispatch binding)
printf '%s\n' "$bindings"
[[ $(printf '%s\n' "$bindings" | sort -u | wc -l) -eq "$ranks" ]] || {
    echo "Expected one distinct GPU PCI address per task" >&2
    exit 1
}
"${step[@]}" --kill-on-bad-exit=0 --output="$PV_WORK/logs/%j-%t.out" python -m scripts.dino_dispatch run \
    --manifest "$PV_MANIFEST" --manifest-sha256 "$PV_MANIFEST_SHA256" \
    --config "$PV_CONFIG" --config-sha256 "$PV_CONFIG_SHA256" \
    --offset "$PV_OFFSET" --weights "$PV_WEIGHTS" --output-root "$PV_OUTPUT" \
    --action "${PV_ACTION:-train}"
