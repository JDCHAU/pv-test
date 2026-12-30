#!/usr/bin/env bash
# Source from a batch allocation, launched from the repository root.
set -euo pipefail
: "${PV_ENV:?set PV_ENV to the Python 3.12 environment}"
: "${PV_WORK:?set PV_WORK to the verified project work directory}"
: "${PV_ROCM_MODULE:?set PV_ROCM_MODULE to the verified GPU-node module}"
: "${PV_WEIGHTS:?set PV_WEIGHTS to the staged safetensors file}"
cd "${SLURM_SUBMIT_DIR:?}"
module load "$PV_ROCM_MODULE"
module list
printf 'Job %s on %s, partition %s, ROCm module %s\n' "$SLURM_JOB_ID" "$(hostname)" "$SLURM_JOB_PARTITION" "$PV_ROCM_MODULE"
source "$PV_ENV/bin/activate"
export PV_RAW_DIR="${PV_RAW_DIR:-$PV_WORK/raw}"
for path in "$PV_RAW_DIR/ism" "$PV_RAW_DIR/pvf" "$PV_WEIGHTS"; do
    [[ -r "$path" ]] || { echo "Missing or unreadable: $path" >&2; exit 1; }
done
export HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=1
export HF_HOME="$PV_WORK/cache/huggingface"
python - <<'PY'
import sys
import timm
import torch
import torchvision

installed = (sys.version_info[:2], torch.__version__, torchvision.__version__, timm.__version__)
expected = ((3, 12), "2.11.0+rocm7.2", "0.26.0+rocm7.2", "1.0.15")
print("Framework versions:", installed, "wheel HIP:", torch.version.hip)
if installed != expected or not (torch.version.hip or "").startswith("7.2"):
    raise SystemExit(f"Unexpected Goethe environment; expected {expected} and HIP 7.2")
PY
