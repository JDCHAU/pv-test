#!/usr/bin/env bash
#SBATCH --job-name=dino-verify
#SBATCH --partition=sgeneral1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:20:00
#SBATCH --output=dino-verify-%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
source "${PV_ENV:?set PV_ENV to the staged Python environment}/bin/activate"
export PV_RAW_DIR="${PV_RAW_DIR:-${PV_WORK:?set the project work directory}/raw}"
printf '%s  %s\n' 04d27f3400d059fc0cfd7d17dd1909a75bf3ea8fb3eeb48b97cb99e57ee20081 \
    "${PV_WEIGHTS:?set the path to the pretrained weights}" | sha256sum -c -
python -m scripts.verify_splits --images
