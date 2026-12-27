#!/bin/bash
#SBATCH --job-name=selfie-yaw-pytest
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --no-requeue
#SBATCH --output=/ceph_data/pjw031003/khuda10th/logs/pytest-%j.out
#SBATCH --error=/ceph_data/pjw031003/khuda10th/logs/pytest-%j.err

set -euo pipefail

PROJECT_CEPH="/ceph_data/pjw031003/khuda10th"
WORK_DIR="/local_datasets/pjw031003/work-${SLURM_JOB_ID}"

cleanup() {
    local pids
    pids=$(jobs -p || true)
    if [[ -n "${pids}" ]]; then
        kill ${pids} 2>/dev/null || true
        wait ${pids} 2>/dev/null || true
    fi
    rm -rf "${WORK_DIR}" || true
}
trap cleanup EXIT

df -h /local_datasets
mkdir -p "${WORK_DIR}/bin" "${WORK_DIR}/cache/tmp" "${WORK_DIR}/cache/xdg" "${WORK_DIR}/cache/hf" \
         "${WORK_DIR}/cache/pip" "${WORK_DIR}/cache/uv" "${WORK_DIR}/cache/python" \
         "${WORK_DIR}/cache/triton" "${WORK_DIR}/cache/vllm" "${WORK_DIR}/cache/torch_ext" \
         "${WORK_DIR}/repo"

export TMPDIR="${WORK_DIR}/cache/tmp"
export XDG_CACHE_HOME="${WORK_DIR}/cache/xdg"
export HF_HOME="${WORK_DIR}/cache/hf"
export PIP_CACHE_DIR="${WORK_DIR}/cache/pip"
export UV_CACHE_DIR="${WORK_DIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${WORK_DIR}/cache/python"
export TRITON_CACHE_DIR="${WORK_DIR}/cache/triton"
export VLLM_CACHE_ROOT="${WORK_DIR}/cache/vllm"
export TORCH_EXTENSIONS_DIR="${WORK_DIR}/cache/torch_ext"
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

# Copy repo snapshot to node-local disk (never build venv or run pytest on /ceph_data)
cp -a "${PROJECT_CEPH}/src/." "${WORK_DIR}/repo/"
cd "${WORK_DIR}/repo"

# Bootstrap isolated Python 3.12 strictly inside node-local WORK_DIR via uv
curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="${WORK_DIR}/bin" sh
export PATH="${WORK_DIR}/bin:${PATH}"

uv venv --python 3.12 "${WORK_DIR}/venv"
source "${WORK_DIR}/venv/bin/activate"
uv pip install --no-cache torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --no-cache -e ".[server,dev]" "transformers>=4.49,<5.0" huggingface_hub

pytest tests/ -v --cov=shared --cov=server --cov-branch --cov-fail-under=80
ruff check shared/ ml/ server/ scripts/ tests/
mypy shared/ server/
