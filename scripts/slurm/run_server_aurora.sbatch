#!/bin/bash
#SBATCH --job-name=selfie-yaw-server
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --no-requeue
#SBATCH --output=/ceph_data/pjw031003/khuda10th/logs/server-%j.out
#SBATCH --error=/ceph_data/pjw031003/khuda10th/logs/server-%j.err

set -euo pipefail

PROJECT_CEPH="/ceph_data/pjw031003/khuda10th"
ARCHIVE_SRC="${1:-${PROJECT_CEPH}/results/latest_phase1.tar.gz}"
WORK_DIR="/local_datasets/pjw031003/work-${SLURM_JOB_ID}"
PORT=$((18000 + SLURM_JOB_ID % 10000))
API_KEY="${API_KEY:-change-me-demo-key}"

CHILD_PIDS=()
cleanup() {
    for pid in "${CHILD_PIDS[@]:-}"; do
        kill "${pid}" 2>/dev/null || true
    done
    wait 2>/dev/null || true
    rm -rf "${WORK_DIR}" || true
}
trap cleanup EXIT

df -h /local_datasets
mkdir -p "${WORK_DIR}/bin" "${WORK_DIR}/cache/tmp" "${WORK_DIR}/cache/xdg" "${WORK_DIR}/cache/hf" \
         "${WORK_DIR}/cache/pip" "${WORK_DIR}/cache/uv" "${WORK_DIR}/cache/python" \
         "${WORK_DIR}/cache/triton" "${WORK_DIR}/cache/torch_ext" "${WORK_DIR}/repo" "${WORK_DIR}/artifacts"

export TMPDIR="${WORK_DIR}/cache/tmp"
export XDG_CACHE_HOME="${WORK_DIR}/cache/xdg"
export HF_HOME="${WORK_DIR}/cache/hf"
export PIP_CACHE_DIR="${WORK_DIR}/cache/pip"
export UV_CACHE_DIR="${WORK_DIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${WORK_DIR}/cache/python"
export TRITON_CACHE_DIR="${WORK_DIR}/cache/triton"
export TORCH_EXTENSIONS_DIR="${WORK_DIR}/cache/torch_ext"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

cp -a "${PROJECT_CEPH}/src/." "${WORK_DIR}/repo/"
cp "${ARCHIVE_SRC}" "${WORK_DIR}/phase1.tar.gz"
tar -xzf "${WORK_DIR}/phase1.tar.gz" -C "${WORK_DIR}/artifacts"
cd "${WORK_DIR}/repo"

curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="${WORK_DIR}/bin" sh
export PATH="${WORK_DIR}/bin:${PATH}"

uv venv --python 3.12 "${WORK_DIR}/venv"
source "${WORK_DIR}/venv/bin/activate"
uv pip install --no-cache torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --no-cache -e ".[server]" "transformers>=4.49,<5.0"

export RANKER_ARTIFACT_DIR="${WORK_DIR}/artifacts/runs/v1"
export MEDIAPIPE_DETECTOR_MODEL_PATH="${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite"
export API_KEY="${API_KEY}"

NODE_NAME="$(hostname)"
echo "================================================================"
echo "Selfie Yaw Guide Server starting on ${NODE_NAME}:${PORT}"
echo "Tunnel from Mac: ssh -N -L 8000:${NODE_NAME}:${PORT} aurora"
echo "Health check:    curl http://127.0.0.1:8000/health"
echo "================================================================"

uvicorn server.app:app --host 127.0.0.1 --port "${PORT}" &
SERVER_PID=$!
CHILD_PIDS+=("${SERVER_PID}")
wait "${SERVER_PID}"
