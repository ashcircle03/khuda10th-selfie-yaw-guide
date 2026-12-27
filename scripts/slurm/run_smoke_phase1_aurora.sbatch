#!/bin/bash
#SBATCH --job-name=selfie-yaw-smoke
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:normal:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=00:45:00
#SBATCH --no-requeue
#SBATCH --output=/ceph_data/pjw031003/khuda10th/logs/smoke-phase1-%j.out
#SBATCH --error=/ceph_data/pjw031003/khuda10th/logs/smoke-phase1-%j.err

set -euo pipefail

PROJECT_CEPH="/ceph_data/pjw031003/khuda10th"
WORK_DIR="/local_datasets/pjw031003/work-${SLURM_JOB_ID}"
PORT=$((18000 + SLURM_JOB_ID % 10000))
MAX_VIDEOS="${MAX_VIDEOS:-50}"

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
         "${WORK_DIR}/cache/triton" "${WORK_DIR}/cache/vllm" "${WORK_DIR}/cache/torch_ext" \
         "${WORK_DIR}/repo" "${WORK_DIR}/data/videos" "${WORK_DIR}/artifacts/models"

export TMPDIR="${WORK_DIR}/cache/tmp"
export XDG_CACHE_HOME="${WORK_DIR}/cache/xdg"
export HF_HOME="${WORK_DIR}/cache/hf"
export PIP_CACHE_DIR="${WORK_DIR}/cache/pip"
export UV_CACHE_DIR="${WORK_DIR}/cache/uv"
export UV_PYTHON_INSTALL_DIR="${WORK_DIR}/cache/python"
export TRITON_CACHE_DIR="${WORK_DIR}/cache/triton"
export VLLM_CACHE_ROOT="${WORK_DIR}/cache/vllm"
export TORCH_EXTENSIONS_DIR="${WORK_DIR}/cache/torch_ext"
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export NUMEXPR_NUM_THREADS=2
export TOKENIZERS_PARALLELISM=false

cp -a "${PROJECT_CEPH}/src/." "${WORK_DIR}/repo/"
cd "${WORK_DIR}/repo"

curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="${WORK_DIR}/bin" sh
export PATH="${WORK_DIR}/bin:${PATH}"

uv venv --python 3.12 "${WORK_DIR}/venv"
source "${WORK_DIR}/venv/bin/activate"
# Aurora NVIDIA driver is 12.2 -> use CUDA 12.1 PyTorch wheels (NOT cu13)
uv pip install --no-cache torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --no-cache -e ".[server,train]" "transformers>=4.49,<5.0" accelerate huggingface_hub httpx

python -c "import torch; print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available()); assert torch.cuda.is_available(); print('gpu:', torch.cuda.get_device_name(0))"

echo "=== [1/5] Downloading MediaPipe models + ${MAX_VIDEOS} portrait videos ==="
python -m ml.data.download_hdtf_subset \
    --videos-dir "${WORK_DIR}/data/videos" \
    --models-dir "${WORK_DIR}/artifacts/models" \
    --max-videos "${MAX_VIDEOS}"

echo "=== [2/5] Extracting multi-yaw crops (5-deg buckets, 4 workers) ==="
python -m ml.data.extract_video_yaw \
    --videos-dir "${WORK_DIR}/data/videos" \
    --out-dir "${WORK_DIR}/artifacts/dataset" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --bucket-step 5.0 \
    --frame-stride 3 \
    --workers 4 \
    --max-frames-per-video 1800 \
    --min-left-frames 2 \
    --min-right-frames 2 \
    --pitch-max-deg 15.0 \
    --jaw-open-max 0.30 \
    --max-angular-velocity 30.0 \
    --max-videos "${MAX_VIDEOS}"

python -m ml.labeling.mini_gate sample \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --out "${WORK_DIR}/artifacts/gate_pairs.csv" \
    --num-pairs 50

echo "=== [3/5] Smoke VLM labeling (Qwen2.5-VL-7B-Instruct, dual-image debiased logprob) ==="
T_VLM_START=$(date +%s)
CUDA_VISIBLE_DEVICES=0 python -m ml.labeling.label_vlm_vllm \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --out "${WORK_DIR}/artifacts/pairs_labeled.jsonl" \
    --backend transformers \
    --scoring-mode logprob \
    --min-yaw-gap 10.0 \
    --batch-size 16 \
    --sub-batch-size 8 \
    --max-queries 1200
T_VLM_END=$(date +%s)
echo "VLM smoke elapsed seconds: $((T_VLM_END - T_VLM_START))"

python -c "
import json
from pathlib import Path
from ml.labeling.label_vlm_vllm import compute_label_diagnostics
rows = [json.loads(l) for l in Path('${WORK_DIR}/artifacts/pairs_labeled.jsonl').read_text().splitlines() if l.strip()]
d = compute_label_diagnostics(rows)
d['vlm_elapsed_s'] = $((T_VLM_END - T_VLM_START))
print(json.dumps(d, indent=2))
"

echo "=== [4/5] Training SigLIP image_yaw & pose_only ==="
CUDA_VISIBLE_DEVICES=0 python -m ml.train.train_eval \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --labels "${WORK_DIR}/artifacts/pairs_labeled.jsonl" \
    --mode image_yaw \
    --epochs 20 \
    --out "${WORK_DIR}/artifacts/runs/v1"

CUDA_VISIBLE_DEVICES=0 python -m ml.train.train_eval \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --labels "${WORK_DIR}/artifacts/pairs_labeled.jsonl" \
    --mode pose_only \
    --epochs 20 \
    --out "${WORK_DIR}/artifacts/runs/pose_only"

echo "=== [5/5] Verifying real FastAPI server inference & latency on RTX 3090 ==="
CUDA_VISIBLE_DEVICES=0 python scripts/verify_trained_server.py \
    --artifact-dir "${WORK_DIR}/artifacts/runs/v1" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --out-json "${WORK_DIR}/artifacts/bench_results.json" \
    --port "${PORT}" \
    --runs 20 \
    --warmup 3

# Single archive + single copy back to /ceph_data ONLY after clean completion
ARCHIVE_PATH="${WORK_DIR}/smoke-phase1-${SLURM_JOB_ID}.tar.gz"
tar -czf "${ARCHIVE_PATH}" -C "${WORK_DIR}/artifacts" \
    runs/v1 runs/pose_only dataset/splits.json pairs_labeled.jsonl gate_pairs.csv bench_results.json models
mkdir -p "${PROJECT_CEPH}/results"
cp "${ARCHIVE_PATH}" "${PROJECT_CEPH}/results/"
echo "Saved smoke archive to ${PROJECT_CEPH}/results/smoke-phase1-${SLURM_JOB_ID}.tar.gz"
