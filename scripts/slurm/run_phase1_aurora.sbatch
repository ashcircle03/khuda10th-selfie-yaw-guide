#!/bin/bash
#SBATCH --job-name=selfie-yaw-phase1
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:normal:4
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=192G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/ceph_data/pjw031003/khuda10th/logs/phase1-%j.out
#SBATCH --error=/ceph_data/pjw031003/khuda10th/logs/phase1-%j.err

set -euo pipefail

PROJECT_CEPH="/ceph_data/pjw031003/khuda10th"
WORK_DIR="/local_datasets/pjw031003/work-${SLURM_JOB_ID}"
PORT=$((18000 + SLURM_JOB_ID % 10000))
MAX_VIDEOS="${MAX_VIDEOS:-400}"
EPOCHS="${EPOCHS:-30}"
LR="${LR:-0.0005}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
EMBED_NOISE_STD="${EMBED_NOISE_STD:-0.02}"
EVAL_SEEDS="${EVAL_SEEDS:-3}"
FRAME_STRIDE="${FRAME_STRIDE:-3}"
BUCKET_STEP="${BUCKET_STEP:-5.0}"
SUB_BATCH_SIZE="${SUB_BATCH_SIZE:-8}"
BATCH_SIZE="${BATCH_SIZE:-16}"
MIN_YAW_GAP="${MIN_YAW_GAP:-10.0}"
MAX_QUERIES_PER_SHARD="${MAX_QUERIES_PER_SHARD:-15000}"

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
         "${WORK_DIR}/repo" "${WORK_DIR}/data/videos" "${WORK_DIR}/artifacts/models" \
         "${WORK_DIR}/artifacts/sample_crops"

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

NUM_GPUS="$(python -c "import torch; n=torch.cuda.device_count(); print(n); assert torch.cuda.is_available() and n >= 1")"
echo "Detected ${NUM_GPUS} healthy CUDA GPUs on $(hostname)"

echo "=== [1/6] Downloading MediaPipe models + ${MAX_VIDEOS} portrait videos ==="
python -m ml.data.download_hdtf_subset \
    --videos-dir "${WORK_DIR}/data/videos" \
    --models-dir "${WORK_DIR}/artifacts/models" \
    --max-videos "${MAX_VIDEOS}"

echo "=== [2/6] Extracting multi-yaw crops (bucket_step=${BUCKET_STEP}, 16 workers) ==="
python -m ml.data.extract_video_yaw \
    --videos-dir "${WORK_DIR}/data/videos" \
    --out-dir "${WORK_DIR}/artifacts/dataset" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --bucket-step "${BUCKET_STEP}" \
    --frame-stride "${FRAME_STRIDE}" \
    --workers 16 \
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

# Pre-download Qwen2.5-VL-7B-Instruct weights once before launching 4 parallel shards
echo "=== [3/6] Pre-caching Qwen2.5-VL-7B-Instruct weights ==="
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen2.5-VL-7B-Instruct')"

echo "=== [4/6] ${NUM_GPUS}x RTX 3090 data-parallel VLM pairwise labeling (debiased logprob) ==="
T_VLM_START=$(date +%s)
SHARD_PIDS=()
for ((i = 0; i < NUM_GPUS; i++)); do
    CUDA_VISIBLE_DEVICES="${i}" python -m ml.labeling.label_vlm_vllm \
        --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
        --out "${WORK_DIR}/artifacts/labels_shard_${i}.jsonl" \
        --backend transformers \
        --scoring-mode logprob \
        --min-yaw-gap "${MIN_YAW_GAP}" \
        --batch-size "${BATCH_SIZE}" \
        --sub-batch-size "${SUB_BATCH_SIZE}" \
        --max-queries "${MAX_QUERIES_PER_SHARD}" \
        --num-shards "${NUM_GPUS}" --shard-idx "${i}" &
    pid=$!
    SHARD_PIDS+=("${pid}")
    CHILD_PIDS+=("${pid}")
done
for pid in "${SHARD_PIDS[@]}"; do
    wait "${pid}"
done
CHILD_PIDS=()
T_VLM_END=$(date +%s)

cat "${WORK_DIR}/artifacts/labels_shard_"*.jsonl > "${WORK_DIR}/artifacts/pairs_labeled.jsonl"
python -c "
import json
from pathlib import Path
from ml.labeling.label_vlm_vllm import compute_label_diagnostics
rows = [json.loads(l) for l in Path('${WORK_DIR}/artifacts/pairs_labeled.jsonl').read_text().splitlines() if l.strip()]
d = compute_label_diagnostics(rows)
d['vlm_elapsed_s'] = $((T_VLM_END - T_VLM_START))
print(json.dumps(d, indent=2))
"

echo "=== [5/6] Training SigLIP image_yaw & pose_only (val_loss ckpt, 3-seed stability) ==="
CUDA_VISIBLE_DEVICES=0 python -m ml.train.train_eval \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --labels "${WORK_DIR}/artifacts/pairs_labeled.jsonl" \
    --mode image_yaw \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --embed-noise-std "${EMBED_NOISE_STD}" \
    --eval-seeds "${EVAL_SEEDS}" \
    --out "${WORK_DIR}/artifacts/runs/v1"

CUDA_VISIBLE_DEVICES=0 python -m ml.train.train_eval \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --labels "${WORK_DIR}/artifacts/pairs_labeled.jsonl" \
    --mode pose_only \
    --epochs "${EPOCHS}" \
    --lr "${LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --embed-noise-std 0.0 \
    --eval-seeds "${EVAL_SEEDS}" \
    --out "${WORK_DIR}/artifacts/runs/pose_only"

echo "=== [6/6] Real FastAPI server verification & latency benchmark ==="
CUDA_VISIBLE_DEVICES=0 python scripts/verify_trained_server.py \
    --artifact-dir "${WORK_DIR}/artifacts/runs/v1" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --splits "${WORK_DIR}/artifacts/dataset/splits.json" \
    --out-json "${WORK_DIR}/artifacts/bench_results.json" \
    --port "${PORT}" \
    --runs 30 \
    --warmup 5

# Save up to 3 sample test identities' crops for offline demo/testing
python -c "
import json, shutil
from pathlib import Path
splits = json.loads(Path('${WORK_DIR}/artifacts/dataset/splits.json').read_text())
dst_root = Path('${WORK_DIR}/artifacts/sample_crops')
for tid in splits['test'][:3]:
    src = Path('${WORK_DIR}/artifacts/dataset/crops') / tid
    if src.is_dir():
        shutil.copytree(src, dst_root / tid, dirs_exist_ok=True)
"

# Single archive + single copy back to /ceph_data ONLY after clean completion (never in EXIT trap)
ARCHIVE_PATH="${WORK_DIR}/phase1-results-${SLURM_JOB_ID}.tar.gz"
tar -czf "${ARCHIVE_PATH}" -C "${WORK_DIR}/artifacts" \
    runs/v1 runs/pose_only dataset/splits.json pairs_labeled.jsonl gate_pairs.csv \
    bench_results.json sample_crops models
mkdir -p "${PROJECT_CEPH}/results"
cp "${ARCHIVE_PATH}" "${PROJECT_CEPH}/results/"
echo "Saved Phase 1 archive to ${PROJECT_CEPH}/results/phase1-results-${SLURM_JOB_ID}.tar.gz"
