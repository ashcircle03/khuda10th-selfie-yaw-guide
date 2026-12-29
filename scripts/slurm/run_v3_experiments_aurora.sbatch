#!/bin/bash
#SBATCH --job-name=selfie-yaw-v3
#SBATCH --partition=batch_ugrad
#SBATCH --account=ugrad
#SBATCH --gres=gpu:normal:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=02:30:00
#SBATCH --no-requeue
#SBATCH --output=/ceph_data/pjw031003/khuda10th/logs/v3-%j.out
#SBATCH --error=/ceph_data/pjw031003/khuda10th/logs/v3-%j.err

set -euo pipefail

PROJECT_CEPH="/ceph_data/pjw031003/khuda10th"
WORK_DIR="/local_datasets/pjw031003/work-${SLURM_JOB_ID}"
PORT=$((18000 + SLURM_JOB_ID % 10000))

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
         "${WORK_DIR}/repo" "${WORK_DIR}/data/london" "${WORK_DIR}/data/london_votes_export" \
         "${WORK_DIR}/data/biwi" "${WORK_DIR}/artifacts/models" "${WORK_DIR}/out"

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

# Copy repo, vote export, and MediaPipe models ONCE to node-local disk
cp -a "${PROJECT_CEPH}/src/." "${WORK_DIR}/repo/"
cp -a "${PROJECT_CEPH}/datasets/london_votes_export/." "${WORK_DIR}/data/london_votes_export/"
cp -a "${PROJECT_CEPH}/datasets/models/." "${WORK_DIR}/artifacts/models/"
cd "${WORK_DIR}/repo"

curl -LsSf https://astral.sh/uv/install.sh | env UV_UNMANAGED_INSTALL="${WORK_DIR}/bin" sh
export PATH="${WORK_DIR}/bin:${PATH}"

uv venv --python 3.12 "${WORK_DIR}/venv"
source "${WORK_DIR}/venv/bin/activate"
# Aurora driver is 12.2 -> CUDA 12.1 PyTorch wheels
uv pip install --no-cache torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install --no-cache -e ".[server,train]" "transformers>=4.49,<5.0" accelerate bitsandbytes huggingface_hub pyarrow httpx

NUM_GPUS="$(python -c "import torch; n=torch.cuda.device_count(); print(n); assert torch.cuda.is_available() and n >= 1")"
echo "Detected ${NUM_GPUS} healthy CUDA GPUs on $(hostname)"

# Ensure London Set raw images exist on node-local disk (copy from ceph if cached, else download from Figshare CC BY 4.0)
if [[ -d "${PROJECT_CEPH}/datasets/london/neutral_left_3quarter" ]]; then
    cp -a "${PROJECT_CEPH}/datasets/london/." "${WORK_DIR}/data/london/"
else
    echo "[london] Downloading London Set (CC BY 4.0, ~90MB) to node-local disk..."
    python -c "from pathlib import Path; from scripts.prepare_london_vote import download_london_subset; download_london_subset(Path('${WORK_DIR}/data/london'))"
fi

# Unpack HDTF splits + sample_crops from latest_phase1.tar.gz for FastAPI server verification
if [[ -f "${PROJECT_CEPH}/results/latest_phase1.tar.gz" ]]; then
    mkdir -p "${WORK_DIR}/phase1_ref"
    tar -xzf "${PROJECT_CEPH}/results/latest_phase1.tar.gz" -C "${WORK_DIR}/phase1_ref" \
        dataset/splits.json sample_crops
fi

echo "=== [1/4] Phase 1B + Phase 2: SCUT-FBP5500 Backbone x Crop Matrix (Zero-Shot London) ==="
CUDA_VISIBLE_DEVICES=0 python -m ml.train.train_human_scorer \
    --cache-dir "${WORK_DIR}/cache/datasets" \
    --london-dir "${WORK_DIR}/data/london" \
    --summary-csv "${WORK_DIR}/data/london_votes_export/pairs_summary.csv" \
    --v2-preds "${WORK_DIR}/data/london_votes_export/london_v2_preds.json" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --out-dir "${WORK_DIR}/out/matrix"

# Free HF vision backbone & SCUT caches before VLM download to stay safe on shared local NVMe
rm -rf "${WORK_DIR}/cache/hf/hub/models--"* "${WORK_DIR}/cache/datasets" || true
AVAIL_GB=$(df -BG --output=avail /local_datasets | tail -n 1 | tr -dc '0-9')
echo "Free local disk before [2/4] VLM: ${AVAIL_GB} GB"

SKIP_32B_FLAG=""
if [[ "${AVAIL_GB:-0}" -lt 75 ]]; then
    echo "[warn] Skipping Qwen2.5-VL-32B download (avail=${AVAIL_GB}GB < 75GB required for safetensors)"
    SKIP_32B_FLAG="--skip-32b"
fi

echo "=== [2/4] Phase 1A: VLM Teacher Diagnosis (7B orig, 7B gaze-aligned, 32B gaze-aligned) ==="
python -m ml.eval.eval_vlm_london \
    --london-dir "${WORK_DIR}/data/london" \
    --summary-csv "${WORK_DIR}/data/london_votes_export/pairs_summary.csv" \
    --v2-preds "${WORK_DIR}/data/london_votes_export/london_v2_preds.json" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --out-json "${WORK_DIR}/out/vlm_london_diag.json" \
    --batch-7b 4 \
    --batch-32b 1 ${SKIP_32B_FLAG}

# Free VLM weights before downloading BIWI (~18GB extracted)
rm -rf "${WORK_DIR}/cache/hf/hub/models--Qwen"* || true
rm -rf "${WORK_DIR}/cache/hf" || true
mkdir -p "${WORK_DIR}/cache/hf"
df -h /local_datasets

echo "=== [3/4] Phase 3: BIWI Wide-Angle (±45°) Curve Verification & Margin Calibration ==="
CUDA_VISIBLE_DEVICES=0 python -m ml.eval.eval_wide_angle_curves \
    --artifact-dir "${WORK_DIR}/out/matrix/best_v3" \
    --biwi-dir "${WORK_DIR}/data/biwi" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --out-json "${WORK_DIR}/out/wide_angle_report.json" \
    --frame-stride 12 \
    --max-seqs 24

echo "=== [4/4] Real RTX 3090 FastAPI Server Verification & Latency Benchmark (best_v3) ==="
# Build a minimal splits.json referencing local sample_crops or London frames for verify_trained_server
python -c "
import json
from pathlib import Path
out = Path('${WORK_DIR}/out/verify_splits.json')
ref_dir = Path('${WORK_DIR}/phase1_ref/sample_crops')
records = []
test_ids = []
if ref_dir.is_dir():
    for d in sorted(ref_dir.iterdir()):
        if not d.is_dir(): continue
        test_ids.append(d.name)
        for p in sorted(d.glob('*.png')):
            stem = p.stem.replace('yaw_', '')
            sign = -1.0 if stem.startswith('m') else 1.0
            deg = sign * float(stem[1:])
            records.append({'identity_id': d.name, 'yaw_deg': deg, 'pitch_deg': 0.0, 'roll_deg': 0.0, 'crop_path': str(p)})
out.write_text(json.dumps({'train': [], 'val': [], 'test': test_ids, 'records': records}))
print(f'verify_splits records={len(records)} ids={test_ids}')
"

CUDA_VISIBLE_DEVICES=0 python scripts/verify_trained_server.py \
    --artifact-dir "${WORK_DIR}/out/matrix/best_v3" \
    --detector-model "${WORK_DIR}/artifacts/models/blaze_face_short_range.tflite" \
    --landmarker-model "${WORK_DIR}/artifacts/models/face_landmarker.task" \
    --splits "${WORK_DIR}/out/verify_splits.json" \
    --out-json "${WORK_DIR}/out/bench_results_v3.json" \
    --port "${PORT}" \
    --runs 30 \
    --warmup 5

# Package single archive and copy ONCE to /ceph_data after clean completion (never in EXIT trap)
ARCHIVE_PATH="${WORK_DIR}/v3-experiments-${SLURM_JOB_ID}.tar.gz"
tar -czf "${ARCHIVE_PATH}" -C "${WORK_DIR}/out" \
    matrix/best_v3 \
    matrix/v3_experiment_matrix.json \
    matrix/v3_experiment_summary.md \
    vlm_london_diag.json \
    wide_angle_report.json \
    bench_results_v3.json
mkdir -p "${PROJECT_CEPH}/results"
cp "${ARCHIVE_PATH}" "${PROJECT_CEPH}/results/"
echo "Saved v3 archive to ${PROJECT_CEPH}/results/v3-experiments-${SLURM_JOB_ID}.tar.gz"