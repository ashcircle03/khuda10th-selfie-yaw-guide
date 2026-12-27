# SelfieYawGuide — iPhone `ARKit` + 딥러닝 기반 왼얼사/오얼사 및 최적 좌우 셀카 각도(`Yaw*`) 시스템

3인 팀 하루(1-Day) 완성형 구현 모노레포입니다.
상세 설계 문서: [docs/designs/optimal_selfie_yaw_angle_design.md](docs/designs/optimal_selfie_yaw_angle_design.md)

## 구조

* `configs/canonical_v1.json`: Python·Swift 공용 계약(부호 규약: `음수 = 왼얼사`, `양수 = 오얼사`)
* `shared/`: Pydantic v2 API 스키마, `MediaPipe` 얼굴 크롭, 1D Gaussian 스무딩·판정(`scoring.py`), 구조적 Flip 대칭화 `YawSiameseRanker`
* `ml/`: HDTF/인물 영상 다각도 추출(`extract_video_yaw.py`), 3인 미니 게이트(`mini_gate.py`), 4× RTX 3090 샤드 병렬 VLM 라벨러(`label_vlm_vllm.py`), 특징 캐시 고속 학습·평가(`train_eval.py`)
* `server/`: ASGI `≤ 2MB` 차단 + 무디스크 인메모리 FastAPI 추론 서버
* `ios/`: `ARKit` `ARFaceTrackingConfiguration` 단일 세션 3화면 SwiftUI 앱 + `Package.swift` / `project.yml` + XCTest

* `artifacts/`: Aurora 4× RTX 3090 학습 완료 모델 번들(`runs/v1`, `runs/pose_only`), `splits.json`, `pairs_labeled.jsonl`, `bench_results.json`, MediaPipe 모델, 샘플 크롭

## Aurora Phase 1 v2 실측 결과 (Job `137655`, 4× RTX 3090, `aurora-g1`, `00:23:52`)

* **누수 방지 & 크롭 일원화**: `canonical_person_id` 기준 **인물 중복 0건 (`person_leakage=0`)**, Phase 1 학습과 Phase 2 서빙 모두 `blaze_face_short_range.tflite` 크롭 사용
* **데이터셋**: `global-optima-research/HDTF` (450개 영상) → **유효 영상 161개 / 고유 인물 121명 / 1,041 크롭** (`persons: train=85, val=18, test=18`)
* **위치 편향 상쇄 VLM 라벨링** (`Qwen/Qwen2.5-VL-7B-Instruct`, dual-image `delta_debiased = 0.5*(delta_ab - delta_ba)`):
  * **1,177쌍 (2,354회 forward pass) / 88초** (4× RTX 3090)
  * `ab_A_rate=0.0017`, `ba_A_rate=0.0000` → **`debiased_A_rate=0.4376`**, **`decisive_rate=0.2668`**, **`triangle_transitivity=1.0000`** (4/4)
* **정규화 & 체크포인트**: `head_hidden_dim=32` (`26,245` params), `dropout=0.3`, `weight_decay=5e-2`, `embed_noise_std=0.02`, 연속 `val_loss` 최저점 선택, 정확 동률 `0.5` 공정 채점, 3-seed(`42, 43, 44`) 검증

| 지표 (미본 테스트 고유 인물 18명, **누수 0%**) | `image_yaw` v2 (`artifacts/runs/v1`) | `pose_only` v2 (`artifacts/runs/pose_only`) |
|---|---:|---:|
| `val_sym_acc` (val, `-θ/+θ` 대칭 쌍) | **0.8824** (15/17, 95% CI [0.657, 0.967]) | 0.5294 (9/17, 95% CI [0.310, 0.738]) |
| `test_vlm_acc` (3-seed mean ± std) | **0.9130 ± 0.0000** (42/46, 95% CI [0.797, 0.966]) | 0.7246 ± 0.0285 (34/46, 95% CI [0.597, 0.844]) |
| `test_sym_acc` (왼얼사 vs 오얼사, 3-seed) | **0.9167 ± 0.0000** (11/12, 95% CI [0.646, 0.985]) | 0.5000 ± 0.0340 (6/12, 95% CI [0.254, 0.746]) |
| `flip_equiv_rate` (좌우 반전 등변성) | **1.0000** | 1.0000 |
| `non_frontal_rate` (`|opt_yaw| >= 5°`) | **0.5357** (`left=0.04, right=0.18`, raw margin 가드 적용) | 0.0000 |

* **실제 RTX 3090 FastAPI 추론 벤치마크** (`RD_Radio11_001`, 10 프레임, 102 KB, 30회 반복):
  * `server_p50_ms=107.0 ms` (`decode=51.5 ms`, `infer=55.0 ms`), **`server_p95_ms=109.0 ms`**
  * `e2e_p50_ms=110.6 ms`, **`e2e_p95_ms=113.2 ms`**
  * `flip_equiv_ok=true` (`orig=-17.5°`, `flip=+17.5°`, **`diff=0.0°`**)

## 빠른 실행 (1일 워크플로우)

### 1. Python 환경 설치
```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
uv pip install -e ".[server,train,dev]" "transformers>=4.49,<5.0" accelerate huggingface_hub
```

### 2. Phase 1 — Aurora 4× RTX 3090 자동 실행
```bash
# 1) Pytest + 브랜치 커버리지(>=80%) + ruff + mypy 검증 (Job 137516 통과: 19/19, 84.02%)
sbatch --parsable scripts/slurm/run_pytest_aurora.sbatch

# 2) 1 GPU Smoke 테스트 (Job 137517 통과)
sbatch --parsable scripts/slurm/run_smoke_phase1_aurora.sbatch

# 3) 4× RTX 3090 Full Phase 1 (Job 137520 통과)
MAX_VIDEOS=450 sbatch --parsable --exclude=aurora-g6 --export=ALL,MAX_VIDEOS=450 \
  scripts/slurm/run_phase1_aurora.sbatch
```

### 3. Phase 2A — FastAPI 추론 서버 & HTTPS 터널
```bash
# Aurora GPU 노드에서 학습 완료 번들(latest_phase1.tar.gz)로 서버 기동:
API_KEY=demo-secret sbatch --parsable --export=ALL,API_KEY=demo-secret \
  scripts/slurm/run_server_aurora.sbatch
# 로그(logs/server-<JOBID>.out)에 출력된 노드로 SSH 터널 연결 후 HTTPS 터널 노출:
ssh -N -L 8000:<NODE>:<PORT> aurora
cloudflared tunnel --url http://127.0.0.1:8000

# (또는 로컬 RTX 3090/CPU에서 직접 기동)
export RANKER_ARTIFACT_DIR=artifacts/runs/v1
export MEDIAPIPE_DETECTOR_MODEL_PATH=artifacts/models/blaze_face_short_range.tflite
export API_KEY=demo-secret
uvicorn server.app:app --host 127.0.0.1 --port 8000 --workers 1
```

### 4. Phase 2B — iOS 앱 빌드 및 단위 테스트
```bash
# macOS 순수 로직 XCTest 즉시 실행 (6/6 통과):
CLANG_MODULE_CACHE_PATH=/tmp/clang-cache SWIFTPM_MODULECACHE_OVERRIDE=/tmp/swift-cache \
  swift test --package-path ios --scratch-path /tmp/swift-build --disable-sandbox

# 실기 Face ID iPhone 빌드 (무료 Apple 계정 USB 연결):
cp ios/Secrets.xcconfig.example ios/Secrets.xcconfig
# ios/Secrets.xcconfig에 cloudflared HTTPS URL과 API_KEY 입력 후
# xcodegen generate --spec ios/project.yml (또는 Xcode에서 ios/SelfieYawGuide 소스 추가)
```
