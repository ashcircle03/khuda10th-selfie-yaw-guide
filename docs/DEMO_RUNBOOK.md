# 현장 시연 운영 런북 (1-Day Demo Runbook)

## 1. Day-1 최우선 검증 (시작 후 30분 내)
1. Face ID iPhone을 macOS Xcode에 USB 연결(무료 Apple Developer 계정: 서명 후 7일 유효).
2. `ScanView`를 실행하고 고개를 **오른쪽으로 돌려 왼쪽 뺨(왼얼사)이 보이게 했을 때** 상단 `Yaw` 값이 **음수(`-θ`)**, 정면 직립 시 `|Roll| < 5°`인지 확인.

## 2. Aurora 학습 완료 모델 기반 서버 기동 및 HTTPS 연결 체크
* **현재 승격 아티팩트 (`v3`, Job `138031`)**:
  * Aurora: `/ceph_data/pjw031003/khuda10th/results/v3-experiments-138031.tar.gz`
  * 로컬: `artifacts/runs/v3/{weights.pt,config.json}` (`7.5 KB` 선형 Ridge 헤드, `facebook/dinov2-base`, `blazeface_135`) + `artifacts/models/blaze_face_short_range.tflite`
  * `configs/canonical_v1.json` 및 `ios/SelfieYawGuide/Models/CanonicalContracts.swift`: `backbone_id="facebook/dinov2-base"`, `crop_mode="blazeface_135"`, `head_hidden_dim=0`, `min_raw_side_margin=0.065`
* **v3 기준 성능 (London Set 15명 블라인드 투표 Zero-Shot + RTX 3090 벤치)**:
  * `pilot 50`: **`33/48 = 68.75%`** (`r=+0.3785`, 95% CI `[54.7%, 80.1%]`) / 합의 ≥70%: **`16/19 = 84.21%`**
  * `all 202`: **`113/181 = 62.43%`** (`r=+0.2450`, 95% CI `[55.2%, 69.2%]`)
  * `server_p50=95.0ms`, **`server_p95=97.0ms`**, `e2e_p95=100.4ms` (8 프레임, `flip_equiv_diff=0.0°`)
  * 로컬 실행 시: `RANKER_ARTIFACT_DIR=artifacts/runs/v3 MEDIAPIPE_DETECTOR_MODEL_PATH=artifacts/models/blaze_face_short_range.tflite API_KEY=demo-secret uvicorn server.app:app --host 0.0.0.0 --port 8000 --workers 1`
* **이전 보관 아티팩트 (`v2`, Job `137655`, `person_leakage=0`, 3-seed)**:
  * Aurora: `/ceph_data/pjw031003/khuda10th/results/latest_phase1.tar.gz` (`phase1-results-137655.tar.gz`, 5.1 MB)
  * 로컬: `artifacts/runs/v1/` (London `pilot 50`: `25/48 = 52.1%`, `all 202`: `95/181 = 52.5%`)
  * `server_p50=107.0ms`, `server_p95=109.0ms`, `e2e_p95=113.2ms` (10 프레임, 102 KB, `flip_equiv_diff=0.0°`)

```bash
# 1) Aurora GPU 노드에서 추론 서버 기동 (최대 4시간)
ssh aurora "API_KEY=demo-secret sbatch --parsable --export=ALL,API_KEY=demo-secret /ceph_data/pjw031003/khuda10th/src/scripts/slurm/run_server_aurora.sbatch"

# 2) 로그에서 할당된 노드/포트 확인 후 Mac에서 SSH 포트 포워딩
ssh aurora "timeout 5s cat /ceph_data/pjw031003/khuda10th/logs/server-<JOBID>.out"
ssh -N -L 8000:<NODE>:<PORT> aurora

# 3) 헬스 체크 및 HTTPS 터널 노출
curl http://127.0.0.1:8000/health   # -> 200 {"status":"ok","model_version":"yaw_ranker_image_yaw_v1"}
cloudflared tunnel --url http://127.0.0.1:8000
```

4. 발급된 `https://*.trycloudflare.com` 주소와 `API_KEY`를 `ios/Secrets.xcconfig`에 입력 후 Xcode로 Face ID iPhone에 재빌드.
5. 시연 30분 전 `python scripts/bench_server.py --url <HTTPS_URL>/api/v1/sessions/analyze --samples <sample_dir> --api-key <API_KEY> --runs 30`으로 `p95 ≤ 3.0초` 확인 (오프라인 테스트용 크롭은 `artifacts/sample_crops/` 사용).

## 3. 현장 Wi-Fi / 서버 장애 시 오프라인 폴백
1. 시연 직전 발표자 얼굴로 1회 정상 스캔을 완료해 `UserDefaults`(`last_analyze_response_v1`)에 결과를 캐싱해 둔다.
2. 발표 중 Wi-Fi 단절이나 서버 타임아웃(4.0초)이 발생하면 앱이 자동으로 로컬 캐시 결과를 불러오거나, `ScanView` 하단 **"이전 결과로 바로 촬영"** 버튼으로 즉시 60fps AR 가이드 시연을 이어간다.
