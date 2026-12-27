# 현장 시연 운영 런북 (1-Day Demo Runbook)

## 1. Day-1 최우선 검증 (시작 후 30분 내)
1. Face ID iPhone을 macOS Xcode에 USB 연결(무료 Apple Developer 계정: 서명 후 7일 유효).
2. `ScanView`를 실행하고 고개를 **오른쪽으로 돌려 왼쪽 뺨(왼얼사)이 보이게 했을 때** 상단 `Yaw` 값이 **음수(`-θ`)**, 정면 직립 시 `|Roll| < 5°`인지 확인.

## 2. Aurora 학습 완료 모델 기반 서버 기동 및 HTTPS 연결 체크
* **검증 완료 아티팩트**:
  * Aurora: `/ceph_data/pjw031003/khuda10th/results/latest_phase1.tar.gz` (`phase1-results-137655.tar.gz`와 동일, 5.1 MB)
  * 로컬: `artifacts/runs/v1/{weights.pt,config.json,metrics.json,metrics_detailed.json,multi_seed_summary.json,eval_report.md}` + `artifacts/models/blaze_face_short_range.tflite`
* **기준 성능 (RTX 3090, Job `137655`, `person_leakage=0`, 3-seed)**:
  * `test_vlm_acc=0.9130 ± 0.0000` (42/46), `test_sym_acc=0.9167 ± 0.0000` (11/12; `pose_only=0.5000 ± 0.0340`), `flip_equiv_rate=1.0000`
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
