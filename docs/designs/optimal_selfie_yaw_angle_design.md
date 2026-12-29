# iPhone `ARKit` 포즈 가이드와 딥러닝 기반 왼얼사/오얼사 판정 및 최적 좌우 셀카 각도(`Yaw*`) 시스템

*   **Author:** ashcircle03
*   **Status:** Updated to v3 (`DINOv2-base` + `SCUT-FBP5500` promoted, Aurora Job `138031`)
*   **Date:** 2026-12-29

> **v3 실증 업데이트 (2026-12-29, Aurora Job `138031`)**: London Set 15명 블라인드 투표(1,662표) 검증 결과, 초기 `v2`(`HDTF + Qwen2.5-VL-7B`)는 `pilot 50` `25/48 (52.1%, r=-0.039)`, `all 202` `95/181 (52.5%, r=-0.019)`에 머물렀으며 교사 `Qwen2.5-VL-7B` 자체도 직접 평가에서 `43.8%`(원본) / `45.8%`(시선 정렬)로 우연 이하였다. 이에 따라 프로덕션 기본 모델을 포즈 지름길 없는 `image_only` 구조적 Flip 대칭 **`DINOv2-base` + `SCUT-FBP5500` Ridge 헤드(`blazeface_135`, `7.5 KB`)**로 승격했고(`configs/canonical_v1.json`, `CanonicalContracts.swift` 동기화), Zero-Shot London **`pilot 33/48 (68.75%, r=+0.3785)`**, **`pilot ≥70%` `16/19 (84.21%)`**, **`all 113/181 (62.43%, r=+0.2450)`**, RTX 3090 `server_p95=97.0ms`, `flip_equiv_diff=0.0°`, `BIWI` 보정 `min_raw_side_margin=0.065`를 확인했다. (한계: `McNemar p=0.082` on `n=181`, `BIWI` 전·후반 일관성 `53.3%`, `32B` 미실행, `MEBeauty`/`K-Face` 대기 중)

--------------------------------------------------------------------------------

## Overview

이 문서는 아이폰 `ARKit` 전면 얼굴 추적(`ARFaceTrackingConfiguration`)과 딥러닝 쌍대 순위(Pairwise Ranking) 모델(`Yaw Ranker`)을 결합해 **개인별 왼얼사/오얼사(Better Side)와 최적 좌우 셀카 각도 `Yaw*` (`-30° ~ +30°`)를 정량 판정하고, iOS 앱에서 실시간 60fps AR 가이드로 촬영까지 완결**하는 시스템의 설계를 정의한다.

본 프로젝트는 3인 대학 AI/ML 동아리 팀이 다중 RTX 3090 GPU 환경에서 수행하며, **Phase 1(딥러닝 `Yaw` 각도 점수 모델 학습·검증)**을 먼저 완성한 뒤 **Phase 2(RTX 3090 추론 서버 + iOS `ARKit` 실기기 시연)**로 연결한다.

## The Problem

사용자가 셀카를 찍을 때 왼쪽 얼굴(왼얼사)과 오른쪽 얼굴(오얼사) 중 어느 방향과 회전 각도가 더 잘 나오는지 판단할 정량 기준이 부족하다. 기존 접근에는 세 가지 한계가 있다.

1.  **타인 간 절대 매력도 회귀의 한계**: `SCUT-FBP5500` 데이터셋처럼 정면 위주 절대 점수로 학습한 모델은 얼굴 정체성(Identity)이 점수의 대부분을 결정하므로, 동일 인물이 고개 각도를 바꿨을 때 생기는 상대적 선호 변화를 포착하기 어렵고 정면(`0°`) 부근에 높은 점수가 편중되는 경향(Frontal Bias)이 나타난다.
2.  **2D 이미지 단독 판단과 3D 얼굴 추적 단독 판단의 한계**: 2D 사진 기반 모델만으로는 실제 촬영 시 정확한 `Yaw`·`Pitch`·물리 거리를 통제하기 어렵고, 반대로 `ARKit`의 3D 얼굴 메쉬(`ARFaceGeometry`)만으로는 왼얼사/오얼사 인상을 크게 좌우하는 가르마·앞머리·피부·점 같은 2D 외형 요소를 반영할 수 없다.
3.  **판정과 실제 촬영의 단절**: 각도를 분석하더라도 전면 카메라 화면에서 해당 각도를 실시간으로 재현할 가이드가 없으면 실제 촬영 결과로 이어지지 않는다.

**제안 해법**: 동일 인물 내 좌/우 `Yaw` 각도 쌍을 상대 비교(Pairwise Ranking)해 Identity 편향을 억제하는 `Yaw Ranker`를 구축한다. iOS 앱에서는 `ARKit` 단일 세션으로 5초간 좌우 고개 스캔을 수행해 `BlendShapes`·각속도·`Pitch`·`Roll`·거리 품질 필터를 통과한 실제 RGB 키프레임 7~13장과 카메라 상대 좌표계 `Yaw` 값을 서버로 전송한다. 서버가 산출한 왼얼사/오얼사 판정과 최적 `Yaw*`는 iOS `ARKit` 60fps 실시간 좌우 각도 가이드와 자동/수동 촬영으로 연결된다.

## Goals

*   **0주차 타당성 게이트 통과**: 확정된 실사 다각도 `Yaw` 데이터셋의 held-out 분할(인물 분할 완료 후)에서 추출한 100쌍(대칭 60쌍 + 인접 40쌍)에 대해 인간 블라인드 투표 다수결 대비 로컬 오픈소스 VLM의 일치율 **70% 이상**을 검증한다(단일 이미지 미적 모델 `Q-Align` 개별 점수 비교 대조군 포함).
*   **Phase 1 — `Yaw Ranker` 정량 달성**:
    *   미학습 인물(Unseen Identity) 테스트셋에서 대칭 쌍(`-θ` vs `+θ`) 및 각도 쌍 Pairwise Accuracy **VLM 기준 75% 이상 / 인간 평가 기준 70% 이상** 달성.
    *   **Flip Equivariance(좌우 반전 대칭 일관성)**: 스코어링 함수의 구조적 반사군 대칭화 $\tilde{s}(x) = \frac{1}{2}(s_\theta(x) + s_\theta(\text{flip}(x)))$를 적용하고, 실제 `hflip(I)` 재추론 평가에서도 `|Yaw*(flip(X)) + Yaw*(X)| ≤ 5°` 비율 **90% 이상** 달성(전역 좌우 편향 억제).
    *   **모델 비교 검증(Ablation)**: `Image + Yaw` 베이스라인, `Pose-only` 대조군, 그리고 3D 비대칭 피처 결합 모델(Open Question 2 결정에 따름)을 동일 인물 분할에서 정량 비교한다.
    *   **정면 편향 탈피**: 미학습 테스트 인물 20명 이상에 대해 예측 최적 `Yaw*` 중 `|Yaw*| ≥ 5°` 비율 **60% 이상**, 좌측(`≤ -5°`) 및 우측(`≥ +5°`) 비율 각각 **25% 이상** 달성.
*   **Phase 2 — iOS `ARKit` 실기기 End-to-End 시연 완결**:
    *   Face ID 지원 iPhone에서 `ARKit` `ARFaceTrackingConfiguration` 단일 세션으로 5초 좌우 스캔(유효 키프레임 7~13장, 좌≥3·우≥3 균형, 업로드 페이로드 **2MB 이하**) 후 **3.0초 이내**(목표 서버 총 처리 시간 `p95 < 500ms`)에 왼얼사/오얼사 판정, 최적 `Yaw*`, 좌/우 점수 곡선 리포트를 표시.
    *   60fps 실시간 `ARKit` 좌우 각도 가이드(`p99 프레임 처리 < 16ms`, UI 권장 거리 `40~50cm`, 실제 허용 오차 `0.38~0.55m`, 수평 `|Pitch| ≤ 10°`, `|Roll| ≤ 15°`)를 제공하고, 목표 `Yaw*` 도달 후 1.0초 안정 유지 시 자동 촬영(수동 촬영 버튼 병행).
    *   서버 장애 또는 네트워크 단절 시 `UserDefaults`에 캐싱된 직전 `AnalyzeResponse`로 60fps 가이드가 단독 동작하는 오프라인 폴백 지원.
*   **운영·프라이버시 기준 준수**: 전 구간 `session_id` 기반 스칼라 지연 로깅, 얼굴 RGB 이미지는 서버 인메모리 처리 후 응답 직후 즉시 해제(디스크 임시 파일 0건), 로그에 원시 이미지·좌표 미기록.

## Non-Goals

*   **`Pitch`(상하 각도) 및 `Distance`(원근 거리) 최적화**: v1은 좌/우 `Yaw` 단일 축(`-30° ~ +30°`) 점수화에 집중하며, 수평 `Pitch`와 표준 거리는 고정 범위 안내로만 제공한다.
*   **Active A/B 개인화(Gaussian Process / Bayesian Optimization)**: 거울 화면에 익숙해져 생기는 본인 취향과 타인 시선 간 차이(거울 효과, Mere Exposure Effect) 보정은 v2로 분리하고, v1은 타인 시선 기준 객관적 왼얼사/오얼사 판정에 집중한다.
*   **`AVFoundation` 원시 TrueDepth Depth 캡처 및 서버 3D 두상 복원·가상 재렌더링**: iOS TrueDepth 카메라 세션 독점 충돌과 복원 아티팩트·지연을 피하기 위해 v1에서 제외한다.
*   **3D 시선(`lookAtPoint`) 강제 셔터 조건 및 고해상도 링 버퍼 사후 프레임 선별**: 라이브 시연 단순화를 위해 v1에서 제외한다.
*   **2D→3D 합성 데이터 대량 생성 파이프라인**: 1순위 실사 데이터셋 확보 실패 시에만 백업 대안으로 재검토하며 v1 주 경로에서 제외한다.
*   **타인 간 절대 외모 점수 평가·서열화**: 동일 인물 내 상대 각도 순위만 출력하며, 인물 간 비교 기능은 제공하지 않는다.
*   **표정·조명·메이크업·헤어·피부 보정·다중 인상 모드**: 표정 변화와 눈 깜빡임은 `BlendShapes` 필터로 제외하며, v1은 단일 매력도 목표만 다룬다.
*   **v1 CoreML 온디바이스 추론 필수화**: v1 시연은 RTX 3090 서버 추론을 기본으로 하며, CoreML 변환은 v2 과제로 둔다.

## Open Questions

*   **Question 1 [ESCALATE] (1순위/백업 데이터셋 및 보유 RTX 3090 수량·VLM 스펙)**: `MEAD`(~60명, `0°/±30°/±60°`뿐)는 7~9버킷 및 테스트 20명+ 목표에 부족하고, `FaceScape`는 헤어캡 착용본 비중 및 학술 승인 기간 확인이 필요하다. 1순위·백업 실사 `Yaw` 데이터셋(실제 인물 수·각도 해상도)과 보유 RTX 3090 장수(`Qwen/Qwen2.5-VL-7B-Instruct` vs 멀티 GPU `32B-Instruct-AWQ`)를 0주차 착수 전 확정해야 한다.
*   **Question 2 [ESCALATE] (v1 기본 모델의 3D 비대칭 피처 포함 범위)**: `ARFaceGeometry`를 모델 입력에서 제외한 상태에서, (A) v1 기본 모델은 `Image + Yaw`로 최소화하고 정면 앵커(`|yaw| ≤ 10°`) `MediaPipe` 3D 비대칭 피처는 2차 비교 실험군으로 둘지, (B) 정면 앵커 `MediaPipe` 3D 비대칭 피처(1회 추출 세션 브로드캐스트)를 v1 기본 모델에 포함할지 확정해야 한다. *(아래 설계는 (A)를 기본 런타임 경로로 두고, (B) 선택 시 `frontal_3d_asymmetry.py`를 활성화할 수 있게 구성했다.)*
*   **Question 3 (일정 및 iOS 배포 조건)**: 총 개발 기간(주 단위), 팀 보유 Face ID iPhone 모델·iOS 버전, 유료 Apple Developer 계정 유무(미보유 시 발표 전날 Xcode 재서명 절차 적용).

## Critical User Journeys (CUJs)

### CUJ 1: 5초 좌우 스캔 및 왼얼사/오얼사·최적 `Yaw*` 진단 리포트 수신

*   **Given**: 사용자가 Face ID 지원 iPhone에서 앱을 실행하고 카메라 및 사진 보관함 추가 권한(`PHPhotoLibrary`)과 서버 임시 분석 동의 알럿을 승인했으며, RTX 3090 추론 서버(`/health`)가 정상 응답하는 상태다.
*   **When**: 사용자가 화면의 `"균일한 정면 조명에서 스캔하세요"` 안내, 표준 권장 거리(`40~50cm`, 허용 오차 `0.38~0.55m`), 수평 `Pitch`/`Roll` 안내에 맞춰 5초간 고개를 **오른쪽으로 돌려 왼쪽 뺨이 보이는 각도(`-30°`, 왼얼사 방향)에서 왼쪽으로 돌려 오른쪽 뺨이 보이는 각도(`+30°`, 오얼사 방향)까지** 천천히 돌린다. 앱은 `ARKit` `BlendShapes`와 각속도 필터로 눈 감음·입 벌림·모션 블러 프레임을 제외하고, 좌측(`[-32.5°, -5.0°]`) 3장 이상 및 우측(`[+5.0°, +32.5°]`) 3장 이상을 포함한 유효 키프레임 7~13장(`≤ 2MB`)과 Portrait 카메라 상대 좌표계 `Yaw`·`Pitch`·`Roll`·거리 메타데이터를 서버로 전송한다.
*   **Then**: 3.0초 이내에 서버가 `Yaw Ranker` 추론과 1D Gaussian 스무딩을 완료해 결과 화면에 `왼얼사`, `오얼사`, 또는 `대칭` 판정, 최적 좌우 각도 `Yaw*`(예: `-18°`, 왼얼사 방향·왼쪽 뺨 노출), 정규화된 `-30° ~ +30°` 각도별 점수 곡선, 그리고 `"타인 시선 기준 객관 판정"` 고지 문구를 표시하며 응답이 `UserDefaults`에 캐싱된다.

### CUJ 2: 60fps 실시간 AR 좌우 각도 가이드 및 셀카 촬영

*   **Given**: CUJ 1을 통해 사용자의 최적 각도 `Yaw*`가 확정되어 iOS 앱에 로드된 상태다.
*   **When**: 사용자가 가이드 촬영 화면에 진입해 전면 카메라를 보며 고개를 돌린다. 앱은 60fps `ARKit` Portrait 카메라 상대 좌표계에서 실시간 `Yaw`, `Pitch`, `Roll`, 거리를 계산해 목표 `Yaw*`와의 오차를 방향 화살표와 각도 게이지로 표시한다.
*   **Then**: `|Yaw - Yaw*| ≤ 3.0°` 및 표준 `Pitch`(`≤ 10°`)·`Roll`(`≤ 15°`)·거리(`0.38~0.55m`) 조건을 1.0초 연속 유지하면 게이지가 초록색으로 바뀌며 `ARFrame.capturedImage` 기반 자동 촬영이 실행된다(수동 셔터 버튼으로 언제든 즉시 촬영 가능). 촬영된 사진은 기기 사진 보관함에 저장된다.

### CUJ 3: 시연 현장 서버 장애 시 오프라인 폴백 촬영

*   **Given**: 사용자가 이전에 스캔을 완료해 직전 `AnalyzeResponse`가 `UserDefaults`에 캐싱되어 있으나, 발표 현장의 Wi-Fi 단절 또는 RTX 3090 서버 오류(`5xx`/타임아웃)가 발생한 상태다.
*   **When**: 신규 스캔 분석 요청이 4.0초 타임아웃 또는 `5xx` 오류로 실패한다.
*   **Then**: 앱은 네트워크 오류 안내와 함께 즉시 `UserDefaults`에 캐싱된 직전 `Yaw*`를 불러와, 서버 통신 없이 60fps 실시간 AR 각도 가이드와 촬영 시연을 이어간다. (캐시가 없는 최초 사용자는 오프라인 안내와 재시도 버튼을 표시한다.)

### CUJ 4: Phase 1 오프라인 0주차 게이트 검증 및 모델 학습·평가

*   **Given**: 팀원이 다중 RTX 3090 환경에서 확정된 실사 다각도 `Yaw` 데이터셋과 로컬 오픈소스 VLM 체크포인트를 준비한 상태다.
*   **When**: 팀원이 인물 단위 분할(`splits.json`) 후 held-out 분할에서 추출한 100쌍으로 인간 블라인드 투표 대비 VLM 일치율 검증(`≥ 70%`)을 통과하고, 정적 희소 비교 그래프 평면 배치 VLM 라벨링 → 구조적 Flip 대칭화 `Yaw Ranker` 학습 → 미학습 인물 테스트셋 평가를 실행한다.
*   **Then**: 추론 서버가 바로 로드할 수 있는 모델 산출물(`weights.pt`, `config.json`, `metrics.json`)과 대칭 쌍 정확도·Flip Equivariance 각도 오차·Ablation 비교 리포트가 생성된다.

## Technical Plan (Architecture)

### 1. 전체 시스템 아키텍처

시스템은 **오프라인 학습 파이프라인(Phase 1)**과 **온라인 추론 서버·iOS 가이드 앱(Phase 2)**으로 분리된다. Python과 Swift는 단일 언어 중립 계약 파일(`configs/canonical_v1.json`)과 공용 골든 픽스처를 함께 로드하며, 얼굴 검출·크롭(`shared/features/face_crop.py`)과 곡선 스무딩·판정(`shared/scoring.py`)은 `shared/` 계층에서 학습·평가·서버가 단일 구현을 공유한다.

```text
[Phase 1: Offline Pipeline on Multi-RTX 3090]
  Approved Real Multi-View Dataset (Yaw in [-30°, +30°])
       │
       ▼
  Identity Split (70/15/15) & Shared Face Crop (MediaPipe FaceDetector, 1.35×, 224×224)
       │
       ├──▶ Week-0 Gate: Held-out 100 Pairs (Human Majority vs Local VLM ≥70% & Q-Align Control)
       │         │ (Pass)
       │         ▼
       │    Local VLM Flat-Batch Labeler (Static Sparse Graph 13~15 pairs/ID, Swap + Tie y=0.5)
       │         │
       ▼         ▼
  Symmetrized Siamese Yaw Ranker Trainer (SigLIP-Base + Optional Frontal-Anchor 3D Asym)
       │
       ▼
  Model Artifact Directory (weights.pt + config.json + metrics.json)
                                   │
                                   ▼
[Phase 2: Online Server & iOS ARKit App]
  iPhone (ARKit ARFaceTrackingConfiguration, Single Session, iOS 16+, 3 Views)
   ├─ ScanView (5s Yaw Scan, BlendShapes + Angular Velocity + Pitch/Roll/Dist QC, 7~13 frames ≤2MB)
   │        │
   │        ▼  POST /api/v1/sessions/analyze (HTTPS, X-API-Key, Multipart: metadata + images)
   │   RTX 3090 FastAPI Server (ASGI MaxBodySizeMiddleware ≤2MB + In-Memory Sync Handler)
   │    ├─ Shared Face Crop (MediaPipe FaceDetector) + Optional Frontal-Anchor 3D Asym
   │    ├─ Symmetrized Yaw Ranker Batch Inference
   │    └─ Shared Scoring (1D Gaussian Nadaraya-Watson 2.5° grid → optimal_yaw_deg, better_side)
   │        │
   │        ▼  JSON Response (≤3.0s, Server p95 <500ms) + Immediate In-Memory Release
   ├─ ReportView (Better Side + Optimal Yaw* + Score Curve + Objective Notice + UserDefaults Cache)
   └─ LiveGuideView (60fps ARKit Portrait Camera-Relative GuideStateMachine → 1.0s Hold Capture)
```

### 2. Canonical Pose & Feature Contract (`configs/canonical_v1.json`)

*   **좌표계 및 `Yaw` 부호 규약 (`pose_schema_version: "v1"`)**:
    *   단위는 도(degree), 곡선 평가 격자는 `[-30.0°, +30.0°]`, 스캔 및 서버 허용 입력 범위는 `[-32.5°, +32.5°]`(13개 `5°` 버킷의 최외곽 경계와 일치).
    *   **음수(`-θ`) = 왼얼사 방향(고개를 오른쪽으로 돌려 사용자 본인의 왼쪽 뺨이 카메라에 더 많이 노출됨)**.
    *   **양수(`+θ`) = 오얼사 방향(고개를 왼쪽으로 돌려 사용자 본인의 오른쪽 뺨이 카메라에 더 많이 노출됨)**.
    *   iOS 클라이언트는 `ARCamera.transform`(항상 Landscape-Right 기준)을 직접 쓰지 않고 `portraitViewMatrix = frame.camera.viewMatrix(for: .portrait)`를 사용해 Portrait 카메라 상대 행렬 `T_rel = simd_mul(portraitViewMatrix, faceTransform)`을 구한 뒤, 카메라 대향 180° Y축 보정(`R_aligned = R_y(π) * R_rel`)에 컬럼-메이저 `YXZ` 오일러 분해를 적용해 `(yaw_deg, pitch_deg, roll_deg)`와 `distance_m = length(T_rel.columns.3.xyz)`를 산출한다.
*   **공통 얼굴 검출 및 이미지 전처리 규약 (`shared/features/face_crop.py`)**:
    *   모든 입력 이미지는 **비반전 원본 좌표(Non-mirrored Portrait)** 기준으로 통일한다.
    *   Phase 1 전처리와 Phase 2 추론 서버 모두 동일한 `MediaPipe FaceDetector`(BlazeFace short-range `.tflite`, `MEDIAPIPE_DETECTOR_MODEL_PATH` 고정)를 호출한다. 다중 얼굴 검출 시 바운딩 박스 면적이 가장 큰 얼굴을 선택하고, 중심 기준 `1.35×` 정사각형 크롭(이미지 경계 초과 시 검정 `BORDER_CONSTANT` 패딩) 후 `224×224`로 리사이즈한다.
*   **정면 앵커 3D 비대칭 피처 정책 (Open Question 2 연동)**:
    *   회전 프레임(`±25°~±30°`)마다 단안 2D→3D 추정기를 돌리면 자기 가림(Self-Occlusion) 노이즈가 섞이므로, Open Question 2에서 (B)를 채택할 경우 **세션 내 정면 근방 앵커 프레임(`|yaw| ≤ 10°`, 부재 또는 검출 실패 시 차선 최소 `|yaw|` 유효 프레임)**에서만 1회 추출해 세션 내 모든 키프레임에 브로드캐스트 결합한다. 부호 피처는 학습 시 **평균 0 고정(scale-only 표준화)**으로 좌우 반전 대칭성을 보존한다.

### 3. Phase 1 오프라인 데이터·라벨링·학습 파이프라인 (Multi-RTX 3090)

1.  **데이터 분할 및 누수 방지**:
    *   확정된 실사 다각도 데이터셋에서 동일 인물·동일 무표정·동일 조명 세션의 `Yaw ∈ [-30°, +30°]` 이미지를 7~9개 각도 버킷으로 정규화하고, **인물(Identity) 단위 결정론적 70/15/15(Train/Val/Test, 고정 시드 `42`)**로 분할(`splits.json`)한다.
2.  **0주차 Go/No-Go 검증 게이트**:
    *   `splits.json` 확정 후 **Test(또는 별도 held-out) 분할에서만** 대칭 60쌍 + 인접 40쌍(총 100쌍)을 샘플링해 Train/Test 인물 누수를 막는다.
    *   인간 투표(5/7/9명 홀수 평가자, 외부 Google Forms/Gradio 활용)와 VLM 모두 동일한 단일 루브릭(**"표정·화질 차이를 배제하고 카메라 각도 기준으로 셀카/프로필에 더 매력적인 쪽 A 또는 B 선택"**)을 사용한다. 인간 동률 쌍은 제외하고, VLM 양방향 스왑 불일치(`0.5`)는 게이트 집계 시 불일치(`0점`)로 엄격 채점해 **≥ 70%** 통과를 확인한다. `Q-Align` 대조군은 `pyiqa` 개별 점수 `score(A) > score(B)`로 쌍대 변환해 비교한다.
3.  **정적 희소 비교 그래프 기반 VLM 평면 배치 라벨링**:
    *   인물당 버킷 수 $K = 7\sim 13$ 구간에서는 정적 희소 비교 그래프(대칭 쌍 전수 + `min_yaw_gap_deg=10°`를 만족하는 step-1/2/3 및 정면 `0°` 앵커 쌍)를 사전 생성해 **멀티 GPU `TransformersQwenVLJudge` (`bfloat16`, `sdpa`)**로 추론한다(또는 `vLLM` 환경 시 `--backend vllm`).
    *   단일 합성 이미지의 `"B"` 위치 편향을 제거하기 위해 **네이티브 듀얼 이미지 입력**으로 `(A, B)`와 `(B, A)`의 첫 토큰 로그잇 차이를 측정하고, $\Delta_{\text{debiased}} = \frac{1}{2}(\Delta_{AB} - \Delta_{BA})$로 가법 위치 편향을 상쇄해 연속 소프트 라벨 $y_{\text{soft}} = \sigma(\Delta_{\text{debiased}})$을 생성한다. 삼각 전이성(`triangle_transitivity`)과 편향 상쇄 후 좌/우 비율(`debiased_A_rate`)을 진단 로그로 기록한다.
4.  **구조적 대칭화 `Yaw Ranker` 학습**:
    *   기본 이미지 백본은 **`google/siglip-base-patch16-224` (`224×224`, `pooler_output` L2-정규화 768차원, 기본 동결 `requires_grad=False`)**로 고정한다.
    *   소표본 과적합 방지를 위해 경량 헤드(`head_hidden_dim=32`, `dropout=0.3`, `weight_decay=5e-2`, `lr=5e-4`, 학습 시 가우시안 임베딩 노이즈 `std=0.02` + L2 재정규화)를 사용하고, 스코어링 함수 자체를 $\tilde{s}(x) = \frac{1}{2}\big(s_\theta(x) + s_\theta(\text{flip}(x))\big)$로 구조적 대칭화해 순수 Bradley-Terry BCE Loss로 학습한다(별도 `augment_sync_flip`은 항등 연산이므로 사용하지 않는다).
    *   체크포인트는 **전체 검증 쌍의 연속 `val_loss`(Bradley-Terry BCE) 최저점**으로 선택하며, 정확 동률(`|sa - sb| <= 1e-6`)은 `0.5`로 공정 채점한다. 다중 시드(3-seed) 평균±표준편차와 95% Wilson 신뢰 구간을 `metrics_detailed.json` 및 `eval_report.md`에 저장한다.

### 4. Phase 2 클라이언트-서버 API 및 iOS `ARKit` 앱 아키텍처

#### A. iOS 클라이언트 (`Swift` + `ARKit`, 단일 세션 · iOS 16+ · 3화면)

*   **Capture & Scan (`ARKitSessionManager`, `YawScanController`)**: `ARFaceTrackingConfiguration` 단일 세션만 구동한다. 미지원 기기 또는 카메라/사진 권한 거부 시 안내 화면 및 설정 이동 링크를 표시한다. 실기 손촬영 환경에 맞춰 **8.0초** 좌우 스캔 동안 `[-32.5°, +32.5°]`를 `5°` 간격 13개 `Yaw` 버킷으로 관리하며, `|Pitch| ≤ 20°`, `|Roll| ≤ 20°`, `0.25m ≤ Distance ≤ 0.75m`, `eyeBlinkLeft/Right < 0.45`, `jawOpen < 0.35`, 각속도 `|Δyaw/Δt| ≤ 80°/s`(첫 프레임은 `0`) 조건을 통과한 최저 각속도 프레임 1장씩 선별하고, 실시간 13버킷 스트립과 필터 사유 안내를 표시한다. 13버킷이 모두 채워지면 조기 완료하고, 만료 시 좌(`[-32.5°, -5.0°]`) ≥ 3장 및 우(`[+5.0°, +32.5°]`) ≥ 3장(총 7~13장)을 충족하면 전송한다(미달 시 부족 방향 안내 및 재스캔).
*   **센서 회전 & 페이로드 규약**: `ARFrame.capturedImage`(Landscape-Right `CVPixelBuffer`)는 `CGImagePropertyOrientation.right`로 비반전 Portrait 정립 후 `UIGraphicsImageRendererFormat.scale = 1.0`으로 고정해 `≤ 512px` JPEG 80%로 압축, 총 **≤ 2MB**(실측 13장 약 700KB)로 전송한다(로컬 Wi-Fi 개발 시 `NSAllowsLocalNetworking = true` 허용).
*   **60fps 라이브 가이드 & 촬영 (`GuideStateMachine`, 3화면 UI)**: UI와 분리된 결정론적 상태 머신(`searching → aligning → holding → captureTriggered → cooldown(2.0s)`)을 구동한다. `Yaw` 진입 `≤ 3.0°`/이탈 `> 4.0°` 히스테리시스를 적용하고, `holding` 중 `Pitch`/`Roll`/`Distance` 이탈 시 `aligning`으로, 얼굴 유실(`pose == nil`) 시 `searching`으로 즉시 복귀한다. 1.0초 유지 시 `ARFrame.capturedImage`로 자동 촬영한다(수동 버튼은 `holding`을 건너뛰고 즉시 촬영 후 `cooldown(2.0s)` 진입; `LiveGuideView`에 비반전/미러링 저장 토글 제공, 기본 비반전). 화면은 `ScanView` → `ReportView` → `LiveGuideView` 3화면으로 구성하고, 직전 `AnalyzeResponse`는 `UserDefaults`(`last_analyze_response_v1`)에 저장한다.

#### B. RTX 3090 추론 서버 (`FastAPI` + `PyTorch`, ASGI 크기 제한 + 인메모리 동기 처리)

*   **엔드포인트 및 와이어 계약 (`/api/v1/...`)**:
    *   `GET /health`: 모델·검출기 로드 완료 시 `200 {"status": "ok", "model_version": "<ver>"}`, 미준비 시 `503`.
    *   `POST /api/v1/sessions/analyze`: ASGI `MaxBodySizeMiddleware`가 Multipart 파싱 전에 `Content-Length` 및 스트리밍 누적 `> 2MB` 요청을 즉시 `413`으로 차단한다. 2MB 이하 요청은 디스크 스풀링 없이 메모리(`BytesIO` / `spool_max_size = 2MB + 1`)에서만 파싱해 동기 `def` 핸들러로 전달한다(Uvicorn 단일 워커, FastAPI 기본 스레드풀로 `/health` 비블로킹 유지).
    *   헤더 `X-API-Key` 검증(`401`), 파트명 `metadata`(JSON) + `images`(파일명 `{frame_id}.jpg`). 실패 응답은 FastAPI 표준 `HTTPException`(`400` JSON/파일명 불일치/손상 JPEG, `401` 인증 실패, `413` 2MB 초과, `422` 스키마 검증 실패·얼굴 미검출 후 좌/우 각 3장 미만, `503` 모델 미로드/추론 오류)을 사용하며, iOS는 `4xx`(재스캔 안내) vs `5xx`/4.0초 타임아웃(`UserDefaults` 오프라인 폴백)으로 분기한다.
*   **공통 스무딩 및 단일 판정 (`shared/scoring.py`)**:
    *   서버는 `cuda → mps(Apple Silicon) → cpu` 순으로 디바이스를 자동 선택하며, 얼굴 미검출 프레임은 드롭하고 잔여 유효 프레임이 좌≥3·우≥3이면 계속 진행(미만 시 `422`).
    *   유효 키프레임 점수 $s_k$에 대해 `[-30.0°, +30.0°]` `2.5°` 균일 격자(25점)에서 Nadaraya-Watson 1D Gaussian 커널 스무딩(`σ = 5.0°`)을 계산하고 세션 내 min-max `[0, 1]` 정규화를 적용한다(평탄 곡선 `max - min < 1e-8`이면 전 점 `0.5`, `optimal_yaw_deg = 0.0`, `better_side = "symmetric"`, `side_margin = 0.0`).
    *   관측되지 않은 외곽 각도로의 가짜 외삽 피크를 막기 위해 `optimal_yaw_deg` 탐색은 **실제 관측 `[min(yaws), max(yaws)]` 범위 안으로 제한**한다(동률 시 `|yaw_deg|` 최소 점 선택).
    *   단일 규칙으로 `better_side`를 판정한다: `|optimal_yaw_deg| < 5.0°` 또는 원시 좌/우 피크 차이 `|left_peak_raw - right_peak_raw| < min_raw_side_margin(0.05)`이면 `"symmetric"`, 그 외 `optimal_yaw_deg ≤ -5.0° → "left"`, `optimal_yaw_deg ≥ +5.0° → "right"`. `side_margin`은 관측 범위 내 좌/우 정규화 최고점 차이의 절댓값이다.

## Alternatives Considered

### Alternative A: `(Yaw, Pitch)` 2축 또는 `(Yaw, Pitch, Distance)` 3축 동시 최적화

*   **Pros**: 위에서 내려찍기(`Pitch`)와 팔 길이 원근 왜곡(`Distance`)까지 함께 최적화할 수 있다.
*   **Cons**: 공개 다각도 데이터셋 대부분은 `Yaw` 대비 `Pitch`·근거리 `Distance` 커버리지가 좁고, 5초 스캔 시 고개뿐 아니라 폰 높이와 팔 거리까지 움직여야 해 유효 프레임 누락과 스캔 실패율이 급증한다.
*   **Reason for Rejection**: 3인 팀 일정 내 핵심 기능을 완결하기 위해 데이터 커버리지가 가장 넓고 스캔 실패 위험이 낮은 좌/우 `Yaw` 단일 축에 v1 범위를 한정했다.

### Alternative B: Phase 2에서 5~6회 Active A/B 개인화(Gaussian Process / Bayesian Optimization) 포함

*   **Pros**: 거울 효과로 인해 타인/모델 기준 왼얼사·오얼사와 본인 취향이 다른 경우 5~6번의 선택으로 개인 보정이 가능하다.
*   **Cons**: 온라인 선호도 학습 상태 관리, A/B UI, 후보 프리페치 파이프라인이 추가되어 1차 목표인 딥러닝 점수 모델 완성도에 쓸 리소스가 분산된다.
*   **Reason for Rejection**: v1은 "5초 좌우 스캔 → 왼얼사/오얼사 & `Yaw*` 객관 판정 → 60fps AR 가이드 촬영" 직선 파이프라인 완결을 우선하고, 본인 취향 A/B 보정은 v2로 연기했다.

### Alternative C: `AVCaptureDataOutputSynchronizer`(원시 TrueDepth Depth) + `ARKit` 동시·2단계 캡처 및 서버 3D 복원·가상 렌더링

*   **Pros**: 원시 깊이 포인트 클라우드로 3D 두상을 복원하면 스캔하지 않은 임의 각도와 거리까지 가상 렌더링할 수 있다.
*   **Cons**: iOS에서 `AVCaptureSession`과 `ARFaceTrackingConfiguration`은 전면 TrueDepth 카메라를 동시 점유할 수 없어 2단계 세션 전환과 별도 표정 필터가 필요하다. 또한 대용량 RGB-D 업로드 지연, 복원 대기 시간, 머리카락·귀 경계 아티팩트로 인해 모델이 각도가 아닌 렌더링 결함을 평가할 위험이 크다.
*   **Reason for Rejection**: iOS 하드웨어 세션 충돌과 3D 복원 아티팩트·지연을 제거하기 위해 `ARKit` 단일 세션 캡처와 실제 촬영 RGB 키프레임 직접 채점을 선택했다.

### Alternative D: `ARFaceGeometry` 캐노니컬 어댑터 매핑 또는 2단계 실기 `ARKit` 파인튜닝

*   **Pros**: `ARFaceGeometry`(1,220-vertex 메쉬)가 점수 모델 입력에 직접 연결된다.
*   **Cons**: 캐노니컬 어댑터 매핑은 오프라인 3D 추정값과 `ARFaceGeometry` 간 스케일·좌표 편차 보정 공수가 크고, 2단계 전이 학습은 3인 팀이 실기 iPhone으로 20~30명 이상 직접 스캔·라벨링해야 하는 수집 병목과 소표본 과적합 위험이 크다.
*   **Reason for Rejection**: 3D 피처 추출기 간 분포 불일치와 실기 수집 병목을 피하기 위해 `ARKit`은 정밀 포즈·거리·필터·60fps 가이드에 집중하고, 모델 입력 피처는 서버 공통 파이프라인으로 통일했다.

### Alternative E: 2D→3D 합성 데이터, 2D 워핑(`300W-LP`), 또는 공개 발화 영상(`HDTF`/`CelebV-HQ`) 우선 사용

*   **Pros**: 학술 승인 대기 없이 0주차에 즉시 대량 확보할 수 있다.
*   **Cons**: 2D→3D 합성 및 2D 워핑(`300W-LP`)은 측면 아티팩트 때문에 합성 아티팩트가 적은 정면만 선호하는 편향을 유발하고, 공개 발화 영상은 입 모양·눈빛·조명 변화 노이즈가 크다.
*   **Reason for Rejection**: 표정과 조명 변수가 통제된 실사 다각도 스튜디오 데이터셋을 1순위로 채택하고, 승인 지연 시에만 백업으로 재검토한다.

### Alternative F: `SCUT-FBP5500` 절대 매력도 회귀, VLM 직접 서버 서빙, 또는 기준 사진 기반 3D-to-2D PnP 역추적 단독

*   **Pros**: 절대 회귀는 구현이 단순하고, VLM 직접 서빙은 Ranker 학습을 생략하며, 3D-to-2D PnP 역추적은 VLM 라벨링이 필요 없다.
*   **Cons**: 절대 매력도 회귀는 Identity 지배와 정면 편향이 강하고, VLM 직접 서빙은 7~13장 실시간 채점 시 지연·VRAM 부담이 크며, PnP 역추적은 기존 기준 셀카가 없는 사용자에게 동작하지 않는다.
*   **Reason for Rejection**: 동일 인물 내 상대 각도 변별력과 3.0초 이내 응답 속도, 1차 딥러닝 모델링 목표 달성을 위해 로컬 VLM Pairwise 증류 기반 `Yaw Ranker`를 선택했다.

--------------------------------------------------------------------------------

## Non-Functional Requirements

*   **Security & Privacy**:
    *   모든 클라이언트-서버 통신은 HTTPS(TLS)로 암호화하고, 요청 헤더 `X-API-Key`(서버 환경 변수 `API_KEY`, iOS 비추적 `Secrets.xcconfig` 주입)를 검증한다.
    *   업로드된 얼굴 RGB 키프레임은 ASGI 2MB 제한 통과 후 인메모리에서만 파싱·디코딩·추론하며 디스크 임시 파일을 생성하지 않고 응답 반환 직후 해제한다.
    *   애플리케이션 로그에는 스칼라 필드(`session_id`, `upload_bytes`, `valid_frames`, `decode_ms`, `infer_ms`, `total_ms`, `http_status`)만 명시적으로 기록하고 원시 이미지·Base64·랜드마크 좌표는 기록하지 않는다.
    *   스캔 최초 진입 시 카메라·사진 보관함 권한 및 서버 임시 분석에 대한 인라인 동의 알럿을 표시한다.
*   **Performance & Latency**:
    *   스캔 업로드 페이로드 상한: `≤ 2MB` (7~13장 `≤ 512px` JPEG 85%).
    *   `POST /api/v1/sessions/analyze` 종단간 응답 시간 목표: `p95 ≤ 3.0초` (목표 서버 총 처리 시간 `p95 < 500ms`, 네트워크 왕복 포함).
    *   iOS 라이브 가이드 프레임레이트: `60fps` 유지(`p99 프레임 처리 < 16ms`).
    *   오프라인 VLM 라벨링 예산 상한: `≤ 60,000` 쿼리(소요 시간은 0주차 100쌍 파일럿 실측 처리량 기준으로 산정).
*   **Observability, Rollout & Rollback**:
    *   모델 롤백: 서버 환경 변수 `RANKER_ARTIFACT_DIR` 변경 및 재시작만으로 이전 `weights.pt + config.json`으로 즉시 롤백한다.
    *   현장 데모 복원력: 서버 오류(`5xx`/4.0초 타임아웃) 시 iOS `UserDefaults`에 저장된 직전 `AnalyzeResponse`로 60fps 가이드 시연을 이어간다. 무료 Apple 계정 사용 시 7일 프로비저닝 만료 방지를 위해 발표 전날 Xcode 재서명 체크리스트를 운영한다.

## Risks & Mitigations

| 리스크 | 영향 | 완화책 및 의사결정 기준 |
| :--- | :--- | :--- |
| **1. 학술 스튜디오 데이터셋 승인 지연** | Phase 1 0주차 착수 차단 | 1주차 내 1순위 스튜디오 데이터셋 승인 미완료 시 Open Question 1에서 사전 지정한 백업 실사 데이터셋(또는 공개 영상 프레임 추출)으로 즉시 전환한다. |
| **2. 0주차 VLM-인간 일치율 `< 70%`** | VLM 라벨 품질 부족으로 Ranker 학습 무효화 | `week0_gate.py verify`가 비정상 종료(`exit 1`)로 본 라벨링을 차단한다. ① 프롬프트 단순화(대칭 쌍 집중) → ② 로컬 VLM 모델 교체(`7B` ↔ `32B-AWQ`) → ③ `Q-Align` 대조군이 우세하거나 모두 미달 시 소규모 인간 라벨링/기존 모델 미세조정으로 전환한다. |
| **3. 거울 효과로 인한 객관 판정 vs 본인 취향 괴리** | 사용자가 결과에 공감하지 못할 가능성 | v1 `ReportView`에 `"타인 시선 기준 객관 판정"` 고지 1줄을 고정 노출하고, 본인 취향 A/B 보정은 v2로 분리한다. |
| **4. 스튜디오(균일 조명) → 실내 셀카(방향성 조명) 갭** | 한쪽 조명이 밝은 측면에 모델이 편중될 위험 | `ScanView`에 `"균일한 정면 조명에서 스캔하세요"` 안내 1줄을 노출해 시연 환경의 방향성 조명 교란을 줄인다. |
| **5. 안경·앞머리·극단 각도(`±30°`) 얼굴 미검출** | 서버 추론 실패 또는 편중된 곡선 산출 | 서버에서 미검출 프레임은 드롭하되 좌≥3·우≥3 미달 시 `422`를 반환해 iOS에서 재스캔을 안내한다. |

--------------------------------------------------------------------------------

## Additional Resources

*   선행 RFC 브리프: [optimal_selfie_yaw_angle.md](./optimal_selfie_yaw_angle.md)
*   브레인스토밍 초안: [concepts_brief.md](../../concepts_brief.md)
*   Apple ARKit Face Tracking 공식 문서: [ARFaceTrackingConfiguration](https://developer.apple.com/documentation/arkit/arfacetrackingconfiguration), [ARFaceAnchor](https://developer.apple.com/documentation/arkit/arfaceanchor)
*   MediaPipe Face Detector / Face Landmarker 공식 문서: [MediaPipe Vision Tasks](https://ai.google.dev/edge/mediapipe/solutions/vision/face_detector)
*   SigLIP 모델 카드: [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224)
*   Bradley-Terry Pairwise Ranking 원문: [Bradley & Terry (1952)](https://www.jstor.org/stable/2334029)

## Future Improvements

*   **거울 효과 개인화 (v2 Active A/B)**: v1 객관적 Better Side 판정 위에서 5~6회 이산 후보 A/B 선택(예: 경량 Bradley-Terry 업데이트 또는 `BoTorch`)으로 본인 거울 취향 보정 추가.
*   **2축·3축 확장 (`Pitch` & `Distance`)**: `Yaw` 단일 축 검증 완료 후 상하 각도와 근거리 원근 왜곡(`30~60cm`)으로 확장.
*   **`ARFaceGeometry` 직접 결합 및 CoreML 온디바이스 추론**: 실기 iPhone `ARKit` 스캔 데이터셋 축적 후 `ARFaceGeometry` 3D 브랜치 결합 및 `Yaw Ranker` CoreML 변환.
*   **도메인 갭 완화 고도화**: 비대칭 조명 증강 파이프라인, 실기 iPhone 검증셋 구축, 목적별 다중 인상 모드(프로필/데일리/화보) 확장.

--------------------------------------------------------------------------------

## Detailed Implementation Plan

현재 저장소에는 구현 소스 코드가 없으므로 아래 모든 파일은 `(Create)` 대상이다. 3인 팀이 ML 파이프라인, 추론 서버, iOS 클라이언트를 단일 JSON 계약 아래 병렬 개발할 수 있도록 모노레포(`configs/`, `shared/`, `ml/`, `server/`, `scripts/`, `ios/`, `tests/`, `docs/`)로 구성한다.

### Phasing & Checkpoints

| Phase | 포함 범위 | 종료 체크포인트 (빌드·테스트 필수 통과) |
| :--- | :--- | :--- |
| **Phase 0 (공통 계약 & 스파이크)** | `pyproject.toml`, `configs/canonical_v1.json`, `shared/` 전체, `tests/conftest.py`, `tests/fixtures/canonical_v1_golden.json`, `tests/test_contracts.py`, `tests/test_ranker.py`, `ios/project.yml`, `ios/Secrets.xcconfig.example`, `ios/SelfieYawGuide/Info.plist`, `SelfieYawGuideApp.swift`, `CanonicalContracts.swift`, `CanonicalPoseAdapterTests.swift` | `ruff check`, `mypy`, `pytest tests/test_contracts.py tests/test_ranker.py`, `xcodebuild test` 통과 + **Day-1 실기 iPhone `Yaw` 부호 검증 완료** |
| **Phase 1A (데이터 수집 & 0주차 게이트)** | `ml/data/prepare_dataset.py`, `ml/labeling/week0_gate.py`, `tests/test_prepare_dataset.py`, `tests/test_labeler_gate.py`, 외부 100쌍 인간 투표 | `splits.json` 인물 무중복 검증 통과 + `week0_gate.py verify` **일치율 ≥ 70%** 통과 (미달 시 Phase 1B 진입 차단) |
| **Phase 1B (VLM 라벨링 & Ranker 학습·평가)** | `ml/labeling/label_vlm.py`, `ml/train/train_eval.py` | 미학습 인물 대칭 쌍 정확도(VLM ≥ 75% / 인간 ≥ 70%), Flip Equivariance 오차(`≤ 5°` 비율 ≥ 90%), 정면 편향 탈피 기준 충족 및 `weights.pt + config.json + metrics.json` 생성 |
| **Phase 2A (RTX 3090 추론 서버)** | `server/app.py`, `server/predictor.py`, `scripts/bench_server.py`, `tests/fixtures/sample_scan_13frames/`, `tests/test_server_api.py` | `pytest tests/ -v --cov=shared --cov=server --cov-branch --cov-fail-under=80` 통과 + RTX 3090 30회 반복 벤치마크 `p95 ≤ 3.0초` (`서버 총 처리 시간 p95 < 500ms`) |
| **Phase 2B (iOS 3화면 앱 & 실기 E2E)** | `ios/SelfieYawGuide/Core/`, `Network/`, `UI/`, `YawScanControllerTests.swift`, `GuideStateMachineTests.swift`, `AnalyzeAPIClientTests.swift`, `README.md`, `docs/DEMO_RUNBOOK.md` | `xcodebuild build-for-testing` 경고 0건 + 전체 XCTest 통과 + 실기 iPhone CUJ 1~3(`p99 < 16ms` 60fps·자동 촬영·오프라인 폴백) 완료 |

### Target Files to Create/Modify

#### 1. `pyproject.toml` (Create)
*   **Type / Scope**: Python 패키지 설정, 패키지 탐색(`shared`, `ml`, `server`), 린트·타입·테스트 설정
*   **Proposed Changes**: `hatchling` 빌드 백엔드와 Python 3.11+ 기준 핵심 의존성(`torch`, `torchvision`, `transformers`, `mediapipe`, `pillow`, `opencv-python-headless`, `scipy`, `numpy`, `pydantic>=2`), extras(`[server]`: `fastapi`, `uvicorn[standard]`, `python-multipart`; `[train]`: `scikit-learn`, `statsmodels`; `[vlm]`: `vllm`, `qwen-vl-utils`, `pyiqa`; `[dev]`: `pytest`, `pytest-cov`, `httpx`, `ruff`, `mypy`)을 선언한다.

#### 2. `configs/canonical_v1.json` (Create)
*   **Type / Scope**: Python·Swift 공용 계약 설정 파일 (Xcode 앱 번들 리소스로 포함)
*   **Proposed Changes**:
    *   **Pose**: `pose_schema_version: "v1"`, `yaw_grid_range_deg: [-30.0, 30.0]`, `accepted_yaw_range_deg: [-32.5, 32.5]`, `yaw_sign_convention: "negative_left_face_exposed"`, `left_yaw_max_deg: -5.0`, `right_yaw_min_deg: 5.0`
    *   **Model**: `backbone_id: "google/siglip-base-patch16-224"`, `image_size: 224`, `crop_margin: 1.35`, `head_hidden_dim: 32`
    *   **Scan**: `scan_bucket_edges_deg` (`-32.5°..+32.5°` `5.0°` 간격 13버킷), `min_left_frames: 3`, `min_right_frames: 3`, `min_total_frames: 7`, `max_total_frames: 13`, `max_payload_bytes: 2097152` (2MB), `pitch_max_deg: 20.0`, `roll_max_deg: 20.0`, `distance_ui_recommended_m: [0.40, 0.50]`, `distance_allowed_m: [0.25, 0.75]`, `blink_max: 0.45`, `jaw_open_max: 0.35`, `max_angular_velocity_deg_s: 80.0`, `scan_duration_sec: 8.0`
    *   **Guide & Scoring**: `guide_yaw_enter_deg: 3.0`, `guide_yaw_exit_deg: 4.0`, `guide_hold_sec: 1.0`, `guide_cooldown_sec: 2.0`, `gaussian_sigma_deg: 5.0`, `curve_grid_step_deg: 2.5`, `symmetric_yaw_threshold_deg: 5.0`, `min_raw_side_margin: 0.05`.

#### 3. `shared/__init__.py`, `shared/schemas/__init__.py`, `shared/schemas/api_v1.py` (Create)
*   **Type / Scope**: Pydantic v2 API 요청/응답, 헬스체크 및 모델 아티팩트 스키마
*   **Proposed Changes**:
    *   `FrameMetadata(frame_id: str, yaw_deg: float, pitch_deg: float, roll_deg: float, distance_m: float)` (`yaw_deg ∈ [-32.5, 32.5]` validator)
    *   `AnalyzeRequestMetadata(session_id: UUID, pose_schema_version: Literal["v1"], device_model: str, frames: list[FrameMetadata])` (총 7~13장, `yaw_deg ≤ -5.0` 3장 이상, `yaw_deg ≥ +5.0` 3장 이상 validator)
    *   `YawScorePoint(yaw_deg: float, score: float)`, `TimingsMs(decode: int, infer: int, total: int)`, `HealthResponse(status: Literal["ok", "not_ready"], model_version: str)`
    *   `AnalyzeResponse(session_id: UUID, model_version: str, better_side: Literal["left", "right", "symmetric"], optimal_yaw_deg: float, side_margin: float, yaw_curve: list[YawScorePoint], timings_ms: TimingsMs)`
    *   `RankerConfig(model_version: str, mode: Literal["image_yaw", "image_yaw_3d", "pose_only"], backbone_id: str, image_size: int, head_hidden_dim: int, freeze_backbone: bool, feature_scale: list[float])` 및 `RunMetrics(week0_gate_report_id: str, val_sym_acc: float, test_vlm_acc: float, test_human_acc: float, flip_equiv_rate: float, non_frontal_rate: float)`.

#### 4. `shared/features/__init__.py`, `shared/features/face_crop.py`, `shared/features/frontal_3d_asymmetry.py`, `shared/scoring.py`, `shared/model/__init__.py`, `shared/model/siamese_ranker.py` (Create)
*   **Type / Scope**: 공통 얼굴 검출·크롭, 선택적 3D 비대칭 추출, 공통 스무딩·판정, 구조적 대칭화 `Yaw Ranker`
*   **Proposed Changes**:
    *   `shared/features/face_crop.py`: `FaceCropper` 클래스 구현(`MediaPipe FaceDetector`, `MEDIAPIPE_DETECTOR_MODEL_PATH` 환경 변수로 `.tflite` 경로 지정). 다중 얼굴 시 최대 면적 선택, `1.35×` 정사각형 크롭(경계 초과 시 `cv2.BORDER_CONSTANT` 검정 패딩), `224×224` 리사이즈, 미검출 시 `None` 반환.
    *   `shared/features/frontal_3d_asymmetry.py`: Open Question 2에서 (B) 선택 시 런타임 플래그(`mode == "image_yaw_3d"`)로 활성화되며, 정면 앵커(`|yaw| ≤ 10°`, 부재·실패 시 차선 최소 `|yaw|` 프레임 재시도, 전 프레임 실패 시 `422`)에서 `MediaPipe Face Landmarker`(`MEDIAPIPE_LANDMARKER_MODEL_PATH`)로 12차원 부호 비대칭 피처(`mean=0` scale-only 정규화)를 1회 산출한다. *(Open Question 2에서 (B) 확정 시 12개 차원의 고정 478점 좌/우 인덱스 쌍 테이블을 본 파일 상수로 잠근다.)*
    *   `shared/scoring.py`: `smooth_and_decide(yaws_deg, raw_scores, config) -> ScoringResult` 구현. `[-30.0°, +30.0°]` `2.5°` 격자(25점) Nadaraya-Watson 1D Gaussian 스무딩(`σ = 5.0°`) + 세션 min-max `[0, 1]` 정규화(평탄 곡선 `max - min < 1e-8` 시 전 점 `0.5`, `optimal_yaw_deg = 0.0`, `better_side = "symmetric"`, `side_margin = 0.0`; 동률 시 최소 `|yaw_deg|` 선택) + 단일 `better_side` 판정 규칙을 `train_eval.py`와 `server/predictor.py`가 공유한다.
    *   `shared/model/siamese_ranker.py`: `google/siglip-base-patch16-224` (`get_image_features()` L2-norm 768차원, 정규화 mean/std `[0.5, 0.5, 0.5]`, 기본 `requires_grad=False`) + 포즈 스칼라(`yaw_rad / (π/6)`, `|yaw_rad| / (π/6)`) + 선택적 12차원 비대칭 벡터를 `RankerConfig.mode`별 입력 차원(`image_yaw`: 770, `image_yaw_3d`: 782, `pose_only`: 2)으로 받아 스코어링 헤드(`LayerNorm → Linear(in, 128) → GELU → Dropout(0.2) → Linear(128, 1)`)로 평가한다. `flip(x)`는 `(hflip(I), -yaw_rad, |yaw_rad|, -asym_3d)`로 정의하며 $\tilde{s}(x) = \frac{1}{2}(s_\theta(x) + s_\theta(\text{flip}(x)))$를 적용한다. `load_artifact(artifact_dir: Path)`로 `weights.pt + config.json`을 로드한다.

#### 5. `ml/__init__.py`, `ml/data/__init__.py`, `ml/data/prepare_dataset.py` (Create)
*   **Type / Scope**: 확정된 1개 스튜디오 다각도 데이터셋 전처리 및 인물 분할 CLI
*   **Proposed Changes**: Open Question 1에서 확정된 스튜디오 데이터셋에서 동일 인물·무표정·동일 조명 세션의 `Yaw ∈ [-30°, +30°]` 이미지를 7~9개 버킷으로 정규화하고 `shared/features/face_crop.py`로 `224×224` 크롭을 생성한다. 인물 단위 결정론적 70/15/15 분할(`splits.json`, `seed=42`, 스키마 `{train: [id], val: [id], test: [id], records: [{id, yaw_deg, crop_path}]}`)을 먼저 수행한 뒤 **Train 분할에서만** 피처 스케일 통계를 산출한다.

#### 6. `ml/labeling/__init__.py`, `ml/labeling/week0_gate.py` (Create)
*   **Type / Scope**: 0주차 Go/No-Go 인간-VLM 타당성 게이트 CLI (`sample` / `run-qalign` / `verify`)
*   **Proposed Changes**:
    *   `sample`: `splits.json`의 held-out(Test) 분할에서만 대칭 60쌍 + 인접 40쌍(총 100쌍)을 샘플링해 외부 투표(Google Forms/Gradio)용 `gate_pairs.csv`(`pair_id, identity_id, img_a, img_b, yaw_a, yaw_b, pair_type`)를 생성한다.
    *   `run-qalign`: `pyiqa.create_metric("qalign")`으로 `gate_pairs.csv`의 각 이미지 점수를 추론해 `score(A) > score(B)` 판정을 `qalign_gate_preds.jsonl`(`{pair_id, winner}`)로 저장한다.
    *   `verify`: 수집된 인간 투표 CSV(`pair_id, rater_id, choice`)에서 `statsmodels`로 Fleiss' Kappa와 다수결(동률 제외)을 산출하고, `vlm_gate_preds.jsonl`(동점 `0.5`는 불일치 처리) 및 `qalign_gate_preds.jsonl`의 일치율을 계산해 `week0_gate_report.json`을 저장한다(VLM 일치율 `< 0.70`이면 `exit 1`).

#### 7. `ml/labeling/label_vlm.py` (Create)
*   **Type / Scope**: 다중 RTX 3090 정적 희소 비교 그래프 VLM 배치 라벨러 CLI
*   **Proposed Changes**: `--pairs-csv`(0주차 100쌍 평가용 `vlm_gate_preds.jsonl` 출력)와 `--splits`(전체 인물당 정적 희소 그래프 13~15쌍 생성, `pairs_labeled.jsonl` 출력) 두 모드를 지원한다. `vLLM` 로컬 배치 추론으로 `(A, B)`와 `(B, A)` 좌우 합성 이미지(`448×224`, 상단 `"A"`/`"B"` 라벨)를 1-pass 배치로 질의하며, 고정 프롬프트(단일 루브릭 + `{"winner": "A"|"B"}` JSON 출력 요구, `prompt_hash` 기록), 쿼리 상한(`--max-queries 60000`), 체크포인트 재개, 파싱 실패 최대 2회 재시도 후 `y = 0.5` 처리를 구현한다. JSONL 스키마는 `{pair_id, identity_id, img_a, img_b, yaw_a, yaw_b, y_soft, swap_consistent}`로 고정한다.

#### 8. `ml/train/__init__.py`, `ml/train/train_eval.py` (Create)
*   **Type / Scope**: `Yaw Ranker` 학습, 3종 Ablation 비교 및 미학습 인물 정량 평가 CLI
*   **Proposed Changes**:
    *   CLI 인자: `--config`, `--splits`, `--labels`, `--human-test-votes`, `--week0-gate-report`, `--mode {image_yaw, image_yaw_3d, pose_only}`, `--out`.
    *   Bradley-Terry BCE Loss(`AdamW`, `lr_head=1e-3`, `CosineAnnealingLR`, `batch_size=32`, `epochs=20`, `tau=1.0`, `seed=42`, 검증 대칭 쌍 정확도 최고 체크포인트 저장)와 배치 50% 쌍 동기 좌우 반전 `(flip(x_A), flip(x_B))`으로 학습한다.
    *   `shared/scoring.py`를 호출해 미학습 인물 테스트셋(VLM 테스트 분할 + 인간 블라인드 테스트셋)의 대칭 쌍 정확도, `hflip(I)` 재추론 기준 `|Yaw*(flip(X)) + Yaw*(X)| ≤ 5°` 비율, `|Yaw*| ≥ 5°` 비율(`≥ 60%`) 및 좌/우 비율(`각 ≥ 25%`)을 산출해 `eval_report.md`, `weights.pt`, `config.json`, `metrics.json`을 저장한다.

#### 9. `server/__init__.py`, `server/app.py`, `server/predictor.py`, `scripts/bench_server.py` (Create)
*   **Type / Scope**: RTX 3090 단일 워커 FastAPI 추론 서버 및 지연 벤치마크 스크립트
*   **Proposed Changes**:
    *   `server/app.py`: 환경 변수(`RANKER_ARTIFACT_DIR`, `API_KEY`, `CANONICAL_CONFIG_PATH`, `MEDIAPIPE_DETECTOR_MODEL_PATH`, 선택적 `MEDIAPIPE_LANDMARKER_MODEL_PATH`)로 기동한다. ASGI `MaxBodySizeMiddleware`로 Multipart 파싱 전 `Content-Length` 및 스트리밍 누적 `> 2MB` 요청을 즉시 `413` 차단하고, 2MB 이하 본문은 `BytesIO`(디스크 스풀링 비활성)로 파싱해 동기 `def` 핸들러에 전달한다. `GET /health` 및 `POST /api/v1/sessions/analyze`(`X-API-Key` `401`, 파트명 `metadata`+`images` 파일명 `{frame_id}.jpg` 불일치/손상 JPEG `400`, 스키마·잔여 프레임 미달 `422`, 모델 미준비/예외 `503`, 스칼라 필드만 명시적으로 로깅)를 구현한다.
    *   `server/predictor.py`: 인메모리 JPEG 디코딩 → `shared/features/face_crop.py` 얼굴 크롭(미검출 드롭, 잔여 좌≥3·우≥3 미달 시 `422`) → `YawSiameseRanker` 일괄 추론 → `shared/scoring.py` 호출로 `AnalyzeResponse`를 반환한다.
    *   `scripts/bench_server.py`: 13장(`≤ 2MB`) 샘플 페이로드를 30회 반복 전송해 E2E p50/p95 지연과 서버 총 처리 시간 p95를 출력한다.

#### 10. `ios/project.yml`, `ios/Secrets.xcconfig.example`, `ios/SelfieYawGuide/Info.plist`, `ios/SelfieYawGuide/App/SelfieYawGuideApp.swift` (Create)
*   **Type / Scope**: XcodeGen 프로젝트/스킴 정의, 시크릿 설정 템플릿, 권한 선언, SwiftUI `@main` 앱 진입점
*   **Proposed Changes**:
    *   `ios/project.yml`: 최소 배포 타깃 `iOS 16.0`(Swift Charts), `SelfieYawGuide` 앱 타깃(번들 리소스에 `configs/canonical_v1.json` 포함) 및 `SelfieYawGuideTests` 타깃(테스트 번들 리소스에 `tests/fixtures/canonical_v1_golden.json` 포함)을 정의한다.
    *   `ios/Secrets.xcconfig.example` & `Info.plist`: `NSCameraUsageDescription`, `NSPhotoLibraryAddUsageDescription`, `ANALYZE_API_BASE_URL`, `ANALYZE_API_KEY`(비추적 `ios/Secrets.xcconfig`에서 빌드 시 치환)를 선언한다.
    *   `SelfieYawGuideApp.swift`: `@main` 진입점에서 3화면 `NavigationStack`(`ScanView → ReportView → LiveGuideView`) 상태와 공유 `AnalyzeResponse` 상태를 소유한다.

#### 11. `ios/SelfieYawGuide/Models/CanonicalContracts.swift` (Create)
*   **Type / Scope**: 공용 JSON 계약 로더, snake_case `Codable` API 모델, 순수 행렬 기반 `CanonicalPoseAdapter`
*   **Proposed Changes**: 앱 번들의 `canonical_v1.json`을 로드하고, `JSONEncoder`/`JSONDecoder`의 `.convertToSnakeCase`/`.convertFromSnakeCase` 전략(또는 명시 `CodingKeys`)으로 Python `api_v1.py`와 직렬화를 일치시킨다. Simulator 단위 테스트가 가능하도록 `CanonicalPoseAdapter.extractPose(faceTransform: simd_float4x4, portraitViewMatrix: simd_float4x4) -> PoseSample`을 구현한다(`T_rel = simd_mul(portraitViewMatrix, faceTransform)` → `R_aligned = R_y(π) * R_rel` → 컬럼-메이저 `YXZ` `atan2`/`asin` 분해 → `negative_left_face_exposed` 부호 적용).

#### 12. `ios/SelfieYawGuide/Core/ARKitSessionManager.swift`, `ios/SelfieYawGuide/Core/YawScanController.swift`, `ios/SelfieYawGuide/Core/GuideStateMachine.swift` (Create)
*   **Type / Scope**: `ARKit` 단일 세션 캡처, 5초 좌우 스캔 선별기, 60fps 가이드 결정론적 상태 머신
*   **Proposed Changes**:
    *   `ARKitSessionManager.swift`: `ARFaceTrackingConfiguration.isSupported` 가드, 카메라/사진 권한 상태 확인, `frame.camera.viewMatrix(for: .portrait)` 전달, `ARFrame.capturedImage` Landscape-Right `CVPixelBuffer`를 `CGImagePropertyOrientation.right`로 비반전 Portrait 이미지로 변환하는 헬퍼를 구현한다.
    *   `YawScanController.swift`: 13개 `Yaw` 버킷(`-32.5°..+32.5°`), `frame_id = "f_{idx:02d}"`, `BlendShapes`·`Pitch`·`Roll`·`Distance`·각속도(첫 프레임 `0`, `≤ 25°/s`) 필터, 13버킷 충족 시 조기 완료 또는 5.0초 만료 시 좌≥3·우≥3 검증, `≤ 512px` JPEG 85% 패키징(2MB 초과 시 JPEG 70% 재압축 후 필요 시 인접 버킷 드롭)을 구현한다.
    *   `GuideStateMachine.swift`: 외부 `timestamp: TimeInterval` 주입 시그니처 `step(pose: PoseSample?, timestamp: TimeInterval) -> GuideState`와 `triggerManualCapture(timestamp:)`를 구현한다(`searching → aligning → holding(progress) → captureTriggered → cooldown(2.0s)`; `yaw` 진입 `≤ 3.0°`/이탈 `> 4.0°`, `holding` 중 `pitch`/`roll`/`distance` 이탈 시 `aligning`, `pose == nil` 시 `searching` 리셋).

#### 13. `ios/SelfieYawGuide/Network/AnalyzeAPIClient.swift`, `ios/SelfieYawGuide/UI/ScanView.swift`, `ios/SelfieYawGuide/UI/ReportView.swift`, `ios/SelfieYawGuide/UI/LiveGuideView.swift` (Create)
*   **Type / Scope**: HTTPS Multipart 네트워크 클라이언트 및 3화면 SwiftUI UI
*   **Proposed Changes**:
    *   `AnalyzeAPIClient.swift`: `Info.plist`의 `ANALYZE_API_BASE_URL`과 `ANALYZE_API_KEY`로 `POST /api/v1/sessions/analyze`(4.0초 타임아웃)를 호출하고, `4xx`(재스캔 안내) vs `5xx`/타임아웃(`UserDefaults` 키 `last_analyze_response_v1` 폴백, 캐시 부재 시 오프라인 재시도 안내)으로 분기한다.
    *   `ScanView.swift`: 최초 진입 인라인 동의 알럿, 권한 거부 시 설정 이동 안내, `"균일한 정면 조명에서 스캔하세요"` 안내, 5.0초 좌우 커버리지 바를 표시한다.
    *   `ReportView.swift`: 왼얼사/오얼사/대칭 판정, 최적 `Yaw*`, 정규화 점수 곡선 차트, `"타인 시선 기준 객관 판정"` 고지 문구를 표시한다.
    *   `LiveGuideView.swift`: 60fps 좌우 방향 화살표·거리(`40~50cm` 권장)·수평 인디케이터, 비반전/미러링 저장 토글(기본 비반전), `ARFrame.capturedImage` 기반 자동/수동 촬영 및 사진 보관함 저장, 토글형 FPS·각도 오버레이(`CADisplayLink` 기반)를 구현한다.

#### 14. `tests/conftest.py`, `tests/fixtures/canonical_v1_golden.json`, `tests/fixtures/sample_scan_13frames/`, `tests/test_contracts.py`, `tests/test_prepare_dataset.py`, `tests/test_ranker.py`, `tests/test_labeler_gate.py`, `tests/test_server_api.py`, `ios/SelfieYawGuideTests/CanonicalPoseAdapterTests.swift`, `ios/SelfieYawGuideTests/YawScanControllerTests.swift`, `ios/SelfieYawGuideTests/GuideStateMachineTests.swift`, `ios/SelfieYawGuideTests/AnalyzeAPIClientTests.swift` (Create)
*   **Type / Scope**: 공용 픽스처·목 인프라 및 Python/Swift 자동화 테스트 스위트
*   **Proposed Changes**:
    *   `tests/conftest.py`, `tests/fixtures/canonical_v1_golden.json`, `tests/fixtures/sample_scan_13frames/`: Mock VLM, Mock `FaceCropper`, 합성 이미지·더미 모델 아티팩트·13장 샘플 스캔 생성기, Python/Swift 공용 `4×4` Portrait 뷰 행렬→기대 `PoseSample` 및 샘플 `AnalyzeResponse` 골든 픽스처를 제공한다.
    *   `tests/test_contracts.py`: `canonical_v1.json` 스키마 검증, 좌≥3·우≥3 및 7~13장 validator, `shared/scoring.py` 스무딩·평탄 곡선(`max == min`) 0-나눗셈 방어·동률 규칙을 검증한다.
    *   `tests/test_prepare_dataset.py`: 인물 분할 무중복(`Train ∩ Val ∩ Test = ∅`)과 Train-only 피처 통계 계산을 검증한다.
    *   `tests/test_ranker.py`: 구조적 대칭화 $|\tilde{s}(x) - \tilde{s}(\text{flip}(x))| \le 10^{-5}$, 3종 Ablation forward shape, `weights.pt + config.json` 저장·로드 왕복, 부호 피처 `mean=0` 정규화 일관성을 검증한다.
    *   `tests/test_labeler_gate.py`: Mock VLM 기반 정적 희소 그래프 대칭 쌍 전수 커버리지, 스왑 동점(`0.5`) 변환, `week0_gate` 70% 미달 `exit 1` 차단 및 `run-qalign` 쌍대 변환을 검증한다.
    *   `tests/test_server_api.py`: FastAPI `TestClient`로 `/health`, `/api/v1/sessions/analyze` 정상·`400`(JSON/파일명 불일치/손상 JPEG)·`401`·`413`(ASGI 미들웨어 2MB 차단)·`422`(미검출 후 좌/우 3장 미만)·`503`(모델 미준비/예외)·평탄 곡선·`privacy_and_limits`(디스크 임시 파일 0건 및 로그 내 이미지/Base64/좌표 0건)를 검증한다.
    *   iOS XCTest 4개 파일: `CanonicalPoseAdapterTests`(골든 픽스처 `±0.1°` 정밀도), `YawScanControllerTests`(13버킷·좌/우 균형·2MB 재압축/드롭), `GuideStateMachineTests`(히스테리시스 `3.0°`/`4.0°`·`pitch`/`roll`/`distance` 및 `pose == nil` 리셋·`1.0초` 자동 촬영·수동 셔터 `2.0초` 쿨다운), `AnalyzeAPIClientTests`(`4xx` vs `5xx` 분기 및 `UserDefaults` 캐시 유/무 폴백).

#### 15. `README.md` 및 `docs/DEMO_RUNBOOK.md` (Create)
*   **Type / Scope**: 프로젝트 설정 가이드 및 현장 시연 운영 런북
*   **Proposed Changes**: Python/XcodeGen/`Secrets.xcconfig` 세팅, Phase 0→2B 실행 명령, RTX 3090 서버 기동 및 TLS 터널 설정, 발표 전날 무료 Apple 계정 Xcode 재서명 체크리스트와 오프라인 폴백 전환 절차를 문서화한다.

### Verification Plan

*   **Static Analysis & Linting**:
    *   Python: `ruff check shared/ ml/ server/ scripts/ tests/` 및 `mypy shared/ server/`
    *   iOS: `xcodegen generate --spec ios/project.yml && xcodebuild build-for-testing -project ios/SelfieYawGuide.xcodeproj -scheme SelfieYawGuide -destination 'platform=iOS Simulator,name=iPhone 16 Pro'` (컴파일 경고 0건)
*   **Unit & Integration Tests**:
    *   Python: `pytest tests/ -v --cov=shared --cov=server --cov-branch --cov-fail-under=80`
    *   iOS: `xcodebuild test -project ios/SelfieYawGuide.xcodeproj -scheme SelfieYawGuide -destination 'platform=iOS Simulator,name=iPhone 16 Pro'` (전체 통과)
*   **Week-0 Go/No-Go Gate (Phase 1A 필수 통과)**:
    *   `python -m ml.labeling.week0_gate verify --pairs artifacts/gate_pairs.csv --human-votes artifacts/human_votes.csv --vlm-preds artifacts/vlm_gate_preds.jsonl --qalign-preds artifacts/qalign_gate_preds.jsonl --out artifacts/week0_gate_report.json` → 인간 다수결 대비 VLM 일치율 **≥ 70%** 확인.
*   **Phase 1B Offline Model Evaluation Gate**:
    *   `python -m ml.train.train_eval --config configs/canonical_v1.json --splits artifacts/splits.json --labels artifacts/pairs_labeled.jsonl --human-test-votes artifacts/human_votes.csv --week0-gate-report artifacts/week0_gate_report.json --mode image_yaw --out artifacts/runs/v1` → 미학습 인물 대칭 쌍 정확도 **VLM ≥ 75% / 인간 ≥ 70%**, `hflip(I)` 재추론 기준 `|Yaw*(flip(X)) + Yaw*(X)| ≤ 5°` **≥ 90%**, `|Yaw*| ≥ 5°` **≥ 60%** 및 좌/우 각 **≥ 25%** 충족 확인.
*   **Phase 2A Server Performance & Privacy Verification**:
    *   `python scripts/bench_server.py --url https://<server>/api/v1/sessions/analyze --samples tests/fixtures/sample_scan_13frames/ --runs 30` → 30회 반복 기준 E2E 지연 **`p95 ≤ 3.0초`**, 서버 총 처리 시간 **`p95 < 500ms`** 확인.
    *   `pytest tests/test_server_api.py -k privacy_and_limits` → 디스크 임시 파일 0건 및 로그 내 원시 이미지/Base64/좌표 0건 확인.
*   **Phase 2B Face ID iPhone 실기기 E2E 검증**:
    *   **Day-1 스파이크**: 실기 iPhone에서 오른쪽으로 고개를 돌려 왼쪽 뺨이 노출될 때 `CanonicalPoseAdapter.extractPose` 출력이 음수(`-θ`)이고 직립 정면 `|Roll| < 5°`인지 3인 팀원 직접 확인.
    *   **CUJ 1~3 실기 검증**: 5.0초 좌우 스캔 → 3.0초 내 리포트 수신 → `LiveGuideView` `CADisplayLink` 오버레이(또는 Xcode Instruments Core Animation FPS)로 **60fps 유지(`p99 프레임 처리 < 16ms`)** 확인 및 1.0초 유지 자동 촬영·사진 보관함 저장 → Wi-Fi 차단 상태에서 `UserDefaults` 오프라인 폴백 60fps 가이드 단독 동작 확인.

--------------------------------------------------------------------------------

*Drafted with EGM*
