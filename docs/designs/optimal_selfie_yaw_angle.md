# iPhone Face ID(`ARKit`) 3D 기반 왼얼사/오얼사 판정 및 최적 좌우 셀카 각도(`Yaw*`) 가이드

* **Author:** ashcircle03
* **Date:** 2026-12-26

## Overview

이 프로젝트는 3인 AI-native 팀이 수행하는 대학 AI/ML 동아리 프로젝트로, **"나는 왼얼사(왼쪽 얼굴이 잘 나오는 사람)인가, 오얼사(오른쪽 얼굴이 잘 나오는 사람)인가?"**라는 문제를 출발점으로 삼아 **개인별 최적 좌우 셀카 각도 `Yaw*` (`-30° ~ +30°`)를 딥러닝과 아이폰 Face ID(`ARKit`) 3D 얼굴 데이터로 정량 판정하고, iOS 실시간 AR 가이드로 촬영까지 완결**하는 단일 핵심 시스템이다.

* **대상 사용자**: 본인 얼굴의 좌/우 중 어느 쪽(왼얼사 vs 오얼사)과 몇 도 회전 각도가 가장 잘 나오는지 데이터로 확인하고, 셀카 촬영 시 해당 각도를 정확히 재현하고 싶은 iPhone(Face ID 지원 기기) 사용자.
* **핵심 파이프라인 (단일 직선 구조)**:
  * **Phase 1 (1차 핵심 목표 — 딥러닝 `Yaw` 각도 점수 모델)**: 기존 실사 다각도 공개 데이터셋(`Multi-PIE`, `FaceScape`, `NerSemble` 등)의 좌/우 `Yaw` 이미지를 확보하고, 다중 RTX 3090에서 로컬 오픈소스 VLM의 Position-bias 제거 Pairwise 라벨링(0주차 100쌍 인간 블라인드 검증 게이트 ≥70% 필수)으로 **2D 얼굴 이미지 + 3D 좌우 비대칭/포즈 피처**를 결합한 경량 Siamese Pairwise Ranker를 학습·검증한다.
  * **Phase 2 (iOS `ARKit` 실시간 시연)**: iOS `ARKit`(`ARFaceTrackingConfiguration`) 단일 세션으로 5초간 **고개를 좌우(`-30° ~ +30°`)로 돌리는 스캔**을 수행해 `BlendShapes`로 눈 깜빡임·표정 변화를 걸러낸 **실제 RGB 키프레임 10~15장(`<5MB`)**과 `ARFaceGeometry`(1,220-vertex 3D 메쉬)·`Yaw` 각도를 RTX 3090 서버로 전송한다. 서버가 **왼얼사/오얼사 판정 + 최적 좌우 각도 `Yaw*` + 좌/우 점수 곡선**을 반환하면, iOS 앱은 `ARKit` 60fps 실시간 좌우 각도 가이드로 목표 `Yaw*` 도달(1초 안정 유지 자동 촬영 또는 수동 버튼)을 안내한다.

## Analysis

7개 독립 Goldfish 렌즈(`Mode: BRAINSTORM`)의 병렬 검토 결과를 바탕으로 과잉 설계 요소를 모두 걷어내고, **컷라인 A(`Yaw` 단일 축 · 왼얼사/오얼사 판정 & 최적 좌우 각도 가이드)**로 단일 핵심을 압축했다.

### Goldfish Reviewer Status

| Reviewer Lens | Persona | Status |
| :--- | :--- | :--- |
| Cost, Quota & Architecture | `egm-design` (`design_critic`) | completed |
| Observability & SRE Debuggability | `egm-codebase-details` (`codebase_details`) | completed |
| Contrarian / YAGNI & Minimization | `egm-zoom-out` (`zoom_out`) | completed |
| UX & Developer Ergonomics | `egm-comprehension` (`comprehension`) | completed |
| Migration & Backward Compatibility | `egm-implementation-readiness` (`implementation_readiness`) | completed |
| Long-Term Tech Debt & Maintainability | `egm-structural` (`structural`) | completed |
| Inventive Contradiction Elimination | `egm-inventive-catalyst` (`inventive_catalyst`) | completed |

### 1. Goldfish Blocker 해소 및 범위 압축 내역

1. **iOS TrueDepth API 배타성 충돌 해소**: 원시 Depth(`AVCaptureDataOutputSynchronizer`)를 제거하고 **`ARKit` `ARFaceTrackingConfiguration` 단일 세션**으로 통일했다. 단일 콜백에서 RGB(`capturedImage`), 6DoF 포즈(`faceAnchor.transform`), 1,220-vertex 3D 메쉬(`ARFaceGeometry`), 52 `BlendShapes`를 모두 취득한다.
2. **서버 3D 복원·재렌더링 지연 및 Uncanny Valley 제거**: 150~400MB RGB-D 업로드와 서버 3D 복원·가상 재렌더링을 제거하고, 5초 좌우 스캔에서 얻은 **실제 RGB 키프레임 10~15장(`<5MB`)**을 직접 채점한다. 고개만 좌우로 돌리는 단순 스캔이므로 상하·거리 커버리지 실패 위험도 함께 제거된다.
3. **3D(`ARFaceGeometry`)의 명확한 역할 확보**: 2D 이미지만으로는 조명·그림자 때문에 갸름해 보이는지 실제 턱선·광대 골격이 비대칭인지 구분하기 어렵고, 반대로 3D 메쉬만으로는 가르마·앞머리·피부 등 2D 외형 요소를 알 수 없다. `2D 이미지 + 3D 메쉬 좌우 비대칭 피처` 결합 구조는 Phase 1 Ablation(`2D 단독` vs `3D 비대칭 단독` vs `2D+3D 결합`)으로 Face ID 3D의 기여를 정량 입증한다.
4. **3축 탐색·Active A/B(GP/BO)·시선 셔터 복잡도 제거**: `Pitch`·`Distance` 최적화, 5~6회 Active A/B(GP/BO), `lookAtPoint` 시선 정렬 및 링 버퍼 자동 셔터를 v1에서 모두 제외해, 3인 팀이 **모델 검증 → 실기기 시연**까지 끊김 없이 완결할 수 있는 단일 핵심으로 좁혔다.

### 2. 현재 단일 핵심 구조에 남아 있는 핵심 리스크 및 통제 기준

1. **전역 좌우 편향(Left-Side Bias) 및 Flip Equivariance 검증 필수**
   * 사진 데이터와 VLM은 역사적·구도적 관성으로 특정 방향(주로 왼쪽 뺨)을 근거 없이 선호하는 전역 편향을 가진다. 또한 이미지에만 `RandomHorizontalFlip` 증강을 적용하면 왼얼사/오얼사 라벨이 오염된다.
   * **통제 기준**: 학습·평가 시 **이미지 + `Yaw → -Yaw` + 3D 메쉬 좌우 좌표를 동시에 반전**해 쌍으로 구성하고, 테스트 인물에서 좌우 반전 입력 시 예측 최적 각도가 `-Yaw*`로 대칭 반전되는지(**Flip Equivariance**)를 필수 합격 지표로 삼는다.
2. **거울 효과(객관적 Better Side vs 본인 거울 취향 차이)**
   * A/B 개인화를 v1에서 뺀 대신, 타인/VLM 기준 객관적 왼얼사·오얼사 판정과 사용자가 거울 화면에 익숙해 선호하는 방향이 다를 수 있다.
   * **통제 기준**: v1의 출력 정의를 **"타인 시선 기준 객관적 왼얼사/오얼사 및 최적 `Yaw*` 추천"**으로 명확히 포지셔닝하고, 본인 취향 A/B 보정은 v2 확장 과제로 분리한다.
3. **0주차 실사 데이터셋 확보 및 VLM 심판 타당성 게이트**
   * 공개 실사 다각도 데이터셋(`Multi-PIE`, `FaceScape`, `NerSemble` 등)은 라이선스 승인에 시일이 걸릴 수 있고, 오픈소스 VLM이 미세 `Yaw` 차이를 사람만큼 일관되게 판정하지 못할 위험이 있다.
   * **통제 기준**: 0주차에 즉시 다운로드 가능한 실사 다각도 `Yaw` 데이터셋을 먼저 확정하고, **대칭 쌍(`-θ` vs `+θ`) 및 인접 `Yaw` 쌍 100개**에 대해 인간 블라인드 투표(5~10명) 대비 로컬 VLM 일치율(≥70%)과 `Q-Align` 등 Zero-Shot 대조군을 선제 검증한다. 미달 시 프롬프트·VLM 모델 교체 또는 인간 라벨 비중 확대로 즉시 전환한다.
4. **Canonical Pose 계약, 시연 SPOF 및 물리적 iOS 제약**
   * 데이터셋의 `Yaw` 부호 규약(좌측 회전 양수/음수)과 iOS `ARKit` `faceAnchor.transform` 규약이 어긋나면 왼얼사/오얼사가 정반대로 안내된다. 또한 대학 RTX 3090 서버의 NAT/방화벽 단절과 무료 Apple 계정의 **7일 프로비저닝 만료**는 시연 당일 치명적 장애 요인이다.
   * **통제 기준**: 단일 `pose_schema_version: v1`(좌/우 부호 정의 포함) 고정, API 버전(`/api/v1/...`), `session_id` 기반 단계별 로깅 및 iOS Debug HUD, 오프라인 불변 매니페스트(`vlm_model_id`, `prompt_hash`, `human_gate_report_id`), 서버 장애 시 로컬 캐싱된 `Yaw*`로 60fps 가이드가 단독 동작하는 **오프라인 폴백 모드**, 서버 얼굴 이미지 단기 TTL(≤15분) 파기 및 PII 로그 마스킹, 시연 전날 Xcode 재서명(또는 유료 계정) 절차를 필수 반영한다.

### 3. 채택된 발명적 패턴 및 Ideal Final Result (IFR)

| 해결한 모순 | 채택 패턴 | 수용한 2차 트레이드오프 | Ideal Final Result (IFR) |
| :--- | :--- | :--- | :--- |
| **3D 복원 지연·깨짐** vs **실사 시각 품질** | **Inversion** (3D 재렌더링 대신 5초 좌우 스캔 실사 키프레임 직접 채점) + **Preliminary Action** (스캔 완료 즉시 `<5MB` 키프레임 일괄 채점) | 촬영 시 표준 수평(`Pitch ≈ 0°`)·표준 거리(`40~50cm`) 유지 안내 필요 | 3D 복원 대기나 깨짐 없이 5초 좌우 스캔 직후 왼얼사/오얼사 판정과 좌우 점수 곡선이 1~2초 내 출력됨 |
| **쌍대 비교 밀도** vs **VLM GPU 비용·스왑 불일치 손실** | **Blessing in Disguise** (`(A,B)`/`(B,A)` 순서 스왑 불일치를 폐기하지 않고 Bradley-Terry 동점 `y=0.5` 소프트 라벨로 재활용) + **Dynamics** (스위스 토너먼트 $O(K \log K)$ 쌍 스케줄링) | 동적 매칭 스케줄러 구현 및 동점 비중 과다 시 온도 스케일링 튜닝 필요 | 위치 편향 불일치가 마진 학습 자산이 되고 최소 쿼리로 인간 합의 게이트(≥70%) 충족 |
| **서버 ML 실험 변경** vs **3인 팀 iOS 앱 안정성** | **Intermediary** (단순 JSON 계약 `better_side, optimal_yaw, yaw_curve[]`로 iOS를 얇은 캡처·HUD 클라이언트로 절연) + **Beforehand Cushioning** (결과 로컬 캐싱 오프라인 폴백) | API 스키마 버전 관리 필요 | 서버 모델·백본 교체 시 iOS 앱 수정 없이 재사용 가능하며, 네트워크 장애 시에도 60fps 가이드 시연 유지 |

## Goals vs. Non-Goals

* **In-Scope Goals:**
  * **0주차 Go/No-Go 검증**: 즉시 사용 가능한 실사 다각도 `Yaw` 데이터셋 확보 + 100쌍 인간 블라인드 투표 대비 다중 RTX 3090 로컬 VLM 일치율(≥70%) 및 Zero-Shot 대조군 비교.
  * **Phase 1 (1차 핵심 목표 — 딥러닝 `Yaw` 각도 점수 모델)**: 동일 인물 `-30° ~ +30°` `Yaw` 구간에 대해 왼얼사/오얼사 판정 및 각도별 상대 점수를 예측하는 경량 Siamese Pairwise Ranker 학습·검증.
    * 필수 검증: ① 대칭 쌍(`-θ` vs `+θ`) 왼얼사/오얼사 정확도(미학습 인물 ≥75% VLM / ≥70% 인간), ② **Flip Equivariance(좌우 반전 대칭 일관성)**, ③ **Ablation(`Image-only` vs `3D 좌우 비대칭 단독` vs `Pose-only` vs `Image + 3D`)**, ④ 정면 편향 탈피(인물별 최적 `Yaw*` 분산).
  * **Phase 2 (iOS `ARKit` 실기기 시연)**: `ARKit` 단일 세션 5초 좌우 스캔(실사 키프레임 10~15장 + `ARFaceGeometry` 좌우 비대칭 피처) → RTX 3090 추론 서버 채점 → **왼얼사/오얼사 판정 + `Yaw*` + 좌/우 점수 곡선 리포트** → `ARKit` 60fps 실시간 좌우 각도 가이드 & 1초 유지 자동 촬영(수동 버튼 포함) + 오프라인 폴백.
  * **공통 계약·안전장치**: `pose_schema_version: v1`(좌/우 부호 명시), 오프라인 불변 매니페스트, `session_id` 로깅 및 Debug HUD, 서버 생체 데이터 15분 TTL 파기 및 PII 마스킹.
* **Out-of-Scope Non-Goals (v1 제외, 추후 v2 확장 후보):**
  * `Pitch`(상하 높낮이) 및 `Distance`(원근 거리) 최적화 *(v1은 표준 수평·40~50cm 범위 유지 안내만 제공)*.
  * 5~6회 Active A/B 개인화(Gaussian Process / Bayesian Optimization).
  * `AVFoundation` 원시 TrueDepth Depth 캡처 및 서버 측 RGB-D 3D 두상 복원·가상 재렌더링.
  * 3D 시선(`lookAtPoint`) 강제 정렬 조건 및 1~2초 고해상도 링 버퍼 사후 프레임 선별.
  * 2D→3D 합성 데이터 대량 생성 파이프라인(실사 데이터셋 부족 시 보조 수단으로만 재검토).
  * 타인 간 절대 외모 점수 평가, 표정·조명·보정 필터·다중 인상 모드, v1 CoreML 온디바이스 추론 필수화(Stretch Goal로 유지).

## Alternatives Weighed

* **`(Yaw, Pitch)` 2축 또는 `(Yaw, Pitch, Distance)` 3축 동시 최적화**: Rejected by author (Cutline A 선택) — 3인 팀이 핵심 하나를 온전하게 완결하기 위해 데이터 커버리지가 가장 풍부하고 스캔 실패율이 낮은 좌/우 `Yaw` 단일 축(왼얼사/오얼사 확장)에 집중.
* **5~6회 Active A/B 개인화(GP/BO 또는 이산 토너먼트)**: Deferred to v2 by author — 1차 목표인 딥러닝 각도 점수 모델 완성도와 단순한 시연 흐름("5초 좌우 스캔 → 왼얼사/오얼사 & `Yaw*` 판정 → 실시간 AR 촬영")을 우선 확보.
* **`AVCaptureDataOutputSynchronizer`(원시 Depth) + `ARKit` 동시/2단계 캡처**: Rejected by author (`1-A`) — iOS 전면 TrueDepth 카메라 세션 독점 충돌 및 2단계 세션 전환 복잡도 제거를 위해 `ARKit` 단일 세션 선택.
* **Phase 2 서버 RGB-D 3D 두상 복원 + 가상 카메라 재렌더링**: Rejected by author (`2-B`) — 업로드 지연, 복원 시간, 머리카락·귀 Uncanny Valley 깨짐 위험 제거를 위해 스캔 실사 키프레임 직접 사용으로 전환.
* **Phase 1 2D→3D 합성 데이터 단독 / 2D 워핑(`300W-LP`) / 절대 매력도(`SCUT-FBP5500`)**: Rejected by author (`3-A`) 및 ideation — 측면 합성 아티팩트·정체성 지배·정면 편향 위험.
* **단일 2D 이미지 앱 내 실시간 2D→3D 렌더링 / 인생샷 역추적 단독 / VLM 직접 서버 서빙 / v1 다중 인상 모드**: Rejected by author — 측면 Hallucination, 1차 ML 목표 이탈, 추론 지연, v1 범위 과적재 방지.

## Key Decisions & Staging for Next Steps

### 확정된 핵심 결정 (Carry Forward to `/egm-draft`)
1. **단일 핵심 제품 정의**: **"왼얼사/오얼사(Better Side) 판정 + 최적 좌우 셀카 각도 `Yaw*` (`-30° ~ +30°`) 추천 & iOS AR 실시간 촬영 가이드"**.
2. **팀·하드웨어 전제**: 3인 팀 전원 AI-native 개발, 다중 RTX 3090(24GB VRAM) 서버 활용. *(총 개발 기간, 실기 Face ID iPhone, Apple Developer 계정 유형은 `/egm-draft` 일정표에 확정 반영.)*
3. **Phase 1 데이터 & 0주차 게이트**: 즉시 확보 가능한 실사 다각도 공개 데이터셋(`Multi-PIE`, `FaceScape`, `NerSemble` 등)의 `Yaw` 축 우선 사용 + 0주차 100쌍 인간 블라인드 투표 대비 로컬 VLM 일치율(≥70%) 및 `Q-Align` Zero-Shot 대조군 통과 필수.
4. **Phase 1 모델 & 검증 스펙**:
   * **입력**: `Canonical Pose/Camera Contract (v1)`에 맞춘 2D 얼굴 이미지(`MobileCLIP`/`SigLIP`) + 3D `Yaw`·좌우 비대칭 기하 피처.
   * **학습**: Siamese Pairwise Ranker (Bradley-Terry Loss, `(A,B)/(B,A)` 스왑 불일치 `y=0.5` 동점 소프트 라벨, 스위스 토너먼트 $O(K \log K)$, **이미지+3D 동시 좌우 반전 증강**).
   * **필수 검증**: 대칭 쌍(`-θ` vs `+θ`) 정확도, **Flip Equivariance**, `Image-only` vs `3D 비대칭 단독` vs `Pose-only` vs `Image+3D` Ablation, 정면 편향 탈피.
5. **Phase 2 iOS `ARKit` 시연 스펙**:
   * **단일 세션 캡처**: `ARFaceTrackingConfiguration`으로 5초 좌우 스캔 → `BlendShapes` 필터 통과 실사 키프레임 10~15장(`<5MB`) + `ARFaceGeometry` 좌우 비대칭 지표 + `Yaw` 업로드.
   * **리포트 & 촬영**: 왼얼사/오얼사 판정 + 최적 `Yaw*` + 좌/우 점수 곡선 표시 → 60fps `ARKit` 좌우 각도 가이드(표준 거리 40~50cm·수평 범위 안내 포함) → 목표 `Yaw*` 1초 유지 자동 촬영 또는 수동 버튼.
6. **운영·안전장치**: `/api/v1/...` 계약, `session_id` 로깅·Debug HUD, 오프라인 불변 매니페스트, `Yaw*` 로컬 캐싱 오프라인 폴백 모드, 서버 얼굴 이미지 15분 TTL 파기 및 PII 로그 마스킹, 시연 전날 Xcode 재서명 루틴.
