#if canImport(SwiftUI) && canImport(ARKit)
import ARKit
import SwiftUI

struct ARCameraPreview: UIViewRepresentable {
    let session: ARSession

    func makeUIView(context: Context) -> ARSCNView {
        let view = ARSCNView(frame: .zero)
        view.session = session
        view.automaticallyUpdatesLighting = false
        return view
    }

    func updateUIView(_ uiView: ARSCNView, context: Context) {}
}

struct ScanView: View {
    @ObservedObject var arManager: ARKitSessionManager
    let config: CanonicalConfig
    let apiClient: AnalyzeAPIClient
    let onComplete: (AnalyzeResponseDTO, String?) -> Void

    @State private var hasConsented = false
    @State private var showConsentAlert = true
    @State private var isScanning = false
    @State private var isUploading = false
    @State private var statusText = "균일한 정면 조명에서 스캔하세요 (권장 거리 40~50cm)"
    @State private var filledBuckets = 0
    @State private var filledIndices: Set<Int> = []
    @State private var liveHint: String?
    @State private var errorMessage: String?

    @State private var scanner: YawScanController?

    var body: some View {
        ZStack {
            if arManager.isSupported {
                ARCameraPreview(session: arManager.session)
                    .ignoresSafeArea()
            } else {
                Text("이 기기는 Face ID(TrueDepth) 카메라를 지원하지 않습니다.")
                    .padding()
            }

            VStack(spacing: 16) {
                VStack(spacing: 6) {
                    Text(statusText)
                        .font(.headline)
                        .foregroundStyle(.white)
                        .multilineTextAlignment(.center)
                    if let pose = arManager.currentPose {
                        Text(String(format: "Yaw: %+.1f° | Pitch: %+.1f° | 거리: %.0fcm", pose.yawDeg, pose.pitchDeg, pose.distanceM * 100))
                            .font(.caption.monospacedDigit())
                            .foregroundStyle(.white.opacity(0.9))
                    }
                    HStack(spacing: 4) {
                        ForEach(0..<max(1, config.maxTotalFrames), id: \.self) { idx in
                            Capsule()
                                .fill(filledIndices.contains(idx) ? Color.green : Color.white.opacity(0.3))
                                .frame(height: 8)
                        }
                    }
                    .padding(.horizontal, 12)
                    if isScanning, let hint = liveHint {
                        Text(hint)
                            .font(.caption)
                            .foregroundStyle(.yellow)
                    }
                }
                .padding()
                .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 12))
                .padding(.top, 24)

                Spacer()

                if let err = errorMessage {
                    Text(err)
                        .font(.footnote)
                        .foregroundStyle(.yellow)
                        .padding(10)
                        .background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 8))
                }

                if isUploading {
                    ProgressView("최적 각도 분석 중...")
                        .padding()
                        .background(.black.opacity(0.75), in: RoundedRectangle(cornerRadius: 12))
                        .foregroundStyle(.white)
                } else {
                    HStack(spacing: 12) {
                        Button(isScanning ? "스캔 중..." : "좌우 스캔 시작 (8초)") {
                            startScan()
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(!hasConsented || isScanning || !arManager.isSupported)

                        if let cached = apiClient.loadCachedResponse() {
                            Button("이전 결과로 바로 촬영") {
                                onComplete(cached, "로컬 캐시 결과 사용")
                            }
                            .buttonStyle(.bordered)
                            .tint(.white)
                        }
                    }
                    .padding(.bottom, 32)
                }
            }
            .padding(.horizontal)
        }
        .navigationTitle("왼얼사/오얼사 스캔")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            arManager.start()
            scanner = YawScanController(config: config)
        }
        .alert("카메라 및 임시 분석 동의", isPresented: $showConsentAlert) {
            Button("동의하고 시작") { hasConsented = true }
            Button("취소", role: .cancel) { hasConsented = false }
        } message: {
            Text("5초 좌우 스캔 키프레임(≤2MB)은 최적 각도 계산을 위해 서버 메모리에서만 임시 처리되며 디스크에 저장되지 않습니다.")
        }
    }

    private func startScan() {
        errorMessage = nil
        liveHint = nil
        filledBuckets = 0
        filledIndices = []
        isScanning = true
        statusText = "고개를 오른쪽(-30°)에서 왼쪽(+30°)으로 천천히 돌리세요"
        let ctrl = YawScanController(config: config)
        scanner = ctrl

        arManager.onFrameUpdate = { frame, pose, blinkL, blinkR, jaw in
            guard isScanning, let pose = pose else { return }
            let result = ctrl.ingest(
                timestamp: frame.timestamp,
                pose: pose,
                eyeBlinkLeft: blinkL,
                eyeBlinkRight: blinkR,
                jawOpen: jaw,
                encodeJPEG: { arManager.encodeScanJPEG(from: frame) }
            )
            liveHint = ctrl.lastRejectReason
            filledIndices = ctrl.filledBucketIndices
            switch result {
            case let .scanning(filled, _, _):
                filledBuckets = filled
            case let .insufficientCoverage(missingLeft, missingRight):
                isScanning = false
                liveHint = nil
                arManager.onFrameUpdate = nil
                var dirs: [String] = []
                if missingLeft { dirs.append("오른쪽으로 돌리기(왼얼사 방향)") }
                if missingRight { dirs.append("왼쪽으로 돌리기(오얼사 방향)") }
                errorMessage = "각도 커버리지가 부족합니다: \(dirs.joined(separator: ", ")). 다시 스캔해 주세요."
                statusText = "균일한 정면 조명에서 다시 스캔하세요"
            case let .ready(frames, images):
                isScanning = false
                arManager.onFrameUpdate = nil
                filledBuckets = frames.count
                uploadScan(frames: frames, images: images)
            }
        }
    }

    private func uploadScan(frames: [FrameMetadataDTO], images: [String: Data]) {
        isUploading = true
        let meta = AnalyzeRequestMetadataDTO(
            sessionId: UUID().uuidString.lowercased(),
            poseSchemaVersion: config.poseSchemaVersion,
            deviceModel: UIDevice.current.model,
            frames: frames
        )
        Task {
            do {
                let outcome = try await apiClient.analyze(metadata: meta, imagesByFrameId: images)
                await MainActor.run {
                    isUploading = false
                    switch outcome {
                    case let .live(resp):
                        onComplete(resp, nil)
                    case let .offlineFallback(resp, reason):
                        onComplete(resp, reason)
                    }
                }
            } catch let AnalyzeAPIError.clientRejected(_, message) {
                await MainActor.run {
                    isUploading = false
                    errorMessage = "재스캔 필요: \(message)"
                }
            } catch {
                await MainActor.run {
                    isUploading = false
                    errorMessage = "서버 연결 실패 (캐시 없음): \(error.localizedDescription)"
                }
            }
        }
    }
}
#endif
