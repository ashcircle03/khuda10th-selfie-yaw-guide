#if canImport(SwiftUI) && canImport(ARKit)
import ARKit
import SwiftUI

struct LiveGuideView: View {
    @ObservedObject var arManager: ARKitSessionManager
    let config: CanonicalConfig
    let targetYawDeg: Double
    let betterSideLabel: String

    @State private var stateMachine: GuideStateMachine?
    @State private var guideState: GuideState = .searching
    @State private var mirrorSavedPhoto: Bool = false
    @State private var showDebugOverlay: Bool = false
    @State private var currentFPS: Double = 60.0
    @State private var lastFrameTs: TimeInterval?
    @State private var saveToast: String?

    var body: some View {
        ZStack {
            ARCameraPreview(session: arManager.session)
                .ignoresSafeArea()

            VStack(spacing: 14) {
                VStack(spacing: 6) {
                    Text(betterSideLabel)
                        .font(.subheadline.bold())
                        .foregroundStyle(.white)
                    Text(instructionText)
                        .font(.title3.bold())
                        .foregroundStyle(isAlignedColor)
                        .multilineTextAlignment(.center)
                    if case let .holding(progress) = guideState {
                        ProgressView(value: progress)
                            .tint(.green)
                            .padding(.horizontal, 40)
                    }
                    if showDebugOverlay, let pose = arManager.currentPose {
                        Text(
                            String(
                                format: "FPS: %.0f | Yaw: %+.1f° (목표 %+.1f°) | Pitch: %+.1f° | Roll: %+.1f° | Dist: %.0fcm",
                                currentFPS, pose.yawDeg, targetYawDeg, pose.pitchDeg, pose.rollDeg, pose.distanceM * 100
                            )
                        )
                        .font(.caption2.monospacedDigit())
                        .foregroundStyle(.white.opacity(0.9))
                    }
                }
                .padding()
                .background(.black.opacity(0.6), in: RoundedRectangle(cornerRadius: 12))
                .padding(.top, 16)

                Spacer()

                if let toast = saveToast {
                    Text(toast)
                        .font(.callout.bold())
                        .foregroundStyle(.white)
                        .padding(10)
                        .background(.green.opacity(0.85), in: Capsule())
                }

                HStack(spacing: 16) {
                    Toggle("좌우반전 저장", isOn: $mirrorSavedPhoto)
                        .labelsHidden()
                    Text(mirrorSavedPhoto ? "미러링 저장" : "비반전 저장")
                        .font(.caption)
                        .foregroundStyle(.white)

                    Spacer()

                    Button {
                        if let frame = arManager.latestFrame, let sm = stateMachine {
                            _ = sm.triggerManualCapture(timestamp: frame.timestamp)
                            captureAndSave(frame: frame)
                        }
                    } label: {
                        Circle()
                            .fill(.white)
                            .frame(width: 64, height: 64)
                            .overlay(Circle().stroke(.black.opacity(0.25), lineWidth: 3).padding(4))
                    }

                    Spacer()

                    Button(showDebugOverlay ? "FPS 숨김" : "FPS 표시") {
                        showDebugOverlay.toggle()
                    }
                    .font(.caption)
                    .buttonStyle(.bordered)
                    .tint(.white)
                }
                .padding()
                .background(.black.opacity(0.55), in: RoundedRectangle(cornerRadius: 16))
                .padding(.bottom, 24)
            }
            .padding(.horizontal)
        }
        .navigationTitle("실시간 각도 가이드")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear {
            let sm = GuideStateMachine(config: config, targetYawDeg: targetYawDeg)
            stateMachine = sm
            arManager.onFrameUpdate = { frame, pose, _, _, _ in
                if let prev = lastFrameTs, frame.timestamp > prev {
                    currentFPS = 0.8 * currentFPS + 0.2 * (1.0 / (frame.timestamp - prev))
                }
                lastFrameTs = frame.timestamp

                let next = sm.step(pose: pose, timestamp: frame.timestamp)
                guideState = next
                if next == .captureTriggered {
                    captureAndSave(frame: frame)
                }
            }
        }
        .onDisappear {
            arManager.onFrameUpdate = nil
        }
    }

    private var instructionText: String {
        switch guideState {
        case .searching: return "얼굴을 화면 중앙에 맞춰주세요 (권장 40~50cm)"
        case let .aligning(_, instruction): return instruction
        case .holding: return "좋습니다! 1초간 유지하세요"
        case .captureTriggered: return "촬영 완료!"
        case .cooldown: return "사진이 저장되었습니다"
        }
    }

    private var isAlignedColor: Color {
        switch guideState {
        case .holding, .captureTriggered: return .green
        default: return .white
        }
    }

    private func captureAndSave(frame: ARFrame) {
        guard let img = arManager.makePortraitUIImage(from: frame, mirrorHorizontally: mirrorSavedPhoto) else {
            return
        }
        arManager.savePhotoToLibrary(img) { ok in
            saveToast = ok ? "사진 보관함에 저장됨" : "사진 저장 권한이 필요합니다"
            DispatchQueue.main.asyncAfter(deadline: .now() + 2.0) {
                saveToast = nil
            }
        }
    }
}
#endif
