import Foundation
import simd

public struct CanonicalConfig: Codable, Equatable, Sendable {
    public let poseSchemaVersion: String
    public let yawGridRangeDeg: [Double]
    public let acceptedYawRangeDeg: [Double]
    public let yawSignConvention: String
    public let leftYawMaxDeg: Double
    public let rightYawMinDeg: Double
    public let backboneId: String
    public let cropMode: String
    public let imageSize: Int
    public let cropMargin: Double
    public let headHiddenDim: Int
    public let scanBucketEdgesDeg: [Double]
    public let minLeftFrames: Int
    public let minRightFrames: Int
    public let minTotalFrames: Int
    public let maxTotalFrames: Int
    public let maxPayloadBytes: Int
    public let pitchMaxDeg: Double
    public let rollMaxDeg: Double
    public let distanceUiRecommendedM: [Double]
    public let distanceAllowedM: [Double]
    public let blinkMax: Double
    public let jawOpenMax: Double
    public let maxAngularVelocityDegS: Double
    public let scanDurationSec: Double
    public let guideYawEnterDeg: Double
    public let guideYawExitDeg: Double
    public let guideHoldSec: Double
    public let guideCooldownSec: Double
    public let gaussianSigmaDeg: Double
    public let curveGridStepDeg: Double
    public let symmetricYawThresholdDeg: Double
    public let minRawSideMargin: Double

    public static func load(from url: URL) throws -> CanonicalConfig {
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(CanonicalConfig.self, from: data)
    }

    public static func loadDefault() -> CanonicalConfig {
        if let bundled = Bundle.main.url(forResource: "canonical_v1", withExtension: "json"),
           let cfg = try? load(from: bundled) {
            return cfg
        }
        return CanonicalConfig(
            poseSchemaVersion: "v1",
            yawGridRangeDeg: [-30.0, 30.0],
            acceptedYawRangeDeg: [-32.5, 32.5],
            yawSignConvention: "negative_left_face_exposed",
            leftYawMaxDeg: -5.0,
            rightYawMinDeg: 5.0,
            backboneId: "facebook/dinov2-base",
            cropMode: "blazeface_135",
            imageSize: 224,
            cropMargin: 1.35,
            headHiddenDim: 0,
            scanBucketEdgesDeg: [-32.5, -27.5, -22.5, -17.5, -12.5, -7.5, -2.5, 2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5],
            minLeftFrames: 3,
            minRightFrames: 3,
            minTotalFrames: 7,
            maxTotalFrames: 13,
            maxPayloadBytes: 2_097_152,
            pitchMaxDeg: 20.0,
            rollMaxDeg: 20.0,
            distanceUiRecommendedM: [0.40, 0.50],
            distanceAllowedM: [0.25, 0.75],
            blinkMax: 0.45,
            jawOpenMax: 0.35,
            maxAngularVelocityDegS: 80.0,
            scanDurationSec: 8.0,
            guideYawEnterDeg: 3.0,
            guideYawExitDeg: 4.0,
            guideHoldSec: 1.0,
            guideCooldownSec: 2.0,
            gaussianSigmaDeg: 5.0,
            curveGridStepDeg: 2.5,
            symmetricYawThresholdDeg: 5.0,
            minRawSideMargin: 0.065
        )
    }
}

public struct PoseSample: Equatable, Sendable {
    public let yawDeg: Double
    public let pitchDeg: Double
    public let rollDeg: Double
    public let distanceM: Double

    public init(yawDeg: Double, pitchDeg: Double, rollDeg: Double, distanceM: Double) {
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.rollDeg = rollDeg
        self.distanceM = distanceM
    }
}

public enum CanonicalPoseAdapter {
    /// Extract canonical (yawDeg, pitchDeg, rollDeg, distanceM) from pure matrices.
    /// Pass `portraitViewMatrix = frame.camera.viewMatrix(for: .portrait)` so Portrait
    /// camera alignment is guaranteed and simulator XCTests work without ARFaceAnchor init.
    ///
    /// Convention (`pose_schema_version: v1`):
    /// - negative yawDeg => head turned right, exposing user's LEFT cheek ("왼얼사").
    /// - positive yawDeg => head turned left, exposing user's RIGHT cheek ("오얼사").
    public static func extractPose(
        faceTransform: simd_float4x4,
        portraitViewMatrix: simd_float4x4
    ) -> PoseSample {
        let tRel = simd_mul(portraitViewMatrix, faceTransform)
        return extractPose(fromRelativeMatrix: tRel)
    }

    public static func extractPose(fromRelativeMatrix tRel: simd_float4x4) -> PoseSample {
        let sinPitch = max(-1.0, min(1.0, Double(-tRel.columns.2.y)))
        let pitchRad = asin(sinPitch)
        let yawRad = atan2(Double(tRel.columns.2.x), Double(tRel.columns.2.z))
        let rollRad = atan2(Double(tRel.columns.0.y), Double(tRel.columns.1.y))

        let pos = tRel.columns.3
        let distanceM = Double(simd_length(SIMD3<Float>(pos.x, pos.y, pos.z)))

        let radToDeg = 180.0 / Double.pi
        return PoseSample(
            yawDeg: yawRad * radToDeg,
            pitchDeg: pitchRad * radToDeg,
            rollDeg: rollRad * radToDeg,
            distanceM: distanceM
        )
    }
}

public struct FrameMetadataDTO: Codable, Equatable, Sendable {
    public let frameId: String
    public let yawDeg: Double
    public let pitchDeg: Double
    public let rollDeg: Double
    public let distanceM: Double

    public init(frameId: String, yawDeg: Double, pitchDeg: Double, rollDeg: Double, distanceM: Double) {
        self.frameId = frameId
        self.yawDeg = yawDeg
        self.pitchDeg = pitchDeg
        self.rollDeg = rollDeg
        self.distanceM = distanceM
    }
}

public struct AnalyzeRequestMetadataDTO: Codable, Equatable, Sendable {
    public let sessionId: String
    public let poseSchemaVersion: String
    public let deviceModel: String
    public let frames: [FrameMetadataDTO]

    public init(sessionId: String, poseSchemaVersion: String = "v1", deviceModel: String, frames: [FrameMetadataDTO]) {
        self.sessionId = sessionId
        self.poseSchemaVersion = poseSchemaVersion
        self.deviceModel = deviceModel
        self.frames = frames
    }
}

public struct YawScorePointDTO: Codable, Equatable, Identifiable, Sendable {
    public var id: Double { yawDeg }
    public let yawDeg: Double
    public let score: Double

    public init(yawDeg: Double, score: Double) {
        self.yawDeg = yawDeg
        self.score = score
    }
}

public struct TimingsMsDTO: Codable, Equatable, Sendable {
    public let decode: Int
    public let infer: Int
    public let total: Int
}

public struct AnalyzeResponseDTO: Codable, Equatable, Sendable {
    public let sessionId: String
    public let modelVersion: String
    public let betterSide: String
    public let optimalYawDeg: Double
    public let sideMargin: Double
    public let yawCurve: [YawScorePointDTO]
    public let timingsMs: TimingsMsDTO

    public var betterSideKorean: String {
        switch betterSide {
        case "left": return "왼얼사 (왼쪽 얼굴 추천)"
        case "right": return "오얼사 (오른쪽 얼굴 추천)"
        default: return "대칭 (정면 균형)"
        }
    }
}
