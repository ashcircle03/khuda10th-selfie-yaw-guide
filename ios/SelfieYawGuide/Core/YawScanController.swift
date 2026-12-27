import Foundation

public struct ScanCandidateFrame: Equatable, Sendable {
    public let bucketIndex: Int
    public let pose: PoseSample
    public let angularVelocityDegS: Double
    public let jpegData: Data
}

public enum ScanCompletionStatus: Equatable, Sendable {
    case scanning(filledBuckets: Int, totalBuckets: Int, elapsedSec: Double)
    case ready(frames: [FrameMetadataDTO], imagesByFrameId: [String: Data])
    case insufficientCoverage(missingLeft: Bool, missingRight: Bool)
}

/// Pure Foundation 5-second left/right yaw scan bucket selector & <=2MB budget manager.
public final class YawScanController {
    public let config: CanonicalConfig
    private var startTimestamp: TimeInterval?
    private var lastYawDeg: Double?
    private var lastTimestamp: TimeInterval?
    private var bestByBucket: [Int: ScanCandidateFrame] = [:]
    public private(set) var lastRejectReason: String?

    public init(config: CanonicalConfig) {
        self.config = config
    }

    public func reset() {
        startTimestamp = nil
        lastYawDeg = nil
        lastTimestamp = nil
        bestByBucket.removeAll()
        lastRejectReason = nil
    }

    public func qualityIssue(
        pose: PoseSample,
        eyeBlinkLeft: Double,
        eyeBlinkRight: Double,
        jawOpen: Double,
        angularVelocityDegS: Double
    ) -> String? {
        let distLo = config.distanceAllowedM.first ?? 0.25
        let distHi = config.distanceAllowedM.last ?? 0.75

        if pose.distanceM < distLo {
            return "조금 더 멀리 떨어져 주세요"
        }
        if pose.distanceM > distHi {
            return "조금 더 가까이 와 주세요"
        }
        if abs(pose.pitchDeg) > config.pitchMaxDeg {
            return "고개를 정면 높이로 맞춰 주세요"
        }
        if abs(pose.rollDeg) > config.rollMaxDeg {
            return "고개를 기울이지 말고 똑바로 세워 주세요"
        }
        if angularVelocityDegS > config.maxAngularVelocityDegS {
            return "고개를 조금 더 천천히 돌려 주세요"
        }
        if eyeBlinkLeft >= config.blinkMax || eyeBlinkRight >= config.blinkMax || jawOpen >= config.jawOpenMax {
            return "눈을 뜨고 입을 다물어 주세요"
        }
        return nil
    }

    public var bucketCount: Int {
        max(0, config.scanBucketEdgesDeg.count - 1)
    }

    public var filledBucketIndices: Set<Int> {
        Set(bestByBucket.keys)
    }

    public func bucketIndex(for yawDeg: Double) -> Int? {
        let edges = config.scanBucketEdgesDeg
        guard edges.count >= 2 else { return nil }
        if yawDeg < edges[0] || yawDeg > edges[edges.count - 1] {
            return nil
        }
        for i in 0..<(edges.count - 1) {
            let isLast = (i == edges.count - 2)
            if yawDeg >= edges[i] && (yawDeg < edges[i + 1] || (isLast && yawDeg <= edges[i + 1])) {
                return i
            }
        }
        return nil
    }

    /// Ingest a frame with timestamp, ARKit pose, blendshapes, and lazy JPEG encoder.
    public func ingest(
        timestamp: TimeInterval,
        pose: PoseSample,
        eyeBlinkLeft: Double,
        eyeBlinkRight: Double,
        jawOpen: Double,
        encodeJPEG: () -> Data?
    ) -> ScanCompletionStatus {
        if startTimestamp == nil {
            startTimestamp = timestamp
        }
        let elapsed = timestamp - (startTimestamp ?? timestamp)

        let angVel: Double
        if let prevYaw = lastYawDeg, let prevTs = lastTimestamp, timestamp > prevTs {
            angVel = abs(pose.yawDeg - prevYaw) / (timestamp - prevTs)
        } else {
            angVel = 0.0
        }
        lastYawDeg = pose.yawDeg
        lastTimestamp = timestamp

        let rejectReason = qualityIssue(
            pose: pose,
            eyeBlinkLeft: eyeBlinkLeft,
            eyeBlinkRight: eyeBlinkRight,
            jawOpen: jawOpen,
            angularVelocityDegS: angVel
        )
        lastRejectReason = rejectReason

        if rejectReason == nil, let bIdx = bucketIndex(for: pose.yawDeg) {
            let isBetter = bestByBucket[bIdx].map { angVel < $0.angularVelocityDegS } ?? true
            if isBetter, let jpeg = encodeJPEG() {
                bestByBucket[bIdx] = ScanCandidateFrame(
                    bucketIndex: bIdx,
                    pose: pose,
                    angularVelocityDegS: angVel,
                    jpegData: jpeg
                )
            }
        }

        // Complete early once all 13 buckets are filled, or evaluate on 5.0s timer expiry
        if bestByBucket.count >= bucketCount || elapsed >= config.scanDurationSec {
            return finalizePackage()
        }

        return .scanning(
            filledBuckets: bestByBucket.count,
            totalBuckets: bucketCount,
            elapsedSec: elapsed
        )
    }

    public func finalizePackage() -> ScanCompletionStatus {
        var selected = bestByBucket.values.sorted { $0.bucketIndex < $1.bucketIndex }

        // Enforce <= maxPayloadBytes (2MB) by dropping interior surplus frames while keeping left>=3 & right>=3
        let budget = config.maxPayloadBytes - 16_384 // reserve header/metadata overhead
        while selected.reduce(0, { $0 + $1.jpegData.count }) > budget && selected.count > config.minTotalFrames {
            let leftCnt = selected.filter { $0.pose.yawDeg <= config.leftYawMaxDeg }.count
            let rightCnt = selected.filter { $0.pose.yawDeg >= config.rightYawMinDeg }.count

            // Drop largest-byte frame that does not violate left/right minimums
            if let dropIdx = selected.indices
                .sorted(by: { selected[$0].jpegData.count > selected[$1].jpegData.count })
                .first(where: { idx in
                    let y = selected[idx].pose.yawDeg
                    if y <= config.leftYawMaxDeg && leftCnt <= config.minLeftFrames { return false }
                    if y >= config.rightYawMinDeg && rightCnt <= config.minRightFrames { return false }
                    return true
                }) {
                selected.remove(at: dropIdx)
            } else {
                break
            }
        }

        let leftCount = selected.filter { $0.pose.yawDeg <= config.leftYawMaxDeg }.count
        let rightCount = selected.filter { $0.pose.yawDeg >= config.rightYawMinDeg }.count
        let missingLeft = leftCount < config.minLeftFrames
        let missingRight = rightCount < config.minRightFrames
        if missingLeft || missingRight || selected.count < config.minTotalFrames {
            return .insufficientCoverage(missingLeft: missingLeft, missingRight: missingRight)
        }

        var frames: [FrameMetadataDTO] = []
        var images: [String: Data] = [:]
        for item in selected {
            let fid = String(format: "f_%02d", item.bucketIndex)
            frames.append(
                FrameMetadataDTO(
                    frameId: fid,
                    yawDeg: (item.pose.yawDeg * 100).rounded() / 100,
                    pitchDeg: (item.pose.pitchDeg * 100).rounded() / 100,
                    rollDeg: (item.pose.rollDeg * 100).rounded() / 100,
                    distanceM: (item.pose.distanceM * 1000).rounded() / 1000
                )
            )
            images[fid] = item.jpegData
        }
        return .ready(frames: frames, imagesByFrameId: images)
    }
}
