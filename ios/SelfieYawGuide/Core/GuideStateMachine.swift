import Foundation

public enum GuideState: Equatable, Sendable {
    case searching
    case aligning(yawDeltaDeg: Double, instruction: String)
    case holding(progress: Double)
    case captureTriggered
    case cooldown(remainingSec: Double)
}

/// Pure deterministic 60fps guide state machine with yaw hysteresis and external timestamp injection.
public final class GuideStateMachine {
    public let config: CanonicalConfig
    public let targetYawDeg: Double

    private var isHolding: Bool = false
    private var holdStartTimestamp: TimeInterval?
    private var cooldownEndTimestamp: TimeInterval?

    public init(config: CanonicalConfig, targetYawDeg: Double) {
        self.config = config
        self.targetYawDeg = targetYawDeg
    }

    public func reset() {
        isHolding = false
        holdStartTimestamp = nil
        cooldownEndTimestamp = nil
    }

    public func triggerManualCapture(timestamp: TimeInterval) -> GuideState {
        isHolding = false
        holdStartTimestamp = nil
        cooldownEndTimestamp = timestamp + config.guideCooldownSec
        return .captureTriggered
    }

    public func step(pose: PoseSample?, timestamp: TimeInterval) -> GuideState {
        if let cdEnd = cooldownEndTimestamp {
            if timestamp < cdEnd {
                return .cooldown(remainingSec: max(0.0, cdEnd - timestamp))
            }
            cooldownEndTimestamp = nil
        }

        guard let pose = pose else {
            isHolding = false
            holdStartTimestamp = nil
            return .searching
        }

        let yawErr = abs(pose.yawDeg - targetYawDeg)
        let distLo = config.distanceAllowedM.first ?? 0.38
        let distHi = config.distanceAllowedM.last ?? 0.55

        let pitchOk = abs(pose.pitchDeg) <= config.pitchMaxDeg
        let rollOk = abs(pose.rollDeg) <= config.rollMaxDeg
        let distOk = pose.distanceM >= distLo && pose.distanceM <= distHi

        let yawAligned = isHolding
            ? (yawErr <= config.guideYawExitDeg)
            : (yawErr <= config.guideYawEnterDeg)

        if yawAligned && pitchOk && rollOk && distOk {
            if !isHolding {
                isHolding = true
                holdStartTimestamp = timestamp
            }
            let elapsed = timestamp - (holdStartTimestamp ?? timestamp)
            if elapsed >= config.guideHoldSec {
                isHolding = false
                holdStartTimestamp = nil
                cooldownEndTimestamp = timestamp + config.guideCooldownSec
                return .captureTriggered
            }
            let progress = min(1.0, max(0.0, elapsed / config.guideHoldSec))
            return .holding(progress: progress)
        } else {
            isHolding = false
            holdStartTimestamp = nil
            let delta = targetYawDeg - pose.yawDeg
            let instruction: String
            if !distOk {
                instruction = pose.distanceM < distLo ? "폰을 조금 더 멀리 드세요" : "폰을 조금 더 가까이 드세요"
            } else if !pitchOk {
                instruction = "고개를 수평으로 맞추세요"
            } else if !rollOk {
                instruction = "고개 기울기를 바로 세우세요"
            } else if delta < 0 {
                // Need more negative yaw -> turn head RIGHT to expose LEFT cheek
                instruction = "고개를 오른쪽으로 조금 돌리세요"
            } else {
                // Need more positive yaw -> turn head LEFT to expose RIGHT cheek
                instruction = "고개를 왼쪽으로 조금 돌리세요"
            }
            return .aligning(yawDeltaDeg: delta, instruction: instruction)
        }
    }
}
