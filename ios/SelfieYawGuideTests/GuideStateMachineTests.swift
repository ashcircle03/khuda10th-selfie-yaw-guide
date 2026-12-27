import Foundation
import XCTest
#if canImport(SelfieYawCore)
@testable import SelfieYawCore
#else
@testable import SelfieYawGuide
#endif

final class GuideStateMachineTests: XCTestCase {
    func testHysteresisHoldAutoShutterAndCooldown() {
        let cfg = CanonicalConfig.loadDefault()
        let sm = GuideStateMachine(config: cfg, targetYawDeg: -15.0)

        // Face missing -> searching
        XCTAssertEqual(sm.step(pose: nil, timestamp: 0.0), .searching)

        // Outside enter tolerance (3.0 deg) -> aligning
        if case .aligning = sm.step(pose: PoseSample(yawDeg: -10.0, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 0.1) {
        } else {
            XCTFail("Expected aligning")
        }

        // Enter holding at yaw = -12.5 (err 2.5 <= 3.0)
        XCTAssertEqual(sm.step(pose: PoseSample(yawDeg: -12.5, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 1.0), .holding(progress: 0.0))

        // Drift to err 3.5 (within exit hysteresis <= 4.0) -> still holding!
        XCTAssertEqual(sm.step(pose: PoseSample(yawDeg: -11.5, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 1.5), .holding(progress: 0.5))

        // Reach 1.0s hold -> captureTriggered
        XCTAssertEqual(sm.step(pose: PoseSample(yawDeg: -14.0, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 2.0), .captureTriggered)

        // Next frame enters 2.0s cooldown
        if case let .cooldown(rem) = sm.step(pose: PoseSample(yawDeg: -15.0, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 2.5) {
            XCTAssertEqual(rem, 1.5, accuracy: 0.01)
        } else {
            XCTFail("Expected cooldown")
        }
    }

    func testPoseLossResetsHoldingImmediately() {
        let cfg = CanonicalConfig.loadDefault()
        let sm = GuideStateMachine(config: cfg, targetYawDeg: 10.0)
        _ = sm.step(pose: PoseSample(yawDeg: 10.0, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), timestamp: 1.0)
        XCTAssertEqual(sm.step(pose: nil, timestamp: 1.2), .searching)
    }
}
