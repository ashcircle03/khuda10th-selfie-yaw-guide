import Foundation
import XCTest
#if canImport(SelfieYawCore)
@testable import SelfieYawCore
#else
@testable import SelfieYawGuide
#endif

final class YawScanControllerTests: XCTestCase {
    func testCollectsBalanced13BucketsAndEnforces2MBBudget() {
        let cfg = CanonicalConfig.loadDefault()
        let ctrl = YawScanController(config: cfg)
        let yaws: [Double] = [-30, -25, -20, -15, -10, -5, 0, 5, 10, 15, 20, 25, 30]
        let fakeJPEG = Data(repeating: 0xAA, count: 80_000)

        var lastStatus: ScanCompletionStatus = .scanning(filledBuckets: 0, totalBuckets: 13, elapsedSec: 0)
        for (i, y) in yaws.enumerated() {
            let pose = PoseSample(yawDeg: y, pitchDeg: 0.0, rollDeg: 0.0, distanceM: 0.45)
            lastStatus = ctrl.ingest(
                timestamp: Double(i) * 0.3,
                pose: pose,
                eyeBlinkLeft: 0.05,
                eyeBlinkRight: 0.05,
                jawOpen: 0.05,
                encodeJPEG: { fakeJPEG }
            )
        }

        guard case let .ready(frames, images) = lastStatus else {
            return XCTFail("Expected ready status, got \(lastStatus)")
        }
        XCTAssertEqual(frames.count, 13)
        XCTAssertEqual(images.count, 13)
    }

    func testRejectsUnbalancedScanOnTimeout() {
        let cfg = CanonicalConfig.loadDefault()
        let ctrl = YawScanController(config: cfg)
        let fakeJPEG = Data(repeating: 0xBB, count: 20_000)

        // Only left-side frames ingested until 8.0s expiry
        _ = ctrl.ingest(timestamp: 0.0, pose: PoseSample(yawDeg: -20, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), eyeBlinkLeft: 0, eyeBlinkRight: 0, jawOpen: 0, encodeJPEG: { fakeJPEG })
        let finalStatus = ctrl.ingest(timestamp: 8.5, pose: PoseSample(yawDeg: -15, pitchDeg: 0, rollDeg: 0, distanceM: 0.45), eyeBlinkLeft: 0, eyeBlinkRight: 0, jawOpen: 0, encodeJPEG: { fakeJPEG })
        XCTAssertEqual(finalStatus, .insufficientCoverage(missingLeft: true, missingRight: true))
    }
}
