import Foundation
import XCTest
#if canImport(SelfieYawCore)
@testable import SelfieYawCore
#else
@testable import SelfieYawGuide
#endif

final class AnalyzeAPIClientTests: XCTestCase {
    func testOfflineFallbackUsesCachedResponseAndThrowsWithoutCache() async {
        let suiteName = "test.selfie.yaw.\(UUID().uuidString)"
        let defaults = UserDefaults(suiteName: suiteName)!
        defer { defaults.removePersistentDomain(forName: suiteName) }

        let client = AnalyzeAPIClient(baseURLString: "not-a-valid-url://", apiKey: "", defaults: defaults)
        let meta = AnalyzeRequestMetadataDTO(sessionId: UUID().uuidString, deviceModel: "iPhone", frames: [])

        // No cache -> throws
        do {
            _ = try await client.analyze(metadata: meta, imagesByFrameId: [:])
            XCTFail("Expected error when no cache exists")
        } catch {
            // expected
        }

        // Save cache -> returns offlineFallback
        let cached = AnalyzeResponseDTO(
            sessionId: "11111111-2222-3333-4444-555555555555",
            modelVersion: "test_v1",
            betterSide: "left",
            optimalYawDeg: -17.5,
            sideMargin: 0.32,
            yawCurve: [YawScorePointDTO(yawDeg: -17.5, score: 1.0)],
            timingsMs: TimingsMsDTO(decode: 10, infer: 20, total: 30)
        )
        client.saveCachedResponse(cached)
        do {
            let outcome = try await client.analyze(metadata: meta, imagesByFrameId: [:])
            if case let .offlineFallback(resp, _) = outcome {
                XCTAssertEqual(resp.optimalYawDeg, -17.5)
            } else {
                XCTFail("Expected offlineFallback")
            }
        } catch {
            XCTFail("Unexpected error with cache present: \(error)")
        }
    }
}
