import Foundation
import simd
import XCTest
#if canImport(SelfieYawCore)
@testable import SelfieYawCore
#else
@testable import SelfieYawGuide
#endif

private struct GoldenFixture: Codable {
    struct ExpectedPose: Codable {
        let yawDeg: Double
        let pitchDeg: Double
        let rollDeg: Double
        let distanceM: Double
    }
    struct PoseCase: Codable {
        let name: String
        let tRelColMajor: [Float]
        let expected: ExpectedPose
    }
    let poseSchemaVersion: String
    let poseCases: [PoseCase]
    let sampleAnalyzeResponse: AnalyzeResponseDTO
}

final class CanonicalPoseAdapterTests: XCTestCase {
    private func loadGoldenFixture() throws -> GoldenFixture {
        // Locate tests/fixtures/canonical_v1_golden.json from either Xcode test bundle or repo path
        let url: URL
        if let bundled = Bundle(for: Self.self).url(forResource: "canonical_v1_golden", withExtension: "json") {
            url = bundled
        } else {
            let repoRoot = URL(fileURLWithPath: #filePath)
                .deletingLastPathComponent()
                .deletingLastPathComponent()
                .deletingLastPathComponent()
            url = repoRoot.appendingPathComponent("tests/fixtures/canonical_v1_golden.json")
        }
        let data = try Data(contentsOf: url)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return try decoder.decode(GoldenFixture.self, from: data)
    }

    func testGoldenPoseCasesMatchWithinPointOneDegree() throws {
        let fixture = try loadGoldenFixture()
        XCTAssertEqual(fixture.poseSchemaVersion, "v1")
        for c in fixture.poseCases {
            XCTAssertEqual(c.tRelColMajor.count, 16)
            let m = simd_float4x4(
                SIMD4<Float>(c.tRelColMajor[0], c.tRelColMajor[1], c.tRelColMajor[2], c.tRelColMajor[3]),
                SIMD4<Float>(c.tRelColMajor[4], c.tRelColMajor[5], c.tRelColMajor[6], c.tRelColMajor[7]),
                SIMD4<Float>(c.tRelColMajor[8], c.tRelColMajor[9], c.tRelColMajor[10], c.tRelColMajor[11]),
                SIMD4<Float>(c.tRelColMajor[12], c.tRelColMajor[13], c.tRelColMajor[14], c.tRelColMajor[15])
            )
            let pose = CanonicalPoseAdapter.extractPose(
                faceTransform: m,
                portraitViewMatrix: matrix_identity_float4x4
            )
            XCTAssertEqual(pose.yawDeg, c.expected.yawDeg, accuracy: 0.1, c.name)
            XCTAssertEqual(pose.pitchDeg, c.expected.pitchDeg, accuracy: 0.1, c.name)
            XCTAssertEqual(pose.rollDeg, c.expected.rollDeg, accuracy: 0.1, c.name)
            XCTAssertEqual(pose.distanceM, c.expected.distanceM, accuracy: 0.005, c.name)
        }
        XCTAssertEqual(fixture.sampleAnalyzeResponse.betterSide, "left")
    }
}
