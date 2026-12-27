#if canImport(SwiftUI) && canImport(Charts)
import Charts
import SwiftUI

struct ReportView: View {
    let response: AnalyzeResponseDTO
    let offlineNotice: String?
    let onStartGuide: () -> Void
    let onRescan: () -> Void

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 20) {
                if let notice = offlineNotice {
                    Text(notice)
                        .font(.footnote)
                        .padding(10)
                        .frame(maxWidth: .infinity, alignment: .leading)
                        .background(.orange.opacity(0.2), in: RoundedRectangle(cornerRadius: 8))
                }

                VStack(alignment: .leading, spacing: 8) {
                    Text(response.betterSideKorean)
                        .font(.title2.bold())
                    Text(String(format: "추천 최적 좌우 각도: %+.1f°", response.optimalYawDeg))
                        .font(.title3.monospacedDigit())
                        .foregroundStyle(.blue)
                    Text("타인 시선 기준 객관 판정")
                        .font(.caption)
                        .foregroundStyle(.secondary)
                }

                VStack(alignment: .leading, spacing: 8) {
                    Text("각도별 상대 점수 곡선 (-30° 왼얼사 ~ +30° 오얼사)")
                        .font(.headline)
                    Chart(response.yawCurve) { pt in
                        LineMark(
                            x: .value("Yaw (°)", pt.yawDeg),
                            y: .value("Score", pt.score)
                        )
                        .interpolationMethod(.catmullRom)
                        PointMark(
                            x: .value("Optimal", response.optimalYawDeg),
                            y: .value("Peak", 1.0)
                        )
                        .foregroundStyle(.green)
                    }
                    .chartXScale(domain: -30...30)
                    .chartYScale(domain: 0...1)
                    .frame(height: 220)
                }

                VStack(spacing: 12) {
                    Button("최적 각도로 실시간 가이드 촬영") {
                        onStartGuide()
                    }
                    .buttonStyle(.borderedProminent)
                    .frame(maxWidth: .infinity)

                    Button("다시 스캔하기") {
                        onRescan()
                    }
                    .buttonStyle(.bordered)
                    .frame(maxWidth: .infinity)
                }
            }
            .padding()
        }
        .navigationTitle("분석 리포트")
    }
}
#endif
