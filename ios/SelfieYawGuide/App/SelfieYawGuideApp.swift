#if canImport(SwiftUI) && canImport(ARKit)
import SwiftUI

enum AppRoute: Hashable {
    case report
    case liveGuide
}

@main
struct SelfieYawGuideApp: App {
    @StateObject private var arManager = ARKitSessionManager()
    @State private var path: [AppRoute] = []
    @State private var latestResponse: AnalyzeResponseDTO?
    @State private var offlineNotice: String?

    private let config = CanonicalConfig.loadDefault()
    private let apiClient = AnalyzeAPIClient()

    var body: some Scene {
        WindowGroup {
            NavigationStack(path: $path) {
                ScanView(
                    arManager: arManager,
                    config: config,
                    apiClient: apiClient,
                    onComplete: { response, notice in
                        latestResponse = response
                        offlineNotice = notice
                        path.append(.report)
                    }
                )
                .navigationDestination(for: AppRoute.self) { route in
                    switch route {
                    case .report:
                        if let resp = latestResponse {
                            ReportView(
                                response: resp,
                                offlineNotice: offlineNotice,
                                onStartGuide: { path.append(.liveGuide) },
                                onRescan: { path.removeAll() }
                            )
                        }
                    case .liveGuide:
                        if let resp = latestResponse {
                            LiveGuideView(
                                arManager: arManager,
                                config: config,
                                targetYawDeg: resp.optimalYawDeg,
                                betterSideLabel: resp.betterSideKorean
                            )
                        }
                    }
                }
            }
        }
    }
}
#endif
