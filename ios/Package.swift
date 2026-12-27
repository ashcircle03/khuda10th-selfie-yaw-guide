// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "SelfieYawCore",
    platforms: [.iOS(.v16), .macOS(.v13)],
    products: [
        .library(name: "SelfieYawCore", targets: ["SelfieYawCore"])
    ],
    targets: [
        .target(
            name: "SelfieYawCore",
            path: "SelfieYawGuide",
            exclude: [
                "App",
                "UI",
                "Core/ARKitSessionManager.swift",
                "Info.plist",
            ],
            sources: [
                "Models/CanonicalContracts.swift",
                "Core/YawScanController.swift",
                "Core/GuideStateMachine.swift",
                "Network/AnalyzeAPIClient.swift",
            ]
        ),
        .testTarget(
            name: "SelfieYawCoreTests",
            dependencies: ["SelfieYawCore"],
            path: "SelfieYawGuideTests"
        ),
    ]
)
