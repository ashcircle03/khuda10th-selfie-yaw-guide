#if canImport(ARKit) && canImport(UIKit)
import ARKit
import AVFoundation
import CoreImage
import Photos
import UIKit

/// Single-session ARFaceTrackingConfiguration manager with Portrait camera-relative pose & JPEG helper.
public final class ARKitSessionManager: NSObject, ObservableObject, ARSessionDelegate {
    public let session = ARSession()
    private let ciContext = CIContext(options: nil)

    @Published public private(set) var isSupported: Bool = ARFaceTrackingConfiguration.isSupported
    @Published public private(set) var currentPose: PoseSample?
    @Published public private(set) var eyeBlinkLeft: Double = 0.0
    @Published public private(set) var eyeBlinkRight: Double = 0.0
    @Published public private(set) var jawOpen: Double = 0.0
    @Published public private(set) var latestFrame: ARFrame?

    public var onFrameUpdate: ((ARFrame, PoseSample?, Double, Double, Double) -> Void)?

    public override init() {
        super.init()
        session.delegate = self
    }

    public func start() {
        guard ARFaceTrackingConfiguration.isSupported else {
            isSupported = false
            return
        }
        let config = ARFaceTrackingConfiguration()
        config.isLightEstimationEnabled = false
        config.maximumNumberOfTrackedFaces = 1
        session.run(config, options: [.resetTracking, .removeExistingAnchors])
    }

    public func pause() {
        session.pause()
    }

    public func session(_ session: ARSession, didUpdate frame: ARFrame) {
        let faceAnchor = frame.anchors.compactMap { $0 as? ARFaceAnchor }.first
        var pose: PoseSample?
        var blinkL = 0.0
        var blinkR = 0.0
        var jaw = 0.0

        if let anchor = faceAnchor, anchor.isTracked {
            let viewMat = frame.camera.viewMatrix(for: .portrait)
            pose = CanonicalPoseAdapter.extractPose(
                faceTransform: anchor.transform,
                portraitViewMatrix: viewMat
            )
            blinkL = anchor.blendShapes[.eyeBlinkLeft]?.doubleValue ?? 0.0
            blinkR = anchor.blendShapes[.eyeBlinkRight]?.doubleValue ?? 0.0
            jaw = anchor.blendShapes[.jawOpen]?.doubleValue ?? 0.0
        }

        DispatchQueue.main.async {
            self.latestFrame = frame
            self.currentPose = pose
            self.eyeBlinkLeft = blinkL
            self.eyeBlinkRight = blinkR
            self.jawOpen = jaw
            self.onFrameUpdate?(frame, pose, blinkL, blinkR, jaw)
        }
    }

    /// Convert Landscape-Right ARFrame.capturedImage CVPixelBuffer to non-mirrored Portrait UIImage.
    public func makePortraitUIImage(from frame: ARFrame, mirrorHorizontally: Bool = false) -> UIImage? {
        let ciImage = CIImage(cvPixelBuffer: frame.capturedImage)
            .oriented(mirrorHorizontally ? .leftMirrored : .right)
        guard let cgImg = ciContext.createCGImage(ciImage, from: ciImage.extent) else {
            return nil
        }
        return UIImage(cgImage: cgImg)
    }

    /// Encode <=512px short-side non-mirrored Portrait JPEG (80% quality, 1x scale) for server analysis.
    public func encodeScanJPEG(from frame: ARFrame, maxShortSide: CGFloat = 512, quality: CGFloat = 0.80) -> Data? {
        guard let portrait = makePortraitUIImage(from: frame, mirrorHorizontally: false) else {
            return nil
        }
        let size = portrait.size
        let shortSide = min(size.width, size.height)
        let scale = shortSide > maxShortSide ? (maxShortSide / shortSide) : 1.0
        let targetSize = CGSize(width: round(size.width * scale), height: round(size.height * scale))
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1.0
        let renderer = UIGraphicsImageRenderer(size: targetSize, format: format)
        let resized = renderer.image { _ in
            portrait.draw(in: CGRect(origin: .zero, size: targetSize))
        }
        return resized.jpegData(compressionQuality: quality)
    }

    public func savePhotoToLibrary(_ image: UIImage, completion: @escaping (Bool) -> Void) {
        PHPhotoLibrary.requestAuthorization(for: .addOnly) { status in
            guard status == .authorized || status == .limited else {
                DispatchQueue.main.async { completion(false) }
                return
            }
            PHPhotoLibrary.shared().performChanges({
                PHAssetChangeRequest.creationRequestForAsset(from: image)
            }) { success, _ in
                DispatchQueue.main.async { completion(success) }
            }
        }
    }
}
#endif
