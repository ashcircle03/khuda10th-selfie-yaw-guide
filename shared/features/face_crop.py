"""Shared face detection and canonical 1.35x square cropping for Phase 1 & Phase 2."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

R_EYE_INDICES = [33, 133, 159, 145]
L_EYE_INDICES = [263, 362, 386, 374]
ALIGNED_CROP_MODES = ("aligned_160", "aligned_160_masked", "aligned_160_lumnorm")


@dataclass(frozen=True)
class FaceBox:
    x: int
    y: int
    w: int
    h: int


class FaceDetectorBackend(Protocol):
    def detect_largest_face(self, rgb_image: np.ndarray) -> FaceBox | None: ...


class MediaPipeTasksFaceDetector:
    """MediaPipe Tasks FaceDetector (BlazeFace short-range .tflite)."""

    def __init__(self, model_path: str | Path, min_confidence: float = 0.5) -> None:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        options = mp_vision.FaceDetectorOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            min_detection_confidence=min_confidence,
        )
        self._detector = mp_vision.FaceDetector.create_from_options(options)

    def detect_largest_face(self, rgb_image: np.ndarray) -> FaceBox | None:
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_image),
        )
        result = self._detector.detect(mp_image)
        if not result.detections:
            return None
        best = max(
            result.detections,
            key=lambda d: d.bounding_box.width * d.bounding_box.height,
        )
        b = best.bounding_box
        return FaceBox(x=int(b.origin_x), y=int(b.origin_y), w=int(b.width), h=int(b.height))


class OpenCVHaarFaceDetector:
    """Zero-external-asset fallback detector using OpenCV's bundled frontal/profile cascades."""

    def __init__(self) -> None:
        cascade_dir = cv2.data.haarcascades  # type: ignore[attr-defined]
        self._frontal = cv2.CascadeClassifier(
            os.path.join(cascade_dir, "haarcascade_frontalface_default.xml")
        )
        self._alt = cv2.CascadeClassifier(
            os.path.join(cascade_dir, "haarcascade_frontalface_alt2.xml")
        )

    def detect_largest_face(self, rgb_image: np.ndarray) -> FaceBox | None:
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        for clf in (self._alt, self._frontal):
            faces = clf.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(48, 48))
            if len(faces) > 0:
                x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
                return FaceBox(x=int(x), y=int(y), w=int(w), h=int(h))
        return None


def crop_square_with_padding(
    rgb_image: np.ndarray,
    box: FaceBox,
    crop_margin: float = 1.35,
    image_size: int = 224,
) -> np.ndarray:
    """Crop a 1.35x square centered on box with black constant padding, then resize."""
    h_img, w_img = rgb_image.shape[:2]
    cx = box.x + box.w * 0.5
    cy = box.y + box.h * 0.5
    side = max(1, int(round(max(box.w, box.h) * crop_margin)))

    x1 = int(round(cx - side * 0.5))
    y1 = int(round(cy - side * 0.5))
    x2 = x1 + side
    y2 = y1 + side

    pad_left = max(0, -x1)
    pad_top = max(0, -y1)
    pad_right = max(0, x2 - w_img)
    pad_bottom = max(0, y2 - h_img)

    if pad_left or pad_top or pad_right or pad_bottom:
        padded = cv2.copyMakeBorder(
            rgb_image,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )
        crop = padded[y1 + pad_top : y2 + pad_top, x1 + pad_left : x2 + pad_left]
    else:
        crop = rgb_image[y1:y2, x1:x2]

    interp = cv2.INTER_AREA if side > image_size else cv2.INTER_LINEAR
    return cv2.resize(crop, (image_size, image_size), interpolation=interp)


class FaceCropper:
    """Canonical face detector + 1.35x square cropper shared across Phase 1 & Phase 2."""

    def __init__(
        self,
        backend: FaceDetectorBackend | None = None,
        crop_margin: float = 1.35,
        image_size: int = 224,
    ) -> None:
        self.crop_margin = crop_margin
        self.image_size = image_size
        if backend is not None:
            self._backend = backend
        else:
            model_path = os.environ.get("MEDIAPIPE_DETECTOR_MODEL_PATH")
            if model_path and Path(model_path).is_file():
                self._backend = MediaPipeTasksFaceDetector(model_path)
            else:
                self._backend = OpenCVHaarFaceDetector()

    def crop(self, rgb_image: np.ndarray) -> np.ndarray | None:
        box = self._backend.detect_largest_face(rgb_image)
        if box is None:
            return None
        return crop_square_with_padding(
            rgb_image,
            box=box,
            crop_margin=self.crop_margin,
            image_size=self.image_size,
        )


def _face_hull_mask(landmarks_crop_xy: np.ndarray, size: int, blur_ksize: int = 5) -> np.ndarray:
    pts = np.round(landmarks_crop_xy[:468]).astype(np.int32)
    hull = cv2.convexHull(pts)
    mask = np.zeros((size, size), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)
    if blur_ksize > 1:
        k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
        return np.asarray(cv2.GaussianBlur(mask, (k, k), 0), dtype=np.uint8)
    return mask


def align_crop_from_landmarks(
    rgb_image: np.ndarray,
    landmarks_px: np.ndarray,
    crop_mode: str = "aligned_160",
    crop_margin: float = 1.6,
    image_size: int = 224,
) -> np.ndarray:
    """Eye-horizontal roll-aligned square crop with optional masking or Lab L normalization."""
    pts = np.asarray(landmarks_px[:468, :2], dtype=np.float64)
    re = pts[R_EYE_INDICES].mean(axis=0)
    le = pts[L_EYE_INDICES].mean(axis=0)
    angle_deg = math.degrees(math.atan2(float(le[1] - re[1]), float(le[0] - re[0])))
    center = pts.mean(axis=0)
    face_h = float(np.ptp(pts[:, 1])) / max(math.cos(math.radians(angle_deg)), 0.5)
    face_w = float(np.ptp(pts[:, 0]))
    side = max(1.0, max(face_h, face_w) * crop_margin)
    scale = image_size / side

    rot = cv2.getRotationMatrix2D((float(center[0]), float(center[1])), angle_deg, scale)
    rot[0, 2] += image_size * 0.5 - float(center[0])
    rot[1, 2] += image_size * 0.5 - float(center[1])
    interp = cv2.INTER_AREA if side > image_size else cv2.INTER_LINEAR
    crop = cv2.warpAffine(
        rgb_image,
        rot,
        (image_size, image_size),
        flags=interp,
        borderMode=cv2.BORDER_REPLICATE,
    )

    if crop_mode == "aligned_160":
        return crop

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    pts_hom = np.concatenate([pts, ones], axis=1)
    pts_crop = (rot @ pts_hom.T).T
    mask = _face_hull_mask(pts_crop, image_size, blur_ksize=5)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]

    if crop_mode == "aligned_160_masked":
        bg = np.full_like(crop, 128, dtype=np.float32)
        blended = crop.astype(np.float32) * alpha + bg * (1.0 - alpha)
        return np.clip(blended, 0, 255).astype(np.uint8)

    if crop_mode == "aligned_160_lumnorm":
        lab = cv2.cvtColor(crop, cv2.COLOR_RGB2LAB).astype(np.float32)
        l_chan = lab[..., 0]
        inside = mask > 127
        if int(inside.sum()) >= 16:
            mu = float(l_chan[inside].mean())
            sd = float(l_chan[inside].std())
            if sd > 1e-3:
                l_norm = np.clip((l_chan - mu) / sd * 35.0 + 140.0, 0.0, 255.0)
                alpha_2d = alpha[..., 0]
                lab[..., 0] = l_norm * alpha_2d + l_chan * (1.0 - alpha_2d)
        norm_rgb = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
        return norm_rgb

    raise ValueError(f"Unsupported aligned crop_mode: {crop_mode}")


class AlignedFaceCropper:
    """MediaPipe FaceLandmarker eye-aligned cropper matching Phase 1 & Phase 2."""

    def __init__(
        self,
        model_path: str | Path,
        crop_mode: str = "aligned_160",
        crop_margin: float = 1.6,
        image_size: int = 224,
        min_confidence: float = 0.5,
    ) -> None:
        if crop_mode not in ALIGNED_CROP_MODES:
            raise ValueError(f"crop_mode must be one of {ALIGNED_CROP_MODES}, got {crop_mode}")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        self._mp = mp
        self.crop_mode = crop_mode
        self.crop_margin = crop_margin
        self.image_size = image_size
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
            num_faces=1,
            min_face_detection_confidence=min_confidence,
            min_face_presence_confidence=min_confidence,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    def crop(self, rgb_image: np.ndarray) -> np.ndarray | None:
        mp_image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=np.ascontiguousarray(rgb_image),
        )
        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            return None
        h, w = rgb_image.shape[:2]
        lms = result.face_landmarks[0]
        pts_px = np.array([(lm.x * w, lm.y * h) for lm in lms], dtype=np.float64)
        return align_crop_from_landmarks(
            rgb_image,
            pts_px,
            crop_mode=self.crop_mode,
            crop_margin=self.crop_margin,
            image_size=self.image_size,
        )

    def close(self) -> None:
        if hasattr(self._landmarker, "close"):
            self._landmarker.close()


def build_cropper(
    crop_mode: str = "blazeface_135",
    image_size: int = 224,
    crop_margin: float = 1.35,
    detector_model_path: str | Path | None = None,
    landmarker_model_path: str | Path | None = None,
) -> FaceCropper | AlignedFaceCropper:
    """Create the exact cropper matching an artifact's crop_mode and image_size."""
    if crop_mode == "blazeface_135":
        det_path = detector_model_path or os.environ.get("MEDIAPIPE_DETECTOR_MODEL_PATH")
        if det_path and Path(det_path).is_file():
            backend: FaceDetectorBackend = MediaPipeTasksFaceDetector(det_path)
        else:
            default_det = Path("artifacts/models/blaze_face_short_range.tflite")
            if default_det.is_file():
                backend = MediaPipeTasksFaceDetector(default_det)
            else:
                backend = OpenCVHaarFaceDetector()
        return FaceCropper(backend=backend, crop_margin=crop_margin, image_size=image_size)

    if crop_mode in ALIGNED_CROP_MODES:
        lm_path = landmarker_model_path or os.environ.get("MEDIAPIPE_LANDMARKER_MODEL_PATH")
        if not lm_path or not Path(lm_path).is_file():
            default_lm = Path("artifacts/models/face_landmarker.task")
            if default_lm.is_file():
                lm_path = str(default_lm)
            else:
                raise FileNotFoundError(
                    f"MEDIAPIPE_LANDMARKER_MODEL_PATH required for crop_mode={crop_mode}"
                )
        return AlignedFaceCropper(
            model_path=lm_path,
            crop_mode=crop_mode,
            crop_margin=1.6,
            image_size=image_size,
        )

    raise ValueError(f"Unsupported crop_mode: {crop_mode}")
