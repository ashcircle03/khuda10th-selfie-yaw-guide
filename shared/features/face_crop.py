"""Shared face detection and canonical 1.35x square cropping for Phase 1 & Phase 2."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np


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
