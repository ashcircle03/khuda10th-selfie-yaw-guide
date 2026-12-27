"""Online inference service: in-memory JPEG decode, face crop, ranker batch, curve smoothing."""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np
import torch

from shared.features.face_crop import FaceCropper
from shared.model.siamese_ranker import YawSiameseRanker, rgb_numpy_batch_to_tensor
from shared.schemas.api_v1 import (
    AnalyzeRequestMetadata,
    AnalyzeResponse,
    CanonicalConfig,
    TimingsMs,
)
from shared.scoring import smooth_and_decide


class InsufficientValidFramesError(ValueError):
    """Raised when remaining frames after face-not-detected drop fail left/right balance."""


class CorruptImageError(ValueError):
    """Raised when an uploaded JPEG cannot be decoded."""


@dataclass
class PredictionOutcome:
    response: AnalyzeResponse
    valid_frames: int
    dropped_frames: int


class YawInferencePredictor:
    def __init__(
        self,
        model: YawSiameseRanker,
        cropper: FaceCropper,
        config: CanonicalConfig,
        device: torch.device | str = "cpu",
    ) -> None:
        self.model = model
        self.cropper = cropper
        self.config = config
        self.device = torch.device(device)
        self.model.to(self.device).eval()

    def analyze(
        self,
        metadata: AnalyzeRequestMetadata,
        images_by_frame_id: dict[str, bytes],
    ) -> PredictionOutcome:
        t0 = time.perf_counter()

        cropped_rgb: list[np.ndarray] = []
        valid_yaws: list[float] = []
        dropped = 0

        for fm in metadata.frames:
            raw_bytes = images_by_frame_id[fm.frame_id]
            arr = np.frombuffer(raw_bytes, dtype=np.uint8)
            bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if bgr is None:
                raise CorruptImageError(f"Could not decode JPEG for frame_id={fm.frame_id}")
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            crop = self.cropper.crop(rgb)
            if crop is None:
                dropped += 1
                continue
            cropped_rgb.append(crop)
            valid_yaws.append(fm.yaw_deg)

        t_decode_end = time.perf_counter()

        left_cnt = sum(1 for y in valid_yaws if y <= self.config.left_yaw_max_deg)
        right_cnt = sum(1 for y in valid_yaws if y >= self.config.right_yaw_min_deg)
        if (
            len(valid_yaws) < self.config.min_total_frames
            or left_cnt < self.config.min_left_frames
            or right_cnt < self.config.min_right_frames
        ):
            raise InsufficientValidFramesError(
                f"Too few valid detected faces after filtering: total={len(valid_yaws)}, "
                f"left={left_cnt}, right={right_cnt} (dropped={dropped})"
            )

        with torch.no_grad():
            img_tensor = rgb_numpy_batch_to_tensor(cropped_rgb, device=self.device)
            yaw_tensor = torch.tensor(valid_yaws, dtype=torch.float32, device=self.device)
            raw_scores = self.model.score_images(img_tensor, yaw_tensor).cpu().tolist()

        scoring = smooth_and_decide(valid_yaws, raw_scores, self.config)
        t_infer_end = time.perf_counter()

        decode_ms = int(round((t_decode_end - t0) * 1000))
        infer_ms = int(round((t_infer_end - t_decode_end) * 1000))
        total_ms = int(round((t_infer_end - t0) * 1000))

        response = AnalyzeResponse(
            session_id=metadata.session_id,
            model_version=self.model.config.model_version,
            better_side=scoring.better_side,
            optimal_yaw_deg=scoring.optimal_yaw_deg,
            side_margin=scoring.side_margin,
            yaw_curve=scoring.yaw_curve,
            timings_ms=TimingsMs(decode=decode_ms, infer=infer_ms, total=total_ms),
        )
        return PredictionOutcome(
            response=response,
            valid_frames=len(valid_yaws),
            dropped_frames=dropped,
        )
