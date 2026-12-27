"""Shared pytest fixtures: deterministic mock backbone, face detector, VLM, and synthetic JPEGs."""

from __future__ import annotations

import io
import json
import uuid
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from server.predictor import YawInferencePredictor
from shared.features.face_crop import FaceBox, FaceCropper
from shared.model.siamese_ranker import YawSiameseRanker
from shared.schemas.api_v1 import CanonicalConfig, RankerConfig


class DeterministicMockBackbone(nn.Module):
    """Deterministic vision encoder sensitive to left/right brightness asymmetry (no downloads)."""

    def __init__(self, embed_dim: int = 16) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        rng = torch.Generator().manual_seed(1234)
        self.register_buffer("proj", torch.randn(6, embed_dim, generator=rng))

    def encode_images(self, images_rgb_01: torch.Tensor) -> torch.Tensor:
        w = images_rgb_01.shape[-1]
        left_mean = images_rgb_01[..., : w // 2].mean(dim=(2, 3))
        right_mean = images_rgb_01[..., w // 2 :].mean(dim=(2, 3))
        feats = torch.cat([left_mean, right_mean], dim=-1)  # (B, 6)
        return F.normalize(feats @ self.proj, p=2, dim=-1)


class FixedCenterFaceDetector:
    """Mock FaceDetector always returning a centered face box, or None when image is dark."""

    def __init__(self, min_brightness: float = 10.0) -> None:
        self.min_brightness = min_brightness

    def detect_largest_face(self, rgb_image: np.ndarray) -> FaceBox | None:
        if float(rgb_image.mean()) < self.min_brightness:
            return None
        h, w = rgb_image.shape[:2]
        return FaceBox(x=w // 4, y=h // 4, w=w // 2, h=h // 2)


def make_synthetic_jpeg(yaw_deg: float, brightness: int = 140, size: int = 256) -> bytes:
    """Generate an asymmetric RGB JPEG whose left/right gradient shifts with yaw_deg."""
    arr = np.full((size, size, 3), brightness, dtype=np.uint8)
    if brightness >= 15:
        grad = np.linspace(0, 60, size, dtype=np.float32)
        if yaw_deg < 0:
            arr[:, :, 0] = np.clip(brightness + grad[None, :], 0, 255).astype(np.uint8)
        else:
            arr[:, :, 2] = np.clip(brightness + grad[None, ::-1], 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=85)
    return buf.getvalue()


@pytest.fixture
def canonical_config() -> CanonicalConfig:
    return CanonicalConfig.load()


@pytest.fixture
def mock_ranker(canonical_config: CanonicalConfig) -> YawSiameseRanker:
    backbone = DeterministicMockBackbone(embed_dim=16)
    cfg = RankerConfig(
        model_version="test_ranker_v1",
        mode="image_yaw",
        image_size=canonical_config.image_size,
        embed_dim=16,
        head_hidden_dim=32,
        freeze_backbone=True,
    )
    model = YawSiameseRanker(config=cfg, backbone=backbone)
    model.eval()
    return model


@pytest.fixture
def mock_predictor(
    mock_ranker: YawSiameseRanker,
    canonical_config: CanonicalConfig,
) -> YawInferencePredictor:
    cropper = FaceCropper(
        backend=FixedCenterFaceDetector(),
        crop_margin=canonical_config.crop_margin,
        image_size=canonical_config.image_size,
    )
    return YawInferencePredictor(
        model=mock_ranker,
        cropper=cropper,
        config=canonical_config,
        device="cpu",
    )


@pytest.fixture
def sample_scan_payload() -> tuple[dict[str, object], dict[str, bytes]]:
    yaws = [-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    frames = []
    images: dict[str, bytes] = {}
    for idx, y in enumerate(yaws):
        fid = f"f_{idx:02d}"
        frames.append(
            {
                "frame_id": fid,
                "yaw_deg": y,
                "pitch_deg": 1.0,
                "roll_deg": -1.5,
                "distance_m": 0.45,
            }
        )
        images[fid] = make_synthetic_jpeg(y)
    metadata = {
        "session_id": str(uuid.uuid4()),
        "pose_schema_version": "v1",
        "device_model": "iPhone16,1",
        "frames": frames,
    }
    return metadata, images


def write_sample_scan_dir(out_dir: Path) -> Path:
    yaws = [-30.0, -25.0, -20.0, -15.0, -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for idx, y in enumerate(yaws):
        fid = f"f_{idx:02d}"
        (out_dir / f"{fid}.jpg").write_bytes(make_synthetic_jpeg(y))
        frames.append(
            {
                "frame_id": fid,
                "yaw_deg": y,
                "pitch_deg": 0.5,
                "roll_deg": 0.0,
                "distance_m": 0.45,
            }
        )
    meta = {
        "session_id": "11111111-2222-3333-4444-555555555555",
        "pose_schema_version": "v1",
        "device_model": "iPhone16,1",
        "frames": frames,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out_dir
