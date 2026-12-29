"""Canonical configuration, client-server API contracts, and artifact schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "canonical_v1.json"


class CanonicalConfig(BaseModel):
    """Single shared contract loaded identically by Python and Swift."""

    model_config = ConfigDict(frozen=True)

    pose_schema_version: Literal["v1"] = "v1"
    yaw_grid_range_deg: tuple[float, float] = (-30.0, 30.0)
    accepted_yaw_range_deg: tuple[float, float] = (-32.5, 32.5)
    yaw_sign_convention: Literal["negative_left_face_exposed"] = "negative_left_face_exposed"
    left_yaw_max_deg: float = -5.0
    right_yaw_min_deg: float = 5.0

    backbone_id: str = "google/siglip-base-patch16-224"
    crop_mode: str = "blazeface_135"
    image_size: int = 224
    crop_margin: float = 1.35
    head_hidden_dim: int = 32

    scan_bucket_edges_deg: list[float]
    min_left_frames: int = 3
    min_right_frames: int = 3
    min_total_frames: int = 7
    max_total_frames: int = 13
    max_payload_bytes: int = 2_097_152

    pitch_max_deg: float = 20.0
    roll_max_deg: float = 20.0
    distance_ui_recommended_m: tuple[float, float] = (0.40, 0.50)
    distance_allowed_m: tuple[float, float] = (0.25, 0.75)
    blink_max: float = 0.45
    jaw_open_max: float = 0.35
    max_angular_velocity_deg_s: float = 80.0
    scan_duration_sec: float = 8.0

    guide_yaw_enter_deg: float = 3.0
    guide_yaw_exit_deg: float = 4.0
    guide_hold_sec: float = 1.0
    guide_cooldown_sec: float = 2.0

    gaussian_sigma_deg: float = 5.0
    curve_grid_step_deg: float = 2.5
    symmetric_yaw_threshold_deg: float = 5.0
    min_raw_side_margin: float = 0.05

    @classmethod
    def load(cls, path: Path | str | None = None) -> CanonicalConfig:
        target = Path(path) if path is not None else DEFAULT_CONFIG_PATH
        raw = json.loads(target.read_text(encoding="utf-8"))
        return cls.model_validate(raw)


class FrameMetadata(BaseModel):
    frame_id: str = Field(min_length=1, max_length=64)
    yaw_deg: float = Field(ge=-32.5, le=32.5)
    pitch_deg: float = Field(ge=-45.0, le=45.0)
    roll_deg: float = Field(ge=-45.0, le=45.0)
    distance_m: float = Field(gt=0.1, lt=2.0)


class AnalyzeRequestMetadata(BaseModel):
    session_id: UUID
    pose_schema_version: Literal["v1"] = "v1"
    device_model: str = Field(min_length=1, max_length=64)
    frames: list[FrameMetadata]

    @model_validator(mode="after")
    def validate_frame_balance(self) -> AnalyzeRequestMetadata:
        n = len(self.frames)
        if not (7 <= n <= 13):
            raise ValueError(f"Expected 7..13 frames, got {n}")
        frame_ids = [f.frame_id for f in self.frames]
        if len(set(frame_ids)) != n:
            raise ValueError("Duplicate frame_id values are not allowed")
        left_count = sum(1 for f in self.frames if f.yaw_deg <= -5.0)
        right_count = sum(1 for f in self.frames if f.yaw_deg >= 5.0)
        if left_count < 3 or right_count < 3:
            raise ValueError(
                f"Unbalanced scan: need >=3 left (yaw<=-5) and >=3 right (yaw>=5), "
                f"got left={left_count}, right={right_count}"
            )
        return self


class YawScorePoint(BaseModel):
    yaw_deg: float
    score: float = Field(ge=0.0, le=1.0)


class TimingsMs(BaseModel):
    decode: int = Field(ge=0)
    infer: int = Field(ge=0)
    total: int = Field(ge=0)


class HealthResponse(BaseModel):
    status: Literal["ok", "not_ready"]
    model_version: str


class AnalyzeResponse(BaseModel):
    session_id: UUID
    model_version: str
    better_side: Literal["left", "right", "symmetric"]
    optimal_yaw_deg: float = Field(ge=-30.0, le=30.0)
    side_margin: float = Field(ge=0.0, le=1.0)
    yaw_curve: list[YawScorePoint]
    timings_ms: TimingsMs


class RankerConfig(BaseModel):
    model_version: str = "yaw_ranker_v1"
    mode: Literal["image_yaw", "pose_only", "image_only"] = "image_yaw"
    backbone_type: Literal["siglip", "clip", "dinov2"] = "siglip"
    backbone_id: str = "google/siglip-base-patch16-224"
    crop_mode: Literal[
        "blazeface_135",
        "aligned_160",
        "aligned_160_masked",
        "aligned_160_lumnorm",
    ] = "blazeface_135"
    image_size: int = 224
    embed_dim: int = 768
    head_hidden_dim: int = 32
    dropout: float = 0.3
    freeze_backbone: bool = True
    temperature: float = 1.0


class RunMetrics(BaseModel):
    week0_gate_report_id: str
    val_sym_acc: float
    test_vlm_acc: float
    test_human_acc: float | None = None
    flip_equiv_rate: float
    non_frontal_rate: float
    left_ratio: float
    right_ratio: float
