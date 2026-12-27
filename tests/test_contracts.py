"""Unit tests for canonical_v1.json, Pydantic validators, pose math, and shared/scoring.py."""

from __future__ import annotations

import json
import math
import uuid
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from shared.schemas.api_v1 import AnalyzeRequestMetadata, AnalyzeResponse, CanonicalConfig
from shared.scoring import smooth_and_decide

GOLDEN_PATH = Path(__file__).parent / "fixtures" / "canonical_v1_golden.json"


def _extract_pose_from_col_major(t_col: list[float]) -> tuple[float, float, float, float]:
    """Reference Python mirror of Swift CanonicalPoseAdapter.extractPose (column-major 4x4)."""
    # Column-major -> standard row-major 4x4
    m = np.asarray(t_col, dtype=np.float64).reshape((4, 4), order="F")
    r = m[:3, :3]
    pitch = math.asin(max(-1.0, min(1.0, -float(r[1, 2]))))
    yaw = math.atan2(float(r[0, 2]), float(r[2, 2]))
    roll = math.atan2(float(r[1, 0]), float(r[1, 1]))
    dist = float(np.linalg.norm(m[:3, 3]))
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll), dist


def test_canonical_config_loads_and_is_consistent(canonical_config: CanonicalConfig) -> None:
    assert canonical_config.pose_schema_version == "v1"
    assert len(canonical_config.scan_bucket_edges_deg) == 14  # 13 buckets
    assert canonical_config.max_total_frames == 13
    assert canonical_config.accepted_yaw_range_deg == (-32.5, 32.5)
    assert canonical_config.max_payload_bytes == 2 * 1024 * 1024


def test_golden_pose_cases_match_canonical_math() -> None:
    golden = json.loads(GOLDEN_PATH.read_text(encoding="utf-8"))
    for case in golden["pose_cases"]:
        yaw, pitch, roll, dist = _extract_pose_from_col_major(case["t_rel_col_major"])
        exp = case["expected"]
        assert abs(yaw - exp["yaw_deg"]) < 1e-3, case["name"]
        assert abs(pitch - exp["pitch_deg"]) < 1e-3, case["name"]
        assert abs(roll - exp["roll_deg"]) < 1e-3, case["name"]
        assert abs(dist - exp["distance_m"]) < 1e-3, case["name"]

    # Validate golden AnalyzeResponse schema compatibility
    resp = AnalyzeResponse.model_validate(golden["sample_analyze_response"])
    assert resp.better_side == "left"


def test_request_metadata_rejects_unbalanced_or_out_of_range_frames() -> None:
    # Unbalanced: 6 left, 1 right -> must fail
    bad_frames = [
        {"frame_id": f"f_{i}", "yaw_deg": y, "pitch_deg": 0.0, "roll_deg": 0.0, "distance_m": 0.45}
        for i, y in enumerate([-30, -25, -20, -15, -10, -5, 10])
    ]
    with pytest.raises(ValidationError):
        AnalyzeRequestMetadata.model_validate(
            {
                "session_id": str(uuid.uuid4()),
                "pose_schema_version": "v1",
                "device_model": "iPhone16,1",
                "frames": bad_frames,
            }
        )

    # Outer bucket (-31.5 deg) inside accepted_yaw_range_deg [-32.5, 32.5] -> must succeed
    good_frames = [
        {"frame_id": f"f_{i}", "yaw_deg": y, "pitch_deg": 0.0, "roll_deg": 0.0, "distance_m": 0.45}
        for i, y in enumerate([-31.5, -20.0, -10.0, 0.0, 10.0, 20.0, 31.5])
    ]
    parsed = AnalyzeRequestMetadata.model_validate(
        {
            "session_id": str(uuid.uuid4()),
            "pose_schema_version": "v1",
            "device_model": "iPhone16,1",
            "frames": good_frames,
        }
    )
    assert len(parsed.frames) == 7


def test_scoring_smooth_and_decide_left_right_symmetric_and_flat(
    canonical_config: CanonicalConfig,
) -> None:
    yaws = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]

    # Left peak (-20 deg)
    res_left = smooth_and_decide(yaws, [0.3, 1.0, 0.5, 0.2, 0.1, 0.1, 0.0], canonical_config)
    assert res_left.better_side == "left"
    assert res_left.optimal_yaw_deg <= -15.0
    assert len(res_left.yaw_curve) == 25

    # Right peak (+20 deg)
    res_right = smooth_and_decide(yaws, [0.0, 0.1, 0.1, 0.2, 0.5, 1.0, 0.3], canonical_config)
    assert res_right.better_side == "right"
    assert res_right.optimal_yaw_deg >= 15.0

    # Symmetric frontal peak (0 deg)
    res_sym = smooth_and_decide(yaws, [0.1, 0.2, 0.6, 1.0, 0.6, 0.2, 0.1], canonical_config)
    assert res_sym.better_side == "symmetric"
    assert abs(res_sym.optimal_yaw_deg) < 5.0

    # Flat curve (max == min) -> no NaN, symmetric 0.0
    res_flat = smooth_and_decide(yaws, [0.7] * len(yaws), canonical_config)
    assert res_flat.better_side == "symmetric"
    assert res_flat.optimal_yaw_deg == 0.0
    assert res_flat.side_margin == 0.0
    assert all(pt.score == 0.5 for pt in res_flat.yaw_curve)


def test_scoring_observed_range_clamp_and_raw_margin_guard(
    canonical_config: CanonicalConfig,
) -> None:
    # Unscanned outer angles must not produce extrapolated fake peak at -30 deg
    yaws_partial = [-15.0, -10.0, -5.0, 0.0, 5.0, 15.0, 25.0]
    scores_partial = [1.0, 0.8, 0.4, 0.2, 0.1, 0.1, 0.0]
    res_clamped = smooth_and_decide(yaws_partial, scores_partial, canonical_config)
    assert res_clamped.optimal_yaw_deg == -15.0
    assert res_clamped.better_side == "left"

    # Tiny raw Bradley-Terry logit difference (< min_raw_side_margin=0.05) -> symmetric
    yaws_full = [-25.0, -15.0, -5.0, 0.0, 5.0, 15.0, 25.0]
    scores_tiny = [0.02, 0.015, 0.005, 0.0, 0.0, 0.0, 0.0]
    res_tiny = smooth_and_decide(yaws_full, scores_tiny, canonical_config)
    assert res_tiny.better_side == "symmetric"

    # Exact flip equivariance under observed-range clamping & raw-margin guard
    res_flip = smooth_and_decide([-y for y in yaws_partial], scores_partial, canonical_config)
    assert res_flip.optimal_yaw_deg == -res_clamped.optimal_yaw_deg
    assert res_flip.better_side == "right"
