"""Shared 1D Gaussian Nadaraya-Watson curve smoothing and Better-Side decision logic."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from shared.schemas.api_v1 import CanonicalConfig, YawScorePoint

BetterSide = Literal["left", "right", "symmetric"]


@dataclass(frozen=True)
class ScoringResult:
    better_side: BetterSide
    optimal_yaw_deg: float
    side_margin: float
    yaw_curve: list[YawScorePoint]


def build_yaw_grid(config: CanonicalConfig) -> np.ndarray:
    """Return the uniform evaluation grid (default: -30.0 .. +30.0 step 2.5 => 25 points)."""
    lo, hi = config.yaw_grid_range_deg
    step = config.curve_grid_step_deg
    count = int(round((hi - lo) / step)) + 1
    return np.linspace(lo, hi, count, dtype=np.float64)


def smooth_and_decide(
    yaws_deg: Sequence[float],
    raw_scores: Sequence[float],
    config: CanonicalConfig,
) -> ScoringResult:
    """Smooth raw frame scores onto the uniform yaw grid and decide Better Side.

    - Nadaraya-Watson 1D Gaussian kernel smoothing (sigma = config.gaussian_sigma_deg).
    - Session min-max normalization to [0, 1].
    - Flat-curve guard: if max - min < 1e-8, emit 0.5 everywhere, optimal_yaw_deg = 0.0,
      better_side = "symmetric", side_margin = 0.0.
    - Tie-break argmax by smallest |yaw_deg| restricted strictly to observed [min(yaws), max(yaws)]
      so unscanned angles never produce extrapolated fake peaks.
    - Single decision rule with Bradley-Terry raw-logit symmetry guard:
        |optimal_yaw_deg| < symmetric_yaw_threshold_deg
        OR raw_side_diff < min_raw_side_margin -> "symmetric"
        optimal_yaw_deg <= -symmetric_yaw_threshold_deg -> "left"
        optimal_yaw_deg >= +symmetric_yaw_threshold_deg -> "right"
    """
    if len(yaws_deg) == 0 or len(yaws_deg) != len(raw_scores):
        raise ValueError("yaws_deg and raw_scores must be non-empty and of equal length")

    yaws = np.asarray(yaws_deg, dtype=np.float64)
    scores = np.asarray(raw_scores, dtype=np.float64)
    if not (np.all(np.isfinite(yaws)) and np.all(np.isfinite(scores))):
        raise ValueError("yaws_deg and raw_scores must contain finite values")

    grid = build_yaw_grid(config)
    sigma = float(config.gaussian_sigma_deg)
    diffs = grid[:, None] - yaws[None, :]  # (G, N)
    weights = np.exp(-0.5 * (diffs / sigma) ** 2)
    denom = np.sum(weights, axis=1)
    # Guard against numerical underflow if all samples are very far from a grid point
    denom = np.where(denom > 1e-12, denom, 1e-12)
    smoothed = (weights @ scores) / denom

    s_min = float(np.min(smoothed))
    s_max = float(np.max(smoothed))
    span = s_max - s_min

    if span < 1e-8:
        curve = [YawScorePoint(yaw_deg=round(float(g), 2), score=0.5) for g in grid]
        return ScoringResult(
            better_side="symmetric",
            optimal_yaw_deg=0.0,
            side_margin=0.0,
            yaw_curve=curve,
        )

    normed = np.clip((smoothed - s_min) / span, 0.0, 1.0)

    # Clamp peak selection strictly to observed [min(yaws), max(yaws)] to prevent extrapolation
    obs_lo = float(np.min(yaws))
    obs_hi = float(np.max(yaws))
    obs_mask = (grid >= obs_lo - 1e-6) & (grid <= obs_hi + 1e-6)
    if not np.any(obs_mask):
        nearest_idx = int(np.argmin(np.abs(grid - 0.5 * (obs_lo + obs_hi))))
        obs_mask = np.zeros_like(grid, dtype=bool)
        obs_mask[nearest_idx] = True

    obs_indices = np.where(obs_mask)[0]
    max_val = float(np.max(normed[obs_indices]))
    tied_indices = obs_indices[np.abs(normed[obs_indices] - max_val) <= 1e-9]
    best_idx = int(tied_indices[np.argmin(np.abs(grid[tied_indices]))])
    optimal_yaw = round(float(grid[best_idx]), 2)

    left_mask = obs_mask & (grid <= config.left_yaw_max_deg)
    right_mask = obs_mask & (grid >= config.right_yaw_min_deg)

    left_peak_raw = float(np.max(smoothed[left_mask])) if np.any(left_mask) else None
    right_peak_raw = float(np.max(smoothed[right_mask])) if np.any(right_mask) else None
    if left_peak_raw is not None and right_peak_raw is not None:
        raw_side_diff = abs(left_peak_raw - right_peak_raw)
    else:
        raw_side_diff = span

    thresh = float(config.symmetric_yaw_threshold_deg)
    if abs(optimal_yaw) < thresh or raw_side_diff < float(config.min_raw_side_margin):
        better_side: BetterSide = "symmetric"
    elif optimal_yaw <= -thresh:
        better_side = "left"
    else:
        better_side = "right"

    left_peak = float(np.max(normed[left_mask])) if np.any(left_mask) else 0.0
    right_peak = float(np.max(normed[right_mask])) if np.any(right_mask) else 0.0
    side_margin = round(float(np.clip(abs(left_peak - right_peak), 0.0, 1.0)), 4)

    curve = [
        YawScorePoint(yaw_deg=round(float(g), 2), score=round(float(v), 4))
        for g, v in zip(grid, normed, strict=True)
    ]
    return ScoringResult(
        better_side=better_side,
        optimal_yaw_deg=optimal_yaw,
        side_margin=side_margin,
        yaw_curve=curve,
    )
