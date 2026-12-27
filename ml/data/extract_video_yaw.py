"""Extract multi-yaw face crops from portrait videos (e.g., HDTF) via MediaPipe Face Landmarker.

Outputs cropped 224x224 non-mirrored PNGs and deterministic 70/15/15 identity splits (splits.json).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from shared.features.face_crop import FaceCropper, MediaPipeTasksFaceDetector
from shared.schemas.api_v1 import CanonicalConfig

# Default 7 canonical bucket centers across [-30, +30] deg (step 10 deg, tolerance +-4.5 deg)
DEFAULT_BUCKET_CENTERS = (-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0)
FIVE_DEG_BUCKET_CENTERS = (
    -30.0,
    -25.0,
    -20.0,
    -15.0,
    -10.0,
    -5.0,
    0.0,
    5.0,
    10.0,
    15.0,
    20.0,
    25.0,
    30.0,
)

# Per-process worker globals initialized once when --workers > 1
_WORKER_LANDMARKER: object | None = None
_WORKER_CROPPER: FaceCropper | None = None
_WORKER_CONFIG: CanonicalConfig | None = None
_WORKER_OUT_CROPS: Path | None = None
_WORKER_FRAME_STRIDE: int = 3
_WORKER_BUCKET_CENTERS: tuple[float, ...] = FIVE_DEG_BUCKET_CENTERS
_WORKER_TOLERANCE_DEG: float = 2.5
_WORKER_MAX_FRAMES: int = 900


def canonical_person_id(video_stem: str) -> str:
    """Collapse multi-clip and multi-video HDTF speaker copies to a single person key.

    Examples:
        WRA_RandPaul1_000, WRA_RandPaul2_000 -> WRA_RandPaul
        WDA_CathyMcMorrisRodgers1_001 -> WDA_CathyMcMorrisRodgers
        RD_Radio11_000, RD_Radio11_001 -> RD_Radio11
    """
    base = re.sub(r"_\d+$", "", video_stem)
    if base.startswith(("WDA_", "WRA_")):
        return re.sub(r"\d+$", "", base)
    return base


def build_bucket_spec(bucket_step: float) -> tuple[tuple[float, ...], float]:
    if abs(bucket_step - 10.0) < 1e-6:
        return DEFAULT_BUCKET_CENTERS, 4.5
    if abs(bucket_step - 5.0) < 1e-6:
        return FIVE_DEG_BUCKET_CENTERS, 2.5
    half_steps = int(math.floor(30.0 / bucket_step))
    centers = tuple(round(i * bucket_step, 3) for i in range(-half_steps, half_steps + 1))
    tolerance = max(0.5, bucket_step * 0.5 - 0.1)
    return centers, tolerance


@dataclass
class ExtractedRecord:
    identity_id: str
    bucket_deg: float
    yaw_deg: float
    pitch_deg: float
    roll_deg: float
    crop_path: str
    stability_score: float


def rotation_matrix_to_canonical_ypr(rot: np.ndarray) -> tuple[float, float, float]:
    """Convert MediaPipe 3x3 facial transformation rotation matrix to canonical (yaw, pitch, roll).

    Convention (pose_schema_version: v1):
      - negative yaw_deg => user turned head right, exposing user's LEFT cheek ("왼얼사").
      - positive yaw_deg => user turned head left, exposing user's RIGHT cheek ("오얼사").
    """
    # YXZ intrinsic decomposition from right-handed camera-facing transform
    sy = math.sqrt(float(rot[0, 0] ** 2 + rot[1, 0] ** 2))
    if sy > 1e-6:
        pitch = math.atan2(float(-rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[2, 0]), sy)
        roll = math.atan2(float(-rot[1, 0]), float(rot[0, 0]))
    else:
        pitch = math.atan2(float(rot[1, 2]), float(rot[1, 1]))
        yaw = math.atan2(float(rot[2, 0]), sy)
        roll = 0.0
    # MediaPipe +yaw turns face right (exposing left cheek) -> negate for canonical negative=left
    return (-math.degrees(yaw), math.degrees(pitch), math.degrees(roll))


def assign_bucket(
    yaw_deg: float,
    centers: tuple[float, ...] = DEFAULT_BUCKET_CENTERS,
    tolerance_deg: float = 4.5,
) -> float | None:
    best_center = min(centers, key=lambda c: abs(yaw_deg - c))
    if abs(yaw_deg - best_center) <= tolerance_deg:
        return best_center
    return None


def split_identities(
    identity_ids: list[str],
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> tuple[list[str], list[str], list[str]]:
    """Deterministic person-level split guaranteeing zero canonical_person_id overlap."""
    groups: dict[str, list[str]] = defaultdict(list)
    for vid in sorted(set(identity_ids)):
        groups[canonical_person_id(vid)].append(vid)

    unique_persons = sorted(groups.keys())
    rng = random.Random(seed)
    rng.shuffle(unique_persons)
    n = len(unique_persons)
    n_train = max(1, int(round(n * train_ratio)))
    n_val = max(1, int(round(n * val_ratio))) if n >= 3 else 0
    if n_train + n_val >= n and n >= 3:
        n_train = max(1, n - 2)
        n_val = 1

    train_persons = set(unique_persons[:n_train])
    val_persons = set(unique_persons[n_train : n_train + n_val])
    test_persons = set(unique_persons[n_train + n_val :])
    assert train_persons.isdisjoint(val_persons)
    assert train_persons.isdisjoint(test_persons)
    assert val_persons.isdisjoint(test_persons)

    train_ids = sorted(vid for p in train_persons for vid in groups[p])
    val_ids = sorted(vid for p in val_persons for vid in groups[p])
    test_ids = sorted(vid for p in test_persons for vid in groups[p])
    return train_ids, val_ids, test_ids


def _extract_single_video(
    video_path: Path,
    identity_id: str,
    out_crops_dir: Path,
    landmarker: object,
    cropper: FaceCropper,
    config: CanonicalConfig,
    frame_stride: int,
    bucket_centers: tuple[float, ...],
    tolerance_deg: float = 4.5,
    max_frames_per_video: int = 900,
) -> tuple[list[ExtractedRecord], str]:
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return [], "unreadable"

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = frame_stride / max(fps, 1.0)
    prev_yaw: float | None = None
    best_per_bucket: dict[float, tuple[float, np.ndarray, float, float, float]] = {}
    saw_face = False
    processed = 0

    frame_idx = 0
    while processed < max_frames_per_video:
        ok, bgr = cap.read()
        if not ok:
            break
        if frame_idx % frame_stride != 0:
            frame_idx += 1
            continue
        frame_idx += 1
        processed += 1

        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        result = landmarker.detect(mp_img)  # type: ignore[attr-defined]
        if (
            not result.face_landmarks
            or not result.facial_transformation_matrixes
            or not result.face_blendshapes
        ):
            prev_yaw = None
            continue
        saw_face = True

        mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_canonical_ypr(mat[:3, :3])

        ang_vel = 0.0 if prev_yaw is None else abs(yaw_deg - prev_yaw) / dt
        prev_yaw = yaw_deg

        if abs(pitch_deg) > config.pitch_max_deg or abs(roll_deg) > config.roll_max_deg:
            continue
        if ang_vel > config.max_angular_velocity_deg_s:
            continue

        bs = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
        if (
            bs.get("eyeBlinkLeft", 0.0) >= config.blink_max
            or bs.get("eyeBlinkRight", 0.0) >= config.blink_max
            or bs.get("jawOpen", 0.0) >= config.jaw_open_max
        ):
            continue

        bucket = assign_bucket(yaw_deg, centers=bucket_centers, tolerance_deg=tolerance_deg)
        if bucket is None:
            continue

        # Prefer lowest angular velocity + closest to bucket center + lowest jawOpen
        cost = ang_vel * 0.5 + abs(yaw_deg - bucket) + bs.get("jawOpen", 0.0) * 10.0
        if bucket in best_per_bucket and cost >= best_per_bucket[bucket][0]:
            continue

        # Use the exact same BlazeFace FaceCropper as Phase 2 serving (no FaceMesh/BlazeFace drift)
        crop = cropper.crop(rgb)
        if crop is None:
            continue
        best_per_bucket[bucket] = (cost, crop, yaw_deg, pitch_deg, roll_deg)

    cap.release()

    if not saw_face:
        return [], "no_face"

    left_cnt = sum(1 for b in best_per_bucket if b <= config.left_yaw_max_deg)
    right_cnt = sum(1 for b in best_per_bucket if b >= config.right_yaw_min_deg)
    if left_cnt < config.min_left_frames or right_cnt < config.min_right_frames:
        return [], "insufficient_left_right"

    id_dir = out_crops_dir / identity_id
    id_dir.mkdir(parents=True, exist_ok=True)
    records: list[ExtractedRecord] = []
    for bucket, (cost, crop, yaw_deg, pitch_deg, roll_deg) in sorted(best_per_bucket.items()):
        tag = f"yaw_{int(round(bucket)):+03d}".replace("+", "p").replace("-", "m")
        crop_file = id_dir / f"{tag}.png"
        cv2.imwrite(str(crop_file), cv2.cvtColor(crop, cv2.COLOR_RGB2BGR))
        records.append(
            ExtractedRecord(
                identity_id=identity_id,
                bucket_deg=bucket,
                yaw_deg=round(yaw_deg, 2),
                pitch_deg=round(pitch_deg, 2),
                roll_deg=round(roll_deg, 2),
                crop_path=str(crop_file),
                stability_score=round(cost, 4),
            )
        )
    return records, "ok"


def _init_worker(
    landmarker_model: str,
    detector_model: str,
    config_json: str,
    out_crops_dir: str,
    frame_stride: int,
    bucket_centers: tuple[float, ...],
    tolerance_deg: float,
    max_frames_per_video: int,
) -> None:
    global _WORKER_LANDMARKER, _WORKER_CROPPER, _WORKER_CONFIG, _WORKER_OUT_CROPS
    global _WORKER_FRAME_STRIDE, _WORKER_BUCKET_CENTERS, _WORKER_TOLERANCE_DEG, _WORKER_MAX_FRAMES
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    cv2.setNumThreads(1)
    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=landmarker_model),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=1,
    )
    _WORKER_LANDMARKER = mp_vision.FaceLandmarker.create_from_options(options)
    _WORKER_CONFIG = CanonicalConfig.model_validate_json(config_json)
    _WORKER_CROPPER = FaceCropper(
        backend=MediaPipeTasksFaceDetector(detector_model),
        crop_margin=_WORKER_CONFIG.crop_margin,
        image_size=_WORKER_CONFIG.image_size,
    )
    _WORKER_OUT_CROPS = Path(out_crops_dir)
    _WORKER_FRAME_STRIDE = frame_stride
    _WORKER_BUCKET_CENTERS = bucket_centers
    _WORKER_TOLERANCE_DEG = tolerance_deg
    _WORKER_MAX_FRAMES = max_frames_per_video


def _process_video_worker(video_path_str: str) -> tuple[list[dict[str, object]], str]:
    assert _WORKER_LANDMARKER is not None
    assert _WORKER_CROPPER is not None
    assert _WORKER_CONFIG is not None
    assert _WORKER_OUT_CROPS is not None
    vp = Path(video_path_str)
    recs, status = _extract_single_video(
        video_path=vp,
        identity_id=vp.stem,
        out_crops_dir=_WORKER_OUT_CROPS,
        landmarker=_WORKER_LANDMARKER,
        cropper=_WORKER_CROPPER,
        config=_WORKER_CONFIG,
        frame_stride=_WORKER_FRAME_STRIDE,
        bucket_centers=_WORKER_BUCKET_CENTERS,
        tolerance_deg=_WORKER_TOLERANCE_DEG,
        max_frames_per_video=_WORKER_MAX_FRAMES,
    )
    return [r.__dict__ for r in recs], status


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract multi-yaw crops from portrait videos.")
    parser.add_argument("--videos-dir", type=Path, required=True, help="Directory with .mp4 videos")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output artifacts directory")
    parser.add_argument(
        "--landmarker-model",
        type=Path,
        default=Path(os.environ.get("MEDIAPIPE_LANDMARKER_MODEL_PATH", "face_landmarker.task")),
        help="Path to MediaPipe face_landmarker.task",
    )
    parser.add_argument(
        "--detector-model",
        type=Path,
        default=Path(
            os.environ.get("MEDIAPIPE_DETECTOR_MODEL_PATH", "blaze_face_short_range.tflite")
        ),
        help="Path to MediaPipe blaze_face_short_range.tflite (matches Phase 2 serving cropper)",
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--frame-stride", type=int, default=3)
    parser.add_argument("--bucket-step", type=float, default=5.0)
    parser.add_argument("--max-frames-per-video", type=int, default=900)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--max-videos", type=int, default=300)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-left-frames", type=int, default=None)
    parser.add_argument("--min-right-frames", type=int, default=None)
    parser.add_argument("--pitch-max-deg", type=float, default=None)
    parser.add_argument("--jaw-open-max", type=float, default=None)
    parser.add_argument("--max-angular-velocity", type=float, default=None)
    args = parser.parse_args()

    from tqdm import tqdm

    base_config = CanonicalConfig.load(args.config)
    overrides: dict[str, object] = {}
    if args.min_left_frames is not None:
        overrides["min_left_frames"] = args.min_left_frames
    if args.min_right_frames is not None:
        overrides["min_right_frames"] = args.min_right_frames
    if args.pitch_max_deg is not None:
        overrides["pitch_max_deg"] = args.pitch_max_deg
    if args.jaw_open_max is not None:
        overrides["jaw_open_max"] = args.jaw_open_max
    if args.max_angular_velocity is not None:
        overrides["max_angular_velocity_deg_s"] = args.max_angular_velocity
    config = base_config.model_copy(update=overrides) if overrides else base_config
    bucket_centers, tolerance_deg = build_bucket_spec(args.bucket_step)
    videos = sorted(args.videos_dir.rglob("*.mp4"))[: args.max_videos]
    crops_dir = args.out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    all_records: list[dict[str, object]] = []
    status_counts: Counter[str] = Counter()

    if args.workers > 1 and len(videos) > 1:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(
                str(args.landmarker_model),
                str(args.detector_model),
                config.model_dump_json(),
                str(crops_dir),
                args.frame_stride,
                bucket_centers,
                tolerance_deg,
                args.max_frames_per_video,
            ),
        ) as ex:
            results = ex.map(_process_video_worker, [str(v) for v in videos])
            for recs, status in tqdm(results, total=len(videos), desc="Extracting multi-yaw faces"):
                status_counts[status] += 1
                all_records.extend(recs)
    else:
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        cv2.setNumThreads(1)
        options = mp_vision.FaceLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(args.landmarker_model)),
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            num_faces=1,
        )
        landmarker = mp_vision.FaceLandmarker.create_from_options(options)
        cropper = FaceCropper(
            backend=MediaPipeTasksFaceDetector(args.detector_model),
            crop_margin=config.crop_margin,
            image_size=config.image_size,
        )
        for vp in tqdm(videos, desc="Extracting multi-yaw faces"):
            recs, status = _extract_single_video(
                video_path=vp,
                identity_id=vp.stem,
                out_crops_dir=crops_dir,
                landmarker=landmarker,
                cropper=cropper,
                config=config,
                frame_stride=args.frame_stride,
                bucket_centers=bucket_centers,
                tolerance_deg=tolerance_deg,
                max_frames_per_video=args.max_frames_per_video,
            )
            status_counts[status] += 1
            all_records.extend([r.__dict__ for r in recs])

    identities = sorted({str(r["identity_id"]) for r in all_records})
    train_ids, val_ids, test_ids = split_identities(identities, seed=args.seed)
    person_counts = {
        "train": len({canonical_person_id(x) for x in train_ids}),
        "val": len({canonical_person_id(x) for x in val_ids}),
        "test": len({canonical_person_id(x) for x in test_ids}),
    }
    payload = {
        "seed": args.seed,
        "pose_schema_version": config.pose_schema_version,
        "cropper_backend": "blazeface_short_range",
        "bucket_step_deg": args.bucket_step,
        "person_counts": person_counts,
        "train": train_ids,
        "val": val_ids,
        "test": test_ids,
        "drop_stats": dict(status_counts),
        "records": all_records,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits_path = args.out_dir / "splits.json"
    splits_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Extracted {len(identities)} valid videos / "
        f"{sum(person_counts.values())} unique persons ({len(all_records)} crops) -> {splits_path} "
        f"[persons={person_counts}, videos=({len(train_ids)},{len(val_ids)},{len(test_ids)})] "
        f"drop_stats={dict(status_counts)}"
    )


if __name__ == "__main__":
    main()
