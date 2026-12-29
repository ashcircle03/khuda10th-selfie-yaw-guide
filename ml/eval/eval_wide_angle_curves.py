"""Phase 3: Evaluate v3 candidate on BIWI (±45°) wide-angle sequences & calibrate margin."""

from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import cv2
import numpy as np
import torch

from ml.data.extract_video_yaw import rotation_matrix_to_canonical_ypr
from shared.features.face_crop import build_cropper
from shared.model.siamese_ranker import YawSiameseRanker, rgb_numpy_batch_to_tensor
from shared.schemas.api_v1 import CanonicalConfig
from shared.scoring import smooth_and_decide


def download_and_extract_biwi(biwi_dir: Path) -> Path:
    from huggingface_hub import snapshot_download

    data_dir = biwi_dir / "data"
    if data_dir.is_dir() and any(data_dir.rglob("*_rgb.png")):
        return data_dir

    biwi_dir.mkdir(parents=True, exist_ok=True)
    hf_dir = biwi_dir / "_hf"
    print("[biwi] Downloading ZihanWang1029/BIWI from HuggingFace...", flush=True)
    snapshot_download("ZihanWang1029/BIWI", repo_type="dataset", local_dir=str(hf_dir))
    data_dir.mkdir(parents=True, exist_ok=True)
    for zpath in sorted(hf_dir.rglob("*.zip")):
        print(f"[biwi] Extracting {zpath.name}...", flush=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall(data_dir)
        zpath.unlink(missing_ok=True)
    return data_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v3 model on BIWI wide-angle sequences.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--biwi-dir", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--landmarker-model", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--frame-stride", type=int, default=12)
    parser.add_argument("--max-seqs", type=int, default=24)
    args = parser.parse_args()

    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    data_dir = download_and_extract_biwi(args.biwi_dir)
    config = CanonicalConfig.load()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = YawSiameseRanker.load_artifact(args.artifact_dir, device=device)
    cropper = build_cropper(
        crop_mode=model.config.crop_mode,
        image_size=model.config.image_size,
        crop_margin=config.crop_margin,
        detector_model_path=args.detector_model,
        landmarker_model_path=args.landmarker_model,
    )

    lm_opts = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(args.landmarker_model)),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    pose_lm = mp_vision.FaceLandmarker.create_from_options(lm_opts)

    # Group *_rgb.png by parent sequence folder
    seq_dirs = sorted({p.parent for p in data_dir.rglob("*_rgb.png")})[: args.max_seqs]
    print(
        f"[biwi] Evaluating {len(seq_dirs)} sequences (stride={args.frame_stride})...",
        flush=True,
    )

    seq_reports: list[dict[str, object]] = []
    raw_side_diffs: list[float] = []
    flip_max_diffs: list[float] = []
    non_frontal = 0
    left_cnt = 0
    right_cnt = 0
    half_match = 0
    half_total = 0

    try:
        for sdir in seq_dirs:
            imgs = sorted(sdir.glob("*_rgb.png"))[:: args.frame_stride]
            crops: list[np.ndarray] = []
            yaws: list[float] = []
            for img_path in imgs:
                bgr = cv2.imread(str(img_path))
                if bgr is None:
                    continue
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                mp_img = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)
                )
                res = pose_lm.detect(mp_img)
                if not res.facial_transformation_matrixes:
                    continue
                mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
                yaw, pitch, _roll = rotation_matrix_to_canonical_ypr(mat[:3, :3])
                if abs(yaw) > 45.0 or abs(pitch) > 25.0:
                    continue
                crop = cropper.crop(rgb)
                if crop is None:
                    continue
                crops.append(crop)
                yaws.append(yaw)

            n_l = sum(1 for y in yaws if y <= -5.0)
            n_r = sum(1 for y in yaws if y >= 5.0)
            if len(crops) < 8 or n_l < 3 or n_r < 3:
                continue

            # Score original & flipped in batches
            s_orig_list: list[float] = []
            s_flip_list: list[float] = []
            with torch.no_grad():
                for start in range(0, len(crops), 32):
                    t = rgb_numpy_batch_to_tensor(crops[start : start + 32], device)
                    yt = torch.tensor(yaws[start : start + 32], dtype=torch.float32, device=device)
                    so = model.score_images(t, yt)
                    sf = model.score_images(torch.flip(t, dims=[-1]), -yt)
                    s_orig_list.extend(float(x) for x in so.cpu().tolist())
                    s_flip_list.extend(float(x) for x in sf.cpu().tolist())

            flip_diff = max(abs(a - b) for a, b in zip(s_orig_list, s_flip_list, strict=True))
            flip_max_diffs.append(flip_diff)

            # Restrict yaws to [-30, 30] grid evaluation via smooth_and_decide
            clipped_yaws = [max(-32.5, min(32.5, y)) for y in yaws]
            sc_res = smooth_and_decide(clipped_yaws, s_orig_list, config)
            # Compute raw side diff independently of threshold
            raw_l = [s for y, s in zip(yaws, s_orig_list, strict=True) if y <= -5.0]
            raw_r = [s for y, s in zip(yaws, s_orig_list, strict=True) if y >= 5.0]
            mean_diff = abs(float(np.mean(raw_l)) - float(np.mean(raw_r)))
            raw_side_diffs.append(mean_diff)

            if abs(sc_res.optimal_yaw_deg) >= 5.0:
                non_frontal += 1
            if sc_res.better_side == "left":
                left_cnt += 1
            elif sc_res.better_side == "right":
                right_cnt += 1

            # Temporal half-split consistency (first half vs second half)
            mid = len(crops) // 2
            y1, s1 = clipped_yaws[:mid], s_orig_list[:mid]
            y2, s2 = clipped_yaws[mid:], s_orig_list[mid:]
            ok1 = (
                sum(1 for y in y1 if y <= -5.0) >= 2 and sum(1 for y in y1 if y >= 5.0) >= 2
            )
            ok2 = (
                sum(1 for y in y2 if y <= -5.0) >= 2 and sum(1 for y in y2 if y >= 5.0) >= 2
            )
            h_agree: bool | None = None
            if ok1 and ok2:
                d1 = float(np.mean([s for y, s in zip(y1, s1, strict=True) if y <= -5.0])) - float(
                    np.mean([s for y, s in zip(y1, s1, strict=True) if y >= 5.0])
                )
                d2 = float(np.mean([s for y, s in zip(y2, s2, strict=True) if y <= -5.0])) - float(
                    np.mean([s for y, s in zip(y2, s2, strict=True) if y >= 5.0])
                )
                h_agree = (d1 > 0) == (d2 > 0)
                half_total += 1
                if h_agree:
                    half_match += 1

            seq_reports.append(
                {
                    "seq": sdir.name,
                    "frames": len(crops),
                    "yaw_min": round(min(yaws), 1),
                    "yaw_max": round(max(yaws), 1),
                    "optimal_yaw_deg": sc_res.optimal_yaw_deg,
                    "better_side": sc_res.better_side,
                    "raw_side_mean_diff": round(mean_diff, 5),
                    "half_split_agree": h_agree,
                    "flip_max_diff": round(flip_diff, 7),
                }
            )
    finally:
        if hasattr(pose_lm, "close"):
            pose_lm.close()

    n_seq = len(seq_reports)
    quantiles = (
        {
            "p10": round(float(np.quantile(raw_side_diffs, 0.10)), 5),
            "p25": round(float(np.quantile(raw_side_diffs, 0.25)), 5),
            "p35": round(float(np.quantile(raw_side_diffs, 0.35)), 5),
            "p50": round(float(np.quantile(raw_side_diffs, 0.50)), 5),
            "p75": round(float(np.quantile(raw_side_diffs, 0.75)), 5),
            "p90": round(float(np.quantile(raw_side_diffs, 0.90)), 5),
        }
        if raw_side_diffs
        else {}
    )
    report = {
        "model_version": model.config.model_version,
        "crop_mode": model.config.crop_mode,
        "sequences_evaluated": n_seq,
        "non_frontal_rate": round(non_frontal / n_seq, 4) if n_seq else 0.0,
        "left_ratio": round(left_cnt / n_seq, 4) if n_seq else 0.0,
        "right_ratio": round(right_cnt / n_seq, 4) if n_seq else 0.0,
        "half_split_consistency": {
            "matched": half_match,
            "total": half_total,
            "rate": round(half_match / half_total, 4) if half_total else None,
        },
        "flip_equiv_max_diff": round(max(flip_max_diffs), 8) if flip_max_diffs else None,
        "raw_side_mean_diff_quantiles": quantiles,
        "recommended_min_raw_side_margin": quantiles.get("p35"),
        "sequences": seq_reports,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sequences"}, indent=2))


if __name__ == "__main__":
    main()
