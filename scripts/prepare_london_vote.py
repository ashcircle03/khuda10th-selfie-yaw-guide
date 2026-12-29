"""Download Face Research Lab London Set (CC BY 4.0), extract BlazeFace 3/4 symmetric pairs,
build blind web voting manifest (web_vote/public/pairs.json), and score with local v2 ranker
(artifacts/london_v2_preds.json).

Source: DeBruine, L. & Jones, B. (2017). Face Research Lab London Set.
DOI: https://doi.org/10.6084/m9.figshare.5047666 (CC BY 4.0)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ml.data.extract_video_yaw import rotation_matrix_to_canonical_ypr  # noqa: E402
from shared.features.face_crop import FaceCropper, MediaPipeTasksFaceDetector  # noqa: E402
from shared.model.siamese_ranker import YawSiameseRanker, rgb_numpy_batch_to_tensor  # noqa: E402

FIGSHARE_ARTICLE_URL = "https://api.figshare.com/v2/articles/5047666"
TARGET_FILES = {
    "london_faces_info.csv",
    "neutral_left_3quarter.zip",
    "neutral_right_3quarter.zip",
    "smiling_left_3quarter.zip",
    "smiling_right_3quarter.zip",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def _md5_file(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_london_subset(data_dir: Path) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    meta = json.loads(urllib.request.urlopen(FIGSHARE_ARTICLE_URL, timeout=30).read().decode())
    found = set()
    for f in meta["files"]:
        name = str(f["name"])
        if name not in TARGET_FILES:
            continue
        found.add(name)
        dest = data_dir / name
        expected_md5 = str(f["computed_md5"])
        if not dest.exists() or _md5_file(dest) != expected_md5:
            print(f"[download] {name} ({f['size'] / 1e6:.2f} MB)...", flush=True)
            urllib.request.urlretrieve(str(f["download_url"]), dest)
        actual_md5 = _md5_file(dest)
        if actual_md5 != expected_md5:
            raise OSError(f"MD5 mismatch for {name}: expected {expected_md5}, got {actual_md5}")
        if dest.suffix == ".zip":
            extract_dir = data_dir / dest.stem
            if not extract_dir.exists() or not any(extract_dir.rglob("*.jpg")):
                print(f"[extract] {name} -> {extract_dir}", flush=True)
                extract_dir.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(dest) as z:
                    z.extractall(extract_dir)
    missing = TARGET_FILES - found
    if missing:
        raise RuntimeError(f"Missing expected files on Figshare: {sorted(missing)}")


def _extract_person_id(path: Path) -> str:
    # Typical London Set filenames: 001_03.jpg, 001_05.jpg, 001_08.jpg etc.
    m = re.match(r"^(\d+)", path.stem)
    if m:
        return m.group(1).zfill(3)
    return path.stem.split("_")[0]


def _collect_images_by_person(folder: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        pid = _extract_person_id(p)
        mapping[pid] = p
    return mapping


def _create_landmarker(model_path: Path):
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(model_path)),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    return mp, mp_vision.FaceLandmarker.create_from_options(options)


def _measure_pose(mp, landmarker, rgb: np.ndarray) -> tuple[float, float, float] | None:
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    res = landmarker.detect(mp_image)
    if not res.facial_transformation_matrixes:
        return None
    mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
    if mat.shape != (4, 4):
        return None
    return rotation_matrix_to_canonical_ypr(mat[:3, :3])


def _select_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare London Set blind voting web assets.")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "london")
    parser.add_argument("--out-public", type=Path, default=ROOT / "web_vote" / "public")
    parser.add_argument(
        "--out-preds", type=Path, default=ROOT / "artifacts" / "london_v2_preds.json"
    )
    parser.add_argument("--artifact-dir", type=Path, default=ROOT / "artifacts" / "runs" / "v1")
    parser.add_argument(
        "--detector-model",
        type=Path,
        default=ROOT / "artifacts" / "models" / "blaze_face_short_range.tflite",
    )
    parser.add_argument(
        "--landmarker-model",
        type=Path,
        default=ROOT / "artifacts" / "models" / "face_landmarker.task",
    )
    parser.add_argument("--pilot-count", type=int, default=50)
    parser.add_argument("--crop-size", type=int, default=384)
    parser.add_argument("--model-size", type=int, default=224)
    parser.add_argument("--jpeg-quality", type=int, default=88)
    parser.add_argument("--max-abs-yaw-diff", type=float, default=12.0)
    parser.add_argument("--min-abs-yaw", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    download_london_subset(args.data_dir)

    mp, landmarker = _create_landmarker(args.landmarker_model)
    detector = MediaPipeTasksFaceDetector(args.detector_model)
    cropper_web = FaceCropper(backend=detector, crop_margin=1.35, image_size=args.crop_size)
    cropper_model = FaceCropper(backend=detector, crop_margin=1.35, image_size=args.model_size)

    images_out = args.out_public / "images"
    images_out.mkdir(parents=True, exist_ok=True)
    for old_img in images_out.glob("*.jpg"):
        old_img.unlink()

    valid_pairs: list[dict[str, object]] = []
    model_inputs: list[tuple[np.ndarray, float, np.ndarray, float]] = []
    dropped_reasons: dict[str, int] = defaultdict(int)
    file_vs_yaw_stats: dict[str, int] = defaultdict(int)

    for expr, dir_a_name, dir_b_name in [
        ("neutral", "neutral_left_3quarter", "neutral_right_3quarter"),
        ("smiling", "smiling_left_3quarter", "smiling_right_3quarter"),
    ]:
        map_a = _collect_images_by_person(args.data_dir / dir_a_name)
        map_b = _collect_images_by_person(args.data_dir / dir_b_name)
        common_ids = sorted(set(map_a) & set(map_b))
        print(f"[{expr}] matched person IDs: {len(common_ids)}", flush=True)

        for pid in common_ids:
            path_a, path_b = map_a[pid], map_b[pid]
            bgr_a = cv2.imread(str(path_a))
            bgr_b = cv2.imread(str(path_b))
            if bgr_a is None or bgr_b is None:
                dropped_reasons["unreadable"] += 1
                continue
            rgb_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            rgb_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)

            pose_a = _measure_pose(mp, landmarker, rgb_a)
            pose_b = _measure_pose(mp, landmarker, rgb_b)
            if pose_a is None or pose_b is None:
                dropped_reasons["no_landmarker_pose"] += 1
                continue

            yaw_a, pitch_a, roll_a = pose_a
            yaw_b, pitch_b, roll_b = pose_b

            # Assign canonical left_cheek (yaw < 0) vs right_cheek (yaw > 0) strictly by yaw sign.
            if yaw_a < -args.min_abs_yaw and yaw_b > args.min_abs_yaw:
                file_vs_yaw_stats["left_3quarter_has_neg_yaw"] += 1
                left_rgb, right_rgb = rgb_a, rgb_b
                left_pose, right_pose = (yaw_a, pitch_a, roll_a), (yaw_b, pitch_b, roll_b)
                left_src, right_src = path_a.name, path_b.name
            elif yaw_b < -args.min_abs_yaw and yaw_a > args.min_abs_yaw:
                file_vs_yaw_stats["right_3quarter_has_neg_yaw"] += 1
                left_rgb, right_rgb = rgb_b, rgb_a
                left_pose, right_pose = (yaw_b, pitch_b, roll_b), (yaw_a, pitch_a, roll_a)
                left_src, right_src = path_b.name, path_a.name
            else:
                dropped_reasons["invalid_yaw_sign_or_small_yaw"] += 1
                continue

            yaw_l, yaw_r = left_pose[0], right_pose[0]
            if abs(abs(yaw_l) - abs(yaw_r)) > args.max_abs_yaw_diff:
                dropped_reasons["yaw_asymmetry_gt_12"] += 1
                continue

            crop_l_web = cropper_web.crop(left_rgb)
            crop_r_web = cropper_web.crop(right_rgb)
            crop_l_mod = cropper_model.crop(left_rgb)
            crop_r_mod = cropper_model.crop(right_rgb)
            if crop_l_web is None or crop_r_web is None or crop_l_mod is None or crop_r_mod is None:
                dropped_reasons["no_blazeface_crop"] += 1
                continue

            pair_id = f"london_{pid}_{expr}"
            out_l = images_out / f"{pair_id}_L.jpg"
            out_r = images_out / f"{pair_id}_R.jpg"
            cv2.imwrite(
                str(out_l),
                cv2.cvtColor(crop_l_web, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
            )
            cv2.imwrite(
                str(out_r),
                cv2.cvtColor(crop_r_web, cv2.COLOR_RGB2BGR),
                [cv2.IMWRITE_JPEG_QUALITY, args.jpeg_quality],
            )

            valid_pairs.append(
                {
                    "pair_id": pair_id,
                    "person_id": pid,
                    "expression": expr,
                    "img_left_cheek": f"images/{pair_id}_L.jpg",
                    "img_right_cheek": f"images/{pair_id}_R.jpg",
                    "yaw_left_cheek": round(yaw_l, 2),
                    "yaw_right_cheek": round(yaw_r, 2),
                    "pitch_left": round(left_pose[1], 2),
                    "pitch_right": round(right_pose[1], 2),
                    "src_left": left_src,
                    "src_right": right_src,
                }
            )
            model_inputs.append((crop_l_mod, yaw_l, crop_r_mod, yaw_r))

    if not valid_pairs:
        raise RuntimeError("No valid symmetric pairs extracted from London Set.")

    # Deterministic batch split: 50 unique persons' neutral pairs (smiling fallback) -> pilot
    rng = random.Random(args.seed)
    person_ids = sorted({str(p["person_id"]) for p in valid_pairs})
    rng.shuffle(person_ids)

    by_person: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for p in valid_pairs:
        by_person[str(p["person_id"])][str(p["expression"])] = p

    pilot_pair_ids: set[str] = set()
    for pid in person_ids:
        if len(pilot_pair_ids) >= args.pilot_count:
            break
        chosen = by_person[pid].get("neutral") or by_person[pid].get("smiling")
        if chosen is not None:
            pilot_pair_ids.add(str(chosen["pair_id"]))

    for p in valid_pairs:
        p["batch"] = "pilot" if str(p["pair_id"]) in pilot_pair_ids else "main"

    # Score all pairs with trained v2 ranker
    device = _select_device()
    print(f"[score] loading v2 ranker from {args.artifact_dir} on {device}...", flush=True)
    model = YawSiameseRanker.load_artifact(args.artifact_dir, device=device)

    scores_l: list[float] = []
    scores_r: list[float] = []
    batch_size = 16
    with torch.no_grad():
        for start in range(0, len(model_inputs), batch_size):
            chunk = model_inputs[start : start + batch_size]
            imgs_l = [c[0] for c in chunk]
            yaws_l = [c[1] for c in chunk]
            imgs_r = [c[2] for c in chunk]
            yaws_r = [c[3] for c in chunk]
            tl = rgb_numpy_batch_to_tensor(imgs_l, device=device)
            tr = rgb_numpy_batch_to_tensor(imgs_r, device=device)
            yl = torch.tensor(yaws_l, dtype=torch.float32, device=device)
            yr = torch.tensor(yaws_r, dtype=torch.float32, device=device)
            sl = model.score_images(tl, yl).cpu().tolist()
            sr = model.score_images(tr, yr).cpu().tolist()
            scores_l.extend(float(x) for x in sl)
            scores_r.extend(float(x) for x in sr)

    # Write blind public manifest (NO yaw_deg, NO person_id, NO predictions)
    public_pairs = [
        {
            "pair_id": p["pair_id"],
            "batch": p["batch"],
            "expression": p["expression"],
            "img_left_cheek": p["img_left_cheek"],
            "img_right_cheek": p["img_right_cheek"],
        }
        for p in valid_pairs
    ]
    manifest = {
        "dataset": "Face Research Lab London Set (DeBruine & Jones, 2017, CC BY 4.0)",
        "version": "london_v1",
        "pilot_count": sum(1 for p in public_pairs if p["batch"] == "pilot"),
        "main_count": sum(1 for p in public_pairs if p["batch"] == "main"),
        "total_count": len(public_pairs),
        "pairs": public_pairs,
    }
    args.out_public.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_public / "pairs.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    # Write private prediction key for post-vote evaluation
    pred_rows = []
    for p, sl, sr in zip(valid_pairs, scores_l, scores_r, strict=True):
        diff = sl - sr
        pred_rows.append(
            {
                "pair_id": p["pair_id"],
                "person_id": p["person_id"],
                "expression": p["expression"],
                "batch": p["batch"],
                "yaw_left_cheek": p["yaw_left_cheek"],
                "yaw_right_cheek": p["yaw_right_cheek"],
                "score_left_cheek": round(sl, 6),
                "score_right_cheek": round(sr, 6),
                "diff_left_minus_right": round(diff, 6),
                "v2_winner": "left_cheek" if diff > 0 else "right_cheek",
            }
        )

    args.out_preds.parent.mkdir(parents=True, exist_ok=True)
    preds_doc = {
        "model_version": model.config.model_version,
        "artifact_dir": str(args.artifact_dir),
        "total_pairs": len(pred_rows),
        "v2_left_cheek_count": sum(1 for r in pred_rows if r["v2_winner"] == "left_cheek"),
        "v2_right_cheek_count": sum(1 for r in pred_rows if r["v2_winner"] == "right_cheek"),
        "predictions": pred_rows,
    }
    args.out_preds.write_text(json.dumps(preds_doc, indent=2, ensure_ascii=False), encoding="utf-8")

    yaws_all_l = [float(p["yaw_left_cheek"]) for p in valid_pairs]
    yaws_all_r = [float(p["yaw_right_cheek"]) for p in valid_pairs]
    total_img_bytes = sum(f.stat().st_size for f in images_out.glob("*.jpg"))
    print("\n=== LONDON SET PREP SUMMARY ===")
    print(
        f"valid_pairs: {len(valid_pairs)} "
        f"(pilot={manifest['pilot_count']}, main={manifest['main_count']})"
    )
    print(f"unique_persons: {len(person_ids)}")
    print(f"dropped: {dict(dropped_reasons)}")
    print(f"filename_vs_yaw: {dict(file_vs_yaw_stats)}")
    print(
        f"yaw_left_cheek:  mean={statistics.mean(yaws_all_l):.2f}°, "
        f"median={statistics.median(yaws_all_l):.2f}°"
    )
    print(
        f"yaw_right_cheek: mean={statistics.mean(yaws_all_r):.2f}°, "
        f"median={statistics.median(yaws_all_r):.2f}°"
    )
    print(
        f"v2_winner_counts: left_cheek={preds_doc['v2_left_cheek_count']}, "
        f"right_cheek={preds_doc['v2_right_cheek_count']}"
    )
    n_imgs = len(list(images_out.glob("*.jpg")))
    print(f"public_images_total: {total_img_bytes / 1e6:.2f} MB ({n_imgs} files)")
    print(f"manifest: {manifest_path}")
    print(f"preds_key: {args.out_preds}")


if __name__ == "__main__":
    main()
