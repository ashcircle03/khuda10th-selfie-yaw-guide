"""Unified Zero-Shot London Set human blind-vote benchmark & confounder audit."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.stats import binomtest, pearsonr, spearmanr

from ml.data.extract_video_yaw import rotation_matrix_to_canonical_ypr
from shared.features.face_crop import build_cropper
from shared.model.siamese_ranker import YawSiameseRanker, rgb_numpy_batch_to_tensor

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def exact_mcnemar_p(model_ok: Sequence[bool], base_ok: Sequence[bool]) -> float | None:
    """Exact two-sided binomial McNemar p-value on discordant pairs."""
    b = sum(1 for m, v in zip(model_ok, base_ok, strict=True) if m and not v)
    c = sum(1 for m, v in zip(model_ok, base_ok, strict=True) if not m and v)
    n = b + c
    if n == 0:
        return 1.0
    return round(float(binomtest(min(b, c), n, 0.5).pvalue), 6)


def _safe_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float | None:
    if len(x) < 3 or float(np.std(x)) < 1e-12 or float(np.std(y)) < 1e-12:
        return None
    val = pearsonr(x, y)[0] if method == "pearson" else spearmanr(x, y)[0]
    if not math.isfinite(float(val)):
        return None
    return round(float(val), 4)


def center_luminance(rgb: np.ndarray) -> float:
    h, w = rgb.shape[:2]
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    return float(rgb[y0:y1, x0:x1].mean())


def load_london_summary_rows(summary_csv: Path) -> list[dict[str, str]]:
    with summary_csv.open("r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _extract_person_id(path: Path) -> str:
    m = re.match(r"^(\d+)", path.stem)
    return m.group(1).zfill(3) if m else path.stem.split("_")[0]


def _collect_images_by_person(folder: Path) -> dict[str, Path]:
    mapping: dict[str, Path] = {}
    if not folder.is_dir():
        return mapping
    for p in sorted(folder.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        if p.name.startswith(".") or "__MACOSX" in p.parts:
            continue
        mapping[_extract_person_id(p)] = p
    return mapping


def load_london_raw_pairs(
    london_dir: Path,
    summary_rows: list[dict[str, str]],
    landmarker_model: Path,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Load raw (left_cheek_rgb, right_cheek_rgb) matching summary_rows canonically."""
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(landmarker_model)),
        output_facial_transformation_matrixes=True,
        num_faces=1,
        min_face_detection_confidence=0.5,
        min_face_presence_confidence=0.5,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    folders = {
        "neutral": (
            _collect_images_by_person(london_dir / "neutral_left_3quarter"),
            _collect_images_by_person(london_dir / "neutral_right_3quarter"),
        ),
        "smiling": (
            _collect_images_by_person(london_dir / "smiling_left_3quarter"),
            _collect_images_by_person(london_dir / "smiling_right_3quarter"),
        ),
    }

    pairs: list[tuple[np.ndarray, np.ndarray]] = []
    try:
        for row in summary_rows:
            pid = str(row["person_id"]).zfill(3)
            expr = str(row["expression"])
            map_a, map_b = folders[expr]
            bgr_a = cv2.imread(str(map_a[pid]))
            bgr_b = cv2.imread(str(map_b[pid]))
            if bgr_a is None or bgr_b is None:
                raise FileNotFoundError(f"Unreadable London image for {row['pair_id']}")
            rgb_a = cv2.cvtColor(bgr_a, cv2.COLOR_BGR2RGB)
            rgb_b = cv2.cvtColor(bgr_b, cv2.COLOR_BGR2RGB)

            def _yaw(img: np.ndarray, _pair_id: str = row["pair_id"]) -> float:
                mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img))
                res = landmarker.detect(mp_img)
                if not res.facial_transformation_matrixes:
                    raise RuntimeError(f"No face pose for {_pair_id}")
                mat = np.asarray(res.facial_transformation_matrixes[0], dtype=np.float64)
                return rotation_matrix_to_canonical_ypr(mat[:3, :3])[0]

            ya = _yaw(rgb_a)
            yb = _yaw(rgb_b)
            if ya < 0.0 < yb:
                pairs.append((rgb_a, rgb_b))
            elif yb < 0.0 < ya:
                pairs.append((rgb_b, rgb_a))
            else:
                # Fall back to matching closer sign to summary yaw_left_cheek
                target_yl = float(row["yaw_left_cheek"])
                if abs(ya - target_yl) <= abs(yb - target_yl):
                    pairs.append((rgb_a, rgb_b))
                else:
                    pairs.append((rgb_b, rgb_a))
    finally:
        if hasattr(landmarker, "close"):
            landmarker.close()
    return pairs


def evaluate_london_scores(
    summary_rows: list[dict[str, str]],
    scores_left: Sequence[float],
    scores_right: Sequence[float],
    v2_preds_map: dict[str, str] | None = None,
    lum_diffs: Sequence[float] | None = None,
    flip_equiv_max_diff: float | None = None,
    model_name: str = "candidate",
) -> dict[str, object]:
    """Compute exact Zero-Shot London benchmark metrics & confounder diagnostics."""
    n = len(summary_rows)
    if len(scores_left) != n or len(scores_right) != n:
        raise ValueError("Score lengths must match summary_rows")

    diffs = np.array(
        [float(sl) - float(sr) for sl, sr in zip(scores_left, scores_right, strict=True)],
        dtype=np.float64,
    )
    human_y = np.array([float(r["human_y_soft"]) for r in summary_rows], dtype=np.float64)
    yaw_diffs = np.array(
        [
            abs(float(r["yaw_left_cheek"])) - abs(float(r["yaw_right_cheek"]))
            for r in summary_rows
        ],
        dtype=np.float64,
    )

    def _subset(pred_fn, include_mcnemar: bool = False) -> dict[str, object]:
        idxs = [i for i, r in enumerate(summary_rows) if pred_fn(r)]
        dec_idxs = [i for i in idxs if summary_rows[i]["human_majority"] != "tie"]
        matched = 0
        m_flags: list[bool] = []
        v_flags: list[bool] = []
        for i in dec_idxs:
            gt = summary_rows[i]["human_majority"]
            pred_w = "left_cheek" if diffs[i] > 0.0 else "right_cheek"
            ok = pred_w == gt
            if ok:
                matched += 1
            if v2_preds_map is not None:
                v_w = v2_preds_map.get(summary_rows[i]["pair_id"])
                if v_w is not None:
                    m_flags.append(ok)
                    v_flags.append(v_w == gt)
        total = len(dec_idxs)
        lo, hi = wilson_ci(matched, total)
        out: dict[str, object] = {
            "matched": matched,
            "total": total,
            "excluded_tie": len(idxs) - total,
            "acc": round(matched / total, 4) if total > 0 else None,
            "wilson_95_ci": [lo, hi] if total > 0 else None,
            "pearson_r": _safe_corr(diffs[idxs], human_y[idxs], "pearson"),
            "spearman_r": _safe_corr(diffs[idxs], human_y[idxs], "spearman"),
        }
        if include_mcnemar and m_flags:
            out["mcnemar_vs_v2_p"] = exact_mcnemar_p(m_flags, v_flags)
        return out

    # Within-person neutral vs smiling consistency
    by_person: dict[str, dict[str, float]] = {}
    for r, d in zip(summary_rows, diffs, strict=True):
        by_person.setdefault(r["person_id"], {})[r["expression"]] = float(d)
    both = [v for v in by_person.values() if "neutral" in v and "smiling" in v]
    ns_r = (
        _safe_corr(
            np.array([v["neutral"] for v in both]),
            np.array([v["smiling"] for v in both]),
            "pearson",
        )
        if len(both) >= 3
        else None
    )
    ns_same = (
        round(sum(1 for v in both if (v["neutral"] > 0) == (v["smiling"] > 0)) / len(both), 4)
        if both
        else None
    )

    corr_lum = (
        _safe_corr(diffs, np.asarray(lum_diffs, dtype=np.float64), "pearson")
        if lum_diffs is not None
        else None
    )

    return {
        "model_name": model_name,
        "pilot_50": _subset(lambda r: r["batch"] == "pilot", include_mcnemar=True),
        "pilot_ge70": _subset(
            lambda r: r["batch"] == "pilot" and float(r["agreement_rate"]) >= 0.70,
            include_mcnemar=True,
        ),
        "pilot_ge80": _subset(
            lambda r: r["batch"] == "pilot" and float(r["agreement_rate"]) >= 0.80,
            include_mcnemar=False,
        ),
        "all_202": _subset(lambda _r: True, include_mcnemar=True),
        "neutral": _subset(lambda r: r["expression"] == "neutral", include_mcnemar=False),
        "smiling": _subset(lambda r: r["expression"] == "smiling", include_mcnemar=False),
        "confounders": {
            "corr_yaw_diff": _safe_corr(diffs, yaw_diffs, "pearson"),
            "corr_lum_diff": corr_lum,
            "pred_left_rate": round(float((diffs > 0.0).mean()), 4),
            "neutral_smiling_r": ns_r,
            "neutral_smiling_same_winner": ns_same,
            "flip_equiv_max_diff": (
                round(float(flip_equiv_max_diff), 8) if flip_equiv_max_diff is not None else None
            ),
        },
        "raw_diff_quantiles": {
            "p25": round(float(np.quantile(np.abs(diffs), 0.25)), 6),
            "p50": round(float(np.quantile(np.abs(diffs), 0.50)), 6),
            "p75": round(float(np.quantile(np.abs(diffs), 0.75)), 6),
            "p90": round(float(np.quantile(np.abs(diffs), 0.90)), 6),
        },
    }


def load_v2_preds_map(path: Path | None) -> dict[str, str] | None:
    if path is None or not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    return {str(p["pair_id"]): str(p["v2_winner"]) for p in doc["predictions"]}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate any artifact Zero-Shot on London Set.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--london-dir", type=Path, default=Path("data/london"))
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("artifacts/london_votes_export/pairs_summary.csv"),
    )
    parser.add_argument(
        "--v2-preds", type=Path, default=Path("artifacts/london_v2_preds.json")
    )
    parser.add_argument(
        "--detector-model",
        type=Path,
        default=Path("artifacts/models/blaze_face_short_range.tflite"),
    )
    parser.add_argument(
        "--landmarker-model",
        type=Path,
        default=Path("artifacts/models/face_landmarker.task"),
    )
    parser.add_argument("--crop-mode", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--out-json", type=Path, default=None)
    args = parser.parse_args()

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    model = YawSiameseRanker.load_artifact(args.artifact_dir, device=device)
    crop_mode = args.crop_mode or model.config.crop_mode
    cropper = build_cropper(
        crop_mode=crop_mode,
        image_size=model.config.image_size,
        crop_margin=1.35,
        detector_model_path=args.detector_model,
        landmarker_model_path=args.landmarker_model,
    )

    summary_rows = load_london_summary_rows(args.summary_csv)
    raw_pairs = load_london_raw_pairs(args.london_dir, summary_rows, args.landmarker_model)

    crops_l: list[np.ndarray] = []
    crops_r: list[np.ndarray] = []
    lum_diffs: list[float] = []
    yaws_l: list[float] = []
    yaws_r: list[float] = []
    kept_rows: list[dict[str, str]] = []
    for row, (rgb_l, rgb_r) in zip(summary_rows, raw_pairs, strict=True):
        cl = cropper.crop(rgb_l)
        cr = cropper.crop(rgb_r)
        if cl is None or cr is None:
            continue
        crops_l.append(cl)
        crops_r.append(cr)
        lum_diffs.append(center_luminance(cl) - center_luminance(cr))
        yaws_l.append(float(row["yaw_left_cheek"]))
        yaws_r.append(float(row["yaw_right_cheek"]))
        kept_rows.append(row)

    sl_all: list[float] = []
    sr_all: list[float] = []
    sl_flip: list[float] = []
    with torch.no_grad():
        for start in range(0, len(crops_l), args.batch_size):
            tl = rgb_numpy_batch_to_tensor(crops_l[start : start + args.batch_size], device)
            tr = rgb_numpy_batch_to_tensor(crops_r[start : start + args.batch_size], device)
            yl = torch.tensor(
                yaws_l[start : start + args.batch_size], dtype=torch.float32, device=device
            )
            yr = torch.tensor(
                yaws_r[start : start + args.batch_size], dtype=torch.float32, device=device
            )
            sl = model.score_images(tl, yl)
            sr = model.score_images(tr, yr)
            slf = model.score_images(torch.flip(tl, dims=[-1]), -yl)
            sl_all.extend(float(x) for x in sl.cpu().tolist())
            sr_all.extend(float(x) for x in sr.cpu().tolist())
            sl_flip.extend(float(x) for x in slf.cpu().tolist())

    flip_max = max(abs(a - b) for a, b in zip(sl_all, sl_flip, strict=True)) if sl_all else 0.0
    v2_map = load_v2_preds_map(args.v2_preds)
    report = evaluate_london_scores(
        kept_rows,
        sl_all,
        sr_all,
        v2_preds_map=v2_map,
        lum_diffs=lum_diffs,
        flip_equiv_max_diff=flip_max,
        model_name=f"{model.config.model_version}|{crop_mode}",
    )
    report["dropped_pairs"] = len(summary_rows) - len(kept_rows)
    out_text = json.dumps(report, indent=2, ensure_ascii=False)
    print(out_text)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(out_text, encoding="utf-8")


if __name__ == "__main__":
    main()
