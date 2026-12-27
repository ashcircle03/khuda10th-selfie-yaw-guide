"""Evaluate the live SelfieYawGuide server on celebrity portrait interview videos.

Downloads short <=480p clips into a scratch directory, extracts single-person frames across
the 13 canonical 5-degree yaw buckets via MediaPipe FaceLandmarker, calls the local FastAPI
server for both original and horizontally flipped sequences, and saves visual contact sheets.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import uuid
from pathlib import Path

import cv2
import httpx
import numpy as np
from PIL import Image, ImageDraw

from ml.data.extract_video_yaw import (
    FIVE_DEG_BUCKET_CENTERS,
    assign_bucket,
    rotation_matrix_to_canonical_ypr,
)
from shared.features.face_crop import FaceBox, crop_square_with_padding
from shared.schemas.api_v1 import CanonicalConfig


def download_clip(query_or_url: str, out_mp4: Path, section_end: str = "4:00") -> Path:
    if out_mp4.is_file() and out_mp4.stat().st_size > 100_000:
        return out_mp4
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(Path(out_mp4).parents[0].resolve() / "__unused__"),  # replaced below
    ]
    import shutil

    ytdlp = str(Path(__file__).resolve().parents[1] / ".venv" / "bin" / "yt-dlp")
    cmd = [ytdlp, "--no-playlist"]
    if shutil.which("node"):
        cmd.extend(["--js-runtimes", "node"])
    elif shutil.which("deno"):
        cmd.extend(["--js-runtimes", "deno"])
    cmd.extend(
        [
            "-f",
            "best[height<=480][ext=mp4]/bestvideo[height<=360][ext=mp4]/best[height<=480]",
            "--max-filesize",
            "60M",
            "-o",
            str(out_mp4),
            query_or_url,
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out_mp4.is_file():
        raise RuntimeError(
            f"yt-dlp failed for {query_or_url} (rc={proc.returncode}): "
            f"{(proc.stderr or proc.stdout)[-800:]}"
        )
    return out_mp4


def encode_short_side_jpeg(rgb: np.ndarray, max_short_side: int = 512, quality: int = 85) -> bytes:
    h, w = rgb.shape[:2]
    short = min(h, w)
    if short > max_short_side:
        scale = max_short_side / short
        new_size = (int(round(w * scale)), int(round(h * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def extract_buckets_from_video(
    video_path: Path,
    landmarker_path: Path,
    config: CanonicalConfig,
    frame_stride: int = 4,
    max_processed_frames: int = 2400,
) -> list[dict[str, object]]:
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    options = mp_vision.FaceLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(landmarker_path)),
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
        num_faces=2,
    )
    landmarker = mp_vision.FaceLandmarker.create_from_options(options)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    dt = frame_stride / max(fps, 1.0)
    prev_yaw: float | None = None
    best_by_bucket: dict[float, dict[str, object]] = {}

    frame_idx = 0
    processed = 0
    while processed < max_processed_frames:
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
        result = landmarker.detect(mp_img)
        # Strict single-person filter so interviewers/guests never leak in
        if len(result.face_landmarks) != 1:
            prev_yaw = None
            continue
        if not result.facial_transformation_matrixes or not result.face_blendshapes:
            prev_yaw = None
            continue

        h, w = rgb.shape[:2]
        lms = result.face_landmarks[0]
        xs = [lm.x * w for lm in lms]
        ys = [lm.y * h for lm in lms]
        fw = max(xs) - min(xs)
        fh = max(ys) - min(ys)
        # Require reasonably close-up face (>= 15% of frame height)
        if fh < h * 0.15 or fw < w * 0.08:
            continue

        mat = np.asarray(result.facial_transformation_matrixes[0], dtype=np.float64)
        yaw_deg, pitch_deg, roll_deg = rotation_matrix_to_canonical_ypr(mat[:3, :3])
        ang_vel = 0.0 if prev_yaw is None else abs(yaw_deg - prev_yaw) / dt
        prev_yaw = yaw_deg

        if abs(pitch_deg) > 22.0 or abs(roll_deg) > 20.0:
            continue
        if ang_vel > 60.0:
            continue

        bs = {b.category_name: float(b.score) for b in result.face_blendshapes[0]}
        if (
            bs.get("eyeBlinkLeft", 0.0) >= 0.40
            or bs.get("eyeBlinkRight", 0.0) >= 0.40
            or bs.get("jawOpen", 0.0) >= 0.40
        ):
            continue

        bucket = assign_bucket(yaw_deg, centers=FIVE_DEG_BUCKET_CENTERS, tolerance_deg=2.5)
        if bucket is None:
            continue

        cost = ang_vel * 0.4 + abs(yaw_deg - bucket) + bs.get("jawOpen", 0.0) * 10.0
        if bucket in best_by_bucket and cost >= float(best_by_bucket[bucket]["cost"]):  # type: ignore[arg-type]
            continue

        box = FaceBox(x=int(min(xs)), y=int(min(ys)), w=max(1, int(fw)), h=max(1, int(fh)))
        crop = crop_square_with_padding(rgb, box=box, crop_margin=1.6, image_size=224)
        best_by_bucket[bucket] = {
            "bucket": bucket,
            "yaw_deg": round(yaw_deg, 2),
            "pitch_deg": round(pitch_deg, 2),
            "roll_deg": round(roll_deg, 2),
            "cost": round(cost, 4),
            "rgb_frame": rgb,
            "crop": crop,
            "time_s": round(frame_idx / max(fps, 1.0), 1),
        }

    cap.release()
    return [best_by_bucket[k] for k in sorted(best_by_bucket)]


def call_server(
    url: str,
    api_key: str,
    items: list[dict[str, object]],
    flip: bool = False,
) -> dict[str, object]:
    frames = []
    files = []
    for idx, it in enumerate(items):
        fid = f"f_{idx:02d}"
        yaw = float(it["yaw_deg"])  # type: ignore[arg-type]
        if flip:
            yaw = -yaw
        frames.append(
            {
                "frame_id": fid,
                "yaw_deg": round(yaw, 2),
                "pitch_deg": float(it["pitch_deg"]),  # type: ignore[arg-type]
                "roll_deg": float(it["roll_deg"]),  # type: ignore[arg-type]
                "distance_m": 0.45,
            }
        )
        rgb = it["rgb_frame"]
        assert isinstance(rgb, np.ndarray)
        if flip:
            rgb = np.ascontiguousarray(rgb[:, ::-1, :])
        jpg = encode_short_side_jpeg(rgb, max_short_side=512, quality=85)
        files.append(("images", (f"{fid}.jpg", jpg, "image/jpeg")))

    meta = {
        "session_id": str(uuid.uuid4()),
        "pose_schema_version": "v1",
        "device_model": "celeb_eval",
        "frames": frames,
    }
    multipart = [("metadata", (None, json.dumps(meta), "application/json"))] + files
    resp = httpx.post(url, files=multipart, headers={"X-API-Key": api_key}, timeout=20.0)
    resp.raise_for_status()
    return resp.json()


def make_contact_sheet(
    name: str,
    known_side: str,
    items: list[dict[str, object]],
    resp: dict[str, object],
    out_png: Path,
) -> None:
    tile = 180
    header_h = 82
    curve_h = 110
    cols = max(1, len(items))
    width = max(720, cols * tile)
    canvas = Image.new("RGB", (width, header_h + tile + 38 + curve_h), color=(24, 24, 28))
    draw = ImageDraw.Draw(canvas)

    pred_side = resp["better_side"]
    opt_yaw = resp["optimal_yaw_deg"]
    margin = resp["side_margin"]
    draw.text(
        (16, 14),
        (
            f"{name} | known={known_side} | pred={pred_side} "
            f"| opt_yaw={opt_yaw:+.1f} deg | margin={margin:.3f}"
        ),
        fill=(255, 255, 255),
    )
    draw.text(
        (16, 42),
        (
            f"frames={len(items)}  "
            "(negative yaw = LEFT cheek exposed / positive yaw = RIGHT cheek exposed)"
        ),
        fill=(190, 200, 215),
    )

    for idx, it in enumerate(items):
        x0 = idx * tile
        crop = Image.fromarray(it["crop"], mode="RGB").resize((tile - 6, tile - 6))  # type: ignore[arg-type]
        canvas.paste(crop, (x0 + 3, header_h + 3))
        draw.text(
            (x0 + 8, header_h + tile + 6),
            f"y={it['yaw_deg']:+.1f}  t={it['time_s']}s",
            fill=(235, 235, 235),
        )

    # Simple score curve plot
    pts = resp["yaw_curve"]
    px0, px1 = 40, width - 40
    py_top = header_h + tile + 48
    py_bot = py_top + curve_h - 32
    draw.rectangle((px0, py_top, px1, py_bot), outline=(90, 95, 110))
    coords = []
    for p in pts:
        ydeg = float(p["yaw_deg"])
        sc = float(p["score"])
        x = px0 + (ydeg + 30.0) / 60.0 * (px1 - px0)
        y = py_bot - sc * (py_bot - py_top)
        coords.append((x, y))
    if len(coords) >= 2:
        draw.line(coords, fill=(80, 220, 140), width=3)
    draw.text((px0, py_bot + 6), "-30 (LEFT)", fill=(180, 180, 180))
    draw.text(((px0 + px1) // 2 - 12, py_bot + 6), "0", fill=(180, 180, 180))
    draw.text((px1 - 75, py_bot + 6), "+30 (RIGHT)", fill=(180, 180, 180))

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate live server on celebrity videos.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--known-side", choices=["left", "right", "symmetric"], required=True)
    parser.add_argument("--query", required=True, help="YouTube URL or ytsearch1:... query")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/api/v1/sessions/analyze")
    parser.add_argument("--api-key", default="demo-secret")
    parser.add_argument(
        "--landmarker",
        type=Path,
        default=Path("artifacts/models/face_landmarker.task"),
    )
    args = parser.parse_args()

    config = CanonicalConfig.load()
    video_path = args.out_dir / f"{args.name}.mp4"
    download_clip(args.query, video_path)
    items = extract_buckets_from_video(video_path, args.landmarker, config)

    left_cnt = sum(1 for it in items if float(it["yaw_deg"]) <= -5.0)  # type: ignore[arg-type]
    right_cnt = sum(1 for it in items if float(it["yaw_deg"]) >= 5.0)  # type: ignore[arg-type]
    if left_cnt < 3 or right_cnt < 3 or len(items) < 7:
        print(
            json.dumps(
                {
                    "name": args.name,
                    "known_side": args.known_side,
                    "status": "insufficient_buckets",
                    "total": len(items),
                    "left": left_cnt,
                    "right": right_cnt,
                    "yaws": [it["yaw_deg"] for it in items],
                },
                ensure_ascii=False,
            )
        )
        return

    resp_orig = call_server(args.url, args.api_key, items, flip=False)
    resp_flip = call_server(args.url, args.api_key, items, flip=True)
    sheet_path = args.out_dir / f"{args.name}_sheet.png"
    make_contact_sheet(args.name, args.known_side, items, resp_orig, sheet_path)

    diff = abs(float(resp_orig["optimal_yaw_deg"]) + float(resp_flip["optimal_yaw_deg"]))  # type: ignore[arg-type]
    print(
        json.dumps(
            {
                "name": args.name,
                "known_side": args.known_side,
                "status": "ok",
                "pred_side": resp_orig["better_side"],
                "opt_yaw_deg": resp_orig["optimal_yaw_deg"],
                "flip_opt_yaw_deg": resp_flip["optimal_yaw_deg"],
                "flip_equiv_ok": diff <= 5.0,
                "side_margin": resp_orig["side_margin"],
                "frames": len(items),
                "left": left_cnt,
                "right": right_cnt,
                "sheet": str(sheet_path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
