"""Verify trained YawSiameseRanker artifact + real MediaPipe detector via FastAPI & RTX 3090."""

from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import time
import uuid
from collections import defaultdict
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

from server.predictor import YawInferencePredictor
from shared.features.face_crop import FaceCropper, MediaPipeTasksFaceDetector, build_cropper
from shared.model.siamese_ranker import YawSiameseRanker
from shared.schemas.api_v1 import AnalyzeRequestMetadata, CanonicalConfig, FrameMetadata


def _encode_jpeg(rgb: np.ndarray, quality: int = 88) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(rgb, mode="RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _select_sample_identity(
    splits_path: Path,
    cropper: FaceCropper,
    config: CanonicalConfig,
) -> tuple[str, list[dict[str, object]], dict[str, bytes], dict[str, bytes]]:
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    test_ids = set(data["test"])
    by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in data["records"]:
        by_id[str(rec["identity_id"])].append(rec)

    # Prefer unseen test identities, fall back to any identity with >= 6 valid left/right crops
    ordered_ids = sorted(test_ids) + sorted(set(by_id.keys()) - test_ids)
    best: tuple[int, str, list[dict[str, object]], dict[str, bytes], dict[str, bytes]] | None = None

    for pid in ordered_ids:
        recs = sorted(by_id.get(pid, []), key=lambda r: float(r["yaw_deg"]))  # type: ignore[arg-type]
        if len(recs) < config.min_total_frames:
            continue
        frames_meta: list[dict[str, object]] = []
        orig_imgs: dict[str, bytes] = {}
        flip_imgs: dict[str, bytes] = {}
        left_cnt = 0
        right_cnt = 0
        for idx, rec in enumerate(recs):
            p = Path(str(rec["crop_path"]))
            if not p.is_file():
                continue
            rgb = np.asarray(Image.open(p).convert("RGB"))
            # Add light padding margin so short-range BlazeFace detects cropped portraits reliably
            padded = np.pad(rgb, ((48, 48), (48, 48), (0, 0)), mode="constant", constant_values=0)
            if cropper.crop(padded) is None:
                continue
            yaw = float(rec["yaw_deg"])  # type: ignore[arg-type]
            if yaw <= config.left_yaw_max_deg:
                left_cnt += 1
            if yaw >= config.right_yaw_min_deg:
                right_cnt += 1
            fid = f"f_{idx:02d}"
            frames_meta.append(
                {
                    "frame_id": fid,
                    "yaw_deg": yaw,
                    "pitch_deg": float(rec.get("pitch_deg", 0.0)),  # type: ignore[arg-type]
                    "roll_deg": float(rec.get("roll_deg", 0.0)),  # type: ignore[arg-type]
                    "distance_m": 0.45,
                }
            )
            orig_imgs[fid] = _encode_jpeg(padded)
            flip_imgs[fid] = _encode_jpeg(np.ascontiguousarray(padded[:, ::-1, :]))

        if (
            len(frames_meta) >= config.min_total_frames
            and left_cnt >= config.min_left_frames
            and right_cnt >= config.min_right_frames
        ):
            if best is None or len(frames_meta) > best[0]:
                best = (len(frames_meta), pid, frames_meta, orig_imgs, flip_imgs)
                if len(frames_meta) >= 9:
                    break

    if best is None:
        raise RuntimeError("No identity with sufficient BlazeFace-detected left/right crops found.")
    _, pid, frames_meta, orig_imgs, flip_imgs = best
    return pid, frames_meta, orig_imgs, flip_imgs


def _build_multipart_files(metadata: dict[str, object], images: dict[str, bytes]):
    files = [("metadata", (None, json.dumps(metadata), "application/json"))]
    for fid, raw in images.items():
        files.append(("images", (f"{fid}.jpg", raw, "image/jpeg")))
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify trained ranker + real FastAPI latency.")
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--landmarker-model", type=Path, default=None)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--runs", type=int, default=30)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--api-key", type=str, default="verify-local-key")
    args = parser.parse_args()

    config = CanonicalConfig.load()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YawSiameseRanker.load_artifact(args.artifact_dir, device=device)
    cropper = build_cropper(
        crop_mode=model.config.crop_mode,
        image_size=model.config.image_size,
        crop_margin=config.crop_margin,
        detector_model_path=args.detector_model,
        landmarker_model_path=args.landmarker_model,
    )
    det_cropper = FaceCropper(
        backend=MediaPipeTasksFaceDetector(args.detector_model),
        crop_margin=config.crop_margin,
        image_size=config.image_size,
    )
    pid, frames_meta, orig_imgs, flip_imgs = _select_sample_identity(
        args.splits, det_cropper, config
    )

    predictor = YawInferencePredictor(model=model, cropper=cropper, config=config, device=device)
    meta_orig = AnalyzeRequestMetadata(
        session_id=uuid.uuid4(),
        pose_schema_version=config.pose_schema_version,
        device_model="verify_script",
        frames=[FrameMetadata.model_validate(f) for f in frames_meta],
    )
    meta_flip = AnalyzeRequestMetadata(
        session_id=uuid.uuid4(),
        pose_schema_version=config.pose_schema_version,
        device_model="verify_script",
        frames=[
            FrameMetadata.model_validate(dict(f, yaw_deg=-float(f["yaw_deg"])))  # type: ignore[arg-type]
            for f in frames_meta
        ],
    )

    out_orig = predictor.analyze(meta_orig, orig_imgs)
    out_flip = predictor.analyze(meta_flip, flip_imgs)
    orig_yaw = out_orig.response.optimal_yaw_deg
    flip_yaw = out_flip.response.optimal_yaw_deg
    flip_equiv_diff = abs(orig_yaw + flip_yaw)
    flip_equiv_ok = flip_equiv_diff <= 5.0

    # Release GPU memory before spawning uvicorn subprocess
    del predictor, model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    env = dict(os.environ)
    env["RANKER_ARTIFACT_DIR"] = str(args.artifact_dir.resolve())
    env["MEDIAPIPE_DETECTOR_MODEL_PATH"] = str(args.detector_model.resolve())
    if args.landmarker_model is not None:
        env["MEDIAPIPE_LANDMARKER_MODEL_PATH"] = str(args.landmarker_model.resolve())
    env["API_KEY"] = args.api_key

    base_url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "server.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(args.port),
            "--log-level",
            "warning",
        ],
        env=env,
    )
    try:
        headers = {"X-API-Key": args.api_key}
        ready = False
        with httpx.Client(timeout=10.0) as client:
            for _ in range(90):
                try:
                    hr = client.get(f"{base_url}/health")
                    if hr.status_code == 200:
                        ready = True
                        break
                except httpx.RequestError:
                    pass
                if proc.poll() is not None:
                    raise RuntimeError(f"uvicorn exited prematurely with code {proc.returncode}")
                time.sleep(1.0)
            if not ready:
                raise RuntimeError("uvicorn failed to become ready within 90s")

            for _ in range(args.warmup):
                m = {
                    "session_id": str(uuid.uuid4()),
                    "pose_schema_version": config.pose_schema_version,
                    "device_model": "verify_script",
                    "frames": frames_meta,
                }
                r = client.post(
                    f"{base_url}/api/v1/sessions/analyze",
                    files=_build_multipart_files(m, orig_imgs),
                    headers=headers,
                )
                r.raise_for_status()

            e2e_ms: list[float] = []
            srv_ms: list[float] = []
            infer_ms: list[float] = []
            decode_ms: list[float] = []
            for _ in range(args.runs):
                m = {
                    "session_id": str(uuid.uuid4()),
                    "pose_schema_version": config.pose_schema_version,
                    "device_model": "verify_script",
                    "frames": frames_meta,
                }
                t0 = time.perf_counter()
                r = client.post(
                    f"{base_url}/api/v1/sessions/analyze",
                    files=_build_multipart_files(m, orig_imgs),
                    headers=headers,
                )
                elapsed = (time.perf_counter() - t0) * 1000.0
                r.raise_for_status()
                timings = r.json()["timings_ms"]
                e2e_ms.append(elapsed)
                srv_ms.append(float(timings["total"]))
                decode_ms.append(float(timings["decode"]))
                infer_ms.append(float(timings["infer"]))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

    result = {
        "device": device,
        "sample_identity_id": pid,
        "num_frames": len(frames_meta),
        "orig_optimal_yaw_deg": orig_yaw,
        "flip_optimal_yaw_deg": flip_yaw,
        "flip_equiv_diff_deg": round(flip_equiv_diff, 4),
        "flip_equiv_ok": flip_equiv_ok,
        "better_side": out_orig.response.better_side,
        "side_margin": out_orig.response.side_margin,
        "runs": args.runs,
        "e2e_p50_ms": round(float(np.percentile(e2e_ms, 50)), 1),
        "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 1),
        "server_p50_ms": round(float(np.percentile(srv_ms, 50)), 1),
        "server_p95_ms": round(float(np.percentile(srv_ms, 95)), 1),
        "decode_p50_ms": round(float(np.percentile(decode_ms, 50)), 1),
        "infer_p50_ms": round(float(np.percentile(infer_ms, 50)), 1),
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    if not flip_equiv_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
