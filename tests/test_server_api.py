"""Integration tests for FastAPI server: status codes, <=2MB guard, zero tmp files, scalar logs."""

from __future__ import annotations

import json
import logging
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from server.app import create_app
from server.predictor import YawInferencePredictor
from shared.schemas.api_v1 import CanonicalConfig
from tests.conftest import make_synthetic_jpeg


def _build_files(metadata: dict[str, object], images: dict[str, bytes]):
    files = [("metadata", (None, json.dumps(metadata), "application/json"))]
    for fid, raw in images.items():
        files.append(("images", (f"{fid}.jpg", raw, "image/jpeg")))
    return files


def test_health_and_happy_path_analyze(
    mock_predictor: YawInferencePredictor,
    canonical_config: CanonicalConfig,
    sample_scan_payload: tuple[dict[str, object], dict[str, bytes]],
) -> None:
    app = create_app(predictor=mock_predictor, config=canonical_config, api_key="secret123")
    client = TestClient(app)

    h = client.get("/health")
    assert h.status_code == 200
    assert h.json()["status"] == "ok"

    meta, imgs = sample_scan_payload
    resp = client.post(
        "/api/v1/sessions/analyze",
        files=_build_files(meta, imgs),
        headers={"X-API-Key": "secret123"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["better_side"] in ("left", "right", "symmetric")
    assert len(body["yaw_curve"]) == 25


def test_auth_401_and_missing_model_503(
    mock_predictor: YawInferencePredictor,
    canonical_config: CanonicalConfig,
    sample_scan_payload: tuple[dict[str, object], dict[str, bytes]],
) -> None:
    meta, imgs = sample_scan_payload
    app_auth = create_app(predictor=mock_predictor, config=canonical_config, api_key="topsecret")
    c_auth = TestClient(app_auth)
    r401 = c_auth.post(
        "/api/v1/sessions/analyze",
        files=_build_files(meta, imgs),
        headers={"X-API-Key": "wrong"},
    )
    assert r401.status_code == 401

    app_unloaded = create_app(predictor=None, config=canonical_config, api_key="")
    c_unloaded = TestClient(app_unloaded)
    assert c_unloaded.get("/health").status_code == 503
    resp_unloaded = c_unloaded.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs))
    assert resp_unloaded.status_code == 503


def test_400_bad_json_and_mismatched_filenames_and_422_insufficient_faces(
    mock_predictor: YawInferencePredictor,
    canonical_config: CanonicalConfig,
    sample_scan_payload: tuple[dict[str, object], dict[str, bytes]],
) -> None:
    app = create_app(predictor=mock_predictor, config=canonical_config, api_key="")
    client = TestClient(app)
    meta, imgs = sample_scan_payload

    # Malformed JSON -> 400
    r_bad_json = client.post(
        "/api/v1/sessions/analyze",
        files=[("metadata", (None, "{not-json", "application/json"))],
    )
    assert r_bad_json.status_code == 400

    # Missing image filename -> 400
    imgs_missing = dict(imgs)
    imgs_missing.pop("f_00")
    r_missing = client.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs_missing))
    assert r_missing.status_code == 400

    # Corrupt JPEG -> 400
    imgs_corrupt = dict(imgs)
    imgs_corrupt["f_00"] = b"not-a-valid-jpeg"
    r_corrupt = client.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs_corrupt))
    assert r_corrupt.status_code == 400

    # All dark images -> face detector drops all -> 422
    imgs_dark = {fid: make_synthetic_jpeg(0.0, brightness=2) for fid in imgs}
    r_dark = client.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs_dark))
    assert r_dark.status_code == 422


def test_privacy_and_limits_413_zero_temp_files_and_no_pii_logs(
    mock_predictor: YawInferencePredictor,
    canonical_config: CanonicalConfig,
    sample_scan_payload: tuple[dict[str, object], dict[str, bytes]],
    caplog,
) -> None:
    app = create_app(predictor=mock_predictor, config=canonical_config, api_key="")
    client = TestClient(app)

    # >2MB payload blocked by ASGI middleware -> 413
    oversized = b"x" * (canonical_config.max_payload_bytes + 4096)
    r413 = client.post(
        "/api/v1/sessions/analyze",
        content=oversized,
        headers={"Content-Type": "multipart/form-data; boundary=abc"},
    )
    assert r413.status_code == 413

    # Verify zero leftover temp files in tempdir and strictly scalar logs
    tmp_dir = Path(tempfile.gettempdir())
    before = set(tmp_dir.iterdir())
    meta, imgs = sample_scan_payload
    with caplog.at_level(logging.INFO, logger="selfie_yaw_server"):
        resp = client.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs))
    after = set(tmp_dir.iterdir())
    assert resp.status_code == 200
    assert after == before

    assert len(caplog.records) >= 1
    logged = json.loads(caplog.records[-1].message)
    assert set(logged.keys()) == {
        "session_id",
        "upload_bytes",
        "valid_frames",
        "decode_ms",
        "infer_ms",
        "total_ms",
        "http_status",
    }


def test_image_only_predictor_and_unknown_backbone_error(
    canonical_config: CanonicalConfig,
    sample_scan_payload: tuple[dict[str, object], dict[str, bytes]],
) -> None:
    import pytest

    from shared.features.face_crop import FaceBox, FaceCropper
    from shared.model.siamese_ranker import YawSiameseRanker, build_backbone
    from shared.schemas.api_v1 import RankerConfig
    from tests.conftest import DeterministicMockBackbone

    with pytest.raises(ValueError, match="Unsupported backbone_type"):
        build_backbone("unknown_bb", "foo/bar")

    cfg = RankerConfig(
        model_version="v3_image_only_api_test",
        mode="image_only",
        embed_dim=16,
        head_hidden_dim=0,
    )
    model = YawSiameseRanker(config=cfg, backbone=DeterministicMockBackbone(embed_dim=16))

    class _FullBoxBackend:
        def detect_largest_face(self, rgb_image):
            h, w = rgb_image.shape[:2]
            return FaceBox(x=0, y=0, w=w, h=h)

    cropper = FaceCropper(backend=_FullBoxBackend(), crop_margin=1.0, image_size=224)
    predictor = YawInferencePredictor(model=model, cropper=cropper, config=canonical_config)
    app = create_app(predictor=predictor, config=canonical_config, api_key="")
    client = TestClient(app)

    meta, imgs = sample_scan_payload
    resp = client.post("/api/v1/sessions/analyze", files=_build_files(meta, imgs))
    assert resp.status_code == 200
    body = resp.json()
    assert body["model_version"] == "v3_image_only_api_test"
    assert body["better_side"] in ("left", "right", "symmetric")
