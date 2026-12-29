"""RTX 3090 FastAPI server: ASGI <=2MB guard, in-memory Multipart parsing, scalar logging."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import torch
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError
from python_multipart.multipart import MultipartParser, parse_options_header
from starlette.concurrency import run_in_threadpool
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from server.predictor import (
    CorruptImageError,
    InsufficientValidFramesError,
    YawInferencePredictor,
)
from shared.features.face_crop import build_cropper
from shared.model.siamese_ranker import YawSiameseRanker
from shared.schemas.api_v1 import (
    AnalyzeRequestMetadata,
    AnalyzeResponse,
    CanonicalConfig,
    HealthResponse,
)

logger = logging.getLogger("selfie_yaw_server")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


class MaxBodySizeMiddleware:
    """ASGI middleware rejecting >max_bytes BEFORE Multipart parsing or disk spooling."""

    def __init__(self, app: ASGIApp, max_bytes: int) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers", []))
        content_length_raw = headers.get(b"content-length")
        if content_length_raw is not None:
            try:
                if int(content_length_raw.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": f"Payload exceeds {self.max_bytes} bytes limit"},
                    )
                    await resp(scope, receive, send)
                    return
            except ValueError:
                pass

        received_bytes = 0
        too_large = False

        async def limited_receive() -> Message:
            nonlocal received_bytes, too_large
            message = await receive()
            if message["type"] == "http.request":
                body_chunk = message.get("body", b"")
                received_bytes += len(body_chunk)
                if received_bytes > self.max_bytes:
                    too_large = True
                    raise _PayloadTooLargeError()
            return message

        try:
            await self.app(scope, limited_receive, send)
        except _PayloadTooLargeError:
            resp = JSONResponse(
                status_code=413,
                content={"detail": f"Payload exceeds {self.max_bytes} bytes limit"},
            )
            await resp(scope, receive, send)


class _PayloadTooLargeError(Exception):
    pass


def parse_multipart_in_memory(
    body: bytes,
    content_type: str,
) -> tuple[str | None, dict[str, bytes]]:
    """Parse multipart/form-data strictly in RAM (zero SpooledTemporaryFile / zero /tmp writes)."""
    media_type, params = parse_options_header(content_type.encode("latin-1"))
    if media_type != b"multipart/form-data" or b"boundary" not in params:
        raise HTTPException(status_code=400, detail="Content-Type must be multipart/form-data")
    boundary = params[b"boundary"]

    metadata_text: str | None = None
    images_by_stem: dict[str, bytes] = {}

    cur_headers: dict[bytes, bytes] = {}
    cur_header_name = bytearray()
    cur_header_val = bytearray()
    cur_data = bytearray()

    def on_part_begin() -> None:
        cur_headers.clear()
        cur_data.clear()

    def on_header_field(data: bytes, start: int, end: int) -> None:
        cur_header_name.extend(data[start:end])

    def on_header_value(data: bytes, start: int, end: int) -> None:
        cur_header_val.extend(data[start:end])

    def on_header_end() -> None:
        cur_headers[bytes(cur_header_name).lower()] = bytes(cur_header_val)
        cur_header_name.clear()
        cur_header_val.clear()

    def on_part_data(data: bytes, start: int, end: int) -> None:
        cur_data.extend(data[start:end])

    def on_part_end() -> None:
        nonlocal metadata_text
        disp = cur_headers.get(b"content-disposition", b"")
        _, disp_params = parse_options_header(disp)
        field_name = disp_params.get(b"name", b"").decode("utf-8", errors="ignore")
        filename = disp_params.get(b"filename", b"").decode("utf-8", errors="ignore")
        payload = bytes(cur_data)
        if field_name == "metadata":
            metadata_text = payload.decode("utf-8", errors="strict")
        elif field_name == "images":
            if not filename:
                raise HTTPException(status_code=400, detail="Image part missing filename")
            stem = Path(filename).stem
            if stem in images_by_stem:
                raise HTTPException(status_code=400, detail=f"Duplicate image filename: {filename}")
            images_by_stem[stem] = payload

    parser = MultipartParser(
        boundary,
        {
            "on_part_begin": on_part_begin,
            "on_header_field": on_header_field,
            "on_header_value": on_header_value,
            "on_header_end": on_header_end,
            "on_part_data": on_part_data,
            "on_part_end": on_part_end,
        },
    )
    parser.write(body)
    parser.finalize()
    return metadata_text, images_by_stem


def create_app(
    predictor: YawInferencePredictor | None = None,
    config: CanonicalConfig | None = None,
    api_key: str | None = None,
) -> FastAPI:
    canonical = config or CanonicalConfig.load(os.environ.get("CANONICAL_CONFIG_PATH"))
    expected_api_key = api_key if api_key is not None else os.environ.get("API_KEY", "")

    app = FastAPI(title="Selfie Yaw Angle Guide API", version="1.0")
    app.state.config = canonical
    app.state.api_key = expected_api_key
    app.state.predictor = predictor

    if app.state.predictor is None:
        artifact_dir = os.environ.get("RANKER_ARTIFACT_DIR")
        if artifact_dir and Path(artifact_dir).is_dir():
            if torch.cuda.is_available():
                device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
            model = YawSiameseRanker.load_artifact(artifact_dir, device=device)
            cropper = build_cropper(
                crop_mode=model.config.crop_mode,
                image_size=model.config.image_size,
                crop_margin=canonical.crop_margin,
            )
            app.state.predictor = YawInferencePredictor(
                model=model,
                cropper=cropper,
                config=canonical,
                device=device,
            )

    app.add_middleware(MaxBodySizeMiddleware, max_bytes=canonical.max_payload_bytes)

    def _log_scalar(
        session_id: str,
        upload_bytes: int,
        valid_frames: int,
        decode_ms: int,
        infer_ms: int,
        total_ms: int,
        http_status: int,
    ) -> None:
        record: dict[str, Any] = {
            "session_id": session_id,
            "upload_bytes": upload_bytes,
            "valid_frames": valid_frames,
            "decode_ms": decode_ms,
            "infer_ms": infer_ms,
            "total_ms": total_ms,
            "http_status": http_status,
        }
        logger.info(json.dumps(record))

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        pred: YawInferencePredictor | None = app.state.predictor
        if pred is None:
            raise HTTPException(status_code=503, detail="Model artifact not loaded")
        return HealthResponse(status="ok", model_version=pred.model.config.model_version)

    @app.post("/api/v1/sessions/analyze", response_model=AnalyzeResponse)
    async def analyze_session(
        request: Request,
        x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    ) -> AnalyzeResponse:
        if app.state.api_key and x_api_key != app.state.api_key:
            _log_scalar("unknown", 0, 0, 0, 0, 0, 401)
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key")

        pred: YawInferencePredictor | None = app.state.predictor
        if pred is None:
            _log_scalar("unknown", 0, 0, 0, 0, 0, 503)
            raise HTTPException(status_code=503, detail="Model artifact not loaded")

        body = await request.body()
        upload_bytes = len(body)
        if upload_bytes > canonical.max_payload_bytes:
            _log_scalar("unknown", upload_bytes, 0, 0, 0, 0, 413)
            raise HTTPException(status_code=413, detail="Payload exceeds 2MB limit")

        content_type = request.headers.get("content-type", "")
        metadata_text, images_by_stem = parse_multipart_in_memory(body, content_type)
        if not metadata_text:
            _log_scalar("unknown", upload_bytes, 0, 0, 0, 0, 400)
            raise HTTPException(status_code=400, detail="Missing 'metadata' multipart field")

        try:
            raw_meta = json.loads(metadata_text)
        except json.JSONDecodeError as exc:
            _log_scalar("unknown", upload_bytes, 0, 0, 0, 0, 400)
            raise HTTPException(status_code=400, detail="Malformed metadata JSON") from exc

        try:
            meta = AnalyzeRequestMetadata.model_validate(raw_meta)
        except ValidationError as exc:
            _log_scalar(str(raw_meta.get("session_id", "unknown")), upload_bytes, 0, 0, 0, 0, 422)
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        expected_ids = {f.frame_id for f in meta.frames}
        uploaded_ids = set(images_by_stem.keys())
        if expected_ids != uploaded_ids:
            _log_scalar(str(meta.session_id), upload_bytes, 0, 0, 0, 0, 400)
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Image filenames must match frame_ids exactly "
                    f"(missing={sorted(expected_ids - uploaded_ids)}, "
                    f"extra={sorted(uploaded_ids - expected_ids)})"
                ),
            )

        try:
            outcome = await run_in_threadpool(pred.analyze, meta, images_by_stem)
        except CorruptImageError as exc:
            _log_scalar(str(meta.session_id), upload_bytes, 0, 0, 0, 0, 400)
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except InsufficientValidFramesError as exc:
            _log_scalar(str(meta.session_id), upload_bytes, 0, 0, 0, 0, 422)
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except Exception as exc:
            _log_scalar(str(meta.session_id), upload_bytes, 0, 0, 0, 0, 503)
            raise HTTPException(status_code=503, detail="Inference failure") from exc

        t = outcome.response.timings_ms
        _log_scalar(
            str(meta.session_id),
            upload_bytes,
            outcome.valid_frames,
            t.decode,
            t.infer,
            t.total,
            200,
        )
        return outcome.response

    return app


app = create_app()
