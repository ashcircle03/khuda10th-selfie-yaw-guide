"""Benchmark POST /api/v1/sessions/analyze p50/p95 E2E and server total latency."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from pathlib import Path

import httpx
import numpy as np


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark analyze API latency.")
    parser.add_argument("--url", type=str, required=True)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--api-key", type=str, default="")
    parser.add_argument("--runs", type=int, default=30)
    args = parser.parse_args()

    meta_template = json.loads((args.samples / "metadata.json").read_text(encoding="utf-8"))
    image_bytes = {
        f["frame_id"]: (args.samples / f"{f['frame_id']}.jpg").read_bytes()
        for f in meta_template["frames"]
    }

    e2e_ms: list[float] = []
    srv_ms: list[float] = []
    headers = {"X-API-Key": args.api_key} if args.api_key else {}

    with httpx.Client(timeout=10.0) as client:
        for _ in range(args.runs):
            meta = dict(meta_template, session_id=str(uuid.uuid4()))
            files = [("metadata", (None, json.dumps(meta), "application/json"))]
            for fid, raw in image_bytes.items():
                files.append(("images", (f"{fid}.jpg", raw, "image/jpeg")))
            t0 = time.perf_counter()
            resp = client.post(args.url, files=files, headers=headers)
            elapsed = (time.perf_counter() - t0) * 1000.0
            resp.raise_for_status()
            e2e_ms.append(elapsed)
            srv_ms.append(float(resp.json()["timings_ms"]["total"]))

    print(
        json.dumps(
            {
                "runs": args.runs,
                "e2e_p50_ms": round(float(np.percentile(e2e_ms, 50)), 1),
                "e2e_p95_ms": round(float(np.percentile(e2e_ms, 95)), 1),
                "server_p50_ms": round(float(np.percentile(srv_ms, 50)), 1),
                "server_p95_ms": round(float(np.percentile(srv_ms, 95)), 1),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
