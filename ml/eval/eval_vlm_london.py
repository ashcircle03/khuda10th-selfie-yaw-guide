"""Phase 1A: Evaluate Qwen2.5-VL-7B (orig vs gaze-aligned) and 32B on London pilot 50 pairs."""

from __future__ import annotations

import argparse
import gc
import json
import math
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ml.labeling.label_vlm_vllm import DUAL_IMAGE_PROMPT
from scripts.eval_london_benchmark import (
    evaluate_london_scores,
    load_london_raw_pairs,
    load_london_summary_rows,
    load_v2_preds_map,
)
from shared.features.face_crop import build_cropper


def _score_pairs_with_qwen(
    model_id: str,
    image_pairs: list[tuple[Image.Image, Image.Image]],
    prompt: str,
    batch_size: int = 4,
    multi_gpu: bool = False,
    load_in_4bit: bool = False,
) -> tuple[list[float], list[float], dict[str, float]]:
    from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

    processor = AutoProcessor.from_pretrained(model_id)
    if not hasattr(processor, "tokenizer"):
        raise RuntimeError("Processor tokenizer required")
    processor.tokenizer.padding_side = "left"
    tok_a = int(processor.tokenizer.encode("A", add_special_tokens=False)[-1])
    tok_b = int(processor.tokenizer.encode("B", add_special_tokens=False)[-1])

    kwargs: dict[str, object] = {"torch_dtype": torch.bfloat16}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_quant_type="nf4",
        )
        kwargs["device_map"] = "auto"
    elif multi_gpu:
        kwargs["device_map"] = "auto"
    else:
        kwargs["device_map"] = None

    try:
        model = AutoModelForImageTextToText.from_pretrained(
            model_id, attn_implementation="sdpa", **kwargs
        )
    except Exception:
        model = AutoModelForImageTextToText.from_pretrained(model_id, **kwargs)

    if not multi_gpu and not load_in_4bit and torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()
    first_device = next(model.parameters()).device

    def _run_batch(
        batch: list[tuple[Image.Image, Image.Image]],
        _model: object = model,
        _processor: object = processor,
    ) -> list[float]:
        texts = []
        imgs_a = []
        imgs_b = []
        for im_a, im_b in batch:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "image"},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            texts.append(
                _processor.apply_chat_template(  # type: ignore[attr-defined]
                    messages, tokenize=False, add_generation_prompt=True
                )
            )
            imgs_a.append(im_a)
            imgs_b.append(im_b)
        flat_images = [im for pair in zip(imgs_a, imgs_b, strict=True) for im in pair]
        inputs = _processor(  # type: ignore[operator]
            text=texts,
            images=flat_images,
            padding=True,
            return_tensors="pt",
        )
        inputs = {
            k: v.to(first_device) if torch.is_tensor(v) else v for k, v in inputs.items()
        }
        with torch.no_grad():
            logits = _model(**inputs).logits[:, -1, :]  # type: ignore[operator]
            delta = (logits[:, tok_a] - logits[:, tok_b]).float().cpu().tolist()
        return [float(x) for x in delta]

    deltas_ab: list[float] = []
    deltas_ba: list[float] = []
    for start in range(0, len(image_pairs), batch_size):
        chunk = image_pairs[start : start + batch_size]
        deltas_ab.extend(_run_batch(chunk))
        deltas_ba.extend(_run_batch([(b, a) for a, b in chunk]))

    deltas_deb = [0.5 * (ab - ba) for ab, ba in zip(deltas_ab, deltas_ba, strict=True)]
    ab_a_rate = float(np.mean([d > 0.0 for d in deltas_ab]))
    ba_a_rate = float(np.mean([d > 0.0 for d in deltas_ba]))
    deb_a_rate = float(np.mean([d > 0.0 for d in deltas_deb]))
    decisive_rate = float(
        np.mean(
            [
                abs(1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, d)))) - 0.5) >= 0.05
                for d in deltas_deb
            ]
        )
    )
    diag = {
        "ab_A_rate": round(ab_a_rate, 4),
        "ba_A_rate": round(ba_a_rate, 4),
        "debiased_A_rate": round(deb_a_rate, 4),
        "decisive_rate": round(decisive_rate, 4),
    }

    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Return score_left=deltas_deb, score_right=0.0 so diff = score_left - score_right = deltas_deb
    return deltas_deb, [0.0] * len(deltas_deb), diag


def _eval_pilot_metrics(
    pilot_rows: list[dict[str, str]],
    scores_l: list[float],
    scores_r: list[float],
    v2_map: dict[str, str] | None,
    name: str,
) -> dict[str, object]:
    rep = evaluate_london_scores(
        pilot_rows,
        scores_l,
        scores_r,
        v2_preds_map=v2_map,
        model_name=name,
    )
    return {
        "name": name,
        "pilot_50": rep["pilot_50"],
        "pilot_ge70": rep["pilot_ge70"],
        "pilot_ge80": rep["pilot_ge80"],
        "pred_left_rate": rep["confounders"]["pred_left_rate"],  # type: ignore[index]
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Diagnose VLM teachers on London pilot 50.")
    parser.add_argument("--london-dir", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--v2-preds", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--landmarker-model", type=Path, required=True)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--skip-32b", action="store_true")
    parser.add_argument("--load-32b-4bit", action="store_true")
    parser.add_argument("--batch-7b", type=int, default=4)
    parser.add_argument("--batch-32b", type=int, default=1)
    args = parser.parse_args()

    all_rows = load_london_summary_rows(args.summary_csv)
    pilot_rows = [r for r in all_rows if r["batch"] == "pilot"]
    raw_pairs = load_london_raw_pairs(args.london_dir, pilot_rows, args.landmarker_model)
    cropper = build_cropper(
        crop_mode="blazeface_135",
        image_size=224,
        crop_margin=1.35,
        detector_model_path=args.detector_model,
    )
    orig_pairs: list[tuple[Image.Image, Image.Image]] = []
    aligned_pairs: list[tuple[Image.Image, Image.Image]] = []
    kept_rows: list[dict[str, str]] = []
    for row, (rgb_l, rgb_r) in zip(pilot_rows, raw_pairs, strict=True):
        cl = cropper.crop(rgb_l)
        cr = cropper.crop(rgb_r)
        if cl is None or cr is None:
            continue
        im_l = Image.fromarray(cl, mode="RGB")
        im_r = Image.fromarray(cr, mode="RGB")
        im_r_flip = Image.fromarray(np.ascontiguousarray(cr[:, ::-1, :]), mode="RGB")
        orig_pairs.append((im_l, im_r))
        aligned_pairs.append((im_l, im_r_flip))
        kept_rows.append(row)

    v2_map = load_v2_preds_map(args.v2_preds)
    results: dict[str, object] = {"pilot_pairs_evaluated": len(kept_rows), "models": {}}
    models_out: dict[str, object] = {}

    # 1. Qwen2.5-VL-7B (unflipped original labeler format)
    print("[1/3] Evaluating Qwen2.5-VL-7B-Instruct (unflipped)...", flush=True)
    sl, sr, diag = _score_pairs_with_qwen(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        orig_pairs,
        DUAL_IMAGE_PROMPT,
        batch_size=args.batch_7b,
        multi_gpu=False,
    )
    m1 = _eval_pilot_metrics(kept_rows, sl, sr, v2_map, "qwen25vl_7b_unflipped")
    m1["label_diag"] = diag
    models_out["qwen25vl_7b_unflipped"] = m1
    print(json.dumps(m1, indent=2), flush=True)

    # 2. Qwen2.5-VL-7B (gaze-aligned, matching human voting UI)
    print("[2/3] Evaluating Qwen2.5-VL-7B-Instruct (gaze-aligned)...", flush=True)
    sl, sr, diag = _score_pairs_with_qwen(
        "Qwen/Qwen2.5-VL-7B-Instruct",
        aligned_pairs,
        DUAL_IMAGE_PROMPT,
        batch_size=args.batch_7b,
        multi_gpu=False,
    )
    m2 = _eval_pilot_metrics(kept_rows, sl, sr, v2_map, "qwen25vl_7b_gaze_aligned")
    m2["label_diag"] = diag
    models_out["qwen25vl_7b_gaze_aligned"] = m2
    print(json.dumps(m2, indent=2), flush=True)

    # 3. Qwen2.5-VL-32B (gaze-aligned, multi-GPU; auto 4-bit NF4 when <4 GPUs)
    if not args.skip_32b:
        use_4bit = args.load_32b_4bit or (
            torch.cuda.is_available() and torch.cuda.device_count() < 4
        )
        mode_tag = "4bit-NF4" if use_4bit else "bf16"
        print(
            f"[3/3] Evaluating Qwen2.5-VL-32B-Instruct (gaze-aligned, {mode_tag})...",
            flush=True,
        )
        try:
            sl, sr, diag = _score_pairs_with_qwen(
                "Qwen/Qwen2.5-VL-32B-Instruct",
                aligned_pairs,
                DUAL_IMAGE_PROMPT,
                batch_size=args.batch_32b,
                multi_gpu=True,
                load_in_4bit=use_4bit,
            )
            m3 = _eval_pilot_metrics(kept_rows, sl, sr, v2_map, "qwen25vl_32b_gaze_aligned")
            m3["label_diag"] = diag
            m3["quantization"] = mode_tag
            models_out["qwen25vl_32b_gaze_aligned"] = m3
            print(json.dumps(m3, indent=2), flush=True)
        except Exception as exc:
            print(f"[warn] Qwen2.5-VL-32B failed: {type(exc).__name__}: {exc}", flush=True)
            models_out["qwen25vl_32b_gaze_aligned"] = {
                "status": "failed",
                "quantization": mode_tag,
                "error": f"{type(exc).__name__}: {exc}",
            }

    results["models"] = models_out
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved VLM diagnosis to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
