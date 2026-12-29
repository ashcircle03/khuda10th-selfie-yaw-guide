"""Phase 1B & Phase 2: SCUT-FBP5500 human-rating Zero-Shot scorer & Backbone x Crop matrix.

Downloads MnLgt/scut-fbp5500 (train=3,300, test=2,200, gated=False), caches crops and frozen
backbone embeddings once per (backbone, crop_mode), trains flip-symmetric image_only Ridge &
hybrid MSE+BT MLP heads, and evaluates every candidate strictly Zero-Shot on London Set.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import RidgeCV

from scripts.eval_london_benchmark import (
    center_luminance,
    evaluate_london_scores,
    load_london_raw_pairs,
    load_london_summary_rows,
    load_v2_preds_map,
)
from shared.features.face_crop import build_cropper
from shared.model.siamese_ranker import (
    YawSiameseRanker,
    bradley_terry_loss,
    build_backbone,
    rgb_numpy_batch_to_tensor,
)
from shared.schemas.api_v1 import RankerConfig


@dataclass(frozen=True)
class BackboneSpec:
    key: str
    backbone_type: str
    backbone_id: str
    image_size: int
    batch_size: int


BACKBONE_SPECS: list[BackboneSpec] = [
    BackboneSpec("siglip_b16", "siglip", "google/siglip-base-patch16-224", 224, 64),
    BackboneSpec("clip_l14", "clip", "openai/clip-vit-large-patch14", 224, 32),
    BackboneSpec("dinov2_b", "dinov2", "facebook/dinov2-base", 224, 64),
    BackboneSpec("siglip_so400m", "siglip", "google/siglip-so400m-patch14-384", 384, 32),
]


def load_scut_dataset(cache_dir: Path) -> list[dict[str, object]]:
    import pyarrow.parquet as pq
    from huggingface_hub import snapshot_download

    ds_dir = cache_dir / "scut_fbp5500"
    snapshot_download(
        "MnLgt/scut-fbp5500",
        repo_type="dataset",
        local_dir=str(ds_dir),
        allow_patterns=["data/*.parquet"],
    )
    records: list[dict[str, object]] = []
    for split, pat in [("train", "data/train-*.parquet"), ("test", "data/test-*.parquet")]:
        for pq_file in sorted(ds_dir.glob(pat)):
            table = pq.read_table(pq_file)
            for row in table.to_pylist():
                img_obj = row["image"]
                raw_bytes = img_obj["bytes"] if isinstance(img_obj, dict) else None
                if raw_bytes is None:
                    continue
                records.append(
                    {
                        "split": split,
                        "image_bytes": raw_bytes,
                        "score": float(row["beauty_score"]),
                        "race": str(row.get("race") or "unknown"),
                        "gender": str(row.get("gender") or "unknown"),
                        "name": str(row.get("image_name") or ""),
                    }
                )
    print(
        f"[scut] Loaded {len(records)} rows "
        f"(train={sum(1 for r in records if r['split']=='train')}, "
        f"test={sum(1 for r in records if r['split']=='test')})",
        flush=True,
    )
    return records


def crop_scut_and_london(
    scut_records: list[dict[str, object]],
    london_raw_pairs: list[tuple[np.ndarray, np.ndarray]],
    crop_mode: str,
    image_size: int,
    detector_model: Path,
    landmarker_model: Path,
) -> tuple[
    list[np.ndarray],
    np.ndarray,
    np.ndarray,
    list[str],
    list[np.ndarray],
    list[np.ndarray],
    list[float],
]:
    """Crop SCUT & London raw images with the exact same cropper instance."""
    cropper = build_cropper(
        crop_mode=crop_mode,
        image_size=image_size,
        crop_margin=1.35,
        detector_model_path=detector_model,
        landmarker_model_path=landmarker_model,
    )
    scut_crops: list[np.ndarray] = []
    scut_scores: list[float] = []
    scut_is_test: list[bool] = []
    scut_races: list[str] = []
    for i, r in enumerate(scut_records):
        im = Image.open(io.BytesIO(r["image_bytes"])).convert("RGB")  # type: ignore[arg-type]
        rgb = np.asarray(im, dtype=np.uint8)
        cropped = cropper.crop(rgb)
        if cropped is None:
            continue
        scut_crops.append(cropped)
        scut_scores.append(float(r["score"]))  # type: ignore[arg-type]
        scut_is_test.append(r["split"] == "test")
        scut_races.append(str(r["race"]))
        if (i + 1) % 1500 == 0:
            print(f"[crop:{crop_mode}:{image_size}] SCUT {i+1}/{len(scut_records)}", flush=True)

    lon_l: list[np.ndarray] = []
    lon_r: list[np.ndarray] = []
    lon_lum: list[float] = []
    for idx, (rgb_l, rgb_r) in enumerate(london_raw_pairs):
        cl = cropper.crop(rgb_l)
        cr = cropper.crop(rgb_r)
        if cl is None or cr is None:
            raise RuntimeError(
                f"London pair index {idx} failed crop under crop_mode={crop_mode}"
            )
        lon_l.append(cl)
        lon_r.append(cr)
        lon_lum.append(center_luminance(cl) - center_luminance(cr))

    if hasattr(cropper, "close"):
        cropper.close()  # type: ignore[union-attr]

    print(
        f"[crop:{crop_mode}:{image_size}] SCUT kept={len(scut_crops)}/{len(scut_records)}, "
        f"London={len(lon_l)}",
        flush=True,
    )
    return (
        scut_crops,
        np.asarray(scut_scores, dtype=np.float32),
        np.asarray(scut_is_test, dtype=bool),
        scut_races,
        lon_l,
        lon_r,
        lon_lum,
    )


@torch.no_grad()
def encode_crops_both_flips(
    backbone: nn.Module,
    crops: list[np.ndarray],
    device: torch.device,
    batch_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    embs: list[np.ndarray] = []
    embs_f: list[np.ndarray] = []
    for start in range(0, len(crops), batch_size):
        t = rgb_numpy_batch_to_tensor(crops[start : start + batch_size], device)
        tf = torch.flip(t, dims=[-1])
        e = backbone.encode_images(t).float().cpu().numpy()  # type: ignore[operator]
        ef = backbone.encode_images(tf).float().cpu().numpy()  # type: ignore[operator]
        embs.append(e)
        embs_f.append(ef)
    return np.concatenate(embs, axis=0), np.concatenate(embs_f, axis=0)


def _scut_eval(preds: np.ndarray, targets: np.ndarray, races: list[str]) -> dict[str, float | int]:
    p_r = float(pearsonr(preds, targets)[0])
    s_r = float(spearmanr(preds, targets)[0])
    mae = float(np.mean(np.abs(preds - targets)))
    out: dict[str, float | int] = {
        "n": int(len(targets)),
        "pearson_r": round(p_r, 4),
        "spearman_r": round(s_r, 4),
        "mae": round(mae, 4),
    }
    for rkey in sorted(set(races)):
        mask = np.array([r == rkey for r in races])
        if mask.sum() >= 10:
            out[f"r_{rkey.lower()}"] = round(float(pearsonr(preds[mask], targets[mask])[0]), 4)
    return out


def build_ridge_ranker(
    spec: BackboneSpec,
    crop_mode: str,
    coef: np.ndarray,
    intercept: float,
    model_version: str,
) -> YawSiameseRanker:
    cfg = RankerConfig(
        model_version=model_version,
        mode="image_only",
        backbone_type=spec.backbone_type,  # type: ignore[arg-type]
        backbone_id=spec.backbone_id,
        crop_mode=crop_mode,  # type: ignore[arg-type]
        image_size=spec.image_size,
        embed_dim=int(coef.shape[0]),
        head_hidden_dim=0,
        dropout=0.0,
        freeze_backbone=True,
    )
    model = YawSiameseRanker(config=cfg, backbone=None)
    assert isinstance(model.head, nn.Linear)
    with torch.no_grad():
        model.head.weight.copy_(torch.from_numpy(coef.astype(np.float32)).unsqueeze(0))
        model.head.bias.copy_(torch.tensor([float(intercept)], dtype=torch.float32))
    model.eval()
    return model


def train_mlp_hybrid(
    spec: BackboneSpec,
    crop_mode: str,
    emb_tr: np.ndarray,
    embf_tr: np.ndarray,
    y_tr: np.ndarray,
    races_tr: list[str],
    seed: int = 42,
    epochs: int = 40,
    lr: float = 5e-4,
    weight_decay: float = 5e-2,
) -> YawSiameseRanker:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(y_tr)
    perm = rng.permutation(n)
    n_val = max(200, int(0.15 * n))
    val_idx, tr_idx = perm[:n_val], perm[n_val:]

    # Standardize targets using ONLY training subset
    mu = float(y_tr[tr_idx].mean())
    sd = max(1e-6, float(y_tr[tr_idx].std()))
    yz = ((y_tr - mu) / sd).astype(np.float32)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    e_tr_t = torch.from_numpy(emb_tr[tr_idx]).to(device)
    ef_tr_t = torch.from_numpy(embf_tr[tr_idx]).to(device)
    y_tr_t = torch.from_numpy(yz[tr_idx]).to(device)
    e_va_t = torch.from_numpy(emb_tr[val_idx]).to(device)
    ef_va_t = torch.from_numpy(embf_tr[val_idx]).to(device)
    y_va_t = torch.from_numpy(yz[val_idx]).to(device)
    z_yaws_tr = torch.zeros(len(tr_idx), dtype=torch.float32, device=device)
    z_yaws_va = torch.zeros(len(val_idx), dtype=torch.float32, device=device)
    # Index race labels for within-race pairwise ranking
    race_names = sorted(set(races_tr))
    race_to_id = {r: idx for idx, r in enumerate(race_names)}
    r_tr_t = torch.tensor(
        [race_to_id[races_tr[i]] for i in tr_idx], dtype=torch.long, device=device
    )

    cfg = RankerConfig(
        model_version=f"v3_{spec.key}_{crop_mode}_mlp_hybrid",
        mode="image_only",
        backbone_type=spec.backbone_type,  # type: ignore[arg-type]
        backbone_id=spec.backbone_id,
        crop_mode=crop_mode,  # type: ignore[arg-type]
        image_size=spec.image_size,
        embed_dim=int(emb_tr.shape[1]),
        head_hidden_dim=32,
        dropout=0.3,
        freeze_backbone=True,
    )
    model = YawSiameseRanker(config=cfg, backbone=None).to(device)
    opt = torch.optim.AdamW(model.head.parameters(), lr=lr, weight_decay=weight_decay)

    best_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    bs = 128
    for _epoch in range(epochs):
        model.train()
        order = torch.randperm(len(tr_idx), device=device)
        for start in range(0, len(tr_idx), bs):
            b = order[start : start + bs]
            pred = model.score_embeddings(e_tr_t[b], ef_tr_t[b], z_yaws_tr[b])
            mse = F.mse_loss(pred, y_tr_t[b])

            # Within-race pairwise BT auxiliary term
            p_a = b
            p_b = b[torch.randperm(len(b), device=device)]
            diff_y = y_tr_t[p_a] - y_tr_t[p_b]
            same_race = r_tr_t[p_a] == r_tr_t[p_b]
            valid = same_race & (diff_y.abs() > 0.25)
            if valid.any():
                pred_b = model.score_embeddings(
                    e_tr_t[p_b[valid]],
                    ef_tr_t[p_b[valid]],
                    z_yaws_tr[: int(valid.sum())],
                )
                y_soft = torch.sigmoid(2.0 * diff_y[valid])
                bt = bradley_terry_loss(pred[valid], pred_b, y_soft)
                loss = mse + 0.5 * bt
            else:
                loss = mse

            opt.zero_grad()
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            va_pred = model.score_embeddings(e_va_t, ef_va_t, z_yaws_va)
            va_loss = float(F.mse_loss(va_pred, y_va_t).item())
        if va_loss < best_loss:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}

    if best_state is not None:
        model.head.load_state_dict(best_state)
    model.to("cpu").eval()
    return model


@torch.no_grad()
def score_embeddings_model(
    model: YawSiameseRanker, emb: np.ndarray, embf: np.ndarray
) -> np.ndarray:
    e_t = torch.from_numpy(emb.astype(np.float32))
    ef_t = torch.from_numpy(embf.astype(np.float32))
    z = torch.zeros(len(emb), dtype=torch.float32)
    return model.score_embeddings(e_t, ef_t, z).cpu().numpy()


def london_oof_reference(
    emb_l: np.ndarray,
    embf_l: np.ndarray,
    emb_r: np.ndarray,
    embf_r: np.ndarray,
    summary_rows: list[dict[str, str]],
    v2_map: dict[str, str] | None,
    lum_diffs: list[float],
    name: str,
) -> dict[str, object]:
    """Strictly segregated 5-fold person-grouped OOF Ridge probe (ceiling reference ONLY)."""
    X = (0.5 * (emb_l + embf_l) - 0.5 * (emb_r + embf_r)).astype(np.float64)
    y = np.array([float(r["human_y_soft"]) - 0.5 for r in summary_rows], dtype=np.float64)
    persons = np.array([r["person_id"] for r in summary_rows])
    uniq_p = sorted(set(persons))
    rng = np.random.default_rng(42)
    perm = rng.permutation(uniq_p)
    folds = {p: i % 5 for i, p in enumerate(perm)}
    fold_ids = np.array([folds[p] for p in persons])
    alphas = np.logspace(-2, 4, 15)
    preds = np.zeros(len(summary_rows), dtype=np.float64)
    for k in range(5):
        tr = fold_ids != k
        te = fold_ids == k
        reg = RidgeCV(alphas=alphas, fit_intercept=False).fit(X[tr], y[tr])
        preds[te] = reg.predict(X[te])
    rep = evaluate_london_scores(
        summary_rows,
        preds.tolist(),
        [0.0] * len(preds),
        v2_preds_map=v2_map,
        lum_diffs=lum_diffs,
        flip_equiv_max_diff=0.0,
        model_name=f"IN_DOMAIN_OOF_REF|{name}",
    )
    return rep


def _composite_score(entry: dict[str, object]) -> tuple[float, float, float]:
    rep = entry["london_zs"]
    p50 = rep["pilot_50"]  # type: ignore[index]
    a202 = rep["all_202"]  # type: ignore[index]
    acc = float(p50["acc"] or 0.0)
    pr = float(p50["pearson_r"] or 0.0)
    all_acc = float(a202["acc"] or 0.0)
    corr_yaw = abs(float(rep["confounders"]["corr_yaw_diff"] or 0.0))  # type: ignore[index]
    return (acc + pr, all_acc, -corr_yaw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SCUT-FBP5500 v3 backbone x crop matrix.")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--london-dir", type=Path, required=True)
    parser.add_argument("--summary-csv", type=Path, required=True)
    parser.add_argument("--v2-preds", type=Path, required=True)
    parser.add_argument("--detector-model", type=Path, required=True)
    parser.add_argument("--landmarker-model", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else ("mps" if torch.backends.mps.is_available() else "cpu")
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    cand_dir = args.out_dir / "candidates"
    cand_dir.mkdir(parents=True, exist_ok=True)

    scut_records = load_scut_dataset(args.cache_dir)
    summary_rows = load_london_summary_rows(args.summary_csv)
    london_raw_pairs = load_london_raw_pairs(
        args.london_dir, summary_rows, args.landmarker_model
    )
    v2_map = load_v2_preds_map(args.v2_preds)

    # Crop cache keyed by (crop_mode, image_size)
    crop_cache: dict[tuple[str, int], tuple] = {}
    emb_cache: dict[tuple[str, str], tuple] = {}

    def get_crops(crop_mode: str, image_size: int):
        key = (crop_mode, image_size)
        if key not in crop_cache:
            crop_cache[key] = crop_scut_and_london(
                scut_records,
                london_raw_pairs,
                crop_mode,
                image_size,
                args.detector_model,
                args.landmarker_model,
            )
        return crop_cache[key]

    loaded_backbones: dict[str, nn.Module] = {}

    def get_embs(spec: BackboneSpec, crop_mode: str):
        key = (spec.key, crop_mode)
        if key in emb_cache:
            return emb_cache[key]
        scut_crops, scut_scores, scut_is_test, scut_races, lon_l, lon_r, lon_lum = get_crops(
            crop_mode, spec.image_size
        )
        if spec.key not in loaded_backbones:
            # Free previous backbone to keep VRAM tidy
            loaded_backbones.clear()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[backbone] Loading {spec.backbone_id} ({spec.backbone_type})...", flush=True)
            bb = build_backbone(spec.backbone_type, spec.backbone_id, freeze=True).to(device)
            bb.eval()
            loaded_backbones[spec.key] = bb
        bb = loaded_backbones[spec.key]
        e_scut, ef_scut = encode_crops_both_flips(bb, scut_crops, device, spec.batch_size)
        e_ll, ef_ll = encode_crops_both_flips(bb, lon_l, device, spec.batch_size)
        e_lr, ef_lr = encode_crops_both_flips(bb, lon_r, device, spec.batch_size)
        emb_cache[key] = (
            e_scut,
            ef_scut,
            scut_scores,
            scut_is_test,
            scut_races,
            e_ll,
            ef_ll,
            e_lr,
            ef_lr,
            lon_lum,
        )
        return emb_cache[key]

    alphas = np.logspace(-3, 3, 25)
    experiments: list[dict[str, object]] = []

    def run_ridge_pair(spec: BackboneSpec, crop_mode: str) -> list[dict[str, object]]:
        (
            e_scut, ef_scut, y_all, is_test, races, e_ll, ef_ll, e_lr, ef_lr, lon_lum
        ) = get_embs(spec, crop_mode)
        x_sym = 0.5 * (e_scut + ef_scut)
        tr_mask = ~is_test
        te_mask = is_test
        races_te = [r for r, m in zip(races, te_mask, strict=True) if m]

        # 1. Train-only 3,300 (strict SCUT official test metrics)
        reg_tr = RidgeCV(alphas=alphas).fit(x_sym[tr_mask], y_all[tr_mask])
        scut_test_pred = reg_tr.predict(x_sym[te_mask])
        scut_metrics = _scut_eval(scut_test_pred, y_all[te_mask], races_te)

        out_entries: list[dict[str, object]] = []
        reg_full = RidgeCV(alphas=alphas).fit(x_sym, y_all)
        for tag, reg in [("ridge_train3300", reg_tr), ("ridge_full5500", reg_full)]:
            name = f"v3_{spec.key}_{crop_mode}_{tag}"
            model = build_ridge_ranker(
                spec, crop_mode, reg.coef_.astype(np.float32), float(reg.intercept_), name
            )
            art_path = cand_dir / name
            model.save_artifact(art_path)
            sl = score_embeddings_model(model, e_ll, ef_ll)
            sr = score_embeddings_model(model, e_lr, ef_lr)
            # Verify flip equivariance numerically on embeddings
            sl_flip = score_embeddings_model(model, ef_ll, e_ll)
            flip_max = float(np.max(np.abs(sl - sl_flip)))
            lon_rep = evaluate_london_scores(
                summary_rows,
                sl.tolist(),
                sr.tolist(),
                v2_preds_map=v2_map,
                lum_diffs=lon_lum,
                flip_equiv_max_diff=flip_max,
                model_name=name,
            )
            entry: dict[str, object] = {
                "name": name,
                "backbone": spec.key,
                "backbone_id": spec.backbone_id,
                "crop_mode": crop_mode,
                "head": tag,
                "alpha": round(float(reg.alpha_), 5),
                "scut_test": scut_metrics,
                "london_zs": lon_rep,
                "artifact_dir": str(art_path),
            }
            experiments.append(entry)
            out_entries.append(entry)
            p50 = lon_rep["pilot_50"]  # type: ignore[index]
            a202 = lon_rep["all_202"]  # type: ignore[index]
            lum_r = lon_rep["confounders"]["corr_lum_diff"]  # type: ignore[index]
            print(
                f"  -> {name:46s} | SCUT r={scut_metrics['pearson_r']:.3f} | "
                f"pilot={p50['matched']}/{p50['total']} "  # type: ignore[index]
                f"({p50['acc']}, r={p50['pearson_r']}) | "  # type: ignore[index]
                f"all={a202['acc']} | lum_r={lum_r}",  # type: ignore[index]
                flush=True,
            )
        return out_entries

    # Stage A: 4 safetensors Backbones x 2 core crops (blazeface_135, aligned_160)
    print("=== STAGE A: 4 Backbones x (blazeface_135, aligned_160) ===", flush=True)
    stage_a_best_by_bb: dict[str, dict[str, object]] = {}
    for spec in BACKBONE_SPECS:
        try:
            for crop_mode in ("blazeface_135", "aligned_160"):
                entries = run_ridge_pair(spec, crop_mode)
                for e in entries:
                    prev = stage_a_best_by_bb.get(spec.key)
                    if prev is None or _composite_score(e) > _composite_score(prev):
                        stage_a_best_by_bb[spec.key] = e
        except Exception as exc:
            print(
                f"[warn] Skipping backbone {spec.key} ({spec.backbone_id}): "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )
    if len(stage_a_best_by_bb) < 2:
        raise RuntimeError(
            f"Expected >= 2 successful backbones in Stage A, got {sorted(stage_a_best_by_bb)}"
        )

    # Pick top 2 backbones for Stage B (masked + lumnorm confounder ablation)
    top2_bbs = sorted(
        stage_a_best_by_bb.values(), key=_composite_score, reverse=True
    )[:2]
    top2_keys = [str(e["backbone"]) for e in top2_bbs]
    print(
        f"\n=== STAGE B: Crop/Confounder Ablation on top 2 backbones: {top2_keys} ===",
        flush=True,
    )
    for spec in BACKBONE_SPECS:
        if spec.key not in top2_keys:
            continue
        for crop_mode in ("aligned_160_masked", "aligned_160_lumnorm"):
            run_ridge_pair(spec, crop_mode)

    # Stage C: Head/Loss Ablation (MLP + BT pairwise hybrid) on top 2 unique (backbone, crop_mode)
    seen_pairs: set[tuple[str, str]] = set()
    top_pairs: list[tuple[str, str]] = []
    for e in sorted(experiments, key=_composite_score, reverse=True):
        pair = (str(e["backbone"]), str(e["crop_mode"]))
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            top_pairs.append(pair)
        if len(top_pairs) >= 2:
            break

    print(f"\n=== STAGE C: MLP+BT Hybrid Head Ablation on {top_pairs} ===", flush=True)
    spec_by_key = {s.key: s for s in BACKBONE_SPECS}
    for bb_key, crop_mode in top_pairs:
        spec = spec_by_key[bb_key]
        (
            e_scut, ef_scut, y_all, is_test, races, e_ll, ef_ll, e_lr, ef_lr, lon_lum
        ) = get_embs(spec, crop_mode)
        tr_mask = ~is_test
        te_mask = is_test
        races_tr = [r for r, m in zip(races, tr_mask, strict=True) if m]
        races_te = [r for r, m in zip(races, te_mask, strict=True) if m]

        model = train_mlp_hybrid(
            spec,
            crop_mode,
            e_scut[tr_mask],
            ef_scut[tr_mask],
            y_all[tr_mask],
            races_tr,
        )
        name = model.config.model_version
        art_path = cand_dir / name
        model.save_artifact(art_path)
        scut_pred = score_embeddings_model(model, e_scut[te_mask], ef_scut[te_mask])
        scut_metrics = _scut_eval(scut_pred, y_all[te_mask], races_te)
        sl = score_embeddings_model(model, e_ll, ef_ll)
        sr = score_embeddings_model(model, e_lr, ef_lr)
        flip_max = float(np.max(np.abs(sl - score_embeddings_model(model, ef_ll, e_ll))))
        lon_rep = evaluate_london_scores(
            summary_rows,
            sl.tolist(),
            sr.tolist(),
            v2_preds_map=v2_map,
            lum_diffs=lon_lum,
            flip_equiv_max_diff=flip_max,
            model_name=name,
        )
        entry = {
            "name": name,
            "backbone": bb_key,
            "backbone_id": spec.backbone_id,
            "crop_mode": crop_mode,
            "head": "mlp_hybrid",
            "alpha": None,
            "scut_test": scut_metrics,
            "london_zs": lon_rep,
            "artifact_dir": str(art_path),
        }
        experiments.append(entry)
        p50 = lon_rep["pilot_50"]  # type: ignore[index]
        a202 = lon_rep["all_202"]  # type: ignore[index]
        lum_r = lon_rep["confounders"]["corr_lum_diff"]  # type: ignore[index]
        print(
            f"  -> {name:46s} | SCUT r={scut_metrics['pearson_r']:.3f} | "
            f"pilot={p50['matched']}/{p50['total']} "  # type: ignore[index]
            f"({p50['acc']}, r={p50['pearson_r']}) | "  # type: ignore[index]
            f"all={a202['acc']} | lum_r={lum_r}",  # type: ignore[index]
            flush=True,
        )

    # Select winning Zero-Shot v3 artifact
    ranked = sorted(experiments, key=_composite_score, reverse=True)
    winner = ranked[0]
    best_dir = args.out_dir / "best_v3"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    shutil.copytree(Path(str(winner["artifact_dir"])), best_dir)

    # Stage D: Strictly segregated In-Domain 5-fold OOF Reference on winner (backbone, crop_mode)
    win_spec = spec_by_key[str(winner["backbone"])]
    win_crop = str(winner["crop_mode"])
    _, _, _, _, _, e_ll, ef_ll, e_lr, ef_lr, lon_lum = get_embs(win_spec, win_crop)
    oof_ref = london_oof_reference(
        e_ll, ef_ll, e_lr, ef_lr, summary_rows, v2_map, lon_lum, f"{win_spec.key}_{win_crop}"
    )

    matrix_doc = {
        "winner": winner,
        "in_domain_oof_reference": oof_ref,
        "experiments": ranked,
    }
    (args.out_dir / "v3_experiment_matrix.json").write_text(
        json.dumps(matrix_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # Human-readable markdown leaderboard
    lines = [
        "# v3 Zero-Shot London Benchmark Leaderboard",
        "",
        "| Rank | Model | SCUT r | Pilot 50 Acc | Pilot r | Pilot ≥70% "
        "| All 202 Acc | McNemar p vs v2 | Yaw r | Lum r | Flip diff |",
        "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for rank, e in enumerate(ranked, start=1):
        sc = e["scut_test"]
        lz = e["london_zs"]
        p50 = lz["pilot_50"]  # type: ignore[index]
        p70 = lz["pilot_ge70"]  # type: ignore[index]
        a202 = lz["all_202"]  # type: ignore[index]
        cf = lz["confounders"]  # type: ignore[index]
        lines.append(
            f"| {rank} | `{e['name']}` | {sc['pearson_r']} | "  # type: ignore[index]
            f"{p50['matched']}/{p50['total']} ({p50['acc']}) | {p50['pearson_r']} | "
            f"{p70['matched']}/{p70['total']} ({p70['acc']}) | "
            f"{a202['matched']}/{a202['total']} ({a202['acc']}) | {p50.get('mcnemar_vs_v2_p')} | "
            f"{cf['corr_yaw_diff']} | {cf['corr_lum_diff']} | {cf['flip_equiv_max_diff']} |"
        )
    oof_p50 = oof_ref["pilot_50"]  # type: ignore[index]
    oof_a202 = oof_ref["all_202"]  # type: ignore[index]
    lines.extend(
        [
            "",
            "## Strictly Segregated In-Domain Ceiling Reference (5-fold London OOF)",
            f"- `{oof_ref['model_name']}`: "
            f"pilot `{oof_p50['matched']}/{oof_p50['total']}` "  # type: ignore[index]
            f"(`{oof_p50['acc']}`, `r={oof_p50['pearson_r']}`), "  # type: ignore[index]
            f"all `{oof_a202['matched']}/{oof_a202['total']}` "  # type: ignore[index]
            f"(`{oof_a202['acc']}`, `r={oof_a202['pearson_r']}`).",  # type: ignore[index]
        ]
    )
    summary_md = args.out_dir / "v3_experiment_summary.md"
    summary_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
