"""Fast feature-cached training & evaluation for structurally symmetrized YawSiameseRanker."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from ml.data.extract_video_yaw import canonical_person_id
from shared.model.siamese_ranker import (
    SigLIPBackbone,
    YawSiameseRanker,
    bradley_terry_loss,
)
from shared.schemas.api_v1 import CanonicalConfig, RankerConfig, RunMetrics
from shared.scoring import smooth_and_decide


def wilson_ci(correct: float, total: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson score interval for proportion correct / total."""
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def precompute_siglip_embeddings(
    image_paths: list[str],
    backbone: SigLIPBackbone,
    image_size: int,
    device: torch.device,
    batch_size: int = 64,
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Extract (emb, emb_flipped) once per unique crop for ~10x faster MLP training."""
    unique_paths = sorted(set(image_paths))
    cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    backbone.to(device).eval()

    for start in range(0, len(unique_paths), batch_size):
        batch_paths = unique_paths[start : start + batch_size]
        imgs = []
        for p in batch_paths:
            im = Image.open(p).convert("RGB").resize((image_size, image_size))
            imgs.append(np.asarray(im, dtype=np.float32) / 255.0)
        t = torch.from_numpy(np.stack(imgs, axis=0)).permute(0, 3, 1, 2).to(device)
        t_flip = torch.flip(t, dims=[-1])
        emb = backbone.encode_images(t).cpu()
        emb_flip = backbone.encode_images(t_flip).cpu()
        for p, e, ef in zip(batch_paths, emb, emb_flip, strict=True):
            cache[p] = (e, ef)
    return cache


class CachedPairDataset(Dataset):
    def __init__(
        self,
        pairs: list[dict[str, object]],
        emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
        augment_sync_flip: bool = False,
    ) -> None:
        self.pairs = pairs
        self.emb_cache = emb_cache
        self.augment_sync_flip = augment_sync_flip

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        p = self.pairs[idx]
        yaw_a = float(p["yaw_a"])  # type: ignore[arg-type]
        yaw_b = float(p["yaw_b"])  # type: ignore[arg-type]
        y_soft = float(p["y_soft"])  # type: ignore[arg-type]
        do_flip = self.augment_sync_flip and (random.random() < 0.5)

        if self.emb_cache is not None:
            ea, eaf = self.emb_cache[str(p["img_a"])]
            eb, ebf = self.emb_cache[str(p["img_b"])]
            if do_flip:
                ea, eaf = eaf, ea
                eb, ebf = ebf, eb
                yaw_a, yaw_b = -yaw_a, -yaw_b
        else:
            ea = eaf = eb = ebf = torch.zeros(1)
            if do_flip:
                yaw_a, yaw_b = -yaw_a, -yaw_b

        return {
            "ea": ea,
            "eaf": eaf,
            "eb": eb,
            "ebf": ebf,
            "yaw_a": torch.tensor(yaw_a, dtype=torch.float32),
            "yaw_b": torch.tensor(yaw_b, dtype=torch.float32),
            "y": torch.tensor(y_soft, dtype=torch.float32),
        }


@torch.no_grad()
def eval_pairwise_detailed(
    model: YawSiameseRanker,
    pairs: list[dict[str, object]],
    emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
    device: torch.device,
    symmetric_only: bool = False,
    decisive_margin: float = 0.05,
    tie_eps: float = 1e-6,
) -> dict[str, float | int]:
    """Evaluate pairwise accuracy (ties scored 0.5), continuous BT loss, and 95% Wilson CI."""
    model.eval()
    use_img = model.config.mode != "pose_only"

    # Continuous Bradley-Terry loss over ALL pairs (including soft ties near 0.5)
    loss_pairs = [
        p
        for p in pairs
        if not symmetric_only or abs(float(p["yaw_a"]) + float(p["yaw_b"])) <= 3.0  # type: ignore[arg-type]
    ]
    total_loss = 0.0
    total_loss_n = 0
    if loss_pairs:
        loss_ds = CachedPairDataset(loss_pairs, emb_cache, augment_sync_flip=False)
        for batch in DataLoader(loss_ds, batch_size=128, shuffle=False):
            sa = model.score_embeddings(
                batch["ea"].to(device) if use_img else None,
                batch["eaf"].to(device) if use_img else None,
                batch["yaw_a"].to(device),
            )
            sb = model.score_embeddings(
                batch["eb"].to(device) if use_img else None,
                batch["ebf"].to(device) if use_img else None,
                batch["yaw_b"].to(device),
            )
            loss_val = bradley_terry_loss(sa, sb, batch["y"].to(device), model.config.temperature)
            n = len(batch["y"])
            total_loss += float(loss_val.item()) * n
            total_loss_n += n
    mean_loss = (total_loss / total_loss_n) if total_loss_n > 0 else 0.0

    filtered = [
        p
        for p in loss_pairs
        if abs(float(p["y_soft"]) - 0.5) >= decisive_margin  # type: ignore[arg-type]
    ]
    if not filtered:
        return {
            "acc": 0.0,
            "correct": 0.0,
            "total": 0,
            "loss": round(mean_loss, 5),
            "wilson_lo": 0.0,
            "wilson_hi": 0.0,
        }

    ds = CachedPairDataset(filtered, emb_cache, augment_sync_flip=False)
    correct = 0.0
    total = 0
    for batch in DataLoader(ds, batch_size=128, shuffle=False):
        sa = model.score_embeddings(
            batch["ea"].to(device) if use_img else None,
            batch["eaf"].to(device) if use_img else None,
            batch["yaw_a"].to(device),
        )
        sb = model.score_embeddings(
            batch["eb"].to(device) if use_img else None,
            batch["ebf"].to(device) if use_img else None,
            batch["yaw_b"].to(device),
        )
        diff = sa - sb
        targets = (batch["y"].to(device) > 0.5).float()
        is_tie = torch.abs(diff) <= tie_eps
        pred_ok = ((diff > 0).float() == targets).float()
        score = torch.where(is_tie, torch.full_like(pred_ok, 0.5), pred_ok)
        correct += float(score.sum().item())
        total += len(targets)

    acc = correct / max(total, 1)
    lo, hi = wilson_ci(correct, total)
    return {
        "acc": round(acc, 4),
        "correct": round(correct, 1),
        "total": total,
        "loss": round(mean_loss, 5),
        "wilson_lo": lo,
        "wilson_hi": hi,
    }


@torch.no_grad()
def eval_pairwise_accuracy(
    model: YawSiameseRanker,
    pairs: list[dict[str, object]],
    emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
    device: torch.device,
    symmetric_only: bool = False,
    decisive_margin: float = 0.05,
) -> float:
    return float(
        eval_pairwise_detailed(
            model,
            pairs,
            emb_cache,
            device,
            symmetric_only=symmetric_only,
            decisive_margin=decisive_margin,
        )["acc"]
    )


@torch.no_grad()
def evaluate_identities_curve_metrics(
    model: YawSiameseRanker,
    records: list[dict[str, object]],
    test_ids: set[str],
    emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None,
    canonical: CanonicalConfig,
    device: torch.device,
) -> dict[str, float]:
    """Verify Flip Equivariance |Yaw*(flip(X)) + Yaw*(X)| <= 5 deg and non-frontal dispersion."""
    by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    for r in records:
        if r["identity_id"] in test_ids:
            by_id[str(r["identity_id"])].append(r)

    use_img = model.config.mode != "pose_only"
    equiv_ok = 0
    non_frontal = 0
    left_cnt = 0
    right_cnt = 0
    evaluated = 0

    for _id, recs in sorted(by_id.items()):
        if len(recs) < 3:
            continue
        yaws = [float(r["yaw_deg"]) for r in recs]  # type: ignore[arg-type]
        yaw_t = torch.tensor(yaws, dtype=torch.float32, device=device)
        if use_img and emb_cache is not None:
            ea = torch.stack([emb_cache[str(r["crop_path"])][0] for r in recs]).to(device)
            eaf = torch.stack([emb_cache[str(r["crop_path"])][1] for r in recs]).to(device)
            scores_orig = model.score_embeddings(ea, eaf, yaw_t).cpu().tolist()
            scores_flip = model.score_embeddings(eaf, ea, -yaw_t).cpu().tolist()
        else:
            scores_orig = model.score_embeddings(None, None, yaw_t).cpu().tolist()
            scores_flip = model.score_embeddings(None, None, -yaw_t).cpu().tolist()

        res_orig = smooth_and_decide(yaws, scores_orig, canonical)
        res_flip = smooth_and_decide([-y for y in yaws], scores_flip, canonical)

        evaluated += 1
        if abs(res_flip.optimal_yaw_deg + res_orig.optimal_yaw_deg) <= 5.0:
            equiv_ok += 1
        if abs(res_orig.optimal_yaw_deg) >= canonical.symmetric_yaw_threshold_deg:
            non_frontal += 1
        if res_orig.better_side == "left":
            left_cnt += 1
        elif res_orig.better_side == "right":
            right_cnt += 1

    denom = max(evaluated, 1)
    return {
        "evaluated_identities": float(evaluated),
        "flip_equiv_rate": round(equiv_ok / denom, 4),
        "non_frontal_rate": round(non_frontal / denom, 4),
        "left_ratio": round(left_cnt / denom, 4),
        "right_ratio": round(right_cnt / denom, 4),
    }


def load_human_test_pairs(
    gate_pairs_csv: Path,
    human_votes_csv: Path,
) -> list[dict[str, object]]:
    votes: dict[str, list[str]] = defaultdict(list)
    with human_votes_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            c = row["choice"].strip().upper()
            if c in ("A", "B"):
                votes[row["pair_id"]].append(c)
    out: list[dict[str, object]] = []
    with gate_pairs_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cs = votes.get(row["pair_id"], [])
            cnt = Counter(cs)
            if not cs or cnt["A"] == cnt["B"]:
                continue
            out.append(
                {
                    "pair_id": row["pair_id"],
                    "identity_id": row["identity_id"],
                    "img_a": row["img_a"],
                    "img_b": row["img_b"],
                    "yaw_a": float(row["yaw_a"]),
                    "yaw_b": float(row["yaw_b"]),
                    "y_soft": 1.0 if cnt["A"] > cnt["B"] else 0.0,
                }
            )
    return out


def _add_emb_noise(emb: torch.Tensor, noise_std: float) -> torch.Tensor:
    if noise_std <= 0.0:
        return emb
    return F.normalize(emb + torch.randn_like(emb) * noise_std, p=2, dim=-1)


def train_and_evaluate(
    canonical: CanonicalConfig,
    splits_data: dict[str, object],
    labeled_pairs: list[dict[str, object]],
    out_dir: Path,
    mode: str = "image_yaw",
    week0_gate_report_id: str = "manual_skip",
    human_test_pairs: list[dict[str, object]] | None = None,
    epochs: int = 30,
    batch_size: int = 32,
    lr_head: float = 5e-4,
    weight_decay: float = 5e-2,
    embed_noise_std: float = 0.02,
    seed: int = 42,
    emb_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] | None = None,
    embed_dim: int = 768,
) -> RunMetrics:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ids = set(splits_data["train"])  # type: ignore[arg-type]
    val_ids = set(splits_data["val"])  # type: ignore[arg-type]
    test_ids = set(splits_data["test"])  # type: ignore[arg-type]

    # Enforce strict zero person-level leakage across splits
    tr_persons = {canonical_person_id(x) for x in train_ids}
    va_persons = {canonical_person_id(x) for x in val_ids}
    te_persons = {canonical_person_id(x) for x in test_ids}
    leak_tr_va = tr_persons & va_persons
    leak_tr_te = tr_persons & te_persons
    leak_va_te = va_persons & te_persons
    if leak_tr_va or leak_tr_te or leak_va_te:
        raise ValueError(
            f"Person-level split leakage detected: "
            f"tr&va={sorted(leak_tr_va)}, tr&te={sorted(leak_tr_te)}, va&te={sorted(leak_va_te)}"
        )

    train_pairs = [p for p in labeled_pairs if p["identity_id"] in train_ids]
    val_pairs = [p for p in labeled_pairs if p["identity_id"] in val_ids]
    test_pairs = [p for p in labeled_pairs if p["identity_id"] in test_ids]

    if mode != "pose_only" and emb_cache is None:
        all_paths = [str(r["crop_path"]) for r in splits_data["records"]]  # type: ignore[attr-defined]
        backbone = SigLIPBackbone(backbone_id=canonical.backbone_id, freeze=True)
        embed_dim = backbone.embed_dim
        emb_cache = precompute_siglip_embeddings(
            all_paths, backbone=backbone, image_size=canonical.image_size, device=device
        )

    ranker_cfg = RankerConfig(
        model_version=f"yaw_ranker_{mode}_v2",
        mode=mode,  # type: ignore[arg-type]
        backbone_id=canonical.backbone_id,
        image_size=canonical.image_size,
        embed_dim=embed_dim,
        head_hidden_dim=canonical.head_hidden_dim,
        dropout=0.3,
        freeze_backbone=True,
    )
    model = YawSiameseRanker(config=ranker_cfg, backbone=None).to(device)
    optimizer = torch.optim.AdamW(model.head.parameters(), lr=lr_head, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(epochs, 1))

    # Sync flip augmentation is mathematically a no-op under exact structural symmetrization
    train_ds = CachedPairDataset(train_pairs, emb_cache, augment_sync_flip=False)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    best_val_loss = float("inf")
    best_epoch = 0
    best_state = None
    use_img = mode != "pose_only"

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            if use_img:
                ea = _add_emb_noise(batch["ea"].to(device), embed_noise_std)
                eaf = _add_emb_noise(batch["eaf"].to(device), embed_noise_std)
                eb = _add_emb_noise(batch["eb"].to(device), embed_noise_std)
                ebf = _add_emb_noise(batch["ebf"].to(device), embed_noise_std)
            else:
                ea = eaf = eb = ebf = None
            sa = model.score_embeddings(ea, eaf, batch["yaw_a"].to(device))
            sb = model.score_embeddings(eb, ebf, batch["yaw_b"].to(device))
            loss = bradley_terry_loss(sa, sb, batch["y"].to(device), ranker_cfg.temperature)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_stats = eval_pairwise_detailed(
            model, val_pairs or train_pairs, emb_cache, device, symmetric_only=False
        )
        v_loss = float(val_stats["loss"])
        if v_loss <= best_val_loss:
            best_val_loss = v_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.head.state_dict().items()}

    if best_state is not None:
        model.head.load_state_dict(best_state)

    val_sym_stats = eval_pairwise_detailed(
        model, val_pairs or train_pairs, emb_cache, device, symmetric_only=True
    )
    test_vlm_stats = eval_pairwise_detailed(
        model, test_pairs, emb_cache, device, symmetric_only=False
    )
    test_sym_stats = eval_pairwise_detailed(
        model, test_pairs, emb_cache, device, symmetric_only=True
    )
    test_human_acc = (
        eval_pairwise_accuracy(model, human_test_pairs, emb_cache, device, symmetric_only=False)
        if human_test_pairs
        else None
    )
    curve_stats = evaluate_identities_curve_metrics(
        model,
        records=splits_data["records"],  # type: ignore[arg-type]
        test_ids=test_ids,
        emb_cache=emb_cache,
        canonical=canonical,
        device=device,
    )

    metrics = RunMetrics(
        week0_gate_report_id=week0_gate_report_id,
        val_sym_acc=float(val_sym_stats["acc"]),
        test_vlm_acc=float(test_vlm_stats["acc"]),
        test_human_acc=round(test_human_acc, 4) if test_human_acc is not None else None,
        flip_equiv_rate=curve_stats["flip_equiv_rate"],
        non_frontal_rate=curve_stats["non_frontal_rate"],
        left_ratio=curve_stats["left_ratio"],
        right_ratio=curve_stats["right_ratio"],
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_artifact(out_dir)
    (out_dir / "metrics.json").write_text(metrics.model_dump_json(indent=2), encoding="utf-8")
    n_params = sum(p.numel() for p in model.head.parameters())
    details = {
        "model_version": ranker_cfg.model_version,
        "seed": seed,
        "best_epoch": best_epoch,
        "best_val_loss": round(best_val_loss, 5),
        "trainable_params": n_params,
        "person_counts": {
            "train": len(tr_persons),
            "val": len(va_persons),
            "test": len(te_persons),
        },
        "person_leakage": 0,
        "pair_counts": {"train": len(train_pairs), "val": len(val_pairs), "test": len(test_pairs)},
        "val_sym": val_sym_stats,
        "test_vlm": test_vlm_stats,
        "test_sym": test_sym_stats,
        "curve_stats": curve_stats,
    }
    (out_dir / "metrics_detailed.json").write_text(
        json.dumps(details, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    report_md = (
        f"# Evaluation Report ({ranker_cfg.model_version}, seed={seed})\n\n"
        f"- `person_leakage`: 0 (persons: train={len(tr_persons)}, val={len(va_persons)}, "
        f"test={len(te_persons)})\n"
        f"- `trainable_params`: {n_params:,} (head_hidden_dim={ranker_cfg.head_hidden_dim}, "
        f"dropout={ranker_cfg.dropout})\n"
        f"- `best_epoch`: {best_epoch}/{epochs} (val_loss={best_val_loss:.5f})\n"
        f"- `val_sym_acc`: {val_sym_stats['acc']:.4f} "
        f"({val_sym_stats['correct']}/{val_sym_stats['total']}, "
        f"95% CI [{val_sym_stats['wilson_lo']:.3f}, {val_sym_stats['wilson_hi']:.3f}])\n"
        f"- `test_vlm_acc`: {test_vlm_stats['acc']:.4f} "
        f"({test_vlm_stats['correct']}/{test_vlm_stats['total']}, "
        f"95% CI [{test_vlm_stats['wilson_lo']:.3f}, {test_vlm_stats['wilson_hi']:.3f}])\n"
        f"- `test_sym_acc`: {test_sym_stats['acc']:.4f} "
        f"({test_sym_stats['correct']}/{test_sym_stats['total']}, "
        f"95% CI [{test_sym_stats['wilson_lo']:.3f}, {test_sym_stats['wilson_hi']:.3f}])\n"
        f"- `test_human_acc`: {metrics.test_human_acc}\n"
        f"- `flip_equiv_rate`: {metrics.flip_equiv_rate:.4f}\n"
        f"- `non_frontal_rate`: {metrics.non_frontal_rate:.4f} "
        f"(left={metrics.left_ratio:.2f}, right={metrics.right_ratio:.2f})\n"
    )
    (out_dir / "eval_report.md").write_text(report_md, encoding="utf-8")
    print(
        f"[seed={seed}] best_epoch={best_epoch} val_loss={best_val_loss:.5f} "
        f"test_vlm={test_vlm_stats['acc']:.4f} ({test_vlm_stats['correct']}/"
        f"{test_vlm_stats['total']}) test_sym={test_sym_stats['acc']:.4f} "
        f"({test_sym_stats['correct']}/{test_sym_stats['total']})"
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train & evaluate YawSiameseRanker.")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--splits", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--gate-pairs", type=Path, default=None)
    parser.add_argument("--human-test-votes", type=Path, default=None)
    parser.add_argument("--week0-gate-report", type=Path, default=None)
    parser.add_argument("--mode", choices=["image_yaw", "pose_only"], default="image_yaw")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--embed-noise-std", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seeds", type=int, default=1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    canonical = CanonicalConfig.load(args.config)
    splits_data = json.loads(args.splits.read_text(encoding="utf-8"))
    labeled_pairs = [
        json.loads(line)
        for line in args.labels.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    human_pairs = (
        load_human_test_pairs(args.gate_pairs, args.human_test_votes)
        if args.gate_pairs and args.human_test_votes
        else None
    )
    gate_id = args.week0_gate_report.stem if args.week0_gate_report else "unverified_dev"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    shared_cache = None
    embed_dim = 768
    if args.mode != "pose_only":
        all_paths = [str(r["crop_path"]) for r in splits_data["records"]]
        backbone = SigLIPBackbone(backbone_id=canonical.backbone_id, freeze=True)
        embed_dim = backbone.embed_dim
        shared_cache = precompute_siglip_embeddings(
            all_paths, backbone=backbone, image_size=canonical.image_size, device=device
        )

    all_vlm: list[float] = []
    all_sym: list[float] = []
    primary_metrics: RunMetrics | None = None
    for offset in range(max(1, args.eval_seeds)):
        cur_seed = args.seed + offset
        target_dir = args.out if offset == 0 else (args.out.parent / f"{args.out.name}_s{cur_seed}")
        m = train_and_evaluate(
            canonical=canonical,
            splits_data=splits_data,
            labeled_pairs=labeled_pairs,
            out_dir=target_dir,
            mode=args.mode,
            week0_gate_report_id=gate_id,
            human_test_pairs=human_pairs,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr_head=args.lr,
            weight_decay=args.weight_decay,
            embed_noise_std=args.embed_noise_std,
            seed=cur_seed,
            emb_cache=shared_cache,
            embed_dim=embed_dim,
        )
        det = json.loads((target_dir / "metrics_detailed.json").read_text(encoding="utf-8"))
        all_vlm.append(float(det["test_vlm"]["acc"]))
        all_sym.append(float(det["test_sym"]["acc"]))
        if offset == 0:
            primary_metrics = m

    if args.eval_seeds > 1:
        summary = {
            "seeds": [args.seed + i for i in range(args.eval_seeds)],
            "test_vlm_acc_mean": round(float(np.mean(all_vlm)), 4),
            "test_vlm_acc_std": round(float(np.std(all_vlm)), 4),
            "test_sym_acc_mean": round(float(np.mean(all_sym)), 4),
            "test_sym_acc_std": round(float(np.std(all_sym)), 4),
        }
        (args.out / "multi_seed_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print("Multi-seed summary:", json.dumps(summary))

    assert primary_metrics is not None
    print(primary_metrics.model_dump_json(indent=2))


if __name__ == "__main__":
    main()
