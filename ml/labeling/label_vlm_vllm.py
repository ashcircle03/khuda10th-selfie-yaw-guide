"""Static sparse comparison graph + 4x RTX 3090 data-parallel local VLM pairwise labeler."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Protocol

from PIL import Image, ImageDraw

FIXED_PROMPT = (
    "You are comparing two portrait photos of the SAME person taken from different horizontal "
    "camera angles (Left image = A, Right image = B). Ignore minor expression or lighting "
    "differences and judge strictly which camera angle is more flattering and attractive for "
    "a selfie/profile photo (jawline, facial contour, proportion, naturalness). "
    'Respond with JSON only: {"winner": "A"} or {"winner": "B"}.'
)
DUAL_IMAGE_PROMPT = (
    "You are comparing two portrait photos of the SAME person taken from different horizontal "
    "camera angles. Image 1 is A. Image 2 is B. Ignore minor expression or lighting differences "
    "and judge strictly which camera angle is more flattering and attractive for a selfie/profile "
    "photo (jawline, facial contour, proportion, naturalness). "
    "Respond with a single letter only: A or B."
)
PROMPT_HASH = hashlib.sha256(FIXED_PROMPT.encode("utf-8")).hexdigest()[:12]
DUAL_PROMPT_HASH = hashlib.sha256(DUAL_IMAGE_PROMPT.encode("utf-8")).hexdigest()[:12]
WINNER_RE = re.compile(r'"winner"\s*:\s*"([AB])"', re.IGNORECASE)


@dataclass(frozen=True)
class PairTask:
    pair_id: str
    identity_id: str
    img_a: str
    img_b: str
    yaw_a: float
    yaw_b: float


class VLMJudge(Protocol):
    def judge_batch(self, composites: list[Image.Image], prompt: str) -> list[str]: ...


def parse_winner(text: str) -> str | None:
    m = WINNER_RE.search(text)
    if m:
        return m.group(1).upper()
    stripped = text.strip().upper()
    if stripped in ("A", "B"):
        return stripped
    return None


def make_side_by_side(
    img_a_path: str | Path,
    img_b_path: str | Path,
    size: int = 224,
) -> Image.Image:
    """Create 448x252 side-by-side composite with explicit A/B header labels."""
    header = 28
    canvas = Image.new("RGB", (size * 2, size + header), color=(20, 20, 20))
    im_a = Image.open(img_a_path).convert("RGB").resize((size, size))
    im_b = Image.open(img_b_path).convert("RGB").resize((size, size))
    canvas.paste(im_a, (0, header))
    canvas.paste(im_b, (size, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((size // 2 - 6, 6), "A", fill=(255, 255, 255))
    draw.text((size + size // 2 - 6, 6), "B", fill=(255, 255, 255))
    return canvas


def build_sparse_pairs(
    splits_data: dict[str, object],
    min_yaw_gap_deg: float = 0.0,
) -> list[PairTask]:
    """Build deterministic static sparse comparison graph per identity:
    - All symmetric pairs (-theta, +theta)
    - Adjacent (or step-2 when min_yaw_gap_deg filters narrow pairs) yaw pairs
    - Frontal (closest to 0 deg) anchor pairs to outer angles
    """
    by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in splits_data["records"]:  # type: ignore[attr-defined]
        by_id[str(rec["identity_id"])].append(rec)

    tasks: list[PairTask] = []
    counter = 0
    for identity_id, recs in sorted(by_id.items()):
        recs_sorted = sorted(recs, key=lambda r: float(r["yaw_deg"]))  # type: ignore[arg-type]
        seen_edges: set[tuple[int, int]] = set()

        def _add_edge(
            i: int,
            j: int,
            *,
            _id: str = identity_id,
            _recs: list[dict[str, object]] = recs_sorted,
            _seen: set[tuple[int, int]] = seen_edges,
            _force: bool = False,
        ) -> None:
            nonlocal counter
            a, b = (i, j) if i < j else (j, i)
            if a == b or (a, b) in _seen:
                return
            ra, rb = _recs[a], _recs[b]
            ya = float(ra["yaw_deg"])  # type: ignore[arg-type]
            yb = float(rb["yaw_deg"])  # type: ignore[arg-type]
            if not _force and min_yaw_gap_deg > 0.0 and abs(ya - yb) < min_yaw_gap_deg:
                return
            _seen.add((a, b))
            tasks.append(
                PairTask(
                    pair_id=f"{_id}_{counter:05d}",
                    identity_id=_id,
                    img_a=str(ra["crop_path"]),
                    img_b=str(rb["crop_path"]),
                    yaw_a=ya,
                    yaw_b=yb,
                )
            )
            counter += 1

        # 1. Symmetric pairs (-theta, +theta)
        bucket_idx = {float(r["bucket_deg"]): idx for idx, r in enumerate(recs_sorted)}  # type: ignore[arg-type]
        for b, idx in sorted(bucket_idx.items()):
            if b < -4.0 and (-b) in bucket_idx:
                _add_edge(idx, bucket_idx[-b], _force=True)

        # 2. Adjacent + step-2 + step-3 pairs when min_yaw_gap_deg filters narrow gaps
        for i in range(len(recs_sorted) - 1):
            _add_edge(i, i + 1)
        if min_yaw_gap_deg > 0.0:
            for i in range(len(recs_sorted) - 2):
                _add_edge(i, i + 2)
            for i in range(len(recs_sorted) - 3):
                _add_edge(i, i + 3)

        # 3. Frontal anchor to outer angles (every bucket when min_yaw_gap_deg > 0, else every 2)
        frontal_idx = min(
            range(len(recs_sorted)),
            key=lambda i: abs(float(recs_sorted[i]["yaw_deg"])),  # type: ignore[arg-type]
        )
        step = 1 if min_yaw_gap_deg > 0.0 else 2
        for i in range(0, len(recs_sorted), step):
            _add_edge(frontal_idx, i)

    return tasks


def combine_swap_results(winner_ab: str | None, winner_ba: str | None) -> tuple[float, bool]:
    """Convert bidirectional (A,B) & (B,A) judgments to Bradley-Terry soft label y_soft.

    - Consistent A wins (ab=='A' and ba=='B') -> (1.0, True)
    - Consistent B wins (ab=='B' and ba=='A') -> (0.0, True)
    - Disagreement or parse failure -> (0.5, False) tie soft label
    """
    if winner_ab == "A" and winner_ba == "B":
        return 1.0, True
    if winner_ab == "B" and winner_ba == "A":
        return 0.0, True
    return 0.5, False


def label_pairs_with_judge(
    tasks: list[PairTask],
    judge: VLMJudge,
    out_jsonl: Path,
    batch_size: int = 32,
    max_queries: int = 60_000,
    max_retries: int = 2,
) -> dict[str, int]:
    """Run bidirectional swap labeling with resume support and query budget cap."""
    done_ids: set[str] = set()
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    done_ids.add(json.loads(line)["pair_id"])

    pending = [t for t in tasks if t.pair_id not in done_ids]
    max_pairs = max_queries // 2
    pending = pending[:max_pairs]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    stats = {"labeled": 0, "consistent": 0, "ties": 0, "queries_used": 0}

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            ab_imgs = [make_side_by_side(t.img_a, t.img_b) for t in chunk]
            ba_imgs = [make_side_by_side(t.img_b, t.img_a) for t in chunk]

            ab_winners: list[str | None] = [None] * len(chunk)
            ba_winners: list[str | None] = [None] * len(chunk)

            for _attempt in range(max_retries + 1):
                missing_ab = [i for i, w in enumerate(ab_winners) if w is None]
                missing_ba = [i for i, w in enumerate(ba_winners) if w is None]
                if not missing_ab and not missing_ba:
                    break
                imgs_to_run = [ab_imgs[i] for i in missing_ab] + [ba_imgs[i] for i in missing_ba]
                raw_outputs = judge.judge_batch(imgs_to_run, FIXED_PROMPT)
                stats["queries_used"] += len(imgs_to_run)
                for idx_pos, raw in zip(
                    missing_ab, raw_outputs[: len(missing_ab)], strict=True
                ):
                    ab_winners[idx_pos] = parse_winner(raw)
                for idx_pos, raw in zip(
                    missing_ba, raw_outputs[len(missing_ab) :], strict=True
                ):
                    ba_winners[idx_pos] = parse_winner(raw)

            for t, w_ab, w_ba in zip(chunk, ab_winners, ba_winners, strict=True):
                y_soft, consistent = combine_swap_results(w_ab, w_ba)
                stats["labeled"] += 1
                if consistent:
                    stats["consistent"] += 1
                else:
                    stats["ties"] += 1
                rec = {
                    "pair_id": t.pair_id,
                    "identity_id": t.identity_id,
                    "img_a": t.img_a,
                    "img_b": t.img_b,
                    "yaw_a": t.yaw_a,
                    "yaw_b": t.yaw_b,
                    "y_soft": y_soft,
                    "swap_consistent": consistent,
                    "prompt_hash": PROMPT_HASH,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
    return stats


class VLLMQwenVLJudge:
    """Single-GPU vLLM wrapper for Qwen/Qwen2.5-VL-7B-Instruct (launch 4 shards on 4x3090)."""

    def __init__(self, model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct", gpu_mem_util: float = 0.88):
        from transformers import AutoProcessor
        from vllm import LLM, SamplingParams

        self.processor = AutoProcessor.from_pretrained(model_id)
        self.llm = LLM(
            model=model_id,
            max_model_len=2048,
            gpu_memory_utilization=gpu_mem_util,
            limit_mm_per_prompt={"image": 1},
        )
        self.sampling = SamplingParams(temperature=0.0, max_tokens=24)

    def judge_batch(self, composites: list[Image.Image], prompt: str) -> list[str]:
        inputs = []
        for img in composites:
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": img},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs.append({"prompt": text, "multi_modal_data": {"image": img}})
        outputs = self.llm.generate(inputs, sampling_params=self.sampling)
        return [o.outputs[0].text for o in outputs]


def _sigmoid_clamped(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, x))))


class LogitPairJudge(Protocol):
    def score_ab_logits_batch(
        self,
        pairs_imgs: list[tuple[Image.Image, Image.Image]],
        prompt: str,
    ) -> list[float]: ...


def compute_label_diagnostics(rows: list[dict[str, object]]) -> dict[str, float | int]:
    """Compute position-bias, swap-consistency, decisiveness, and triangle transitivity."""
    n = len(rows)
    if n == 0:
        return {
            "labeled": 0,
            "consistent": 0,
            "hard_consistency_rate": 0.0,
            "ab_A_rate": 0.0,
            "ba_A_rate": 0.0,
            "debiased_A_rate": 0.0,
            "decisive_rate": 0.0,
            "triangles_evaluated": 0,
            "triangle_transitivity": 0.0,
        }

    consistent = sum(1 for r in rows if bool(r.get("swap_consistent")))
    ab_a = sum(1 for r in rows if r.get("winner_ab") == "A")
    ba_a = sum(1 for r in rows if r.get("winner_ba") == "A")
    deb_a = sum(1 for r in rows if float(r["y_soft"]) > 0.5)  # type: ignore[arg-type]
    decisive = sum(
        1 for r in rows if abs(float(r["y_soft"]) - 0.5) >= 0.05  # type: ignore[arg-type]
    )

    # Triangle transitivity on decisive edges within each identity
    adj: dict[str, dict[tuple[str, str], int]] = defaultdict(dict)
    nodes_by_id: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        y_soft = float(r["y_soft"])  # type: ignore[arg-type]
        if abs(y_soft - 0.5) < 0.05:
            continue
        pid = str(r["identity_id"])
        u, v = str(r["img_a"]), str(r["img_b"])
        nodes_by_id[pid].add(u)
        nodes_by_id[pid].add(v)
        pref = 1 if y_soft > 0.5 else -1
        adj[pid][(u, v)] = pref
        adj[pid][(v, u)] = -pref

    tri_total = 0
    tri_acyclic = 0
    for pid, nodes in nodes_by_id.items():
        edge_map = adj[pid]
        for u, v, w in combinations(sorted(nodes), 3):
            if (u, v) in edge_map and (v, w) in edge_map and (u, w) in edge_map:
                # Cycle iff u>v>w>u or u<v<w<u
                uv, vw, wu = edge_map[(u, v)], edge_map[(v, w)], -edge_map[(u, w)]
                is_cycle = uv == vw == wu
                tri_total += 1
                if not is_cycle:
                    tri_acyclic += 1

    return {
        "labeled": n,
        "consistent": consistent,
        "hard_consistency_rate": round(consistent / n, 4),
        "ab_A_rate": round(ab_a / n, 4),
        "ba_A_rate": round(ba_a / n, 4),
        "debiased_A_rate": round(deb_a / n, 4),
        "decisive_rate": round(decisive / n, 4),
        "triangles_evaluated": tri_total,
        "triangle_transitivity": round(tri_acyclic / tri_total, 4) if tri_total > 0 else 0.0,
    }


def label_pairs_with_logprob(
    tasks: list[PairTask],
    judge: LogitPairJudge,
    out_jsonl: Path,
    batch_size: int = 16,
    max_queries: int = 60_000,
) -> dict[str, float | int]:
    """Position-debiased pairwise scoring using exact first-token logit difference.

    Computes delta_debiased = 0.5 * (delta_ab - delta_ba), cancelling additive A/B position bias.
    """
    done_ids: set[str] = set()
    existing_rows: list[dict[str, object]] = []
    if out_jsonl.exists():
        with out_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    done_ids.add(obj["pair_id"])
                    existing_rows.append(obj)

    pending = [t for t in tasks if t.pair_id not in done_ids]
    max_pairs = max_queries // 2
    pending = pending[:max_pairs]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    new_rows: list[dict[str, object]] = []
    queries_used = 0

    with out_jsonl.open("a", encoding="utf-8") as fout:
        for start in range(0, len(pending), batch_size):
            chunk = pending[start : start + batch_size]
            ab_pairs = [
                (
                    Image.open(t.img_a).convert("RGB").resize((224, 224)),
                    Image.open(t.img_b).convert("RGB").resize((224, 224)),
                )
                for t in chunk
            ]
            ba_pairs = [(b, a) for a, b in ab_pairs]
            all_deltas = judge.score_ab_logits_batch(ab_pairs + ba_pairs, DUAL_IMAGE_PROMPT)
            queries_used += len(ab_pairs) * 2
            deltas_ab = all_deltas[: len(chunk)]
            deltas_ba = all_deltas[len(chunk) :]

            for t, d_ab, d_ba in zip(chunk, deltas_ab, deltas_ba, strict=True):
                d_deb = 0.5 * (d_ab - d_ba)
                y_soft = _sigmoid_clamped(d_deb)
                w_ab = "A" if d_ab > 0.0 else "B"
                w_ba = "A" if d_ba > 0.0 else "B"
                consistent = (d_ab > 0.0 and d_ba < 0.0) or (d_ab < 0.0 and d_ba > 0.0)
                rec: dict[str, object] = {
                    "pair_id": t.pair_id,
                    "identity_id": t.identity_id,
                    "img_a": t.img_a,
                    "img_b": t.img_b,
                    "yaw_a": t.yaw_a,
                    "yaw_b": t.yaw_b,
                    "y_soft": round(y_soft, 6),
                    "delta_ab": round(d_ab, 5),
                    "delta_ba": round(d_ba, 5),
                    "delta_debiased": round(d_deb, 5),
                    "winner_ab": w_ab,
                    "winner_ba": w_ba,
                    "swap_consistent": consistent,
                    "scoring_mode": "logprob",
                    "prompt_hash": DUAL_PROMPT_HASH,
                }
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                new_rows.append(rec)
            fout.flush()

    stats = compute_label_diagnostics(existing_rows + new_rows)
    stats["queries_used"] = queries_used
    return stats


class TransformersQwenVLJudge:
    """Single-GPU PyTorch/Transformers wrapper for Qwen2.5-VL-7B-Instruct (no vLLM wheel needed)."""

    def __init__(
        self,
        model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
        sub_batch_size: int = 8,
        device: str = "cuda",
    ) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.sub_batch_size = max(1, sub_batch_size)
        self.processor = AutoProcessor.from_pretrained(model_id)
        if hasattr(self.processor, "tokenizer"):
            self.processor.tokenizer.padding_side = "left"
            self.tok_a = int(self.processor.tokenizer.encode("A", add_special_tokens=False)[-1])
            self.tok_b = int(self.processor.tokenizer.encode("B", add_special_tokens=False)[-1])
        else:
            raise RuntimeError("Processor tokenizer is required for logit scoring")

        model_cls = AutoModelForImageTextToText
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        try:
            try:
                self.model = model_cls.from_pretrained(
                    model_id,
                    dtype=dtype,
                    attn_implementation="sdpa",
                )
            except TypeError:
                self.model = model_cls.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                )
        except Exception:
            from transformers import Qwen2_5_VLForConditionalGeneration

            try:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id,
                    dtype=dtype,
                )
            except TypeError:
                self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
                    model_id,
                    torch_dtype=dtype,
                )
        self.model.to(self.device).eval()

    def score_ab_logits_batch(
        self,
        pairs_imgs: list[tuple[Image.Image, Image.Image]],
        prompt: str,
    ) -> list[float]:
        import torch

        deltas: list[float] = []
        for start in range(0, len(pairs_imgs), self.sub_batch_size):
            chunk = pairs_imgs[start : start + self.sub_batch_size]
            texts: list[str] = []
            flat_imgs: list[Image.Image] = []
            for img_a, img_b in chunk:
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
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
                flat_imgs.extend([img_a, img_b])

            inputs = self.processor(
                text=texts,
                images=flat_imgs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                logits = self.model(**inputs).logits[:, -1, :]
                diff = (logits[:, self.tok_a] - logits[:, self.tok_b]).float().cpu().tolist()
            deltas.extend(float(d) for d in diff)
        return deltas

    def judge_batch(self, composites: list[Image.Image], prompt: str) -> list[str]:
        import torch

        results: list[str] = []
        for start in range(0, len(composites), self.sub_batch_size):
            batch_imgs = composites[start : start + self.sub_batch_size]
            texts = []
            for _ in batch_imgs:
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image"},
                            {"type": "text", "text": prompt},
                        ],
                    }
                ]
                texts.append(
                    self.processor.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            inputs = self.processor(
                text=texts,
                images=batch_imgs,
                padding=True,
                return_tensors="pt",
            ).to(self.device)
            prompt_len = int(inputs["input_ids"].shape[1])
            with torch.inference_mode():
                generated = self.model.generate(
                    **inputs,
                    max_new_tokens=24,
                    do_sample=False,
                )
            trimmed = generated[:, prompt_len:]
            decoded = self.processor.batch_decode(trimmed, skip_special_tokens=True)
            results.extend(decoded)
        return results


def create_judge(
    backend: str = "auto",
    model_id: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    sub_batch_size: int = 8,
) -> VLMJudge:
    if backend == "vllm":
        return VLLMQwenVLJudge(model_id=model_id)
    if backend == "transformers":
        return TransformersQwenVLJudge(model_id=model_id, sub_batch_size=sub_batch_size)
    if backend == "auto":
        try:
            import vllm  # noqa: F401
        except ImportError:
            return TransformersQwenVLJudge(model_id=model_id, sub_batch_size=sub_batch_size)
        return VLLMQwenVLJudge(model_id=model_id)
    raise ValueError(f"Unsupported backend: {backend}")


def load_pairs_from_csv(pairs_csv: Path) -> list[PairTask]:
    tasks: list[PairTask] = []
    with pairs_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            tasks.append(
                PairTask(
                    pair_id=row["pair_id"],
                    identity_id=row["identity_id"],
                    img_a=row["img_a"],
                    img_b=row["img_b"],
                    yaw_a=float(row["yaw_a"]),
                    yaw_b=float(row["yaw_b"]),
                )
            )
    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(description="Local pairwise VLM labeler (4x3090 sharded).")
    src = parser.add_mutually_exclusive_group(required=True)
    src.add_argument("--splits", type=Path, help="splits.json for full sparse-graph labeling")
    src.add_argument("--pairs-csv", type=Path, help="gate_pairs.csv for mini-gate evaluation")
    parser.add_argument("--out", type=Path, required=True, help="Output JSONL path")
    parser.add_argument("--model-id", type=str, default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--backend", choices=["auto", "transformers", "vllm"], default="auto")
    parser.add_argument("--scoring-mode", choices=["auto", "logprob", "generate"], default="auto")
    parser.add_argument("--min-yaw-gap", type=float, default=10.0)
    parser.add_argument("--sub-batch-size", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-queries", type=int, default=60_000)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-idx", type=int, default=0)
    args = parser.parse_args()

    if args.pairs_csv is not None:
        all_tasks = load_pairs_from_csv(args.pairs_csv)
    else:
        splits = json.loads(args.splits.read_text(encoding="utf-8"))
        all_tasks = build_sparse_pairs(splits, min_yaw_gap_deg=args.min_yaw_gap)

    shard_tasks = [t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_idx]
    judge = create_judge(
        backend=args.backend,
        model_id=args.model_id,
        sub_batch_size=args.sub_batch_size,
    )
    use_logprob = args.scoring_mode == "logprob" or (
        args.scoring_mode == "auto" and hasattr(judge, "score_ab_logits_batch")
    )
    if use_logprob:
        stats = label_pairs_with_logprob(
            tasks=shard_tasks,
            judge=judge,  # type: ignore[arg-type]
            out_jsonl=args.out,
            batch_size=args.batch_size,
            max_queries=args.max_queries,
        )
    else:
        stats = label_pairs_with_judge(
            tasks=shard_tasks,
            judge=judge,
            out_jsonl=args.out,
            batch_size=args.batch_size,
            max_queries=args.max_queries,
        )
    print(f"Shard {args.shard_idx}/{args.num_shards} complete: {json.dumps(stats)}")


if __name__ == "__main__":
    main()
