"""Unit tests for static sparse graph VLM labeling and mini-gate verification."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from PIL import Image

from ml.labeling.label_vlm_vllm import (
    build_sparse_pairs,
    combine_swap_results,
    label_pairs_with_judge,
    parse_winner,
)
from ml.labeling.mini_gate import sample_gate_pairs, verify_gate


class MockJudge:
    def __init__(self, responses: list[str]) -> None:
        self._responses = responses
        self._idx = 0

    def judge_batch(self, composites: list[Image.Image], prompt: str) -> list[str]:
        out = []
        for _ in composites:
            out.append(self._responses[self._idx % len(self._responses)])
            self._idx += 1
        return out


def _make_dummy_splits(tmp_path: Path) -> Path:
    records = []
    buckets = [-30.0, -20.0, -10.0, 0.0, 10.0, 20.0, 30.0]
    for pid in ["id_0", "id_1", "id_2"]:
        for b in buckets:
            img_p = tmp_path / f"{pid}_{int(b)}.png"
            Image.new("RGB", (64, 64), color=(120, 120, 120)).save(img_p)
            records.append(
                {
                    "identity_id": pid,
                    "bucket_deg": b,
                    "yaw_deg": b,
                    "pitch_deg": 0.0,
                    "roll_deg": 0.0,
                    "crop_path": str(img_p),
                }
            )
    splits = {"train": ["id_0"], "val": ["id_1"], "test": ["id_2"], "records": records}
    splits_path = tmp_path / "splits.json"
    splits_path.write_text(json.dumps(splits), encoding="utf-8")
    return splits_path


def test_sparse_graph_covers_all_symmetric_pairs(tmp_path: Path) -> None:
    splits = json.loads(_make_dummy_splits(tmp_path).read_text(encoding="utf-8"))
    tasks = build_sparse_pairs(splits)
    # 3 identities x (3 symmetric + 6 adjacent + 2 extra frontal outer = 11..13 pairs)
    id0_tasks = [t for t in tasks if t.identity_id == "id_0"]
    sym_edges = {
        (min(t.yaw_a, t.yaw_b), max(t.yaw_a, t.yaw_b))
        for t in id0_tasks
        if abs(t.yaw_a + t.yaw_b) < 1e-3
    }
    assert sym_edges == {(-30.0, 30.0), (-20.0, 20.0), (-10.0, 10.0)}


def test_swap_combiner_and_labeler_produces_ties_on_disagreement(tmp_path: Path) -> None:
    assert parse_winner('{"winner": "A"}') == "A"
    assert combine_swap_results("A", "B") == (1.0, True)
    assert combine_swap_results("B", "A") == (0.0, True)
    assert combine_swap_results("A", "A") == (0.5, False)

    splits = json.loads(_make_dummy_splits(tmp_path).read_text(encoding="utf-8"))
    tasks = build_sparse_pairs(splits)[:2]
    # Pair 0: AB->A, BA->B (consistent 1.0); Pair 1: AB->A, BA->A (inconsistent 0.5)
    judge = MockJudge(['{"winner": "A"}', '{"winner": "A"}', '{"winner": "B"}', '{"winner": "A"}'])
    out_jsonl = tmp_path / "labeled.jsonl"
    stats = label_pairs_with_judge(tasks, judge, out_jsonl, batch_size=2)
    assert stats["consistent"] == 1
    assert stats["ties"] == 1


def test_mini_gate_samples_only_test_split_and_enforces_threshold(tmp_path: Path) -> None:
    splits_path = _make_dummy_splits(tmp_path)
    gate_csv = tmp_path / "gate_pairs.csv"
    rows = sample_gate_pairs(splits_path, gate_csv, num_pairs=6, seed=42)
    assert len(rows) > 0
    assert all(r["identity_id"] == "id_2" for r in rows)  # strictly test split

    votes_csv = tmp_path / "votes.csv"
    with votes_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pair_id", "rater_id", "choice"])
        for r in rows:
            for rater in ("r1", "r2", "r3"):
                w.writerow([r["pair_id"], rater, "A"])

    # VLM agrees on only 1 pair -> fails 70% gate
    vlm_jsonl = tmp_path / "vlm_preds.jsonl"
    with vlm_jsonl.open("w", encoding="utf-8") as f:
        for i, r in enumerate(rows):
            y = 1.0 if i == 0 else 0.0
            f.write(json.dumps({"pair_id": r["pair_id"], "y_soft": y}) + "\n")

    rep = verify_gate(gate_csv, votes_csv, vlm_jsonl, tmp_path / "report.json", min_agreement=0.70)
    assert rep["passed"] is False


def test_create_judge_backend_selection(monkeypatch) -> None:
    import builtins

    import pytest

    from ml.labeling import label_vlm_vllm as mod

    calls: list[str] = []

    class _FakeTransformers:
        def __init__(self, model_id: str, sub_batch_size: int = 8) -> None:
            calls.append(f"transformers:{model_id}:{sub_batch_size}")

    class _FakeVLLM:
        def __init__(self, model_id: str) -> None:
            calls.append(f"vllm:{model_id}")

    monkeypatch.setattr(mod, "TransformersQwenVLJudge", _FakeTransformers)
    monkeypatch.setattr(mod, "VLLMQwenVLJudge", _FakeVLLM)

    mod.create_judge(backend="transformers", model_id="m1", sub_batch_size=4)
    mod.create_judge(backend="vllm", model_id="m2")

    real_import = builtins.__import__

    def _no_vllm(name, *args, **kwargs):
        if name == "vllm":
            raise ImportError("vllm not installed")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _no_vllm)
    mod.create_judge(backend="auto", model_id="m3", sub_batch_size=6)

    assert calls == ["transformers:m1:4", "vllm:m2", "transformers:m3:6"]
    with pytest.raises(ValueError, match="Unsupported backend"):
        mod.create_judge(backend="unknown")


def test_logprob_labeling_cancels_position_bias_and_keeps_transitivity(tmp_path: Path) -> None:
    from ml.labeling.label_vlm_vllm import PairTask, label_pairs_with_logprob

    # Three crops with true latent quality: img_0 (3.0) > img_1 (1.5) > img_2 (0.0)
    quality = {}
    paths = []
    for i, val in enumerate([3.0, 1.5, 0.0]):
        p = tmp_path / f"q_{i}.png"
        Image.new("RGB", (32, 32), color=(int(val * 60), 100, 100)).save(p)
        paths.append(p)
        quality[int(val * 60)] = val

    class BiasedLogitJudge:
        """Always adds +3.0 bias to position A (Image 1)."""

        def score_ab_logits_batch(
            self,
            pairs_imgs: list[tuple[Image.Image, Image.Image]],
            prompt: str,
        ) -> list[float]:
            out = []
            for img_a, img_b in pairs_imgs:
                qa = quality[img_a.getpixel((0, 0))[0]]
                qb = quality[img_b.getpixel((0, 0))[0]]
                out.append((qa - qb) + 3.0)
            return out

    tasks = [
        PairTask("p01", "id_0", str(paths[0]), str(paths[1]), -20.0, 0.0),
        PairTask("p12", "id_0", str(paths[1]), str(paths[2]), 0.0, 20.0),
        PairTask("p02", "id_0", str(paths[0]), str(paths[2]), -20.0, 20.0),
    ]
    out_jsonl = tmp_path / "logprob.jsonl"
    stats = label_pairs_with_logprob(tasks, BiasedLogitJudge(), out_jsonl, batch_size=3)
    rows = [json.loads(line) for line in out_jsonl.read_text().splitlines()]
    assert all(r["y_soft"] > 0.7 for r in rows)  # true order recovered despite +3.0 bias
    assert stats["ab_A_rate"] == 1.0  # raw position bias detected
    assert stats["triangle_transitivity"] == 1.0
    assert stats["decisive_rate"] == 1.0
