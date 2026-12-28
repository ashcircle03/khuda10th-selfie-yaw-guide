"""Mini-gate CLI: held-out pair sampling, Gradio vote UI, Q-Align baseline, and verification."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def sample_gate_pairs(
    splits_path: Path,
    out_csv: Path,
    num_pairs: int = 50,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Sample held-out pairs strictly from splits['test'] (60% symmetric, 40% adjacent)."""
    data = json.loads(splits_path.read_text(encoding="utf-8"))
    test_ids = set(data["test"])
    by_id: dict[str, list[dict[str, object]]] = defaultdict(list)
    for rec in data["records"]:
        if rec["identity_id"] in test_ids:
            by_id[str(rec["identity_id"])].append(rec)

    sym_candidates: list[dict[str, object]] = []
    adj_candidates: list[dict[str, object]] = []

    for identity_id, recs in sorted(by_id.items()):
        recs_sorted = sorted(recs, key=lambda r: float(r["yaw_deg"]))  # type: ignore[arg-type]
        by_bucket = {float(r["bucket_deg"]): r for r in recs_sorted}  # type: ignore[arg-type]
        for b in sorted(by_bucket):
            if b < -4.0 and (-b) in by_bucket:
                sym_candidates.append(
                    {
                        "identity_id": identity_id,
                        "img_a": by_bucket[b]["crop_path"],
                        "img_b": by_bucket[-b]["crop_path"],
                        "yaw_a": by_bucket[b]["yaw_deg"],
                        "yaw_b": by_bucket[-b]["yaw_deg"],
                        "pair_type": "symmetric",
                    }
                )
        for i in range(len(recs_sorted) - 1):
            adj_candidates.append(
                {
                    "identity_id": identity_id,
                    "img_a": recs_sorted[i]["crop_path"],
                    "img_b": recs_sorted[i + 1]["crop_path"],
                    "yaw_a": recs_sorted[i]["yaw_deg"],
                    "yaw_b": recs_sorted[i + 1]["yaw_deg"],
                    "pair_type": "adjacent",
                }
            )

    rng = random.Random(seed)
    rng.shuffle(sym_candidates)
    rng.shuffle(adj_candidates)
    n_sym = min(len(sym_candidates), int(round(num_pairs * 0.6)))
    n_adj = min(len(adj_candidates), num_pairs - n_sym)
    chosen = sym_candidates[:n_sym] + adj_candidates[:n_adj]
    rng.shuffle(chosen)

    rows: list[dict[str, object]] = []
    for idx, item in enumerate(chosen):
        # Randomize A/B display order to avoid left/right position correlation
        if rng.random() < 0.5:
            row = {
                "pair_id": f"gate_{idx:04d}",
                "identity_id": item["identity_id"],
                "img_a": item["img_a"],
                "img_b": item["img_b"],
                "yaw_a": item["yaw_a"],
                "yaw_b": item["yaw_b"],
                "pair_type": item["pair_type"],
            }
        else:
            row = {
                "pair_id": f"gate_{idx:04d}",
                "identity_id": item["identity_id"],
                "img_a": item["img_b"],
                "img_b": item["img_a"],
                "yaw_a": item["yaw_b"],
                "yaw_b": item["yaw_a"],
                "pair_type": item["pair_type"],
            }
        rows.append(row)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["pair_id", "identity_id", "img_a", "img_b", "yaw_a", "yaw_b", "pair_type"]
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def verify_gate(
    pairs_csv: Path,
    human_votes_csv: Path,
    vlm_preds_jsonl: Path,
    out_json: Path,
    min_agreement: float = 0.70,
    qalign_preds_jsonl: Path | None = None,
) -> dict[str, object]:
    """Compute human majority vs VLM agreement (treating VLM tie 0.5 as mismatch)."""
    votes_by_pair: dict[str, list[str]] = defaultdict(list)
    with human_votes_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            choice = row["choice"].strip().upper()
            if choice in ("A", "B"):
                votes_by_pair[row["pair_id"]].append(choice)

    human_majority: dict[str, str] = {}
    excluded_ties = 0
    for pid, choices in votes_by_pair.items():
        counts = Counter(choices)
        if counts["A"] == counts["B"]:
            excluded_ties += 1
            continue
        human_majority[pid] = "A" if counts["A"] > counts["B"] else "B"

    vlm_map: dict[str, float] = {}
    vlm_norm_map: dict[tuple[str, str, str], float] = {}
    with vlm_preds_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            obj = json.loads(line)
            y_val = float(obj["y_soft"])
            vlm_map[obj["pair_id"]] = y_val
            if "identity_id" in obj and "img_a" in obj and "img_b" in obj:
                pid_name = str(obj["identity_id"])
                na = Path(str(obj["img_a"])).name
                nb = Path(str(obj["img_b"])).name
                vlm_norm_map[(pid_name, na, nb)] = y_val
                vlm_norm_map[(pid_name, nb, na)] = 1.0 - y_val

    pair_rows_by_id: dict[str, dict[str, str]] = {}
    with pairs_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pair_rows_by_id[row["pair_id"]] = row

    matched = 0
    vlm_ties = 0
    evaluated = 0
    for pid, gt in human_majority.items():
        y: float | None = vlm_map.get(pid)
        if y is None and pid in pair_rows_by_id:
            pr = pair_rows_by_id[pid]
            key = (
                str(pr.get("identity_id", "")),
                Path(str(pr.get("img_a", ""))).name,
                Path(str(pr.get("img_b", ""))).name,
            )
            y = vlm_norm_map.get(key)
        if y is None:
            continue
        evaluated += 1
        if abs(y - 0.5) < 1e-6:
            vlm_ties += 1
            continue
        pred = "A" if y > 0.5 else "B"
        if pred == gt:
            matched += 1

    agreement = (matched / evaluated) if evaluated > 0 else 0.0
    report: dict[str, object] = {
        "gate_report_id": out_json.stem,
        "evaluated_pairs": evaluated,
        "excluded_human_ties": excluded_ties,
        "vlm_ties_counted_as_mismatch": vlm_ties,
        "vlm_agreement": round(agreement, 4),
        "min_agreement_threshold": min_agreement,
        "passed": agreement >= min_agreement and evaluated > 0,
    }

    if qalign_preds_jsonl is not None and qalign_preds_jsonl.is_file():
        qa_map: dict[str, str] = {}
        with qalign_preds_jsonl.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    obj = json.loads(line)
                    qa_map[obj["pair_id"]] = str(obj["winner"]).upper()
        qa_eval = sum(1 for pid in human_majority if pid in qa_map)
        qa_match = sum(1 for pid, gt in human_majority.items() if qa_map.get(pid) == gt)
        report["qalign_agreement"] = round(qa_match / qa_eval, 4) if qa_eval > 0 else None

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def run_qalign_baseline(pairs_csv: Path, out_jsonl: Path, device: str = "cuda") -> None:
    """Evaluate single-image Q-Align scores via pyiqa and convert to pairwise A/B winners."""
    import pyiqa

    metric = pyiqa.create_metric("qalign", device=device)
    score_cache: dict[str, float] = {}

    def _score(path: str) -> float:
        if path not in score_cache:
            score_cache[path] = float(metric(path).item())
        return score_cache[path]

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with (
        pairs_csv.open("r", encoding="utf-8") as fin,
        out_jsonl.open("w", encoding="utf-8") as fout,
    ):
        for row in csv.DictReader(fin):
            sa = _score(row["img_a"])
            sb = _score(row["img_b"])
            winner = "A" if sa >= sb else "B"
            fout.write(
                json.dumps({"pair_id": row["pair_id"], "winner": winner, "sa": sa, "sb": sb}) + "\n"
            )


def launch_vote_ui(pairs_csv: Path, out_votes_csv: Path, rater_id: str) -> None:
    """Fast 5-minute Gradio blind A/B voting UI for the 3-person team."""
    import gradio as gr

    with pairs_csv.open("r", encoding="utf-8") as f:
        pairs = list(csv.DictReader(f))

    if not out_votes_csv.exists():
        out_votes_csv.parent.mkdir(parents=True, exist_ok=True)
        with out_votes_csv.open("w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["pair_id", "rater_id", "choice"])

    state = {"idx": 0}

    def _current():
        i = state["idx"]
        if i >= len(pairs):
            return None, None, f"완료! ({len(pairs)}/{len(pairs)}) 창을 닫아도 됩니다."
        p = pairs[i]
        return p["img_a"], p["img_b"], f"진행률: {i + 1} / {len(pairs)} (표정·화질 제외, 각도 기준)"

    def _vote(choice: str):
        i = state["idx"]
        if i < len(pairs):
            with out_votes_csv.open("a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow([pairs[i]["pair_id"], rater_id, choice])
            state["idx"] += 1
        return _current()

    with gr.Blocks(title="Yaw Blind Vote") as demo:
        status = gr.Markdown()
        with gr.Row():
            img_a = gr.Image(label="A", interactive=False)
            img_b = gr.Image(label="B", interactive=False)
        with gr.Row():
            btn_a = gr.Button("A가 더 잘 나옴", variant="primary")
            btn_b = gr.Button("B가 더 잘 나옴", variant="primary")
        demo.load(_current, outputs=[img_a, img_b, status])
        btn_a.click(lambda: _vote("A"), outputs=[img_a, img_b, status])
        btn_b.click(lambda: _vote("B"), outputs=[img_a, img_b, status])
    demo.launch(inbrowser=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Mini human-VLM validation gate CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sample = sub.add_parser("sample")
    p_sample.add_argument("--splits", type=Path, required=True)
    p_sample.add_argument("--out", type=Path, required=True)
    p_sample.add_argument("--num-pairs", type=int, default=50)
    p_sample.add_argument("--seed", type=int, default=42)

    p_vote = sub.add_parser("vote-ui")
    p_vote.add_argument("--pairs", type=Path, required=True)
    p_vote.add_argument("--out", type=Path, required=True)
    p_vote.add_argument("--rater-id", type=str, required=True)

    p_qa = sub.add_parser("run-qalign")
    p_qa.add_argument("--pairs", type=Path, required=True)
    p_qa.add_argument("--out", type=Path, required=True)
    p_qa.add_argument("--device", type=str, default="cuda")

    p_ver = sub.add_parser("verify")
    p_ver.add_argument("--pairs", type=Path, required=True)
    p_ver.add_argument("--human-votes", type=Path, required=True)
    p_ver.add_argument("--vlm-preds", type=Path, required=True)
    p_ver.add_argument("--qalign-preds", type=Path, default=None)
    p_ver.add_argument("--min-agreement", type=float, default=0.70)
    p_ver.add_argument("--out", type=Path, required=True)

    args = parser.parse_args()
    if args.cmd == "sample":
        rows = sample_gate_pairs(args.splits, args.out, num_pairs=args.num_pairs, seed=args.seed)
        print(f"Sampled {len(rows)} held-out pairs -> {args.out}")
    elif args.cmd == "vote-ui":
        launch_vote_ui(args.pairs, args.out, args.rater_id)
    elif args.cmd == "run-qalign":
        run_qalign_baseline(args.pairs, args.out, device=args.device)
    elif args.cmd == "verify":
        rep = verify_gate(
            pairs_csv=args.pairs,
            human_votes_csv=args.human_votes,
            vlm_preds_jsonl=args.vlm_preds,
            out_json=args.out,
            min_agreement=args.min_agreement,
            qalign_preds_jsonl=args.qalign_preds,
        )
        print(json.dumps(rep, indent=2, ensure_ascii=False))
        if not rep["passed"]:
            sys.exit(1)


if __name__ == "__main__":
    main()
