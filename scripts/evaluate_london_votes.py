"""Aggregate London Set human blind votes and evaluate against yaw_ranker_image_yaw_v2.

Supports:
  - Directory of per-rater backup JSON files downloaded from the web app
  - Single JSON file containing a list of vote records (e.g. Firestore export)
  - NDJSON file (one JSON vote record per line)
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path


def wilson_ci(correct: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return 0.0, 0.0
    p = correct / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return round(max(0.0, center - half), 4), round(min(1.0, center + half), 4)


def load_votes(path: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    if path.is_dir():
        files = sorted(path.glob("*.json"))
    else:
        files = [path]

    for fp in files:
        text = fp.read_text(encoding="utf-8").strip()
        if not text:
            continue
        if fp.suffix == ".jsonl" or fp.suffix == ".ndjson":
            for line in text.splitlines():
                if line.strip():
                    records.append(json.loads(line))
            continue
        data = json.loads(text)
        if isinstance(data, list):
            records.extend(data)
        elif isinstance(data, dict):
            if "votes" in data and isinstance(data["votes"], list):
                rater_fallback = str(data.get("raterName") or data.get("raterUid") or fp.stem)
                for row in data["votes"]:
                    if isinstance(row, dict):
                        row.setdefault("raterUid", rater_fallback)
                        row.setdefault("raterName", str(data.get("raterName") or rater_fallback))
                        records.append(row)
            elif "documents" in data and isinstance(data["documents"], list):
                # Firestore REST export shape
                for doc in data["documents"]:
                    fields = doc.get("fields", {})
                    row = {}
                    for k, v in fields.items():
                        for tk in ("stringValue", "integerValue", "doubleValue", "timestampValue"):
                            if tk in v:
                                row[k] = (
                                    float(v[tk])
                                    if tk in ("integerValue", "doubleValue")
                                    else v[tk]
                                )
                                break
                    if row:
                        records.append(row)
            else:
                records.append(data)

    # Deduplicate by (rater_id, pairId), keeping latest updatedAt if present
    dedup: dict[tuple[str, str], dict[str, object]] = {}
    for r in records:
        pair_id = str(r.get("pairId") or r.get("pair_id") or "")
        rater_id = str(r.get("raterUid") or r.get("raterName") or "unknown")
        if not pair_id:
            continue
        dedup[(rater_id, pair_id)] = r
    return list(dedup.values())


def fleiss_kappa(ratings_by_item: dict[str, list[str]], categories: list[str]) -> float | None:
    """Compute Fleiss' kappa across items rated by the same count n >= 2 of raters."""
    counts_per_n: dict[int, list[list[int]]] = defaultdict(list)
    for choices in ratings_by_item.values():
        if len(choices) < 2:
            continue
        c = Counter(choices)
        row = [c[cat] for cat in categories]
        counts_per_n[len(choices)].append(row)
    if not counts_per_n:
        return None
    n = max(counts_per_n, key=lambda k: len(counts_per_n[k]))
    mat = counts_per_n[n]
    m = len(mat)
    if m == 0:
        return None
    p_j = [sum(row[j] for row in mat) / (m * n) for j in range(len(categories))]
    p_e = sum(p * p for p in p_j)
    p_bar = sum(sum(r * r for r in row) - n for row in mat) / (m * n * (n - 1))
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(p_bar - 1.0) < 1e-12 else 0.0
    return round((p_bar - p_e) / (1.0 - p_e), 4)


def evaluate(votes: list[dict[str, object]], preds_doc: dict[str, object]) -> dict[str, object]:
    preds_map = {str(p["pair_id"]): p for p in preds_doc["predictions"]}  # type: ignore[index]

    by_rater: dict[str, list[dict[str, object]]] = defaultdict(list)
    by_pair: dict[str, dict[str, str]] = defaultdict(dict)
    rater_names: dict[str, str] = {}

    for v in votes:
        pid = str(v.get("pairId") or v.get("pair_id"))
        uid = str(v.get("raterUid") or v.get("raterName") or "unknown")
        rater_names[uid] = str(v.get("raterName") or uid)
        choice = str(v.get("choiceCanonical") or v.get("choice_canonical") or "")
        if choice not in ("left_cheek", "right_cheek", "tie"):
            continue
        by_rater[uid].append(v)
        by_pair[pid][uid] = choice

    # Per-rater diagnostics
    rater_stats = []
    for uid, rows in sorted(by_rater.items()):
        choices = [str(r.get("choiceCanonical") or r.get("choice_canonical")) for r in rows]
        times = [float(r.get("elapsedMs", 0)) for r in rows if r.get("elapsedMs") is not None]
        fast_count = sum(1 for t in times if t < 400.0)
        rater_stats.append(
            {
                "rater": rater_names[uid],
                "uid": uid,
                "votes": len(rows),
                "tie_rate": round(choices.count("tie") / len(rows), 4) if rows else 0.0,
                "left_cheek_rate": (
                    round(choices.count("left_cheek") / len(rows), 4) if rows else 0.0
                ),
                "median_elapsed_ms": round(statistics.median(times), 1) if times else None,
                "fast_lt_400ms": fast_count,
                "suspicious_speed": fast_count >= max(3, int(len(rows) * 0.25)),
            }
        )

    # Pairwise inter-annotator agreement
    pairwise_iaa: dict[str, dict[str, float | int]] = {}
    uids = sorted(by_rater.keys())
    for u1, u2 in combinations(uids, 2):
        common = [p for p, m in by_pair.items() if u1 in m and u2 in m]
        if not common:
            continue
        agree_3 = sum(1 for p in common if by_pair[p][u1] == by_pair[p][u2])
        dec_common = [
            p for p in common if by_pair[p][u1] != "tie" and by_pair[p][u2] != "tie"
        ]
        agree_2 = sum(1 for p in dec_common if by_pair[p][u1] == by_pair[p][u2])
        key = f"{rater_names[u1]} vs {rater_names[u2]}"
        pairwise_iaa[key] = {
            "shared_pairs": len(common),
            "agreement_3way": round(agree_3 / len(common), 4),
            "decisive_shared": len(dec_common),
            "agreement_decisive": round(agree_2 / len(dec_common), 4) if dec_common else 0.0,
        }

    kappa_3 = fleiss_kappa(
        {p: list(m.values()) for p, m in by_pair.items()},
        ["left_cheek", "right_cheek", "tie"],
    )

    # Majority human GT vs v2 ranker
    def _eval_subset(filter_fn) -> dict[str, object]:
        matched = 0
        total = 0
        excluded_human_tie = 0
        for pid, rater_choices in sorted(by_pair.items()):
            pred = preds_map.get(pid)
            if pred is None or not filter_fn(pred):
                continue
            c = Counter(rater_choices.values())
            lc, rc = c["left_cheek"], c["right_cheek"]
            # Require strict non-tie majority between left_cheek and right_cheek
            if lc == rc:
                excluded_human_tie += 1
                continue
            gt = "left_cheek" if lc > rc else "right_cheek"
            total += 1
            if str(pred["v2_winner"]) == gt:
                matched += 1
        lo, hi = wilson_ci(matched, total)
        return {
            "matched": matched,
            "total": total,
            "excluded_tie_or_split": excluded_human_tie,
            "test_human_acc": round(matched / total, 4) if total > 0 else None,
            "wilson_95_ci": [lo, hi] if total > 0 else None,
        }

    diffs = [abs(float(p["diff_left_minus_right"])) for p in preds_map.values()]
    median_abs_diff = statistics.median(diffs) if diffs else 0.0

    return {
        "model_version": preds_doc.get("model_version"),
        "total_vote_records": len(votes),
        "unique_pairs_voted": len(by_pair),
        "raters": rater_stats,
        "pairwise_iaa": pairwise_iaa,
        "fleiss_kappa_3way": kappa_3,
        "overall_vs_v2": _eval_subset(lambda _p: True),
        "pilot_vs_v2": _eval_subset(lambda p: p.get("batch") == "pilot"),
        "neutral_vs_v2": _eval_subset(lambda p: p.get("expression") == "neutral"),
        "smiling_vs_v2": _eval_subset(lambda p: p.get("expression") == "smiling"),
        "high_margin_vs_v2": _eval_subset(
            lambda p: abs(float(p["diff_left_minus_right"])) >= median_abs_diff
        ),
        "median_abs_v2_diff": round(median_abs_diff, 6),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate London Set human votes vs v2 ranker.")
    parser.add_argument("--votes", type=Path, required=True, help="JSON/NDJSON file or directory.")
    parser.add_argument(
        "--preds", type=Path, default=Path("artifacts/london_v2_preds.json")
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    votes = load_votes(args.votes)
    preds_doc = json.loads(args.preds.read_text(encoding="utf-8"))
    report = evaluate(votes, preds_doc)
    out_text = json.dumps(report, indent=2, ensure_ascii=False)
    print(out_text)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(out_text, encoding="utf-8")


if __name__ == "__main__":
    main()
