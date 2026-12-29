"""Export live Firestore London Set human blind-voting results for teammate sharing.

Outputs under artifacts/london_votes_export/:
  - votes_raw.csv         (utf-8-sig, 1 row per vote, teamCode omitted)
  - votes_raw.json        (compatible with scripts/evaluate_london_votes.py --votes)
  - pairs_summary.csv     (utf-8-sig, 1 row per pair across all 202 pairs)
  - evaluation_report.json (evaluate_london_votes output + consistency_diagnostics)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import subprocess
import sys
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path

import scipy.stats as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts import evaluate_london_votes as ev  # noqa: E402

KST = timezone(timedelta(hours=9))
DEFAULT_PROJECT_ID = "khuda-yaw-vote"
FIRESTORE_BASE = (
    "https://firestore.googleapis.com/v1/projects/{project_id}"
    "/databases/(default)/documents/votes"
)


def _to_kst_iso(ts_str: str | None) -> str:
    if not ts_str:
        return ""
    try:
        dt = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
        return dt.astimezone(KST).isoformat(timespec="seconds")
    except ValueError:
        return ts_str


def fetch_firestore_votes(project_id: str) -> list[dict[str, object]]:
    tok = subprocess.check_output(["gcloud", "auth", "print-access-token"], text=True).strip()
    base = FIRESTORE_BASE.format(project_id=project_id)
    docs: list[dict[str, object]] = []
    page_token: str | None = None

    while True:
        url = base + "?pageSize=300"
        if page_token:
            url += "&pageToken=" + urllib.parse.quote(page_token)
        req = urllib.request.Request(
            url,
            headers={
                "Authorization": f"Bearer {tok}",
                "x-goog-user-project": project_id,
            },
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        docs.extend(data.get("documents", []))
        page_token = data.get("nextPageToken")
        if not page_token:
            break

    votes: list[dict[str, object]] = []
    for doc in docs:
        fields = doc.get("fields", {})
        if not isinstance(fields, dict):
            continue
        row: dict[str, object] = {}
        for k, v in fields.items():
            # Omit live team access code from exported files
            if k == "teamCode" or not isinstance(v, dict):
                continue
            if "stringValue" in v:
                row[k] = str(v["stringValue"])
            elif "integerValue" in v:
                row[k] = int(v["integerValue"])
            elif "doubleValue" in v:
                row[k] = float(v["doubleValue"])
            elif "timestampValue" in v:
                row[k] = str(v["timestampValue"])
            elif "booleanValue" in v:
                row[k] = bool(v["booleanValue"])
        if "createdAt" in row:
            row["createdAt"] = _to_kst_iso(str(row["createdAt"]))
        if "updatedAt" in row:
            row["updatedAt"] = _to_kst_iso(str(row["updatedAt"]))
        if row.get("pairId"):
            votes.append(row)
    return votes


def compute_consistency_diagnostics(
    votes: list[dict[str, object]],
    preds_doc: dict[str, object],
    seed: int = 42,
    n_splits: int = 1000,
) -> dict[str, object]:
    preds = preds_doc["predictions"]  # type: ignore[index]
    by_pair: dict[str, dict[str, str]] = defaultdict(dict)
    by_uid: dict[str, dict[str, str]] = defaultdict(dict)
    for v in votes:
        pid = str(v["pairId"])
        uid = str(v["raterUid"])
        ch = str(v["choiceCanonical"])
        by_pair[pid][uid] = ch
        by_uid[uid][pid] = ch

    all_uids = sorted(by_uid.keys())
    pilot_preds = [p for p in preds if p["batch"] == "pilot"]
    pilot_ids = [str(p["pair_id"]) for p in pilot_preds]

    # 1. 2-way (non-tie) pairwise agreement & Fleiss/Scott kappa on pilot pairs
    pair_agrs: list[float] = []
    for u1, u2 in combinations(all_uids, 2):
        dec = [
            p
            for p in pilot_ids
            if by_pair[p].get(u1) in ("left_cheek", "right_cheek")
            and by_pair[p].get(u2) in ("left_cheek", "right_cheek")
        ]
        if dec:
            pair_agrs.append(sum(1 for p in dec if by_pair[p][u1] == by_pair[p][u2]) / len(dec))

    obs_p_list: list[float] = []
    total_l = 0
    total_r = 0
    chi2_stat = 0.0
    chi2_df = 0
    for p in pilot_ids:
        cs = [c for c in by_pair[p].values() if c in ("left_cheek", "right_cheek")]
        n = len(cs)
        if n >= 2:
            nl = cs.count("left_cheek")
            nr = cs.count("right_cheek")
            total_l += nl
            total_r += nr
            obs_p_list.append((nl * (nl - 1) + nr * (nr - 1)) / (n * (n - 1)))
        if n >= 1:
            nl = cs.count("left_cheek")
            chi2_stat += ((nl - n * 0.5) ** 2) / (n * 0.25)
            chi2_df += 1

    p_obs_2way = statistics.mean(obs_p_list) if obs_p_list else 0.0
    p_l = total_l / (total_l + total_r) if (total_l + total_r) > 0 else 0.5
    p_exp_2way = p_l**2 + (1.0 - p_l) ** 2
    kappa_2way = (p_obs_2way - p_exp_2way) / (1.0 - p_exp_2way) if p_exp_2way < 1.0 else 0.0
    chi2_p = float(st.chi2.sf(chi2_stat, df=chi2_df)) if chi2_df > 0 else 1.0

    # 2. Split-half reliability across n_splits random partitions of voters
    rng = random.Random(seed)
    half_k = len(all_uids) // 2
    split_corrs: list[float] = []
    split_maj_agrs: list[float] = []
    split_strong_agrs: list[float] = []
    for _ in range(n_splits):
        shuf = list(all_uids)
        rng.shuffle(shuf)
        g1, g2 = set(shuf[:half_k]), set(shuf[half_k:])
        s1: list[float] = []
        s2: list[float] = []
        m_all = t_all = m_str = t_str = 0
        for p in pilot_ids:
            c1 = [by_pair[p][u] for u in g1 if by_pair[p].get(u) in ("left_cheek", "right_cheek")]
            c2 = [by_pair[p][u] for u in g2 if by_pair[p].get(u) in ("left_cheek", "right_cheek")]
            if not c1 or not c2:
                continue
            r1 = c1.count("left_cheek") / len(c1)
            r2 = c2.count("left_cheek") / len(c2)
            s1.append(r1)
            s2.append(r2)
            if r1 != 0.5 and r2 != 0.5:
                t_all += 1
                if (r1 > 0.5) == (r2 > 0.5):
                    m_all += 1
                if abs(r1 - 0.5) >= 0.25:
                    t_str += 1
                    if (r1 > 0.5) == (r2 > 0.5):
                        m_str += 1
        if len(s1) >= 2:
            split_corrs.append(float(st.pearsonr(s1, s2)[0]))
        if t_all > 0:
            split_maj_agrs.append(m_all / t_all)
        if t_str > 0:
            split_strong_agrs.append(m_str / t_str)

    r_half = statistics.mean(split_corrs) if split_corrs else 0.0
    sb_rel = (2.0 * r_half) / (1.0 + r_half) if (1.0 + r_half) > 0 else 0.0

    # 3. Within-person neutral vs smiling vote-share correlation
    by_person_expr: dict[str, dict[str, str]] = defaultdict(dict)
    for p in preds:
        by_person_expr[str(p["person_id"])][str(p["expression"])] = str(p["pair_id"])
    xn: list[float] = []
    xs: list[float] = []
    ns_same = ns_tot = 0
    for expr_map in by_person_expr.values():
        if "neutral" not in expr_map or "smiling" not in expr_map:
            continue
        cn = [
            c
            for c in by_pair[expr_map["neutral"]].values()
            if c in ("left_cheek", "right_cheek")
        ]
        cs = [
            c
            for c in by_pair[expr_map["smiling"]].values()
            if c in ("left_cheek", "right_cheek")
        ]
        if cn and cs:
            rn = cn.count("left_cheek") / len(cn)
            rs = cs.count("left_cheek") / len(cs)
            xn.append(rn)
            xs.append(rs)
            if rn != 0.5 and rs != 0.5:
                ns_tot += 1
                if (rn > 0.5) == (rs > 0.5):
                    ns_same += 1

    r_ns, p_ns = st.pearsonr(xn, xs) if len(xn) >= 2 else (0.0, 1.0)

    # 4. Pilot accuracy by consensus threshold
    by_threshold: dict[str, dict[str, object]] = {}
    for thr in (0.5, 0.7, 0.8):
        matched = total = 0
        for p in pilot_preds:
            cs = [
                c
                for c in by_pair[str(p["pair_id"])].values()
                if c in ("left_cheek", "right_cheek")
            ]
            if not cs:
                continue
            c = Counter(cs)
            lc, rc = c["left_cheek"], c["right_cheek"]
            if lc == rc or (max(lc, rc) / len(cs)) < thr:
                continue
            gt = "left_cheek" if lc > rc else "right_cheek"
            total += 1
            if str(p["v2_winner"]) == gt:
                matched += 1
        lo, hi = ev.wilson_ci(matched, total)
        by_threshold[f"ge_{int(thr * 100)}pct"] = {
            "matched": matched,
            "total": total,
            "test_human_acc": round(matched / total, 4) if total > 0 else None,
            "wilson_95_ci": [lo, hi] if total > 0 else None,
        }

    return {
        "pilot_n_pairs": len(pilot_ids),
        "pilot_n_voters": len(all_uids),
        "pairwise_agreement_decisive_mean": round(statistics.mean(pair_agrs), 4)
        if pair_agrs
        else None,
        "pairwise_agreement_decisive_min": round(min(pair_agrs), 4) if pair_agrs else None,
        "pairwise_agreement_decisive_median": round(statistics.median(pair_agrs), 4)
        if pair_agrs
        else None,
        "pairwise_agreement_decisive_max": round(max(pair_agrs), 4) if pair_agrs else None,
        "fleiss_kappa_2way_decisive": round(kappa_2way, 4),
        "observed_agreement_2way": round(p_obs_2way, 4),
        "expected_agreement_2way": round(p_exp_2way, 4),
        "chi2_homogeneity": {
            "chi2": round(chi2_stat, 4),
            "df": chi2_df,
            "p_value": float(f"{chi2_p:.4e}"),
        },
        "split_half_reliability": {
            "n_splits": n_splits,
            "seed": seed,
            "split_sizes": [half_k, len(all_uids) - half_k],
            "split_half_r": round(r_half, 4),
            "spearman_brown_full": round(sb_rel, 4),
            "split_half_majority_acc": round(statistics.mean(split_maj_agrs), 4)
            if split_maj_agrs
            else None,
            "split_half_strong75_acc": round(statistics.mean(split_strong_agrs), 4)
            if split_strong_agrs
            else None,
        },
        "neutral_vs_smiling_within_person": {
            "n_persons": len(xn),
            "vote_share_pearson_r": round(float(r_ns), 4),
            "vote_share_pearson_p": round(float(p_ns), 6),
            "majority_direction_matched": ns_same,
            "majority_direction_total": ns_tot,
            "majority_direction_acc": round(ns_same / ns_tot, 4) if ns_tot > 0 else None,
        },
        "pilot_v2_acc_by_consensus": by_threshold,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export London Set votes from Firestore.")
    parser.add_argument("--project-id", default=DEFAULT_PROJECT_ID)
    parser.add_argument("--preds", type=Path, default=ROOT / "artifacts" / "london_v2_preds.json")
    parser.add_argument(
        "--manifest", type=Path, default=ROOT / "web_vote" / "public" / "pairs.json"
    )
    parser.add_argument(
        "--out-dir", type=Path, default=ROOT / "artifacts" / "london_votes_export"
    )
    args = parser.parse_args()

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    exported_at_kst = datetime.now(KST).isoformat(timespec="seconds")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    preds_doc = json.loads(args.preds.read_text(encoding="utf-8"))
    preds_map = {str(p["pair_id"]): p for p in preds_doc["predictions"]}

    votes = fetch_firestore_votes(args.project_id)
    votes_sorted = sorted(
        votes,
        key=lambda r: (
            str(r.get("batch", "")),
            str(r.get("pairId", "")),
            str(r.get("raterName", "")),
            str(r.get("raterUid", "")),
        ),
    )

    # 1. votes_raw.csv (utf-8-sig for Excel Korean compatibility)
    raw_csv_path = out_dir / "votes_raw.csv"
    raw_cols = [
        "pair_id",
        "person_id",
        "expression",
        "batch",
        "rater_uid",
        "rater_name",
        "choice_raw",
        "choice_canonical",
        "a_side",
        "facing_dir",
        "elapsed_ms",
        "created_at_kst",
        "updated_at_kst",
    ]
    with raw_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=raw_cols)
        writer.writeheader()
        for v in votes_sorted:
            pid = str(v["pairId"])
            pmeta = preds_map.get(pid, {})
            writer.writerow(
                {
                    "pair_id": pid,
                    "person_id": pmeta.get("person_id", ""),
                    "expression": pmeta.get("expression", ""),
                    "batch": v.get("batch", ""),
                    "rater_uid": v.get("raterUid", ""),
                    "rater_name": v.get("raterName", ""),
                    "choice_raw": v.get("choiceRaw", ""),
                    "choice_canonical": v.get("choiceCanonical", ""),
                    "a_side": v.get("aSide", ""),
                    "facing_dir": v.get("facingDir", ""),
                    "elapsed_ms": v.get("elapsedMs", ""),
                    "created_at_kst": v.get("createdAt", ""),
                    "updated_at_kst": v.get("updatedAt", ""),
                }
            )

    # 2. votes_raw.json (compatible with evaluate_london_votes.py --votes)
    unique_voters = len({str(v.get("raterUid", "")) for v in votes_sorted})
    raw_json_path = out_dir / "votes_raw.json"
    raw_json_doc = {
        "exported_at_kst": exported_at_kst,
        "dataset": manifest.get(
            "dataset", "Face Research Lab London Set (DeBruine & Jones, 2017, CC BY 4.0)"
        ),
        "version": manifest.get("version", "london_v1"),
        "total_voters": unique_voters,
        "total_votes": len(votes_sorted),
        "votes": votes_sorted,
    }
    raw_json_path.write_text(
        json.dumps(raw_json_doc, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    # 3. pairs_summary.csv (utf-8-sig, 1 row per pair across all 202 pairs)
    votes_by_pair: dict[str, list[dict[str, object]]] = defaultdict(list)
    for v in votes_sorted:
        votes_by_pair[str(v["pairId"])].append(v)

    summary_cols = [
        "pair_id",
        "person_id",
        "expression",
        "batch",
        "n_votes",
        "n_left_cheek",
        "n_right_cheek",
        "n_tie",
        "left_share_decisive",
        "agreement_rate",
        "human_majority",
        "human_y_soft",
        "yaw_left_cheek",
        "yaw_right_cheek",
        "v2_score_left",
        "v2_score_right",
        "v2_diff_l_minus_r",
        "v2_winner",
        "v2_matches_human",
    ]
    summary_csv_path = out_dir / "pairs_summary.csv"
    preds_sorted = sorted(
        preds_doc["predictions"], key=lambda p: (str(p["batch"]), str(p["pair_id"]))
    )
    with summary_csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols)
        writer.writeheader()
        for p in preds_sorted:
            pid = str(p["pair_id"])
            pv = votes_by_pair.get(pid, [])
            c = Counter(str(r.get("choiceCanonical", "")) for r in pv)
            n_total = len(pv)
            n_l = c["left_cheek"]
            n_r = c["right_cheek"]
            n_t = c["tie"]
            n_dec = n_l + n_r
            left_share_dec = f"{(n_l / n_dec):.4f}" if n_dec > 0 else ""
            agree_rate = f"{(max(n_l, n_r) / n_dec):.4f}" if n_dec > 0 else ""
            if n_l > n_r:
                majority = "left_cheek"
            elif n_r > n_l:
                majority = "right_cheek"
            else:
                majority = "tie"
            y_soft = f"{((n_l + 0.5 * n_t) / n_total):.4f}" if n_total > 0 else ""
            v2_winner = str(p["v2_winner"])
            v2_match = "" if majority == "tie" else str(v2_winner == majority)
            writer.writerow(
                {
                    "pair_id": pid,
                    "person_id": p["person_id"],
                    "expression": p["expression"],
                    "batch": p["batch"],
                    "n_votes": n_total,
                    "n_left_cheek": n_l,
                    "n_right_cheek": n_r,
                    "n_tie": n_t,
                    "left_share_decisive": left_share_dec,
                    "agreement_rate": agree_rate,
                    "human_majority": majority,
                    "human_y_soft": y_soft,
                    "yaw_left_cheek": p["yaw_left_cheek"],
                    "yaw_right_cheek": p["yaw_right_cheek"],
                    "v2_score_left": p["score_left_cheek"],
                    "v2_score_right": p["score_right_cheek"],
                    "v2_diff_l_minus_r": p["diff_left_minus_right"],
                    "v2_winner": v2_winner,
                    "v2_matches_human": v2_match,
                }
            )

    # 4. evaluation_report.json
    eval_report = ev.evaluate(votes_sorted, preds_doc)
    eval_report["exported_at_kst"] = exported_at_kst
    eval_report["total_voters"] = unique_voters
    eval_report["consistency_diagnostics"] = compute_consistency_diagnostics(
        votes_sorted, preds_doc
    )
    eval_json_path = out_dir / "evaluation_report.json"
    eval_json_path.write_text(
        json.dumps(eval_report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print(f"Exported {len(votes_sorted)} votes from {unique_voters} voters at {exported_at_kst}")
    print(f"- {raw_csv_path}")
    print(f"- {raw_json_path}")
    print(f"- {summary_csv_path}")
    print(f"- {eval_json_path}")


if __name__ == "__main__":
    main()
