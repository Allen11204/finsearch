"""Compute nDCG@10, MRR, Recall@10 and average latency for BM25, Dense, Hybrid (RRF) and Hybrid + Rerank,
using the LLM judge's ratings as ground truth.

Inputs
  results/eval_raw.jsonl    from `python -m evaluation.run_queries` (ranked results + latency per call)
  results/judge_rated.json  the judge's output: per question, 10 passages with "rating" (1 = most
                            relevant ... 10 = least) and a justification

Usage (from the project root):
    python -m evaluation.metrics
    python -m evaluation.metrics --sensitivity        # also show how the numbers move under other choices
    python -m evaluation.metrics --judged path/to/judge_rated.json --raw path/to/eval_raw.jsonl

How the judge's ratings become relevance labels  (see the ASSUMPTIONS block below)
  The judge ranked each question's 10 pooled passages 1-10 (every rating used once), so a rating is
  a rank, not an absolute grade. The justification text falls into bands, which this script uses:

      rating 1      "directly addresses the question"              -> grade 3
      rating 2-3    "closely related information"                  -> grade 2
      rating 4-6    "useful background, does not fully answer"     -> grade 1
      rating 7-10   "limited connection" / "largely off-topic"     -> grade 0

  nDCG@10 uses these grades. MRR and Recall@10 need a yes/no, so a passage counts as RELEVANT when
  its rating is <= --relevant-max-rating (default 3: directly addresses or closely related).
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import statistics
import sys
from pathlib import Path

from evaluation.run_queries import DEFAULT_OUT, RETRIEVAL_METHODS, latest_records

log = logging.getLogger("finsearch.metrics")

# --------------------------------------------------------------------------- #
# ASSUMPTIONS: kept as data so the printed report and the HTML explorer always show the same text.
# --------------------------------------------------------------------------- #
ASSUMPTIONS = [
    "The judge's rating is a rank within each question's pool of 10 passages (every rating 1-10 is used once), "
    "not an absolute grade. The bands used for grading come from the wording of its justifications.",
    "nDCG@10 uses graded relevance: rating 1 = 3, ratings 2-3 = 2, ratings 4-6 = 1, ratings 7-10 = 0 "
    "(gain = grade; the ideal ordering is the judged pool sorted best-first).",
    "For MRR and Recall@10 a passage is relevant when its rating is 3 or better (directly addresses the "
    "question, or closely related). Because the judge always ranks 10 passages, exactly 3 passages are "
    "relevant per question, so Recall@10's denominator is always 3.",
    "A retrieved passage the judge never saw is treated as not relevant. The judged pool contains only about "
    "half of each method's top 10, so every score is a lower bound; methods whose results overlap less with the "
    "others lose more. Run with --sensitivity to see a condensed-list variant that ignores unjudged passages.",
    "The 10 unanswerable questions are excluded: the judge's own notes say none of their passages provide the "
    "answer, so relevance cannot be measured. They are included in latency.",
    "Scores are macro-averaged over questions. Only 20 questions are scored, so differences of a few "
    "hundredths are within noise.",
    "Latency is the wall-clock time of each call as recorded by run_queries (after a warm-up). 'Hybrid + Rerank' "
    "includes its own hybrid search (50 candidates) plus the cross-encoder. Methods ran back to back on the same "
    "query, so later ones may benefit from caches warmed by earlier ones.",
]


K = 10
METHOD_LABELS = {"bm25": "BM25", "dense": "Dense", "hybrid": "Hybrid (RRF)", "rerank": "Hybrid + Rerank"}
DEFAULT_JUDGED = DEFAULT_OUT.parent / "judge_rated.json"
DEFAULT_METRICS_JSON = DEFAULT_OUT.parent / "metrics.json"
DEFAULT_RELEVANT_MAX = 3
ANSWERABLE_TYPES = ("terminology", "natural")


# --------------------------------------------------------------------------- #
# Grades
# --------------------------------------------------------------------------- #
def grade_tiered(rating: int) -> int:
    #Judge's bands -> 3 / 2 / 1 / 0 (see module docstring).
    if rating <= 1:
        return 3
    if rating <= 3:
        return 2
    if rating <= 6:
        return 1
    return 0


def grade_linear(rating: int, n: int = 10) -> int:
    #Rank 1 -> 10 ... rank 10 -> 1. Treats every pooled passage as at least slightly relevant.
    return max(0, n + 1 - rating)


GRADERS = {"tiered": grade_tiered, "linear": grade_linear}


# --------------------------------------------------------------------------- #
# Loading and matching the judge's ratings to passage ids
# --------------------------------------------------------------------------- #
def norm_key(text: str) -> str:
    #Whitespace-normalised text, also decoding literal \\uXXXX escapes if a tool double-escaped them.
    text = re.sub(r"\\u([0-9a-fA-F]{4})", lambda m: chr(int(m.group(1), 16)), text or "")
    return re.sub(r"\s+", " ", text).strip()


def load_judgments(judged_path: Path, latest: dict) -> dict[str, dict]:
    """{qid: {"question", "passages": [{"rating","justification","source","text","ids"}], "rating_of": {id: rating},
    "passage_of": {id: index into passages}}}. Matching is by passage text, so no answer key is needed."""
    judged = json.loads(Path(judged_path).read_text(encoding="utf-8"))
    by_text: dict[str, dict[str, set]] = {}
    for (qid, method), rec in latest.items():
        if rec["status"] != "ok":
            continue
        for r in rec["results"]:
            by_text.setdefault(qid, {}).setdefault(norm_key(r["text"]), set()).add(r["id"])

    out, problems = {}, []
    for q in judged:
        qid = q["qid"]
        passages, rating_of, passage_of = [], {}, {}
        for p in q["passages"]:
            if not isinstance(p.get("rating"), int):
                problems.append(f"{qid} passage {p.get('n')}: rating {p.get('rating')!r} is not an integer")
                continue
            ids = sorted(by_text.get(qid, {}).get(norm_key(p["text"]), ()))
            if not ids:
                problems.append(f"{qid} passage {p.get('n')}: text not found in any retrieved result")
                continue
            idx = len(passages)
            passages.append({"n": p.get("n"), "rating": p["rating"], "justification": p.get("justification", ""),
                             "source": p.get("source", ""), "text": p["text"], "ids": ids})
            for i in ids:
                rating_of[i] = p["rating"]
                passage_of[i] = idx
        out[qid] = {"question": q["question"], "passages": passages, "rating_of": rating_of, "passage_of": passage_of}
    if problems:
        raise ValueError(f"{len(problems)} judged passage(s) could not be used, e.g. {problems[:3]}. "
                         "Is --raw the same run the judge input was built from?")
    return out


# --------------------------------------------------------------------------- #
# Metrics for one ranked list
# --------------------------------------------------------------------------- #
def evaluate_list(ranked_ids: list[str], judgment: dict, relevant_max: int = DEFAULT_RELEVANT_MAX,
                  grader=grade_tiered, k: int = K, condensed: bool = False) -> dict:
    """nDCG@k, reciprocal rank and recall@k for one method on one question.

    A judged passage counts at most once per list (an identical-text duplicate scores 0).
    Unjudged ids score 0 (not relevant), or are dropped first when condensed=True.
    """
    passage_of, rating_of = judgment["passage_of"], judgment["rating_of"]
    ideal = sorted((grader(p["rating"]) for p in judgment["passages"]), reverse=True)[:k]
    relevant_total = sum(1 for p in judgment["passages"] if p["rating"] <= relevant_max)

    ids = [i for i in ranked_ids if i in passage_of] if condensed else list(ranked_ids)
    seen, gains, first_rel, hits = set(), [], None, 0
    for rank, pid in enumerate(ids[:k], start=1):
        idx = passage_of.get(pid)
        if idx is None or idx in seen:
            gains.append(0)
            continue
        seen.add(idx)
        gains.append(grader(rating_of[pid]))
        if rating_of[pid] <= relevant_max:
            hits += 1
            first_rel = first_rel or rank

    dcg = sum(g / math.log2(r + 1) for r, g in enumerate(gains, start=1))
    idcg = sum(g / math.log2(r + 1) for r, g in enumerate(ideal, start=1))
    return {
        "ndcg": (dcg / idcg) if idcg > 0 else None,
        "mrr": (1.0 / first_rel if first_rel else 0.0) if relevant_total else None,
        "recall": (hits / relevant_total) if relevant_total else None,
        "judged_in_top_k": len(seen),
        "n_relevant_in_pool": relevant_total,
    }


# --------------------------------------------------------------------------- #
# Aggregation
# --------------------------------------------------------------------------- #
def _mean(values):
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def per_question_metrics(latest, judgments, methods, relevant_max, grader, condensed, types) -> dict:
    #{qid: {method: metrics}} for the answerable questions of the requested types.
    result = {}
    for qid, judgment in sorted(judgments.items()):
        recs = {m: latest.get((qid, m)) for m in methods}
        qtype = next((r["type"] for r in recs.values() if r), None)
        if qtype not in types:
            continue
        result[qid] = {"type": qtype}
        for m, rec in recs.items():
            if rec and rec["status"] == "ok":
                result[qid][m] = evaluate_list([r["id"] for r in rec["results"]], judgment, relevant_max,
                                               grader, K, condensed)
    return result


def summarize(per_q: dict, methods) -> dict:
    out = {}
    for m in methods:
        rows = [q[m] for q in per_q.values() if m in q]
        out[m] = {"n_questions": len(rows),
                  "ndcg": _mean(r["ndcg"] for r in rows), "mrr": _mean(r["mrr"] for r in rows),
                  "recall": _mean(r["recall"] for r in rows),
                  "judged_share_of_top_k": _mean(r["judged_in_top_k"] / K for r in rows)}
    return out


def latency_stats(latest, methods, qtypes=None) -> dict:
    out = {}
    for m in methods:
        times = [r["elapsed_s"] for (qid, mm), r in latest.items()
                 if mm == m and r["status"] == "ok" and (not qtypes or r["type"] in qtypes)]
        if times:
            out[m] = {"n": len(times), "mean_ms": 1000 * statistics.mean(times),
                      "median_ms": 1000 * statistics.median(times), "max_ms": 1000 * max(times)}
    return out


def compute(judged_path: Path, raw_path: Path, relevant_max=DEFAULT_RELEVANT_MAX, grades="tiered",
            condensed=False, types=ANSWERABLE_TYPES, methods=RETRIEVAL_METHODS) -> dict:
    latest = latest_records(raw_path)
    if not latest:
        raise SystemExit(f"No results in {raw_path}. Run `python -m evaluation.run_queries` first.")
    judgments = load_judgments(judged_path, latest)
    grader = GRADERS[grades]
    per_q = per_question_metrics(latest, judgments, methods, relevant_max, grader, condensed, types)
    by_type = {t: summarize({q: v for q, v in per_q.items() if v["type"] == t}, methods) for t in types}
    return {
        "settings": {"relevant_max_rating": relevant_max, "grades": grades, "condensed_lists": condensed,
                     "k": K, "question_types": list(types)},
        "n_questions": len(per_q),
        "summary": summarize(per_q, methods),
        "by_type": by_type,
        "latency": latency_stats(latest, methods),
        "latency_rag": latency_stats(latest, ["rag"]).get("rag"),
        "per_question": per_q,
        "assumptions": ASSUMPTIONS,
        "_judgments": judgments, "_latest": latest,   # reused by build_explorer; stripped before saving
    }


SENSITIVITY_VARIANTS = [
    ("default (rating <= 3, tiered grades)", {}),
    ("relevant = rating 1 only", {"relevant_max": 1}),
    ("relevant = rating <= 6", {"relevant_max": 6}),
    ("linear grades (11 - rating) for nDCG", {"grades": "linear"}),
    ("condensed lists (unjudged passages removed)", {"condensed": True}),
]


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _fmt(v, nd=3):
    return "  n/a" if v is None else f"{v:.{nd}f}"


def format_table(result: dict, methods=RETRIEVAL_METHODS) -> str:
    s, lat = result["summary"], result["latency"]
    head = (f"{'Method':<17} {'nDCG@10':>8} {'MRR':>7} {'Recall@10':>10} "
            f"{'Avg latency (ms)':>17} {'Median (ms)':>12} {'Judged top-10':>14}")
    rows = [head, "-" * len(head)]
    for m in methods:
        mean_ms = lat[m]["mean_ms"] if m in lat else float("nan")
        median_ms = lat[m]["median_ms"] if m in lat else float("nan")
        rows.append(f"{METHOD_LABELS[m]:<17} {_fmt(s[m]['ndcg']):>8} {_fmt(s[m]['mrr']):>7} {_fmt(s[m]['recall']):>10} "
                    f"{mean_ms:>17.1f} {median_ms:>12.1f} {100 * (s[m]['judged_share_of_top_k'] or 0):>13.0f}%")
    return "\n".join(rows)


def format_by_type(result: dict, methods=RETRIEVAL_METHODS) -> str:
    lines = []
    for t, summ in result["by_type"].items():
        n = sum(1 for q in result["per_question"].values() if q["type"] == t)
        lines.append(f"\n{t} questions (n={n})")
        lines.append(f"{'Method':<17} {'nDCG@10':>8} {'MRR':>7} {'Recall@10':>10}")
        for m in methods:
            lines.append(f"{METHOD_LABELS[m]:<17} {_fmt(summ[m]['ndcg']):>8} {_fmt(summ[m]['mrr']):>7} "
                         f"{_fmt(summ[m]['recall']):>10}")
    return "\n".join(lines)


def public(result: dict) -> dict:
    return {k: v for k, v in result.items() if not k.startswith("_")}


def write_outputs(result: dict, json_path: Path) -> Path:
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(public(result), indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = json_path.with_name(json_path.stem + "_per_question.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["qid", "type", "method", "ndcg@10", "mrr", "recall@10", "judged_in_top_10"])
        for qid, q in result["per_question"].items():
            for m in RETRIEVAL_METHODS:
                if m in q:
                    r = q[m]
                    w.writerow([qid, q["type"], METHOD_LABELS[m], r["ndcg"], r["mrr"], r["recall"], r["judged_in_top_k"]])
    return csv_path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="nDCG@10, MRR, Recall@10 and latency per method, judged by an LLM.")
    p.add_argument("--judged", type=Path, default=DEFAULT_JUDGED, help="judge output (judge_rated.json)")
    p.add_argument("--raw", type=Path, default=DEFAULT_OUT, help="results from run_queries (eval_raw.jsonl)")
    p.add_argument("--out", type=Path, default=DEFAULT_METRICS_JSON, help="where to save the metrics JSON")
    p.add_argument("--relevant-max-rating", type=int, default=DEFAULT_RELEVANT_MAX,
                   help="a passage is relevant for MRR/Recall if its rating is <= this (default 3)")
    p.add_argument("--grades", choices=sorted(GRADERS), default="tiered", help="rating -> gain mapping for nDCG")
    p.add_argument("--condensed", action="store_true", help="drop unjudged passages before scoring")
    p.add_argument("--types", nargs="+", default=list(ANSWERABLE_TYPES),
                   help="question types to score (default: terminology natural; unanswerable has no relevant passages)")
    p.add_argument("--sensitivity", action="store_true", help="also show results under alternative choices")
    return p.parse_args(argv)


def run(args) -> int:
    result = compute(args.judged, args.raw, args.relevant_max_rating, args.grades, args.condensed, tuple(args.types))
    st = result["settings"]
    print(f"\nScored {result['n_questions']} questions ({', '.join(st['question_types'])}); "
          f"relevant = rating <= {st['relevant_max_rating']}; grades = {st['grades']}"
          f"{'; condensed lists' if st['condensed_lists'] else ''}\n")
    print(format_table(result))
    print(format_by_type(result))
    lat_all = result["latency"]
    if result["latency_rag"]:
        print(f"\nRAG answer (retrieve + LLM), for reference: mean {result['latency_rag']['mean_ms'] / 1000:.1f} s per question")
    print("\nAssumptions:")
    for i, a in enumerate(ASSUMPTIONS, start=1):
        print(f"  {i}. {a}")
    if args.sensitivity:
        print("\nSensitivity (macro averages over the same questions):")
        for label, overrides in SENSITIVITY_VARIANTS:
            r = compute(args.judged, args.raw, overrides.get("relevant_max", args.relevant_max_rating),
                        overrides.get("grades", args.grades), overrides.get("condensed", args.condensed),
                        tuple(args.types))
            print(f"\n  {label}")
            for m in RETRIEVAL_METHODS:
                s = r["summary"][m]
                print(f"    {METHOD_LABELS[m]:<17} nDCG {_fmt(s['ndcg'])}  MRR {_fmt(s['mrr'])}  Recall {_fmt(s['recall'])}")
    csv_path = write_outputs(result, args.out)
    print(f"\nSaved {args.out} and {csv_path}")
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
