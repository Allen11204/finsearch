"""Build the pooled, anonymized passage lists that an LLM judge will label.

Reads the raw results of `python -m evaluation.run_queries` and writes two files:

  results/judge_input.json   WHAT THE JUDGE SEES. For each question: the question text and a
                             shuffled list of passages, each just {"n": <1..N>, "text": "..."}.
                             No passage ids, methods, ranks, scores, companies, years, question
                             types or labels, so nothing hints at how good a passage is.
  results/judge_key.json     WHAT YOU KEEP. Maps each (question, n) back to the real passage
                             id(s) and to the rank each method gave it, plus coverage statistics.
                             Never show this file to the judge.

How the pool is chosen (per question)
  Candidates are the top `--depth` (10) passages of each retrieval method (bm25, dense, hybrid,
  rerank; not rag). If there are more candidates than `--pool-size`, passages are taken
  round-robin by rank: every method's #1, then every method's #2, and so on, skipping passages
  already taken, until the pool is full. The method order within a round is shuffled per
  question so no method is favoured. The chosen passages are then shuffled into random order.
  Passages with identical text are merged (the judge could not tell them apart); a label for
  one applies to all of its ids.

  --pool-size 10 (default) gives exactly the requested 10 passages per question.
  --pool-size 0 keeps the full union (typically ~25 per question); see the coverage report.

Everything is seeded: the same inputs and --seed always give the same files, and one question's
order does not depend on any other question.

Usage (from the project root):
    python -m evaluation.build_judge_input
    python -m evaluation.build_judge_input --pool-size 0        # judge the whole union
    python -m evaluation.build_judge_input --include-source     # add "Company, FYxxxx, Item" per passage
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import random
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

from evaluation.run_queries import DEFAULT_OUT, RETRIEVAL_METHODS, latest_records

log = logging.getLogger("finsearch.judge_input")

DEFAULT_JUDGE_INPUT = DEFAULT_OUT.parent / "judge_input.json"
DEFAULT_JUDGE_KEY = DEFAULT_OUT.parent / "judge_key.json"
DEFAULT_POOL_SIZE = 10
DEFAULT_DEPTH = 10
DEFAULT_SEED = 2140


# --------------------------------------------------------------------------- #
# Pooling
# --------------------------------------------------------------------------- #
def text_key(text: str) -> str:
    """Identity of a passage as the judge sees it: its whitespace-normalised text."""
    return hashlib.sha1(re.sub(r"\s+", " ", text or "").strip().encode("utf-8")).hexdigest()


def pool_question(qid: str, per_method: dict[str, list[dict]], size: int, depth: int, seed: int):
    """Choose and shuffle the passages the judge will see for one question.

    per_method: {method: ranked list of hit dicts (id, text, rank, ...)}.
    Returns (ordered_entries, union_size). Each entry: {"text", "ids", "ranks": {method: rank}, "hit"}.
    """
    entries: dict[str, dict] = {}
    for method, hits in per_method.items():
        for pos, h in enumerate(hits[:depth], start=1):
            e = entries.setdefault(text_key(h["text"]), {"text": h["text"], "ids": [], "ranks": {}, "hit": h})
            if h["id"] not in e["ids"]:
                e["ids"].append(h["id"])
            e["ranks"][method] = min(e["ranks"].get(method, pos), pos)

    rng = random.Random(f"{seed}:{qid}")        # per-question stream: independent of other questions
    methods = sorted(per_method)
    rng.shuffle(methods)                         # no method always goes first within a round

    chosen: list[str] = []
    seen: set[str] = set()
    for pos in range(depth):
        for m in methods:
            hits = per_method[m]
            if pos >= len(hits):
                continue
            k = text_key(hits[pos]["text"])
            if k not in seen:
                seen.add(k)
                chosen.append(k)
                if size and len(chosen) >= size:
                    break
        if size and len(chosen) >= size:
            break

    rng.shuffle(chosen)                          # final order is random, not by rank or method
    return [entries[k] for k in chosen], len(entries)


def source_label(hit: dict) -> str:
    parts = [hit.get("company"), f"FY{hit['year']}" if hit.get("year") else None, hit.get("section")]
    return ", ".join(p for p in parts if p)


def build(raw_path: Path, size: int, depth: int, seed: int, methods, include_source: bool = False):
    latest = latest_records(raw_path)
    if not latest:
        raise SystemExit(f"No results found in {raw_path}. Run `python -m evaluation.run_queries` first.")
    qids = sorted({qid for qid, _ in latest})

    judge_input, key_questions = [], {}
    covered = {m: 0 for m in methods}      # method top-`depth` passages that made it into a pool
    total = {m: 0 for m in methods}
    union_sizes = []
    for qid in qids:
        per_method, question = {}, None
        for m in methods:
            rec = latest.get((qid, m))
            if rec and rec["status"] == "ok" and rec["results"]:
                per_method[m] = rec["results"]
                question = rec["question"]
            else:
                log.warning("%s: no usable %s results; pooling without it", qid, m)
        if not per_method:
            raise SystemExit(f"{qid}: no method has usable results; re-run run_queries to retry the failures.")

        entries, union_n = pool_question(qid, per_method, size, depth, seed)
        union_sizes.append(union_n)

        passages, key_passages = [], {}
        for n, e in enumerate(entries, start=1):
            p = {"n": n, "text": e["text"]}
            if include_source:
                p["source"] = source_label(e["hit"])
            passages.append(p)
            key_passages[str(n)] = {"ids": e["ids"], "ranks": e["ranks"]}
        judge_input.append({"qid": qid, "question": question, "passages": passages})

        pooled_keys = {text_key(e["text"]) for e in entries}
        for m, hits in per_method.items():
            top = hits[:depth]
            total[m] += len(top)
            covered[m] += sum(1 for h in top if text_key(h["text"]) in pooled_keys)
        key_questions[qid] = {"n_pooled": len(entries), "n_union": union_n, "passages": key_passages}

    coverage = {m: round(covered[m] / total[m], 3) for m in methods if total[m]}
    meta = {"built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "source": str(raw_path),
            "pool_size": size, "depth": depth, "seed": seed, "methods": list(methods),
            "include_source": include_source, "n_questions": len(qids),
            "mean_union_size": round(sum(union_sizes) / len(union_sizes), 2),
            "coverage_of_top_depth_by_method": coverage}
    return judge_input, {"meta": meta, "questions": key_questions}


# --------------------------------------------------------------------------- #
# Writing (never silently replace files a judge may already be working from)
# --------------------------------------------------------------------------- #
def _dump(data) -> str:
    return json.dumps(data, indent=2, ensure_ascii=False)


def _stable(key: dict) -> dict:
    """The key without its timestamp, for 'is this the same pooling?' comparisons."""
    return {**key, "meta": {k: v for k, v in key["meta"].items() if k != "built_at"}}


def write_outputs(judge_input, key, input_path: Path, key_path: Path, force: bool) -> bool:
    new_input = _dump(judge_input)
    if input_path.exists() and key_path.exists():
        old_key = json.loads(key_path.read_text(encoding="utf-8"))
        if input_path.read_text(encoding="utf-8") == new_input and _stable(old_key) == _stable(key):
            log.info("Existing files are identical; nothing to do.")
            return False
    for p in (input_path, key_path):
        if p.exists() and not force:
            raise SystemExit(f"{p} already exists and would change. If labelling has started, regenerating "
                             "breaks the mapping between labels and passages. Use --force to overwrite.")
    for path, text in ((input_path, new_input), (key_path, _dump(key))):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
    return True


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Build the shuffled, anonymized judge input and its answer key.")
    p.add_argument("--raw", type=Path, default=DEFAULT_OUT, help="results file from run_queries")
    p.add_argument("--out", type=Path, default=DEFAULT_JUDGE_INPUT, help="judge-facing file")
    p.add_argument("--key", type=Path, default=DEFAULT_JUDGE_KEY, help="answer key (keep private)")
    p.add_argument("--pool-size", type=int, default=DEFAULT_POOL_SIZE,
                   help="passages per question; 0 = the full union of every method's top results")
    p.add_argument("--depth", type=int, default=DEFAULT_DEPTH, help="how deep into each method's list to look")
    p.add_argument("--methods", nargs="+", choices=RETRIEVAL_METHODS, default=list(RETRIEVAL_METHODS))
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--include-source", action="store_true",
                   help='add a "source" (company, fiscal year, section) to each passage; off by default')
    p.add_argument("--force", action="store_true", help="overwrite existing output files")
    return p.parse_args(argv)


def run(args) -> int:
    judge_input, key = build(args.raw, args.pool_size, args.depth, args.seed, args.methods, args.include_source)
    changed = write_outputs(judge_input, key, args.out, args.key, args.force)
    m = key["meta"]
    sizes = [q["n_pooled"] for q in key["questions"].values()]
    if changed:
        log.info("Wrote %s (%d questions, %d-%d passages each) and %s",
                 args.out, m["n_questions"], min(sizes), max(sizes), args.key)
    log.info("Mean union of all methods' top-%d: %.1f passages per question", args.depth, m["mean_union_size"])
    log.info("Share of each method's top-%d that is in the pool (the rest would go unjudged):", args.depth)
    for method, share in m["coverage_of_top_depth_by_method"].items():
        log.info("  %-7s %5.1f%%", method, 100 * share)
    if args.pool_size and m["mean_union_size"] > args.pool_size:
        log.warning("Pool size %d is below the average union (%.1f): passages outside the pool get no label "
                    "and would be scored as irrelevant. --pool-size 0 judges the whole union.",
                    args.pool_size, m["mean_union_size"])
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
