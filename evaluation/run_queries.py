"""Run every test question through every retrieval method and the RAG pipeline, saving raw results.

Methods:  bm25 | dense | hybrid     -> search.retrieval.{bm25,vector,hybrid}_search
          rerank                    -> search.rerank.search_with_rerank (hybrid top 50 -> cross-encoder)
          rag                       -> rag.answer.answer (retrieve -> LLM -> citations)

Usage (from the project root, with OpenSearch running; Ollama too for rag):

    python -m evaluation.run_queries --check          # try one question per method; writes nothing
    python -m evaluation.run_queries                  # run everything (resumes if interrupted)
    python -m evaluation.run_queries --methods bm25 dense hybrid rerank   # skip the slow LLM step
    python -m evaluation.run_queries --fresh          # start over (old files are renamed, not deleted)
    python -m evaluation.run_queries --pool-only      # just rebuild results/eval_pool.json

Crash safety: each result is appended to results/eval_raw.jsonl and fsync'd as soon as it is
produced, and nothing is kept in memory. Stop it any time and run the same command again: 
finished (question, method) pairs are skipped, failed ones are retried.
If a run is cut mid-write, the half-written last line is removed on restart.

"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("finsearch.evaluation")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_QUERIES = PROJECT_ROOT / "evaluation" / "queries.json"
DEFAULT_OUT = PROJECT_ROOT / "results" / "eval_raw.jsonl"

METHODS = ("bm25", "dense", "hybrid", "rerank", "rag")
RETRIEVAL_METHODS = ("bm25", "dense", "hybrid", "rerank")   # the four that get nDCG / MRR / Recall
QUERY_TYPES = ("terminology", "natural", "unanswerable")
DEFAULT_K = 10
POOL_DEPTH = 10   # how deep each method's list goes into the labeling pool
WARMUP_QUERY = "health insurance medical costs"
HIT_FIELDS = ("id", "company", "ticker", "year", "section")
DECLINE_PHRASE = "couldn't find this in the filings"   # rag/answer.py system prompt


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _default(obj):
    #json fallback for numpy scalars/arrays, paths, sets, etc.
    if hasattr(obj, "item"):
        return obj.item()
    if hasattr(obj, "tolist"):
        return obj.tolist()
    if isinstance(obj, (set, frozenset)):
        return sorted(obj)
    return str(obj)


def load_queries(path: Path) -> tuple[list[dict], str]:
    raw = Path(path).read_bytes()
    queries = json.loads(raw)
    seen = set()
    for q in queries:
        if not q.get("qid") or not q.get("question"):
            raise ValueError(f"Query needs 'qid' and 'question': {q}")
        if q.get("type") not in QUERY_TYPES:
            raise ValueError(f"{q['qid']}: type must be one of {QUERY_TYPES}, got {q.get('type')!r}")
        if q["qid"] in seen:
            raise ValueError(f"Duplicate qid {q['qid']}")
        seen.add(q["qid"])
    return queries, hashlib.sha256(raw).hexdigest()


def normalize_hits(hits) -> list[dict]:
    #Plain passage dicts -> compact, JSON-safe records with 1-based ranks.
    out = []
    for rank, h in enumerate(hits, start=1):
        rec = {"rank": rank, "id": h.get("id"), "score": h.get("score")}
        if "rerank_score" in h:
            rec["rerank_score"] = h["rerank_score"]
        rec.update({f: h.get(f) for f in HIT_FIELDS if f != "id"})
        rec["text"] = h.get("text")
        out.append(json.loads(json.dumps(rec, default=_default)))   # force JSON-safe now, not at write time
    return out


# --------------------------------------------------------------------------- #
# Backend: the only code that calls into the FinSearch modules
# --------------------------------------------------------------------------- #
class RepoBackend:
    """Calls the real search/ and rag/ modules. Imports are lazy so a missing dependency
    (e.g. Ollama) only matters if you actually run that method."""

    def run(self, method: str, query: str, k: int):
        #Return (hits, extra). `hits` is the ranked passage list; `extra` is rag-only info.
        if method == "bm25":
            return importlib.import_module("search.retrieval").bm25_search(query, size=k), None
        if method == "dense":
            return importlib.import_module("search.retrieval").vector_search(query, size=k), None
        if method == "hybrid":
            return importlib.import_module("search.retrieval").hybrid_search(query, size=k), None
        if method == "rerank":
            # hybrid top 50 (CANDIDATES in search/rerank.py) -> cross-encoder -> top k
            return importlib.import_module("search.rerank").search_with_rerank(query, top_k=k), None
        if method == "rag":
            return self._rag(query)
        raise ValueError(f"Unknown method {method!r}")

    @staticmethod
    def _rag(query: str):
        ra = importlib.import_module("rag.answer")
        captured: dict = {}
        original = ra.search_with_rerank

        def spy(question, top_k=ra.TOP_K):
            # answer() only returns the passages the LLM *cited*; capture all that it was *sent*.
            t0 = time.perf_counter()
            passages = original(question, top_k=top_k)
            captured["retrieval_seconds"] = time.perf_counter() - t0
            captured["passages"] = passages
            return passages

        ra.search_with_rerank = spy
        try:
            out = ra.answer(query)
        finally:
            ra.search_with_rerank = original

        extra = {
            "answer": out["answer"],
            "cited": [{"n": c["n"], "id": c["id"]} for c in out["citations"]],
            "invalid_citations": out["invalid_citations"],
            "generation_seconds": out["generation_seconds"],
            "retrieval_seconds": captured.get("retrieval_seconds"),
        }
        return captured.get("passages", []), extra

    def describe(self) -> dict:
        #Facts about the system under test, stored in the run metadata.
        info: dict = {}
        try:
            config = importlib.import_module("config")
            info["index"] = getattr(config, "INDEX_NAME", None)
            info["llm_model"] = getattr(config, "LLM_MODEL", None)
            info["doc_count"] = config.get_client().count(index=config.INDEX_NAME)["count"]
        except Exception as exc:  # metadata must never stop a run
            info["config_error"] = f"{type(exc).__name__}: {exc}"
        try:   # timings are only comparable between runs if they used the same hardware
            torch = importlib.import_module("torch")
            info["torch"] = torch.__version__
            info["cuda_available"] = bool(torch.cuda.is_available())
            if info["cuda_available"]:
                info["cuda_device"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
        for mod, attrs in (("search.retrieval", ("RRF_K",)), ("search.rerank", ("CANDIDATES", "TOP_K")),
                           ("rag.answer", ("TOP_K",)), ("models.embeddings", ("MODEL_NAME", "DIMENSION"))):
            try:
                m = importlib.import_module(mod)
                for a in attrs:
                    if hasattr(m, a):
                        info[f"{mod}.{a}"] = getattr(m, a)
            except Exception:
                pass
        return info


# --------------------------------------------------------------------------- #
# Result file: append-only JSONL, flushed and fsync'd per record
# --------------------------------------------------------------------------- #
def repair_partial_line(path: Path) -> int:
    #If the file ends mid-line (crash during a write), drop the partial line. Returns bytes removed.
    if not path.exists():
        return 0
    with open(path, "rb+") as f:
        f.seek(0, 2)
        size = f.tell()
        if size == 0:
            return 0
        f.seek(-1, 2)
        if f.read(1) == b"\n":
            return 0
        cut, pos = 0, size
        while pos > 0:
            step = min(8192, pos)
            pos -= step
            f.seek(pos)
            i = f.read(step).rfind(b"\n")
            if i != -1:
                cut = pos + i + 1
                break
        f.truncate(cut)
        return size - cut


def iter_records(path: Path):
    #Stream records from the JSONL file, skipping unreadable lines.
    if not path.exists():
        return
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                log.warning("%s line %d is not valid JSON; skipped", path.name, n)


def latest_records(path: Path) -> dict[tuple[str, str], dict]:
    #{(qid, method): record}, keeping the last line written for each pair.
    return {(r["qid"], r["method"]): r for r in iter_records(path)}


class JsonlWriter:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._f = open(path, "ab")

    def write(self, record: dict) -> None:
        self._f.write((json.dumps(record, ensure_ascii=False, default=_default) + "\n").encode("utf-8"))
        self._f.flush()
        os.fsync(self._f.fileno())   # survive a crash or power loss right after this call

    def close(self) -> None:
        self._f.close()


def write_json_atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False, default=_default), encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Running one (question, method)
# --------------------------------------------------------------------------- #
def run_one(backend, q: dict, method: str, k: int, run_id: str) -> dict:
    record = {"run_id": run_id, "qid": q["qid"], "question": q["question"], "type": q["type"],
              "method": method, "k": k, "started_at": now_iso()}
    t0 = time.perf_counter()
    try:
        hits, extra = backend.run(method, q["question"], k)
        elapsed = time.perf_counter() - t0   # time of the call only; formatting below is not counted
    except Exception as exc:
        record.update(status="error", elapsed_s=time.perf_counter() - t0, n_results=0, results=[],
                      error=f"{type(exc).__name__}: {exc}", traceback=traceback.format_exc()[-1500:])
        return record

    results = normalize_hits(hits)
    warnings = []
    if method != "rag" and len(results) > k:
        results = results[:k]
    if method != "rag" and len(results) < k:
        warnings.append(f"returned {len(results)} results, fewer than k={k}")
    record.update(status="ok", elapsed_s=elapsed, n_results=len(results), results=results, error=None)
    if extra is not None:   # rag
        answer = extra.get("answer") or ""
        record["rag"] = {**extra,
                         "declined": DECLINE_PHRASE in answer.lower().replace("\u2019", "'"),
                         "passages_sent_to_llm": [r["id"] for r in results]}
    if warnings:
        record["warnings"] = warnings
    return record


# --------------------------------------------------------------------------- #
# Labeling pool: the union of every method's top results, per question
# --------------------------------------------------------------------------- #
def build_pool(raw_path: Path, queries: list[dict], depth: int = POOL_DEPTH, run_meta: dict | None = None) -> dict:
    """For each question, every distinct passage that appears in any method's top `depth`,
    with the rank each method gave it. This is what a judge labels, and the labels
    (`relevant_ids`) plus each method's ranked ids are all nDCG/MRR/Recall need."""
    latest = latest_records(raw_path)
    out = []
    for q in queries:
        cands: dict[str, dict] = {}
        for method in RETRIEVAL_METHODS:
            rec = latest.get((q["qid"], method))
            if not rec or rec["status"] != "ok":
                continue
            for r in rec["results"][:depth]:
                c = cands.setdefault(r["id"], {**{f: r.get(f) for f in HIT_FIELDS}, "text": r.get("text"), "ranks": {}})
                c["ranks"][method] = r["rank"]
        ordered = sorted(cands.values(), key=lambda c: (min(c["ranks"].values()), c["id"]))
        out.append({"qid": q["qid"], "question": q["question"], "type": q["type"],
                    "relevant_ids": q.get("relevant_ids", []), "n_candidates": len(ordered),
                    "candidates": ordered})
    return {"meta": {"built_at": now_iso(), "depth": depth, **(run_meta or {})}, "queries": out}


# --------------------------------------------------------------------------- #
# Summary
# --------------------------------------------------------------------------- #
def summarize(raw_path: Path, methods) -> list[str]:
    latest = latest_records(raw_path)
    lines = [f"{'method':8} {'ok':>4} {'err':>4} {'short':>5} {'mean s':>8} {'median s':>9} {'max s':>8}"]
    for m in methods:
        recs = [r for (qid, mm), r in latest.items() if mm == m]
        ok = [r for r in recs if r["status"] == "ok"]
        times = [r["elapsed_s"] for r in ok]
        short = sum(1 for r in ok if r.get("warnings"))
        lines.append(f"{m:8} {len(ok):4d} {len(recs) - len(ok):4d} {short:5d} "
                     f"{(statistics.mean(times) if times else 0):8.2f} {(statistics.median(times) if times else 0):9.2f} "
                     f"{(max(times) if times else 0):8.2f}")
    return lines


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def git_commit() -> str | None:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except Exception:
        return None


def meta_path_for(out: Path) -> Path:
    return out.with_suffix(".meta.json")


def move_aside(path: Path) -> None:
    if path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        path.rename(path.with_name(f"{path.name}.bak-{stamp}"))


def run(args, backend=None) -> int:
    backend = backend or RepoBackend()
    queries, sha = load_queries(args.queries)
    methods = [m for m in METHODS if m in args.methods]
    selected = [q for q in queries if not args.qids or q["qid"] in set(args.qids)]
    if args.limit:
        selected = selected[:args.limit]
    out: Path = args.out
    meta_file = meta_path_for(out)
    pool_file = out.parent / "eval_pool.json"

    if args.pool_only:
        write_json_atomic(pool_file, build_pool(out, queries, args.pool_depth))
        log.info("Wrote %s", pool_file)
        return 0

    if args.check:   # one question through each method; nothing is written
        q, bad = selected[0], 0
        for m in methods:
            rec = run_one(backend, q, m, args.k, "check")
            if rec["status"] == "ok":
                first = rec["results"][0]["id"] if rec["results"] else None
                log.info("%-7s ok    %6.2fs  %2d results  first=%s %s", m, rec["elapsed_s"], rec["n_results"],
                         first, rec.get("warnings", ""))
            else:
                bad += 1
                log.error("%-7s ERROR %s", m, rec["error"])
        return 1 if bad else 0

    # --- start fresh or resume ------------------------------------------------
    if args.fresh:
        move_aside(out)
        move_aside(meta_file)
    meta = None
    if out.exists() or meta_file.exists():
        if not meta_file.exists():
            raise SystemExit(f"{out} exists but {meta_file.name} does not; use --fresh to start over.")
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        if meta["queries_sha256"] != sha or meta["k"] != args.k:
            raise SystemExit("The questions file or --k changed since this run started, so results would be "
                             "mixed. Use --fresh to start a new run (the old files are kept).")
        removed = repair_partial_line(out)
        if removed:
            log.warning("Removed %d bytes of a half-written last line from %s", removed, out.name)
        log.info("Resuming run %s", meta["run_id"])
    if meta is None:
        meta = {"run_id": datetime.now().strftime("%Y%m%d-%H%M%S"), "created_at": now_iso(), "k": args.k,
                "queries_path": str(args.queries), "queries_sha256": sha, "n_queries": len(queries),
                "git_commit": git_commit(), "python": platform.python_version(), "machine": platform.platform(),
                "system": backend.describe() if hasattr(backend, "describe") else {}}
        write_json_atomic(meta_file, meta)
    run_id = meta["run_id"]

    done = {key for key, r in latest_records(out).items() if r["status"] == "ok"}
    tasks = [(q, m) for q in selected for m in methods if (q["qid"], m) not in done]
    log.info("%d of %d (question, method) pairs to run (%d already done)",
             len(tasks), len(selected) * len(methods), len(selected) * len(methods) - len(tasks))

    # --- warm-up: first calls load models; keep that out of the timings ----------
    if tasks and not args.no_warmup:
        warm = {}
        for m in dict.fromkeys(m for _, m in tasks):
            t0 = time.perf_counter()
            try:
                backend.run(m, WARMUP_QUERY, args.k)
                warm[m] = round(time.perf_counter() - t0, 3)
            except Exception as exc:
                log.warning("Warm-up for %s failed: %s", m, exc)
        meta.setdefault("warmup_s", {}).update(warm)
        write_json_atomic(meta_file, meta)

    # --- main loop ---------------------------------------------------------------
    writer, consecutive_errors, rc = JsonlWriter(out), 0, 0
    try:
        for i, (q, m) in enumerate(tasks, start=1):
            rec = run_one(backend, q, m, args.k, run_id)
            writer.write(rec)
            if rec["status"] == "ok":
                consecutive_errors = 0
                log.info("[%d/%d] %s %-7s ok  %6.2fs  %d results", i, len(tasks), q["qid"], m,
                         rec["elapsed_s"], rec["n_results"])
            else:
                consecutive_errors += 1
                rc = 1
                log.error("[%d/%d] %s %-7s ERROR %s", i, len(tasks), q["qid"], m, rec["error"])
                if consecutive_errors >= args.max_consecutive_errors:
                    log.error("%d errors in a row; stopping. Fix the problem and re-run to resume.", consecutive_errors)
                    rc = 2
                    break
    except KeyboardInterrupt:
        log.warning("Interrupted. Results so far are saved; re-run the same command to resume.")
        rc = 130
    finally:
        writer.close()

    for line in summarize(out, methods):
        log.info(line)
    if not args.no_pool:
        write_json_atomic(pool_file, build_pool(out, queries, args.pool_depth, {"run_id": run_id, "k": args.k}))
        log.info("Labeling pool: %s", pool_file)
    final = latest_records(out)
    still = [(q["qid"], m) for q in selected for m in methods if final.get((q["qid"], m), {}).get("status") != "ok"]
    if rc == 0 and still:
        rc = 1
    if still:
        log.info("%d pair(s) not yet successful; re-run to retry them.", len(still))
    return rc


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run all test questions through every retrieval method and RAG.")
    p.add_argument("--queries", type=Path, default=DEFAULT_QUERIES)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT, help="results file (JSON Lines)")
    p.add_argument("--k", type=int, default=DEFAULT_K, help="results per method (nDCG@10 etc. need 10)")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    p.add_argument("--qids", nargs="*", help="only these question ids")
    p.add_argument("--limit", type=int, help="only the first N selected questions")
    p.add_argument("--fresh", action="store_true", help="start a new run; old files are renamed, not deleted")
    p.add_argument("--no-warmup", action="store_true")
    p.add_argument("--no-pool", action="store_true", help="don't write eval_pool.json at the end")
    p.add_argument("--pool-depth", type=int, default=POOL_DEPTH)
    p.add_argument("--pool-only", action="store_true", help="rebuild eval_pool.json from existing results")
    p.add_argument("--check", action="store_true", help="run one question through each method; write nothing")
    p.add_argument("--max-consecutive-errors", type=int, default=5)
    return p.parse_args(argv)


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    # Our INFO progress lines are wanted; a per-request log line from the HTTP libraries is not.
    for noisy in ("httpx", "httpcore", "urllib3", "huggingface_hub"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())