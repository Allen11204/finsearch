"""
Usage (from the project root):

    python -m indexing.embed                 # data/chunks -> data/embeddings/chunks_embedded.json
    python -m indexing.embed --dry-run       # report how many passages would be embedded
    python -m indexing.embed --force         # ignore the cache and re-embed everything
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

log = logging.getLogger("finsearch.embed")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:  # use the project's own setting so we always read what chunk.py wrote
    from config import CHUNKS_DIR as _CHUNKS_DIR
    DEFAULT_INPUT = Path(_CHUNKS_DIR)
except ImportError:  # e.g. running tests without the project's dependencies
    DEFAULT_INPUT = PROJECT_ROOT / "data" / "chunks"
DEFAULT_OUTPUT = DEFAULT_INPUT.parent / "embeddings" / "chunks_embedded.json"
DEFAULT_PATTERN = "*_chunks.json"   # chunk.py writes e.g. UNH_2023_chunks.json
REQUIRED_FIELDS = ("id", "company", "ticker", "year", "section", "text")  # README data contract
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"   # README design decision; recorded in the output
DEFAULT_BATCH_SIZE = 64
FORMAT_VERSION = 1
DECIMALS = 6          # vectors are unit-length, so 6 decimals changes cosine by ~1e-6
NORM_TOLERANCE = 0.01  # how far from unit length a vector may be before we call it unnormalized


# --------------------------------------------------------------------------- #
# Reading passages
# --------------------------------------------------------------------------- #
def text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def validate_chunks(records: list[dict]) -> None:
    seen: dict[str, int] = {}
    for i, rec in enumerate(records):
        if not isinstance(rec, dict):
            raise ValueError(f"Passage #{i} is not a JSON object")
        pid, text = rec.get("id"), rec.get("text")
        absent = [f for f in REQUIRED_FIELDS if rec.get(f) in (None, "")]
        if absent and isinstance(pid, str) and pid:
            raise ValueError(f"Passage {pid!r} is missing required field(s): {absent}")
        if not isinstance(pid, str) or not pid:
            raise ValueError(f"Passage #{i} has no string 'id'")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"Passage {pid!r} has no 'text'")
        seen[pid] = seen.get(pid, 0) + 1
    dupes = sorted(p for p, n in seen.items() if n > 1)
    if dupes:
        raise ValueError(f"{len(dupes)} duplicate passage ids, e.g. {dupes[:5]}")


def load_chunks(path: Path, exclude: Path | None = None, pattern: str = DEFAULT_PATTERN) -> list[dict]:
    """Read passage records from one JSON file, or every file matching `pattern` in a directory."""
    if path.is_file():
        files = [path]
    elif path.is_dir():
        files = sorted(path.glob(pattern))
    else:
        raise FileNotFoundError(f"No such file or directory: {path}")
    if exclude is not None:
        files = [f for f in files if f.resolve() != exclude.resolve()]
    if not files:
        raise ValueError(f"No files matching {pattern!r} found in {path}")

    records: list[dict] = []
    for f in files:
        data = json.loads(f.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"{f}: expected a JSON list of passage records")
        records.extend(data)
    validate_chunks(records)
    log.info("Read %d passages from %d file(s)", len(records), len(files))
    return records


# --------------------------------------------------------------------------- #
# Cache (the previous output file)
# --------------------------------------------------------------------------- #
def load_cache(output: Path, model: str) -> dict[str, list[float]]:
    """Return {text_hash: vector} from an earlier output, or {} if it can't be trusted."""
    if not output.exists():
        return {}
    try:
        data = json.loads(output.read_text(encoding="utf-8"))
        meta, records = data["meta"], data["records"]
    except (ValueError, KeyError, TypeError) as exc:
        log.warning("Ignoring unreadable cache %s (%s)", output, exc)
        return {}
    if meta.get("format_version") != FORMAT_VERSION or meta.get("model") != model:
        log.warning("Cache was built with model=%r format=%r; discarding it (now %r / %r)",
                    meta.get("model"), meta.get("format_version"), model, FORMAT_VERSION)
        return {}
    cache = {}
    for rec in records:
        vec = rec.get("embedding")
        if isinstance(rec.get("text"), str) and isinstance(vec, list) and len(vec) == meta.get("dim"):
            cache[text_hash(rec["text"])] = vec
    return cache


# --------------------------------------------------------------------------- #
# Embedding
# --------------------------------------------------------------------------- #
def _as_list(vec) -> list[float]:
    return [float(x) for x in (vec.tolist() if hasattr(vec, "tolist") else vec)]


def embed_texts(texts: list[str], embed_fn, batch_size: int) -> list[list[float]]:
    """Embed in batches, checking that every vector is finite and the same length."""
    out: list[list[float]] = []
    t0 = time.monotonic()
    for start in range(0, len(texts), batch_size):
        batch = texts[start:start + batch_size]
        vecs = [_as_list(v) for v in embed_fn(batch)]
        if len(vecs) != len(batch):
            raise RuntimeError(f"embed_fn returned {len(vecs)} vectors for {len(batch)} texts")
        out.extend(vecs)
        done = start + len(batch)
        log.info("Embedded %d/%d (%.1f/s)", done, len(texts), done / max(time.monotonic() - t0, 1e-9))
    if out:
        dim = len(out[0])
        for i, v in enumerate(out):
            if len(v) != dim:
                raise ValueError(f"Vector {i} has length {len(v)}, expected {dim}")
            if not all(math.isfinite(x) for x in v):
                raise ValueError(f"Vector {i} contains NaN or infinity")
    return out


def _is_unit_length(vec: list[float]) -> bool:
    return abs(math.sqrt(sum(x * x for x in vec)) - 1.0) <= NORM_TOLERANCE


def build_embedded(records, cache, embed_fn, batch_size=DEFAULT_BATCH_SIZE):
    """Attach an 'embedding' to every record, embedding only what the cache lacks.

    Returns (embedded_records, stats). Input records are not modified.
    """
    hashes = [text_hash(r["text"]) for r in records]
    first_text = {}
    for h, r in zip(hashes, records):
        first_text.setdefault(h, r["text"])
    missing = [h for h in first_text if h not in cache]

    vectors = dict(cache)
    new_vecs = embed_texts([first_text[h] for h in missing], embed_fn, batch_size)
    for h, v in zip(missing, new_vecs):
        vectors[h] = v

    dims = {len(vectors[h]) for h in hashes}
    if len(dims) != 1:
        raise ValueError(f"Cached and new vectors disagree on dimension: {sorted(dims)}")

    embedded = [{**r, "embedding": [round(x, DECIMALS) for x in vectors[h]]}
                for r, h in zip(records, hashes)]
    stats = {
        "passages": len(records),
        "unique_texts": len(first_text),
        "embedded_now": len(missing),
        "reused": len(first_text) - len(missing),
        "dim": dims.pop(),
        "normalized": all(_is_unit_length(vectors[h]) for h in first_text),
    }
    return embedded, stats


def write_output(output: Path, embedded: list[dict], stats: dict, model: str) -> None:
    meta = {
        "format_version": FORMAT_VERSION,
        "model": model,
        "dim": stats["dim"],
        "normalized": stats["normalized"],
        "count": stats["passages"],
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump({"meta": meta, "records": embedded}, fh, separators=(",", ":"))
    tmp.replace(output)  # atomic: a crash never leaves a half-written file behind


def load_embedded(path: Path = DEFAULT_OUTPUT, expected_model: str | None = None,
                  expected_dim: int | None = None):
    """For index_chunks.py: return (meta, records). Raises if the model or dimension doesn't match."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    meta, records = data["meta"], data["records"]
    if meta.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"Unsupported embedding file version {meta.get('format_version')!r}")
    if expected_model and meta["model"] != expected_model:
        raise ValueError(f"{path} was embedded with {meta['model']!r}, expected {expected_model!r}. "
                         "Re-run `python -m indexing.embed`.")
    if expected_dim is not None and meta["dim"] != expected_dim:
        raise ValueError(f"{path} has {meta['dim']}-d vectors but the index expects {expected_dim}-d. "
                         "Re-run `python -m indexing.embed`, then `python -m indexing.create_index`.")
    if len(records) != meta["count"] or (records and len(records[0]["embedding"]) != meta["dim"]):
        raise ValueError(f"{path} is inconsistent with its metadata; re-run `python -m indexing.embed`.")
    return meta, records


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def resolve_model_name(cli_value: str | None) -> str:
    """Prefer --model, then models.embeddings.MODEL_NAME if it exists, else the README default."""
    if cli_value:
        return cli_value
    try:
        from models import embeddings
        return getattr(embeddings, "MODEL_NAME", DEFAULT_MODEL)
    except ImportError:
        return DEFAULT_MODEL


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Embed passage records into chunks_embedded.json.")
    p.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="passage JSON file, or a directory of *_chunks.json files")
    p.add_argument("--pattern", default=DEFAULT_PATTERN, help="file pattern when --input is a directory")
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--model", help="model label stored in the output; must match models/embeddings.py")
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p.add_argument("--force", action="store_true", help="ignore the cache and re-embed everything")
    p.add_argument("--dry-run", action="store_true", help="report what would be embedded; write nothing")
    return p.parse_args(argv)


def run(args, embed_fn=None) -> dict:
    """Run the step. `embed_fn(list[str]) -> vectors` defaults to models.embeddings.embed_passages."""
    model = args.model if embed_fn is not None else resolve_model_name(args.model)
    model = model or DEFAULT_MODEL

    records = load_chunks(args.input, exclude=args.output, pattern=args.pattern)
    cache = {} if args.force else load_cache(args.output, model)

    if args.dry_run:
        wanted = {text_hash(r["text"]) for r in records}
        todo = len(wanted - set(cache))
        log.info("[dry-run] %d passages, %d unique texts: %d to embed, %d reusable",
                 len(records), len(wanted), todo, len(wanted) - todo)
        return {"passages": len(records), "unique_texts": len(wanted),
                "embedded_now": todo, "reused": len(wanted) - todo}

    if embed_fn is None:
        from models.embeddings import embed_passages
        embed_fn = embed_passages

    embedded, stats = build_embedded(records, cache, embed_fn, args.batch_size)
    if not stats["normalized"]:
        log.warning("Some vectors are not unit length; the README design decision says the "
                    "embedding model returns normalized vectors. Check models/embeddings.py.")
    write_output(args.output, embedded, stats, model)
    log.info("Wrote %s: %d passages (%d embedded now, %d reused), dim=%d",
             args.output, stats["passages"], stats["embedded_now"], stats["reused"], stats["dim"])
    return stats


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(parse_args(argv))
    return 0


if __name__ == "__main__":
    sys.exit(main())
