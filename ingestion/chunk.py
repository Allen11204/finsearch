"""Stage 4: sections -> passage records, for every filing in the download manifest.

    python -m ingestion.chunk
    python -m ingestion.chunk --tickers UNH --force

"""
import argparse
import json
import logging
import sys
from pathlib import Path

from ingestion.filings import add_filter_args, iter_filings

log = logging.getLogger("finsearch.chunk")

CHUNK_SIZE = 200   # words per chunk
OVERLAP = 50       # words shared by adjacent chunks


def chunk_text(text):
    words = text.split()
    step = CHUNK_SIZE - OVERLAP   # advance 150 words each time
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + CHUNK_SIZE]
        chunks.append(" ".join(piece))
        if start + CHUNK_SIZE >= len(words):   # this chunk already reaches the end, stop
            break
    return chunks


def build_records(filing, sections: dict[str, str]) -> list[dict]:
    records = []
    for section, text in sections.items():
        for i, chunk in enumerate(chunk_text(text)):
            records.append({
                "id": f"{filing.ticker}_{filing.fy}_{section.replace(' ', '')}_{i:03d}",
                "company": filing.company,
                "ticker": filing.ticker,
                "year": filing.fy,
                "section": section,
                "text": chunk,
            })
    return records


def run(filings, text_dir: Path, chunks_dir: Path, force: bool = False) -> int:
    chunks_dir.mkdir(parents=True, exist_ok=True)
    failed = 0
    for f in filings:
        src = text_dir / f"{f.stem}_sections.json"
        dest = chunks_dir / f"{f.stem}_chunks.json"
        if not src.exists():
            log.error("%s: %s not found (section extraction failed or not run); skipping", f.stem, src.name)
            failed += 1
            continue
        if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime and not force:
            log.info("%s: up to date, skipping", f.stem)
            continue
        records = build_records(f, json.loads(src.read_text(encoding="utf-8")))
        dest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        per_section = {}
        for r in records:
            per_section[r["section"]] = per_section.get(r["section"], 0) + 1
        log.info("%s: %d chunks (%s)", f.stem, len(records), ", ".join(f"{k}: {v}" for k, v in per_section.items()))
    return 1 if failed else 0


def main(argv=None) -> int:
    from config import CHUNKS_DIR, RAW_DIR, TEXT_DIR
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_filter_args(p)
    args = p.parse_args(argv)
    return run(iter_filings(Path(RAW_DIR), args.tickers, args.years), Path(TEXT_DIR), Path(CHUNKS_DIR), args.force)


if __name__ == "__main__":
    sys.exit(main())
