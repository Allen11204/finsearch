"""Stage 3: plain text -> Items 1, 1A and 7, for every filing in the download manifest.

    python -m ingestion.extract_sections
    python -m ingestion.extract_sections --tickers MOH --force
"""
import argparse
import csv
import json
import logging
import sys
from pathlib import Path

from ingestion.filings import add_filter_args, iter_filings
from ingestion.sections import MIN_SECTION_CHARS, SECTION_LABELS, find_sections

log = logging.getLogger("finsearch.extract_sections")

REPORT_FIELDS = ["ticker", "fy", *SECTION_LABELS, "status", "notes"]


def extract_sections(text: str) -> tuple[dict[str, str], dict[str, int | None]]:
    #Return ({label: section text} for the sections found, {key: length or None}).
    spans = find_sections(text)
    sections = {SECTION_LABELS[k]: text[s:e] for k, v in spans.items() if v for s, e in [v]}
    lengths = {k: (None if v is None else v[1] - v[0]) for k, v in spans.items()}
    return sections, lengths


def run(filings, text_dir: Path, force: bool = False) -> int:
    report, failed = [], 0
    for f in filings:
        src = text_dir / f"{f.stem}_10K.txt"
        dest = text_dir / f"{f.stem}_sections.json"
        if not src.exists():
            log.error("%s: %s not found; run extract_text first", f.stem, src.name)
            failed += 1
            continue
        if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime and not force:
            log.info("%s: up to date, skipping", f.stem)
            continue

        sections, lengths = extract_sections(src.read_text(encoding="utf-8"))
        missing = [k for k, n in lengths.items() if n is None]
        short = [f"{k}({n} chars)" for k, n in lengths.items() if n is not None and n < MIN_SECTION_CHARS]
        row = {"ticker": f.ticker, "fy": f.fy, **{k: ("" if n is None else n) for k, n in lengths.items()}}

        if missing:
            failed += 1
            row.update(status="missing", notes="not found: " + ", ".join(missing))
            dest.unlink(missing_ok=True)   # don't leave a stale, partial file behind
            log.error("%s: could not find %s; nothing written for this filing", f.stem, ", ".join(missing))
        else:
            dest.write_text(json.dumps(sections, ensure_ascii=False, indent=2), encoding="utf-8")
            row.update(status="short" if short else "ok", notes="; ".join(short))
            if short:
                log.warning("%s: short section(s) %s, check manually", f.stem, ", ".join(short))
            log.info("%s: %s", f.stem, ", ".join(f"{k}={v}" for k, v in lengths.items()))
        report.append(row)

    if report:
        report_path = text_dir / "sections_report.csv"
        merged = {}
        if report_path.exists():   # keep rows from earlier runs for filings we skipped this time
            with report_path.open(newline="", encoding="utf-8") as fh:
                merged = {(r["ticker"], int(r["fy"])): r for r in csv.DictReader(fh)}
        merged.update({(r["ticker"], int(r["fy"])): r for r in report})
        with report_path.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=REPORT_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(merged[k] for k in sorted(merged))
        log.info("Review report: %s", report_path)
    return 1 if failed else 0


def main(argv=None) -> int:
    from config import RAW_DIR, TEXT_DIR
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_filter_args(p)
    args = p.parse_args(argv)
    return run(iter_filings(Path(RAW_DIR), args.tickers, args.years), Path(TEXT_DIR), args.force)


if __name__ == "__main__":
    sys.exit(main())
