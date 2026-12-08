"""Stage 2: HTML 10-K -> plain text, for every filing in the download manifest.

    python -m ingestion.extract_text                  # all downloaded filings
    python -m ingestion.extract_text --tickers UNH    # just one company
    python -m ingestion.extract_text --force          # redo even if the .txt is up to date
"""
import argparse
import logging
import sys
from pathlib import Path

from bs4 import BeautifulSoup

from ingestion.filings import add_filter_args, iter_filings

log = logging.getLogger("finsearch.extract_text")


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")

    # Remove non-body content: scripts, styles, SEC hidden XBRL data
    for tag in soup.find_all(["script", "style", "ix:header"]):
        tag.decompose()

    # Extract text, with a newline between tags
    text = soup.get_text(separator="\n")

    # Clean whitespace: replace non-breaking spaces, strip each line, drop empty lines
    text = text.replace("\xa0", " ")
    lines = [line.strip() for line in text.split("\n")]
    return "\n".join(line for line in lines if line)


def run(filings, raw_dir: Path, text_dir: Path, force: bool = False) -> int:
    text_dir.mkdir(parents=True, exist_ok=True)
    for f in filings:
        src = raw_dir / f.raw_file
        dest = text_dir / f"{f.stem}_10K.txt"
        if dest.exists() and dest.stat().st_mtime >= src.stat().st_mtime and not force:
            log.info("%s: up to date, skipping", f.stem)
            continue
        text = html_to_text(src.read_text(encoding="utf-8", errors="ignore"))
        dest.write_text(text, encoding="utf-8")
        log.info("%s: %d characters", f.stem, len(text))
    return 0


def main(argv=None) -> int:
    from config import RAW_DIR, TEXT_DIR
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_filter_args(p)
    args = p.parse_args(argv)
    raw_dir = Path(RAW_DIR)
    return run(iter_filings(raw_dir, args.tickers, args.years), raw_dir, Path(TEXT_DIR), args.force)


if __name__ == "__main__":
    sys.exit(main())
