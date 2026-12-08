"""List the filings recorded in the download manifest (data/raw/manifest.csv).

Every ingestion stage after download loops over this list instead of hard-coding one filing.
"""
from __future__ import annotations

import argparse
import csv
import logging
from dataclasses import dataclass
from pathlib import Path

log = logging.getLogger("finsearch.filings")

USABLE_STATUSES = {"ok", "flagged"}   # flagged = downloaded but needs a look; still processed


@dataclass(frozen=True)
class Filing:
    ticker: str
    fy: int
    company: str
    sector: str
    raw_file: str   # file name inside RAW_DIR, e.g. UNH_2023_10K.htm

    @property
    def stem(self) -> str:
        #'UNH_2023', the prefix every later file for this filing uses.
        return f"{self.ticker}_{self.fy}"


def iter_filings(raw_dir: Path | None = None, tickers=None, years=None) -> list[Filing]:
    #Filings in the manifest that were downloaded, optionally filtered by ticker / fiscal year.
    if raw_dir is None:
        from config import RAW_DIR
        raw_dir = Path(RAW_DIR)
    manifest = Path(raw_dir) / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError(f"{manifest} not found. Run `python -m ingestion.download` first.")
    wanted_t = {t.upper() for t in tickers} if tickers else None
    wanted_y = set(years) if years else None

    filings = []
    with manifest.open(newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            fy = int(row["fy"])
            if (wanted_t and row["ticker"] not in wanted_t) or (wanted_y and fy not in wanted_y):
                continue
            if row["status"] not in USABLE_STATUSES or not row.get("file"):
                log.warning("Skipping %s FY%s: status=%s %s", row["ticker"], fy, row["status"], row.get("notes", ""))
                continue
            if not (Path(raw_dir) / row["file"]).exists():
                log.warning("Skipping %s FY%s: %s is missing from %s", row["ticker"], fy, row["file"], raw_dir)
                continue
            filings.append(Filing(row["ticker"], fy, row["company"], row.get("sector", ""), row["file"]))
    return sorted(filings, key=lambda f: (f.ticker, f.fy))


def add_filter_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tickers", nargs="*", help="only these tickers (default: every downloaded filing)")
    parser.add_argument("--years", nargs="*", type=int, help="only these fiscal years")
    parser.add_argument("--force", action="store_true", help="redo filings whose output already exists")
