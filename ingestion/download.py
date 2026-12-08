"""Download 10-K filings from SEC EDGAR for the FinSearch corpus.

For each company in the list, this script:
  1. resolves the ticker to a CIK (SEC's company_tickers.json, cached locally),
  2. reads the EDGAR submissions API to find the 10-K for each wanted fiscal year,
  3. downloads the primary filing document to data/raw/{TICKER}_{FY}_10K.htm,
  4. runs sanity checks on each file, including a section-length check: Items 1, 1A and 7
     are located and any section under 1,000 characters (or not found) is flagged, and
  5. records everything in data/raw/manifest.csv, which later ingestion steps read.

Usage (run as a module from the project root):

    export SEC_USER_AGENT="Your Name your.email@example.com"
    python -m ingestion.download                    # FY2023-FY2025, default companies
    python -m ingestion.download --years 2021 2023
    python -m ingestion.download --tickers UNH ELV  # subset
    python -m ingestion.download --dry-run          # show the plan, write nothing
    python -m ingestion.download --force            # re-download everything
    python -m ingestion.download --recheck          # re-run the file checks on files already
                                                    # on disk (no network); updates the manifest

The script is idempotent: filings already on disk and recorded in the manifest
are skipped, and a run with nothing to do makes no network requests at all.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import logging
import os
import re
import sys
import time
from dataclasses import dataclass
from datetime import date, datetime, timezone
from pathlib import Path

import requests

from ingestion.sections import MIN_SECTION_CHARS, measure_sections

log = logging.getLogger("finsearch.download")

# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:  # use the project's own folder setting so every stage reads and writes the same place
    from config import RAW_DIR as _RAW_DIR
    RAW_DIR = Path(_RAW_DIR)
except ImportError:
    RAW_DIR = PROJECT_ROOT / "data" / "raw"
COMPANIES_CSV = PROJECT_ROOT / "ingestion" / "companies.csv"  # optional override

DEFAULT_YEARS = (2023, 2025)  # inclusive
DEFAULT_MAX_RPS = 5.0         # SEC's cap is 10/s; leave a 2x margin
MAX_ALLOWED_RPS = 9.0         # hard ceiling we refuse to exceed
MIN_BYTES = 100_000           # a real 10-K is far larger than this

SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
SUBMISSIONS_PAGE_URL = "https://data.sec.gov/submissions/{name}"
TICKER_MAP_URL = "https://www.sec.gov/files/company_tickers.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/{doc}"

RETRY_STATUS = {429, 500, 502, 503, 504}

MANIFEST_FIELDS = [
    "ticker", "company", "sector", "cik", "fy", "form", "accession",
    "report_date", "filing_date", "url", "file", "bytes", "sha256", "section_chars",
    "status", "notes", "downloaded_at",
]
# Statuses: ok | flagged (downloaded, needs a look) | planned (dry run)
#           missing | ambiguous | error (nothing downloaded)
DONE_STATUSES = {"ok", "flagged"}
FAILED_STATUSES = {"missing", "ambiguous", "error"}


@dataclass(frozen=True)
class Company:
    ticker: str
    name: str
    sector: str
    cik: int | None = None  # optional override of the ticker lookup


# Draft list for the team to confirm: mostly December fiscal year-ends and
# plain 10-K filers, which keeps fiscal-year mapping and section regexes simple.
DEFAULT_COMPANIES = [
    Company("UNH", "UnitedHealth", "insurance"),
    Company("ELV", "Elevance Health", "insurance"),
    Company("CI", "Cigna", "insurance"),
    Company("HUM", "Humana", "insurance"),
    Company("CNC", "Centene", "insurance"),
    Company("MOH", "Molina Healthcare", "insurance"),
    Company("PFE", "Pfizer", "pharma"),
    Company("MRK", "Merck & Co.", "pharma"),
    Company("LLY", "Eli Lilly", "pharma"),
    Company("ABBV", "AbbVie", "pharma"),
    Company("BMY", "Bristol-Myers Squibb", "pharma"),
    Company("AMGN", "Amgen", "pharma"),
    Company("HCA", "HCA Healthcare", "healthcare services"),
    Company("CVS", "CVS Health", "healthcare services"),
    Company("ABT", "Abbott Laboratories", "devices"),
]


# --------------------------------------------------------------------------- #
# EDGAR HTTP client
# --------------------------------------------------------------------------- #
class EdgarError(RuntimeError):
    pass


class EdgarClient:
    #Single-threaded, rate-limited client for sec.gov and data.sec.gov.

    def __init__(self, user_agent=None, max_rps=DEFAULT_MAX_RPS, session=None,
                 sleep=time.sleep, clock=time.monotonic):
        ua = user_agent or os.environ.get("SEC_USER_AGENT", "")
        if "@" not in ua:
            raise ValueError(
                'SEC requires a User-Agent with your name and email. Set '
                'SEC_USER_AGENT="Your Name your.email@example.com" or pass --user-agent.'
            )
        if not 0 < max_rps <= MAX_ALLOWED_RPS:
            raise ValueError(f"max_rps must be in (0, {MAX_ALLOWED_RPS}] (SEC limit is 10/s)")
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": ua, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = 1.0 / max_rps
        self.sleep = sleep
        self.clock = clock
        self._last = float("-inf")

    def _throttle(self):
        wait = self._last + self.min_interval - self.clock()
        if wait > 0:
            self.sleep(wait)
        self._last = self.clock()

    def get(self, url: str, retries: int = 5):
        for attempt in range(retries):
            self._throttle()
            try:
                resp = self.session.get(url, timeout=60)
            except requests.RequestException as exc:
                log.warning("Request error for %s (%s); retrying", url, exc)
                self.sleep(min(60, 2 ** attempt * 2))
                continue
            if resp.status_code == 200:
                return resp
            if resp.status_code == 403:
                # Retrying a blocked client only makes things worse.
                raise EdgarError(
                    f"403 Forbidden for {url}. Check the User-Agent, or you may be "
                    "temporarily rate-limited; wait a few minutes before retrying."
                )
            if resp.status_code in RETRY_STATUS:
                retry_after = resp.headers.get("Retry-After", "")
                delay = float(retry_after) if retry_after.isdigit() else min(60, 2 ** attempt * 2)
                log.warning("HTTP %s for %s; sleeping %.0fs", resp.status_code, url, delay)
                self.sleep(delay)
                continue
            resp.raise_for_status()
            raise EdgarError(f"Unexpected status {resp.status_code} for {url}")
        raise EdgarError(f"Gave up after {retries} attempts: {url}")

    def get_json(self, url: str):
        return self.get(url).json()


# --------------------------------------------------------------------------- #
# Filing discovery
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Filing:
    form: str
    accession: str
    report_date: str
    filing_date: str
    primary_doc: str
    fy: int


def fiscal_year(report_date: str) -> int:
    """Fiscal year = year of the period-end date.

    52/53-week companies can end the year in the first days of January; those
    belong to the prior fiscal year (e.g. period ending 2023-01-01 is FY2022).
    """
    d = date.fromisoformat(report_date)
    return d.year - 1 if (d.month == 1 and d.day <= 7) else d.year


def doc_url(cik: int, accession: str, primary_doc: str) -> str:
    return ARCHIVE_URL.format(cik=cik, acc=accession.replace("-", ""), doc=primary_doc)


def filings_from_block(block: dict):
    #Yield 10-K / 10-K/A filings from one submissions 'recent' or archive block.
    for i, form in enumerate(block.get("form", [])):
        if form not in ("10-K", "10-K/A"):
            continue
        report_date = block["reportDate"][i]
        if not report_date:
            continue
        yield Filing(
            form=form,
            accession=block["accessionNumber"][i],
            report_date=report_date,
            filing_date=block["filingDate"][i],
            primary_doc=block["primaryDocument"][i],
            fy=fiscal_year(report_date),
        )


def collect_filings(sub: dict, fetch_json, wanted_years) -> dict[int, list[Filing]]:
    #Group 10-K filings by fiscal year, reading older archive pages only if needed.
    wanted = set(wanted_years)
    found: dict[int, list[Filing]] = {}
    seen: set[str] = set()

    def scan(block):
        for f in filings_from_block(block):
            if f.fy in wanted and f.accession not in seen:
                seen.add(f.accession)
                found.setdefault(f.fy, []).append(f)

    def have_all_originals():
        return all(any(f.form == "10-K" for f in found.get(y, [])) for y in wanted)

    filings = sub.get("filings", {})
    scan(filings.get("recent", {}))
    for page in filings.get("files", []):
        if have_all_originals():
            break
        scan(fetch_json(SUBMISSIONS_PAGE_URL.format(name=page["name"])))
    return found


AMENDMENT_NOTE = "no original 10-K found; using 10-K/A (may be partial)"


def choose_filing(candidates: list[Filing]):
    #Pick the filing for one fiscal year. Returns (filing | None, status, note).
    originals = [f for f in candidates if f.form == "10-K"]
    amendments = [f for f in candidates if f.form == "10-K/A"]
    if len(originals) == 1:
        return originals[0], "ok", ""
    if len(originals) > 1:
        accs = ", ".join(f.accession for f in originals)
        return None, "ambiguous", f"multiple 10-Ks map to this fiscal year: {accs}"
    if amendments:
        latest = max(amendments, key=lambda f: f.filing_date)
        return latest, "flagged", AMENDMENT_NOTE
    return None, "missing", "no 10-K found for this fiscal year"


# --------------------------------------------------------------------------- #
# Ticker -> CIK
# --------------------------------------------------------------------------- #
def load_ticker_map(client, cache_path: Path, write_cache: bool = True) -> dict[str, int]:
    import json

    if cache_path.exists():
        data = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        data = client.get_json(TICKER_MAP_URL)
        if write_cache:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(data), encoding="utf-8")
    return {v["ticker"].upper(): int(v["cik_str"]) for v in data.values()}


def resolve_cik(company: Company, ticker_map: dict[str, int]) -> int:
    if company.cik:
        return company.cik
    key = company.ticker.upper().replace(".", "-")
    if key not in ticker_map:
        raise EdgarError(f"Could not resolve CIK for ticker {company.ticker!r}; set cik in companies.csv")
    return ticker_map[key]


# --------------------------------------------------------------------------- #
# Sanity checks and manifest
# --------------------------------------------------------------------------- #
_SCRIPT_STYLE_RE = re.compile(r"<(script|style)\b.*?</\1>", re.IGNORECASE | re.DOTALL)
_TAG_RE = re.compile(r"<[^>]+>")

def check_content(path: Path) -> tuple[list[str], dict[str, int | None]]:
    #Check a downloaded filing. Returns (problems, section_lengths).
    
    problems = []
    size = path.stat().st_size
    if size < MIN_BYTES:
        problems.append(f"small_file({size}B)")
    raw = path.read_text(encoding="utf-8", errors="ignore")
    text = html.unescape(_TAG_RE.sub(" ", _SCRIPT_STYLE_RE.sub(" ", raw)))
    text = re.sub(r"\s+", " ", text)
    lengths = measure_sections(text)
    for name, n in lengths.items():
        if n is None:
            problems.append(f"missing_{name}")
        elif n < MIN_SECTION_CHARS:
            problems.append(f"short_{name}({n} chars)")
    return problems, lengths


def format_section_chars(lengths: dict[str, int | None]) -> str:
    return ";".join(f"{k}={'n/a' if v is None else v}" for k, v in lengths.items())


def file_status(form: str, problems: list[str], note: str = "") -> tuple[str, str]:
    #Manifest status and notes for a downloaded file.
    status = "flagged" if (problems or form != "10-K") else "ok"
    return status, "; ".join(p for p in [note, *problems] if p)


def load_manifest(path: Path) -> dict[tuple[str, int], dict]:
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {(r["ticker"], int(r["fy"])): r for r in csv.DictReader(fh)}


def write_manifest(path: Path, manifest: dict) -> None:
    rows = [manifest[k] for k in sorted(manifest)]
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def is_done(row: dict | None, raw_dir: Path) -> bool:
    return bool(row) and row["status"] in DONE_STATUSES and (raw_dir / row["file"]).exists()


def load_companies(path: Path) -> list[Company]:
    if not path.exists():
        return list(DEFAULT_COMPANIES)
    with path.open(newline="", encoding="utf-8") as fh:
        return [
            Company(r["ticker"].strip().upper(), r.get("name", "").strip(),
                    r.get("sector", "").strip(), int(r["cik"]) if r.get("cik") else None)
            for r in csv.DictReader(fh) if r.get("ticker")
        ]


# --------------------------------------------------------------------------- #
# Per-company processing
# --------------------------------------------------------------------------- #
def process_company(client, company: Company, cik: int, years, raw_dir: Path,
                    dry_run: bool = False) -> list[dict]:
    #Find and download the wanted filings for one company. Returns manifest rows.
    sub = client.get_json(SUBMISSIONS_URL.format(cik=cik))
    found = collect_filings(sub, client.get_json, years)
    rows = []
    for fy in sorted(years):
        base = {"ticker": company.ticker, "company": company.name, "sector": company.sector,
                "cik": cik, "fy": fy}
        filing, status, note = choose_filing(found.get(fy, []))
        if filing is None:
            log.warning("%s FY%d: %s", company.ticker, fy, note)
            rows.append({**base, "status": status, "notes": note})
            continue

        url = doc_url(cik, filing.accession, filing.primary_doc)
        base.update(form=filing.form, accession=filing.accession, report_date=filing.report_date,
                    filing_date=filing.filing_date, url=url)
        if dry_run:
            log.info("[dry-run] %s FY%d: %s %s -> %s", company.ticker, fy, filing.form,
                     filing.accession, url)
            rows.append({**base, "status": "planned", "notes": note})
            continue

        dest = raw_dir / f"{company.ticker}_{fy}_10K.htm"
        data = client.get(url).content
        tmp = dest.with_suffix(".tmp")
        tmp.write_bytes(data)
        tmp.replace(dest)

        problems, lengths = check_content(dest)
        status, notes = file_status(filing.form, problems, note)
        log.info("%s FY%d: saved %s (%d bytes, %s)", company.ticker, fy, dest.name, len(data), status)
        rows.append({**base, "file": dest.name, "bytes": len(data),
                     "sha256": hashlib.sha256(data).hexdigest(),
                     "section_chars": format_section_chars(lengths), "status": status,
                     "notes": notes, "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    return rows


def recheck_files(manifest: dict, raw_dir: Path, keys) -> list[dict]:
    #Re-run the file checks on files already on disk (no network). Updates rows in place.
    updated = []
    for key in keys:
        row = manifest.get(key)
        if not row or row.get("status") not in DONE_STATUSES or not row.get("file"):
            continue
        path = raw_dir / row["file"]
        if not path.exists():
            continue
        problems, lengths = check_content(path)
        note = AMENDMENT_NOTE if row.get("form") == "10-K/A" else ""
        row["status"], row["notes"] = file_status(row.get("form", "10-K"), problems, note)
        row["section_chars"] = format_section_chars(lengths)
        updated.append(row)
    return updated


# --------------------------------------------------------------------------- #
# Orchestration / CLI
# --------------------------------------------------------------------------- #
def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Download 10-K filings from SEC EDGAR.")
    p.add_argument("--years", nargs=2, type=int, metavar=("START", "END"), default=list(DEFAULT_YEARS),
                   help="inclusive fiscal-year range (default: %d %d)" % DEFAULT_YEARS)
    p.add_argument("--tickers", nargs="*", help="only these tickers (default: all companies)")
    p.add_argument("--companies", type=Path, default=COMPANIES_CSV,
                   help="CSV with columns ticker,name,sector[,cik]; built-in list if the file is absent")
    p.add_argument("--raw-dir", type=Path, default=RAW_DIR)
    p.add_argument("--max-rps", type=float, default=DEFAULT_MAX_RPS)
    p.add_argument("--user-agent", help="overrides $SEC_USER_AGENT")
    p.add_argument("--dry-run", action="store_true", help="show planned downloads; write nothing")
    p.add_argument("--force", action="store_true", help="re-download even if already on disk")
    p.add_argument("--recheck", action="store_true",
                   help="re-run the file checks (incl. section lengths) on files already downloaded; no network")
    return p.parse_args(argv)


def run(args, client=None) -> int:
    start, end = args.years
    if start > end:
        raise SystemExit("--years START must be <= END")
    years = list(range(start, end + 1))

    companies = load_companies(args.companies)
    if args.tickers:
        wanted = {t.upper() for t in args.tickers}
        unknown = wanted - {c.ticker for c in companies}
        if unknown:
            raise SystemExit(f"Unknown tickers (not in company list): {sorted(unknown)}")
        companies = [c for c in companies if c.ticker in wanted]

    raw_dir: Path = args.raw_dir
    manifest_path = raw_dir / "manifest.csv"
    manifest = load_manifest(manifest_path)

    if args.recheck:
        for c in companies:  # keep company names/sectors in step with the company list
            for fy in years:
                if (c.ticker, fy) in manifest:
                    manifest[(c.ticker, fy)].update(company=c.name, sector=c.sector)
        rows = recheck_files(manifest, raw_dir, [(c.ticker, fy) for c in companies for fy in years])
        write_manifest(manifest_path, manifest)
        flagged = [r for r in rows if r["status"] == "flagged"]
        log.info("Rechecked %d files: %d ok, %d flagged", len(rows), len(rows) - len(flagged), len(flagged))
        for r in flagged:
            log.info("  %s FY%s: %s", r["ticker"], r["fy"], r["notes"])
        return 0

    pending = {
        c.ticker: [fy for fy in years if args.force or not is_done(manifest.get((c.ticker, fy)), raw_dir)]
        for c in companies
    }
    pending = {t: fys for t, fys in pending.items() if fys}
    if not pending:
        log.info("Nothing to do: all %d filings already downloaded.", len(companies) * len(years))
        return 0

    if not args.dry_run:
        raw_dir.mkdir(parents=True, exist_ok=True)
    client = client or EdgarClient(args.user_agent, args.max_rps)
    ticker_map = load_ticker_map(client, raw_dir / "_cache" / "company_tickers.json",
                                 write_cache=not args.dry_run)

    results: list[dict] = []
    for company in companies:
        fys = pending.get(company.ticker)
        if not fys:
            continue
        try:
            cik = resolve_cik(company, ticker_map)
            rows = process_company(client, company, cik, fys, raw_dir, dry_run=args.dry_run)
        except Exception as exc:  # keep going; one bad company shouldn't stop the batch
            log.exception("%s failed", company.ticker)
            rows = [{"ticker": company.ticker, "company": company.name, "sector": company.sector,
                     "fy": fy, "status": "error", "notes": f"{type(exc).__name__}: {exc}"} for fy in fys]
        results.extend(rows)
        if not args.dry_run:
            for row in rows:
                manifest[(row["ticker"], int(row["fy"]))] = row
            write_manifest(manifest_path, manifest)  # after each company, so a crash loses little

    counts: dict[str, int] = {}
    for row in results:
        counts[row["status"]] = counts.get(row["status"], 0) + 1
    log.info("Summary: %s", ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    for row in results:
        if row["status"] in FAILED_STATUSES or row["status"] == "flagged":
            log.info("  %s FY%s %s: %s", row["ticker"], row["fy"], row["status"], row.get("notes", ""))
    return 1 if any(r["status"] in FAILED_STATUSES for r in results) else 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    return run(parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
