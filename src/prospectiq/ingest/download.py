"""Download public DRHP/RHP PDFs listed in data/manifest.csv, once.

Manifest columns: doc_id, company, filing_type, filing_date, sector, page_count, source_url.
Fill in rows by hand from sebi.gov.in (Filings -> Public Issues); this script fetches
the PDFs with a delay between requests and never downloads a cached file again.

    uv run python -m prospectiq.ingest.download
"""

from __future__ import annotations

import csv
import time
from dataclasses import dataclass, fields
from pathlib import Path

import httpx
import pymupdf

from prospectiq.config import get_settings
from prospectiq.logging_utils import get_logger

log = get_logger(__name__)
USER_AGENT = "ProspectIQ research downloader (non-commercial; one request every 2s)"


@dataclass
class ManifestRow:
    doc_id: str
    company: str
    filing_type: str  # DRHP or RHP
    filing_date: str
    sector: str
    page_count: str
    source_url: str


def read_manifest(path: Path) -> list[ManifestRow]:
    with path.open(newline="") as f:
        return [ManifestRow(**row) for row in csv.DictReader(f)]


def write_manifest(path: Path, rows: list[ManifestRow]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[x.name for x in fields(ManifestRow)])
        writer.writeheader()
        writer.writerows(row.__dict__ for row in rows)


def download_all(
    manifest: Path,
    out_dir: Path,
    client: httpx.Client | None = None,
    delay_s: float = 2.0,
) -> list[Path]:
    rows = read_manifest(manifest)
    out_dir.mkdir(parents=True, exist_ok=True)
    client = client or httpx.Client(
        headers={"User-Agent": USER_AGENT}, follow_redirects=True, timeout=60
    )
    paths, fetched = [], 0
    for row in rows:
        target = out_dir / f"{row.doc_id}.pdf"
        if not target.exists():
            if fetched:
                time.sleep(delay_s)
            resp = client.get(row.source_url)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                log.warning("download.not_pdf", extra={"doc_id": row.doc_id})
                continue
            target.write_bytes(resp.content)
            fetched += 1
            log.info("download.saved", extra={"doc_id": row.doc_id, "bytes": len(resp.content)})
        if not row.page_count:
            row.page_count = str(pymupdf.open(target).page_count)
        paths.append(target)
    write_manifest(manifest, rows)
    return paths


def main() -> None:  # pragma: no cover
    s = get_settings()
    for p in download_all(s.data_dir / "manifest.csv", s.raw_dir):
        print(p)


if __name__ == "__main__":  # pragma: no cover
    main()
