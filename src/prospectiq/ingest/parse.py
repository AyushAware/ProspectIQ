"""Parse a prospectus PDF into page-tagged text blocks and tables.

Text: PyMuPDF. Tables: pdfplumber, with Docling as an optional fallback for pages
where pdfplumber finds nothing. Text inside table regions is dropped from the prose so
numbers are not indexed twice.
"""

from __future__ import annotations

import re
from pathlib import Path

import pdfplumber
import pymupdf

from prospectiq.ingest.models import PageInfo, ParsedDoc, ParsedTable, TextBlock
from prospectiq.ingest.sections import assign_sections
from prospectiq.logging_utils import get_logger, log_duration
from prospectiq.units import detect_unit

log = get_logger(__name__)

_LABEL = re.compile(r"^(\d{1,4}|[ivxlc]{1,6})$", re.I)
_CAPTION_GAP = 70.0  # points above a table searched for its title and unit caption


def printed_page_label(page: pymupdf.Page) -> str | None:
    """The page number printed in the header or footer, if any."""
    height = page.rect.height
    candidates = []
    for _x0, y0, _x1, y1, text, *_ in page.get_text("blocks"):
        t = text.strip()
        if _LABEL.match(t) and (y0 > height * 0.88 or y1 < height * 0.08):
            candidates.append((abs(y0 - height), t))
    return min(candidates)[1] if candidates else None


def _inside(bbox, region, pad: float = 2.0) -> bool:
    x0, y0, x1, y1 = bbox
    r0, s0, r1, s1 = region
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return r0 - pad <= cx <= r1 + pad and s0 - pad <= cy <= s1 + pad


def _clean_row(row: list[str | None]) -> list[str]:
    return [" ".join((c or "").split()) for c in row]


def _tables_pdfplumber(pl_page, page_no: int) -> list[tuple[ParsedTable, tuple]]:
    out = []
    for found in pl_page.find_tables():
        rows = [_clean_row(r) for r in found.extract()]
        rows = [r for r in rows if any(r)]
        if len(rows) < 2 or len(rows[0]) < 2:
            continue
        top = found.bbox[1]
        above = pl_page.crop((0, max(0, top - _CAPTION_GAP), pl_page.width, top))
        caption_lines = [ln.strip() for ln in (above.extract_text() or "").splitlines()]
        caption_lines = [ln for ln in caption_lines if ln]
        unit_line = next((ln for ln in reversed(caption_lines) if detect_unit(ln)), "")
        title = next((ln for ln in reversed(caption_lines) if ln != unit_line and len(ln) > 8), "")
        table = ParsedTable(
            page=page_no,
            title=title,
            caption=unit_line,
            unit=detect_unit(unit_line) if unit_line else None,
            header=rows[0],
            rows=rows[1:],
        )
        out.append((table, found.bbox))
    return out


def _tables_docling(path: Path, pages: list[int]) -> list[ParsedTable]:  # pragma: no cover
    """Fallback for complex tables. Slow on CPU, so only run on pages that need it."""
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(str(path), page_range=(min(pages), max(pages)))
    tables = []
    for item in result.document.tables:
        df = item.export_to_dataframe()
        if df.empty:
            continue
        page_no = item.prov[0].page_no if item.prov else min(pages)
        caption = item.caption_text(result.document) or ""
        tables.append(
            ParsedTable(
                page=page_no,
                title=caption,
                caption=caption,
                unit=detect_unit(caption),
                header=[str(c) for c in df.columns],
                rows=[[str(v) for v in row] for row in df.itertuples(index=False)],
            )
        )
    return tables


def parse_pdf(path: Path | str, doc_id: str, docling_pages: list[int] | None = None) -> ParsedDoc:
    path = Path(path)
    with log_duration(log, "ingest.parse", doc_id=doc_id) as stats:
        doc = pymupdf.open(path)
        blocks: list[TextBlock] = []
        tables: list[ParsedTable] = []
        page_texts: list[str] = []
        labels: list[str | None] = []
        with pdfplumber.open(path) as pl:
            for i, page in enumerate(doc, start=1):
                found = _tables_pdfplumber(pl.pages[i - 1], i)
                tables.extend(t for t, _ in found)
                regions = [bbox for _, bbox in found]
                label = printed_page_label(page)
                labels.append(label)
                kept = []
                for x0, y0, x1, y1, text, *_ in page.get_text("blocks"):
                    text = text.strip()
                    if not text or text == label:
                        continue
                    if any(_inside((x0, y0, x1, y1), r) for r in regions):
                        continue
                    kept.append(TextBlock(page=i, text=text, bbox=(x0, y0, x1, y1)))
                blocks.extend(kept)
                page_texts.append(page.get_text())
        if docling_pages:
            tables.extend(_tables_docling(path, docling_pages))
        sections = assign_sections(page_texts)
        pages = [
            PageInfo(page=i, printed_label=labels[i - 1], section=sections[i - 1], text=t)
            for i, t in enumerate(page_texts, start=1)
        ]
        stats.update(pages=len(pages), tables=len(tables), blocks=len(blocks))
    return ParsedDoc(doc_id=doc_id, source=str(path), pages=pages, blocks=blocks, tables=tables)
