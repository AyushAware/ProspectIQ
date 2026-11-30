"""Financial agent: restated statements -> FinancialStatements.

Reads the primary statement tables directly (not top-k retrieval: three years of
statements span too many pages). Offline it maps row labels and column headers
deterministically; with an LLM it sends the same tables to the financial prompt.
"""

from __future__ import annotations

import re

from prospectiq.agents.common import AgentContext
from prospectiq.ingest.models import ParsedTable
from prospectiq.llm import Prompt
from prospectiq.schemas import FinancialStatements, FinancialYear, Value
from prospectiq.units import TO_CRORE, parse_amount

FINANCIAL_SECTIONS = ("Restated Financial Information", "Other Financial Information")

# Field -> row-label patterns, checked in order; first match wins.
ROW_PATTERNS: dict[str, list[re.Pattern[str]]] = {
    "revenue_from_operations": [re.compile(r"^revenue from operations\b", re.I)],
    "total_income": [re.compile(r"^total income\b", re.I)],
    "profit_after_tax": [
        re.compile(r"^restated (net )?profit", re.I),
        re.compile(r"^(net )?profit(/\(loss\))? (after tax|for the (year|period))", re.I),
    ],
    "total_assets": [re.compile(r"^total assets\b", re.I)],
    "net_worth": [re.compile(r"^(total equity|net worth)\b", re.I)],
    "total_borrowings": [re.compile(r"^(total )?borrowings\b", re.I)],
    "cash_from_operations": [re.compile(r"operating activities", re.I)],
    "ebitda": [re.compile(r"^ebitda$", re.I), re.compile(r"^ebitda \(", re.I)],
}
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def parse_period(header: str) -> tuple[str, int] | None:
    """Column header -> (period key, months). "Fiscal 2025" -> ("FY2025", 12)."""
    h = " ".join(header.split())
    m = re.search(
        r"(six|three|nine|\d{1,2})\s+months?\s+ended\s+([a-z]+)\s+\d{1,2},?\s+(\d{4})", h, re.I
    )
    if m:
        words = {"three": 3, "six": 6, "nine": 9}
        months = words.get(m.group(1).lower()) or int(m.group(1))
        mon = m.group(2)[:3].lower()
        mon = mon.capitalize() if mon in _MONTHS else m.group(2)[:3]
        return f"{months}M {mon}-{m.group(3)}", months
    m = re.search(r"(?:fiscal|fy)\s*'?(\d{4}|\d{2})\b", h, re.I) or re.search(
        r"march\s+31,?\s+(\d{4})", h, re.I
    )
    if m:
        year = m.group(1)
        return f"FY{'20' + year if len(year) == 2 else year}", 12
    return None


def _pick_tables(tables: list[ParsedTable], sections: dict[int, str]) -> list[ParsedTable]:
    candidates = [t for t in tables if sections.get(t.page) in FINANCIAL_SECTIONS]
    consolidated = [t for t in candidates if "consolidated" in t.title.lower()]
    standalone = [t for t in candidates if "standalone" in t.title.lower()]
    if consolidated and standalone:
        return consolidated + [t for t in candidates if t not in standalone + consolidated]
    return candidates


def extract_offline(ctx: AgentContext) -> FinancialStatements | None:
    doc = ctx.doc
    sections = {p.page: p.section for p in doc.pages}
    tables = _pick_tables(doc.tables, sections)
    if not tables:
        return None
    base_unit = next((t.unit for t in tables if t.unit), None) or "crore"
    basis = (
        "consolidated" if any("consolidated" in t.title.lower() for t in tables) else ("standalone")
    )
    years: dict[str, FinancialYear] = {}
    for table in tables:
        periods = [parse_period(h) for h in table.header]
        if not any(periods):
            continue
        scale = TO_CRORE[table.unit or base_unit] / TO_CRORE[base_unit]
        for row in table.rows:
            label = " ".join(row[0].split())
            field = next(
                (f for f, pats in ROW_PATTERNS.items() if any(p.search(label) for p in pats)),
                None,
            )
            if field is None:
                continue
            for col, period in enumerate(periods):
                if period is None or col >= len(row):
                    continue
                key, months = period
                year = years.setdefault(key, FinancialYear(period_label=key, period_months=months))
                if getattr(year, field).amount is not None:
                    continue  # keep the first table's value (consolidated before others)
                amount = parse_amount(row[col])
                if amount is not None:
                    amount = round(amount * scale, 4)
                setattr(
                    year,
                    field,
                    Value(amount=amount, page=table.page if amount is not None else None),
                )
    if not years:
        return None
    stubs = sorted(
        (y for y in years.values() if not y.is_full_year),
        key=lambda y: y.period_label,
        reverse=True,
    )
    full = sorted(
        (y for y in years.values() if y.is_full_year), key=lambda y: y.period_label, reverse=True
    )
    ordered = stubs[:1] + full[:3]  # latest stub first, then fiscal years newest first
    return FinancialStatements(basis=basis, original_unit=base_unit, years=ordered)


def extract_llm(ctx: AgentContext) -> FinancialStatements:
    tables = [c for c in ctx.chunks if c.chunk_type == "table" and c.section in FINANCIAL_SECTIONS]
    table_text = "\n\n".join(
        f'<context page="{c.page_start}">\n{c.text}\n</context>' for c in tables
    )
    return ctx.llm.complete_json(
        Prompt("financial"), FinancialStatements, doc_id=ctx.doc.doc_id, table_chunks=table_text
    )


def run(ctx: AgentContext) -> FinancialStatements | None:
    if ctx.llm.offline:
        return extract_offline(ctx)
    return extract_llm(ctx)
