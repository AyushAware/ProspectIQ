"""Verifier: check every claim and extracted value against its cited page.

Cheap checks run in code first:
1. the citation quote must appear verbatim on the cited page, else the claim is unsupported;
2. a claim is supported without an LLM call only when every number in it appears inside
   the quote itself (a number found elsewhere on the page may belong to another year).
Remaining claims go to the LLM verifier, or to a conservative rule offline.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher
from typing import Literal

from pydantic import BaseModel

from prospectiq.agents.common import (
    NOT_DISCLOSED,
    AgentContext,
    locate_quote,
    norm,
    numbers_in,
    quote_on_page,
)
from prospectiq.ingest.models import ParsedDoc
from prospectiq.llm import Prompt
from prospectiq.schemas import FINANCIAL_FIELDS, Claim, ClaimStatus, FinancialStatements
from prospectiq.units import TO_CRORE, parse_amount, statements_in_crore

_NUM_TOKEN = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?%?")
_COMPUTED = re.compile(r"\(computed:[^)]*\)")  # figures derived in code, not printed


def _with_unit_conversions(numbers: set[float]) -> set[float]:
    """Page numbers as printed, in absolute value, under every unit conversion to crore."""
    out = set()
    for n in numbers:
        for factor in TO_CRORE.values():
            out.add(round(abs(n) * factor, 4))
    return out


class Verdict(BaseModel):
    status: Literal["supported", "unsupported", "contradicted"]
    reason: str


def _strip_numbers(text: str) -> str:
    return _NUM_TOKEN.sub("#", norm(text).lower())


def _numbers_match(claim_numbers: set[float], available: set[float], tol: float = 0.01) -> bool:
    return all(any(abs(c - a) <= tol * max(abs(a), 1e-9) for a in available) for c in claim_numbers)


def check_claim(ctx: AgentContext, claim: Claim) -> tuple[ClaimStatus, str]:
    doc = ctx.doc
    if not claim.citations:
        if claim.text.startswith(NOT_DISCLOSED):
            return "supported", "abstained: not disclosed"
        return "unsupported", "no citation"
    for cit in claim.citations:
        if not quote_on_page(doc, cit.page, cit.quote):
            elsewhere = locate_quote(doc, cit.quote)
            if elsewhere:
                return "unsupported", f"quote is on page {elsewhere}, not page {cit.page}"
            return "unsupported", f"quote not found on page {cit.page}"

    claim_numbers = numbers_in(_COMPUTED.sub("", claim.text))
    quote_numbers = set().union(*(numbers_in(c.quote) for c in claim.citations))
    if claim_numbers and _numbers_match(claim_numbers, quote_numbers):
        return "supported", "all numbers appear in the quote"
    if claim.owner_agent in ("financial", "red_flags"):
        # values computed from extracted tables: every number must be printed on the page
        page_numbers = set().union(*(numbers_in(doc.page_text(c.page)) for c in claim.citations))
        available = _with_unit_conversions(page_numbers | quote_numbers)
        if not claim_numbers or _numbers_match({abs(n) for n in claim_numbers}, available):
            return "supported", "values appear on the cited page"

    if not ctx.llm.offline:
        cit = claim.citations[0]
        v = ctx.llm.complete_json(
            Prompt("verifier"),
            Verdict,
            claim_text=claim.text,
            page=str(cit.page),
            page_text=doc.page_text(cit.page),
        )
        return v.status, v.reason

    # Offline rule: wording matches the quote but the numbers differ -> contradicted.
    best = max(
        SequenceMatcher(None, _strip_numbers(claim.text), _strip_numbers(c.quote)).ratio()
        for c in claim.citations
    )
    if claim_numbers and best >= 0.8:
        return "contradicted", "same statement as the quote with different numbers"
    if not claim_numbers and best >= 0.9:
        return "supported", "claim matches the quote"
    return "unsupported", "could not confirm offline; needs manual check"


def verify_claims(ctx: AgentContext, claims: list[Claim]) -> list[Claim]:
    out = []
    for claim in claims:
        status, note = check_claim(ctx, claim)
        out.append(claim.model_copy(update={"status": status, "verifier_note": note}))
    return out


def verify_values(doc: ParsedDoc, fs: FinancialStatements) -> dict[str, str]:
    """FR-11 for extracted numbers: each value must be printed on its cited page."""
    checks: dict[str, str] = {}
    page_numbers: dict[int, set[float]] = {}
    for year in fs.years:
        for field in FINANCIAL_FIELDS:
            v = getattr(year, field)
            if v.amount is None:
                continue
            key = f"{year.period_label}.{field}"
            if v.page is None:
                checks[key] = "unsupported"
                continue
            nums = page_numbers.setdefault(v.page, numbers_in(doc.page_text(v.page)))
            checks[key] = (
                "supported"
                if _numbers_match({round(v.amount, 4)}, nums, 0.001)
                else ("unsupported")
            )
    return checks


_REVENUE_MENTION = re.compile(
    r"revenue from operations (?:was|of|stood at|amounted to) (?:Rs\.?|₹|INR)\s?([\d,]+(?:\.\d+)?)"
    r"\s?(lakhs?|million|crores?) in (?:Fiscal|FY)\s?(\d{4})",
    re.I,
)
_UNIT_WORD = {
    "lakh": "lakh",
    "lakhs": "lakh",
    "million": "million",
    "crore": "crore",
    "crores": "crore",
}


def detect_conflicts(doc: ParsedDoc, fs: FinancialStatements, tol: float = 0.01) -> list[str]:
    """FR-12: revenue quoted in prose that disagrees with the restated table."""
    crore = statements_in_crore(fs)
    revenue = {y.period_label: y.revenue_from_operations for y in crore.years}
    conflicts = []
    for page in doc.pages:
        for m in _REVENUE_MENTION.finditer(norm(page.text)):
            amount = parse_amount(m.group(1))
            table = revenue.get(f"FY{m.group(3)}")
            if amount is None or table is None or table.amount is None:
                continue
            stated = amount * TO_CRORE[_UNIT_WORD[m.group(2).lower()]]
            if abs(stated - table.amount) > tol * abs(table.amount):
                conflicts.append(
                    f"Revenue from operations FY{m.group(3)}: Rs. {stated:,.2f} crore on page "
                    f"{page.page} vs Rs. {table.amount:,.2f} crore in the restated table on page "
                    f"{table.page}"
                )
    return conflicts


def rework_offline(ctx: AgentContext, claim: Claim) -> Claim:
    """Evaluator-optimizer step without an LLM: fix a misplaced page, else abstain."""
    note = claim.verifier_note or ""
    m = re.search(r"quote is on page (\d+)", note)
    if m and claim.citations:
        page = int(m.group(1))
        fixed = [
            c.model_copy(
                update={"page": page, "printed_page": ctx.doc.pages[page - 1].printed_label}
            )
            for c in claim.citations
        ]
        return claim.model_copy(update={"citations": fixed, "status": "pending"})
    return claim.model_copy(
        update={
            "text": NOT_DISCLOSED,
            "citations": [],
            "status": "pending",
            "verifier_note": f"replaced after failed verification: {note}",
        }
    )
