"""Detect the monetary unit of a table and convert values to ₹ crore.

1 crore = 10^7 rupees, 1 lakh = 10^5, 1 million = 10^6, 1 thousand = 10^3.
"""

from __future__ import annotations

import re

from prospectiq.schemas import FINANCIAL_FIELDS, FinancialStatements, Unit, Value

TO_CRORE: dict[str, float] = {
    "thousand": 1e-4,
    "lakh": 1e-2,
    "million": 1e-1,
    "crore": 1.0,
}

# Order matters: "lakhs" must not be read as something else, and "million" before "mn".
_UNIT_PATTERNS: list[tuple[Unit, re.Pattern[str]]] = [
    ("crore", re.compile(r"\b(crores?|cr\.?)\b", re.I)),
    ("lakh", re.compile(r"\b(lakhs?|lacs?)\b", re.I)),
    ("million", re.compile(r"\b(millions?|mn)\b", re.I)),
    ("thousand", re.compile(r"\b(thousands?|'?000s?)\b", re.I)),
]
_CAPTION_HINT = re.compile(r"(₹|rs\.?|inr|rupees)\s*(in\s*)?", re.I)


def detect_unit(text: str) -> Unit | None:
    """Find the unit in a caption such as "(₹ in lakhs, unless otherwise stated)".

    Prefers a unit that follows a currency marker; falls back to the first unit word.
    """
    for m in _CAPTION_HINT.finditer(text):
        tail = text[m.end() : m.end() + 40]
        for unit, pattern in _UNIT_PATTERNS:
            if pattern.match(tail.strip()) or pattern.search(tail[:20]):
                return unit
    for unit, pattern in _UNIT_PATTERNS:
        if pattern.search(text):
            return unit
    return None


def to_crore(amount: float | None, unit: Unit) -> float | None:
    if amount is None:
        return None
    return round(amount * TO_CRORE[unit], 6)


_NUM = re.compile(r"\(?-?[\d,]+(?:\.\d+)?\)?")


def parse_amount(text: str) -> float | None:
    """Parse "1,24,350.50" (Indian grouping), "(1,243.5)" (negative) or "-" (nil)."""
    s = text.strip().replace("₹", "").replace(" ", "")
    if s in {"", "-", "–", "—", "nil", "Nil", "NIL", "N.A.", "NA"}:
        return None
    m = _NUM.fullmatch(s)
    if not m:
        return None
    negative = (s.startswith("(") and s.endswith(")")) or s.startswith("-")
    digits = s.strip("()-").replace(",", "")
    try:
        value = float(digits)
    except ValueError:
        return None
    return -value if negative else value


def normalize_number_text(text: str) -> str:
    """Canonical string for number matching: "1,243.50" -> "1243.5"."""
    value = parse_amount(text)
    if value is None:
        return text.strip()
    return f"{value:.6f}".rstrip("0").rstrip(".")


def statements_in_crore(fs: FinancialStatements) -> FinancialStatements:
    """Return a copy with every Value converted to ₹ crore (unit becomes "crore")."""
    years = []
    for year in fs.years:
        updates = {}
        for field in FINANCIAL_FIELDS:
            v: Value = getattr(year, field)
            updates[field] = Value(amount=to_crore(v.amount, fs.original_unit), page=v.page)
        years.append(year.model_copy(update=updates))
    return fs.model_copy(update={"years": years, "original_unit": "crore"})
