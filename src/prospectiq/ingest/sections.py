"""Map DRHP headings to the fixed SEBI section list.

Offer documents follow a fixed structure under the SEBI ICDR Regulations, but heading
wording varies ("Our Business" vs "Business Overview"), so matching is fuzzy.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

FRONT_MATTER = "Front Matter"

# Canonical name -> alternative headings seen in filings.
SECTIONS: dict[str, list[str]] = {
    "Summary of the Offer Document": ["summary of the offer document", "offer document summary"],
    "Risk Factors": ["risk factors"],
    "Capital Structure": ["capital structure"],
    "Objects of the Offer": ["objects of the offer", "objects of the issue"],
    "Basis for Offer Price": ["basis for offer price", "basis for issue price"],
    "Industry Overview": ["industry overview", "industry"],
    "Our Business": ["our business", "business overview", "business"],
    "Government and Other Approvals": ["government and other approvals"],
    "Our Management": ["our management", "management"],
    "Our Promoters": ["our promoters", "our promoter and promoter group", "our promoter"],
    "Restated Financial Information": [
        "restated financial information",
        "financial information",
        "restated consolidated financial information",
        "financial statements",
    ],
    "Other Financial Information": ["other financial information"],
    "Financial Indebtedness": ["financial indebtedness"],
    "MD&A": [
        "management's discussion and analysis of financial condition and results of operations",
        "management's discussion and analysis",
    ],
    "Outstanding Litigation": [
        "outstanding litigation and material developments",
        "outstanding litigation",
    ],
}

_SECTION_PREFIX = re.compile(r"^(section\s+[ivxlc\d]+\s*[:\-–]\s*)", re.I)


def _norm(text: str) -> str:
    text = _SECTION_PREFIX.sub("", text.strip().lower())
    text = text.replace("’", "'").replace("&", "and")
    return re.sub(r"[^a-z' ]+", " ", text).strip()


def match_heading(line: str, threshold: float = 0.9) -> str | None:
    """Return the canonical section for a heading line, or None."""
    norm = _norm(line)
    if not norm or len(norm) > 120:
        return None
    best, best_score = None, 0.0
    for canonical, variants in SECTIONS.items():
        for v in variants:
            v_norm = _norm(v)
            if norm == v_norm:
                score = 1.0
            elif len(v_norm) >= 12 and norm.startswith(v_norm):
                score = 0.95  # heading wrapped or extended, e.g. "...AND RESULTS OF"
            else:
                score = SequenceMatcher(None, norm, v_norm).ratio()
            if score > best_score:
                best, best_score = canonical, score
    return best if best_score >= threshold else None


def _looks_like_heading(line: str) -> bool:
    stripped = line.strip()
    letters = [c for c in stripped if c.isalpha()]
    return (
        bool(letters)
        and len(stripped) <= 120
        and sum(c.isupper() for c in letters) / len(letters) > 0.8
    )


def detect_page_section(page_text: str, top_lines: int = 6) -> str | None:
    """Section that starts on this page, judged from upper-case lines near the top.

    A page listing three or more section names is a table of contents and starts nothing.
    """
    lines = [ln for ln in page_text.splitlines() if ln.strip()]
    hits = {match_heading(ln) for ln in lines if _looks_like_heading(ln)} - {None}
    if len(hits) >= 3:
        return None
    for line in lines[:top_lines]:
        if _looks_like_heading(line):
            found = match_heading(line)
            if found:
                return found
    return None


def assign_sections(page_texts: list[str]) -> list[str]:
    """Section for every page: the last section that started on or before it."""
    current = FRONT_MATTER
    out = []
    for text in page_texts:
        current = detect_page_section(text) or current
        out.append(current)
    return out
