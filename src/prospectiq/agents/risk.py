"""Risk agent: top risks with citations, litigation summary, and red-flag inputs."""

from __future__ import annotations

import re

from pydantic import BaseModel

from prospectiq.agents.common import AgentContext, citation_for, format_context, norm, sentences
from prospectiq.llm import Prompt
from prospectiq.schemas import Claim, RedFlagInputs, Risk, Value
from prospectiq.units import parse_amount

_NUMBERED = re.compile(r"^\s*(\d{1,3})\.\s+(.{20,})", re.S)
SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2}

_HIGH = re.compile(
    r"pledg|criminal|insolven|solvency|default|negative (net )?cash flow|cancel|revocation|"
    r"wilful|fraud|search and seizure",
    re.I,
)
_LOW = re.compile(r"general economic|macro|global|political|natural calamit|pandemic", re.I)
_CATEGORY = [
    ("legal", re.compile(r"legal proceedings|litigation|court|lawsuit", re.I)),
    ("promoter", re.compile(r"promoter", re.I)),
    ("regulatory", re.compile(r"approval|licen[cs]e|regulat|sebi|rbi\b", re.I)),
    ("financial", re.compile(r"cash flow|borrowing|debt|margin|cost|working capital|loan", re.I)),
    ("market", re.compile(r"economic|market|competition|interest rate", re.I)),
]
_PERCENT = re.compile(r"(\d+(?:\.\d+)?)%")


class RiskList(BaseModel):
    risks: list[Risk]


def classify(title: str, body: str) -> tuple[str, str]:
    text = f"{title} {body}"
    category = next((c for c, p in _CATEGORY if p.search(title)), None) or next(
        (c for c, p in _CATEGORY if p.search(text)), "business"
    )
    concentration = re.search(r"customer|client|supplier|vendor", title, re.I)
    big_share = bool(concentration) and any(float(x) > 50 for x in _PERCENT.findall(title))
    if _HIGH.search(text) or big_share:
        severity = "high"
    elif _LOW.search(title) and not _PERCENT.search(text):
        severity = "low"
    else:
        severity = "medium"
    return category, severity


def risk_factors_offline(ctx: AgentContext, limit: int = 10) -> list[Risk]:
    doc = ctx.doc
    blocks = [b for b in doc.blocks if doc.section_of(b.page) == "Risk Factors"]
    found: list[tuple[Risk, int]] = []
    for i, block in enumerate(blocks):
        m = _NUMBERED.match(block.text)
        if not m:
            continue
        # A wrapped heading can span several blocks: join until the sentence ends.
        title, j = norm(m.group(2)), i + 1
        while not title.endswith(".") and j < len(blocks) and j <= i + 3:
            if _NUMBERED.match(blocks[j].text):
                break
            title = f"{title} {norm(blocks[j].text)}"
            j += 1
        body = norm(blocks[j].text) if j < len(blocks) else ""
        category, severity = classify(title, body)
        quoted = norm(f"{m.group(1)}. {title}")[:300]
        risk = Risk(
            title=title,
            category=category,
            severity=severity,
            summary=(sentences(body) or [body])[0][:400],
            citations=[citation_for(doc, quoted, block.page)],
        )
        found.append((risk, int(m.group(1))))
    # rank by severity, then quantified risks first, then document order
    found.sort(
        key=lambda x: (
            SEVERITY_ORDER[x[0].severity],
            not _PERCENT.search(x[0].title) and "Rs" not in x[0].title,
            x[1],
        )
    )
    return [r for r, _ in found[:limit]]


def litigation_claim(ctx: AgentContext) -> Claim | None:
    doc = ctx.doc
    for page in doc.pages:
        if page.section != "Outstanding Litigation":
            continue
        for sent in sentences(page.text):
            if re.search(r"proceedings", sent, re.I) and re.search(r"\d", sent):
                return Claim(
                    id="risk-litigation",
                    text=sent,
                    citations=[citation_for(doc, sent, page.page)],
                    owner_agent="risk",
                    section="Key risks",
                )
    return None


_AMOUNT = r"(?:Rs\.?|₹|INR)\s?([\d,]+(?:\.\d+)?)\s?(lakhs?|million|crores?)"
_PLEDGED = re.compile(
    r"(\d+(?:\.\d+)?)% of the Equity Shares held by (?:our|the) Promoters? (?:are|is) pledged", re.I
)
_NOT_PLEDGED = re.compile(
    r"none of the Equity Shares held by (?:our|the) Promoters? (?:are|is) pledged", re.I
)
_RPT = re.compile(r"related party transactions[^.]{0,80}?" + _AMOUNT, re.I)
_CONTINGENT = re.compile(r"contingent liabilities[^.]{0,120}?" + _AMOUNT, re.I)
_AUDITOR = re.compile(r"[^.]*(emphasis of matter|qualified opinion|adverse opinion)[^.]*\.", re.I)
_NO_QUAL = re.compile(r"no (qualifications?|emphasis of matter)", re.I)
_UNIT_WORD = {
    "lakh": "lakh",
    "lakhs": "lakh",
    "million": "million",
    "crore": "crore",
    "crores": "crore",
}


def red_flag_inputs_offline(ctx: AgentContext) -> RedFlagInputs:
    doc = ctx.doc
    out = RedFlagInputs()
    for page in doc.pages:
        text = norm(page.text)
        if out.promoter_shares_pledged_pct is None:
            if m := _PLEDGED.search(text):
                out.promoter_shares_pledged_pct = float(m.group(1))
                out.citations.append(citation_for(doc, m.group(0), page.page))
            elif m := _NOT_PLEDGED.search(text):
                out.promoter_shares_pledged_pct = 0.0
                out.citations.append(citation_for(doc, m.group(0), page.page))
        for pattern, field in (
            (_RPT, "related_party_txn"),
            (_CONTINGENT, "contingent_liabilities"),
        ):
            if getattr(out, field).amount is None and (m := pattern.search(text)):
                unit = _UNIT_WORD[m.group(2).lower()]
                amount = parse_amount(m.group(1))
                if out.unit is None:
                    out.unit = unit
                if unit == out.unit and amount is not None:
                    setattr(out, field, Value(amount=amount, page=page.page))
                    out.citations.append(citation_for(doc, m.group(0), page.page))
        for m in _AUDITOR.finditer(text):
            sentence = m.group(0).strip()
            if not _NO_QUAL.search(sentence) and sentence not in out.auditor_qualifications:
                out.auditor_qualifications.append(sentence[:300])
                out.citations.append(citation_for(doc, sentence, page.page))
    return out


def run(ctx: AgentContext, risk_questions: list[str] | None = None):
    """Returns (risks, risk claims, red-flag inputs)."""
    if ctx.llm.offline:
        risks = risk_factors_offline(ctx)
        inputs = red_flag_inputs_offline(ctx)
    else:
        sections = ("Risk Factors", "Outstanding Litigation")
        chunks = [c for c in ctx.chunks if c.section in sections][:40]
        risks = ctx.llm.complete_json(
            Prompt("risk"),
            RiskList,
            doc_id=ctx.doc.doc_id,
            context=format_context(chunks),
            risk_questions="\n".join(risk_questions or []),
        ).risks[:10]
        rf_sections = ("Capital Structure", "Restated Financial Information")
        rf_chunks = [c for c in ctx.chunks if c.section in rf_sections and c.chunk_type == "prose"]
        inputs = ctx.llm.complete_json(
            Prompt("red_flag_inputs"),
            RedFlagInputs,
            doc_id=ctx.doc.doc_id,
            context=format_context(rf_chunks[:30]),
        )
    claims = [
        Claim(
            id=f"risk-{i}",
            text=r.title,
            citations=r.citations,
            owner_agent="risk",
            section="Key risks",
        )
        for i, r in enumerate(risks, start=1)
    ]
    if (lit := litigation_claim(ctx)) is not None:
        claims.append(lit)
    return risks, claims, inputs
