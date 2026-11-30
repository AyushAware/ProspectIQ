"""Writer: assemble the final Markdown report with [p. N] citations (FR-15).

The default writer is a deterministic template, so every citation comes from a verified
claim and always resolves. With an LLM configured, the writer prompt rewrites it, and the
template is kept if the rewrite cites a page that does not exist.
"""

from __future__ import annotations

import re
from datetime import date

from pydantic import BaseModel

from prospectiq.agents.common import NOT_DISCLOSED, AgentContext
from prospectiq.ingest.models import ParsedDoc
from prospectiq.llm import Prompt
from prospectiq.schemas import FINANCIAL_FIELDS, Claim, GraphState
from prospectiq.units import statements_in_crore

DISCLAIMER = "This report summarizes the prospectus and is not investment advice."
REPORT_SECTIONS = ("Business overview", "Financial performance", "Key risks", "Red flags")
_CITE = re.compile(r"\[p\. (\d+)\]")
_COMPANY = re.compile(r"\b([A-Z][A-Za-z&.\-]*(?: [A-Z][A-Za-z&.\-]*){0,6} (?:LIMITED|Limited))\b")
FIELD_LABELS = {
    "revenue_from_operations": "Revenue from operations",
    "total_income": "Total income",
    "ebitda": "EBITDA",
    "profit_after_tax": "Profit after tax",
    "total_assets": "Total assets",
    "total_borrowings": "Total borrowings",
    "net_worth": "Net worth",
    "cash_from_operations": "Cash from operations",
}
RATIO_LABELS = {
    "ebitda_margin": ("EBITDA margin", "pct"),
    "pat_margin": ("PAT margin", "pct"),
    "roe": ("Return on equity", "pct"),
    "revenue_cagr": ("Revenue CAGR", "pct"),
    "debt_to_equity": ("Debt to equity", "x"),
    "cfo_to_pat": ("CFO / PAT", "x"),
}


class WrittenReport(BaseModel):
    report_md: str


def detect_company(doc: ParsedDoc) -> str:
    for page in doc.pages[:5]:
        if m := _COMPANY.search(page.text):
            return " ".join(w.capitalize() if w.isupper() else w for w in m.group(1).split())
    return doc.doc_id


def cite(claim: Claim) -> str:
    return " ".join(f"[p. {c.page}]" for c in claim.citations)


def _fmt_ratio(value: float | None, kind: str) -> str:
    if value is None:
        return "n/a"
    return f"{100 * value:.1f}%" if kind == "pct" else f"{value:.2f}x"


def _financial_table(state: GraphState) -> list[str]:
    fs = state.financials
    if fs is None:
        return [f"{NOT_DISCLOSED}: restated financial statements were not found."]
    crore = statements_in_crore(fs)
    header = ["Particulars (Rs. crore)", *[y.period_label for y in crore.years], "Source"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for field in FINANCIAL_FIELDS:
        cells, pages = [], set()
        for y in crore.years:
            v = getattr(y, field)
            if v.amount is None:
                cells.append("not disclosed")
                continue
            mark = (
                "" if state.value_checks.get(f"{y.period_label}.{field}") == "supported" else " †"
            )
            cells.append(f"{v.amount:,.2f}{mark}")
            if v.page:
                pages.add(v.page)
        source = " ".join(f"[p. {p}]" for p in sorted(pages)) or "-"
        lines.append(f"| {FIELD_LABELS[field]} | " + " | ".join(cells) + f" | {source} |")
    lines += [
        "",
        f"Basis: {fs.basis}; printed in Rs. {fs.original_unit}, converted to Rs. crore in code. "
        "† = value not found on its cited page.",
        "",
        "| Ratio (latest full year, computed in code) | Value |",
        "|---|---|",
    ]
    lines += [
        f"| {label} | {_fmt_ratio(state.ratios.get(key), kind)} |"
        for key, (label, kind) in RATIO_LABELS.items()
    ]
    return lines


def _snapshot(state: GraphState, by_section: dict[str, list[Claim]]) -> list[str]:
    bullets = []
    business = [c for c in by_section.get("Business overview", []) if c.citations]
    bullets += [f"- {c.text} {cite(c)}" for c in business[:2]]
    if state.financials:
        crore = statements_in_crore(state.financials)
        full = [y for y in crore.years if y.is_full_year]
        if full:
            y = full[0]
            rev, pat = y.revenue_from_operations, y.profit_after_tax
            if rev.amount is not None:
                pat_text = f", profit after tax Rs. {pat.amount:,.2f} crore" if pat.amount else ""
                bullets.append(
                    f"- {y.period_label}: revenue from operations Rs. {rev.amount:,.2f} crore"
                    f"{pat_text} [p. {rev.page}]"
                )
    high = [r for r in state.risks if r.severity == "high"]
    bullets.append(f"- {len(high)} high-severity risk(s) among the top {len(state.risks)} risks.")
    flags = [c for c in state.red_flags if c.status == "supported"]
    bullets.append(f"- {len(flags)} rule-based red flag(s) raised.")
    return bullets[:5]


def render(ctx: AgentContext, state: GraphState, questions: list[str] | None = None) -> str:
    claims = [*state.claims, *state.red_flags]
    rejected = {s for s, v in state.section_reviews.items() if v == "rejected"}
    by_section: dict[str, list[Claim]] = {}
    for c in claims:
        if c.status == "supported":
            by_section.setdefault(c.section, []).append(c)

    company = state.company or detect_company(ctx.doc)
    out = [
        f"# Due-diligence report: {company}",
        "",
        f"Source: `{ctx.doc.doc_id}` ({len(ctx.doc.pages)} pages). Generated {date.today()}. "
        "Citations [p. N] refer to PDF page numbers.",
        "",
        "## 1. Snapshot",
        *_snapshot(state, by_section),
        "",
        "## 2. Business overview",
    ]
    if "Business overview" in rejected:
        out.append("_Section rejected by the reviewer._")
    else:
        for c in by_section.get("Business overview", []):
            if c.text == NOT_DISCLOSED:
                idx = int(c.id.split("-")[-1]) - 1 if c.id.split("-")[-1].isdigit() else -1
                q = questions[idx].split(" [")[0] if questions and 0 <= idx < len(questions) else ""
                out.append(f"- {q} {NOT_DISCLOSED}.".strip())
            else:
                out.append(f"- {c.text} {cite(c)}")
    out += ["", "## 3. Financial performance"]
    out += (
        ["_Section rejected by the reviewer._"]
        if "Financial performance" in rejected
        else _financial_table(state)
    )
    if state.conflicts:
        out += ["", "Conflicting figures:", *[f"- {x}" for x in state.conflicts]]
    out += ["", "## 4. Key risks"]
    if "Key risks" in rejected:
        out.append("_Section rejected by the reviewer._")
    else:
        supported_risk_ids = {c.id for c in by_section.get("Key risks", [])}
        for i, r in enumerate(state.risks, start=1):
            if f"risk-{i}" not in supported_risk_ids:
                continue
            pages = " ".join(f"[p. {c.page}]" for c in r.citations)
            out.append(f"{i}. **{r.severity.capitalize()}** ({r.category}): {r.title} {pages}")
        lit = next((c for c in by_section.get("Key risks", []) if c.id == "risk-litigation"), None)
        if lit:
            out += ["", f"Litigation: {lit.text} {cite(lit)}"]
    out += ["", "## 5. Red flags"]
    flags = by_section.get("Red flags", [])
    if "Red flags" in rejected:
        out.append("_Section rejected by the reviewer._")
    elif flags:
        out += [f"- {c.text} {cite(c)}" for c in flags]
    else:
        out.append("- No rule-based red flags were raised.")
    out += ["", "## 6. Items needing manual review"]
    review = [c for c in claims if c.status in ("unsupported", "contradicted")]
    unverified_values = [k for k, v in state.value_checks.items() if v != "supported"]
    out += [f"- [{c.status}] {c.text} ({c.verifier_note})" for c in review]
    out += [f"- [value not found on page] {k}" for k in unverified_values]
    if not review and not unverified_values:
        out.append("- None: every claim and value passed verification.")
    out += ["", "## 7. Disclaimer", DISCLAIMER, ""]
    return "\n".join(out)


def unresolved_citations(report: str, doc: ParsedDoc) -> list[int]:
    return [int(p) for p in _CITE.findall(report) if not 1 <= int(p) <= len(doc.pages)]


def run(ctx: AgentContext, state: GraphState, questions: list[str] | None = None) -> str:
    report = render(ctx, state, questions)
    if ctx.llm.offline:
        return report
    supported = [c for c in state.claims if c.status == "supported"]
    unsupported = [c for c in state.claims if c.status != "supported"]
    rewritten = ctx.llm.complete_json(
        Prompt("writer"),
        WrittenReport,
        temperature=0.3,
        company=state.company,
        supported_claims="\n".join(f"{c.text} {cite(c)}" for c in supported),
        financials_table="\n".join(_financial_table(state)),
        ratios=str(state.ratios),
        risks="\n".join(f"{r.severity}: {r.title}" for r in state.risks),
        red_flags="\n".join(f"{c.text} {cite(c)}" for c in state.red_flags),
        unsupported_claims="\n".join(c.text for c in unsupported),
    ).report_md
    if unresolved_citations(rewritten, ctx.doc) or DISCLAIMER not in rewritten:
        return report
    return rewritten
