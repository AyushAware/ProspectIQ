"""Rule-based red flags (FR-17). Each flag is a Claim citing its source page."""

from __future__ import annotations

import itertools

from prospectiq.ingest.models import ParsedDoc
from prospectiq.ratios import full_years_oldest_first
from prospectiq.schemas import Citation, Claim, FinancialStatements, RedFlagInputs
from prospectiq.units import statements_in_crore, to_crore

RPT_SHARE_OF_REVENUE = 0.10
CONTINGENT_SHARE_OF_NET_WORTH = 0.20
YOY_JUMP = 5.0
WATCHED_FOR_JUMPS = ("revenue_from_operations", "profit_after_tax", "total_borrowings")
ROW_QUOTE = {
    "revenue_from_operations": "Revenue from operations",
    "profit_after_tax": "profit",
    "total_borrowings": "borrowings",
}


def _cite(doc: ParsedDoc, page: int | None, quote: str) -> list[Citation]:
    if page is None:
        return []
    return [
        Citation(
            doc_id=doc.doc_id,
            page=page,
            printed_page=doc.pages[page - 1].printed_label,
            quote=quote[:300],
        )
    ]


def _flag(i: int, text: str, citations: list[Citation]) -> Claim:
    return Claim(
        id=f"redflag-{i}",
        text=text,
        citations=citations,
        owner_agent="red_flags",
        section="Red flags",
    )


def _citation_with(inputs: RedFlagInputs, words: str) -> list[Citation]:
    return [c for c in inputs.citations if words.lower() in c.quote.lower()][:1]


def evaluate(
    doc: ParsedDoc, fs: FinancialStatements | None, inputs: RedFlagInputs | None
) -> list[Claim]:
    flags: list[Claim] = []
    years = full_years_oldest_first(statements_in_crore(fs)) if fs else []
    latest = years[-1] if years else None

    if inputs and inputs.promoter_shares_pledged_pct:
        flags.append(
            _flag(
                len(flags) + 1,
                f"{inputs.promoter_shares_pledged_pct}% of the Promoters' shareholding is pledged.",
                _citation_with(inputs, "pledged"),
            )
        )

    for y in years:
        cfo = y.cash_from_operations
        if cfo.amount is not None and cfo.amount < 0:
            flags.append(
                _flag(
                    len(flags) + 1,
                    f"Negative operating cash flow of Rs. {abs(cfo.amount):,.2f} crore in "
                    f"{y.period_label}.",
                    _cite(doc, cfo.page, "operating activities"),
                )
            )

    if inputs and latest and inputs.unit:
        revenue = latest.revenue_from_operations.amount
        rpt = to_crore(inputs.related_party_txn.amount, inputs.unit)
        if rpt is not None and revenue and rpt > RPT_SHARE_OF_REVENUE * revenue:
            flags.append(
                _flag(
                    len(flags) + 1,
                    f"Related party transactions of Rs. {rpt:,.2f} crore in "
                    f"{latest.period_label} (computed: {100 * rpt / revenue:.1f}% of "
                    "revenue from operations).",
                    _citation_with(inputs, "related party"),
                )
            )
        net_worth = latest.net_worth.amount
        contingent = to_crore(inputs.contingent_liabilities.amount, inputs.unit)
        if (
            contingent is not None
            and net_worth
            and net_worth > 0
            and (contingent > CONTINGENT_SHARE_OF_NET_WORTH * net_worth)
        ):
            flags.append(
                _flag(
                    len(flags) + 1,
                    f"Contingent liabilities of Rs. {contingent:,.2f} crore (computed: "
                    f"{100 * contingent / net_worth:.1f}% of net worth).",
                    _citation_with(inputs, "contingent"),
                )
            )

    if inputs:
        for remark in inputs.auditor_qualifications:
            flags.append(
                _flag(
                    len(flags) + 1, f"Auditor remark: {remark}", _citation_with(inputs, remark[:40])
                )
            )

    for field in WATCHED_FOR_JUMPS:
        for prev, cur in itertools.pairwise(years):
            a, b = getattr(prev, field).amount, getattr(cur, field).amount
            if a and b and a > 0 and b / a > YOY_JUMP:
                flags.append(
                    _flag(
                        len(flags) + 1,
                        f"{field.replace('_', ' ').capitalize()} rose from "
                        f"{prev.period_label} to {cur.period_label} (computed: "
                        f"{b / a:.1f}x); check units.",
                        _cite(doc, getattr(cur, field).page, ROW_QUOTE[field]),
                    )
                )
    return flags
