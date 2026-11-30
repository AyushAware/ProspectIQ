"""Pydantic models for every structured output and for the LangGraph state.

Rule: None means "not disclosed". Nothing may write 0 for a missing value; that is how
hallucination rate is measured.
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal

from pydantic import BaseModel, Field

Unit = Literal["thousand", "lakh", "million", "crore"]
ClaimStatus = Literal["pending", "supported", "unsupported", "contradicted"]
OwnerAgent = Literal["business", "financial", "risk", "red_flags"]

FINANCIAL_FIELDS: tuple[str, ...] = (
    "revenue_from_operations",
    "total_income",
    "ebitda",
    "profit_after_tax",
    "total_assets",
    "total_borrowings",
    "net_worth",
    "cash_from_operations",
)


class Citation(BaseModel):
    doc_id: str
    page: int = Field(ge=1)  # 1-based PDF page index
    printed_page: str | None = None  # label printed on the page, e.g. "214"
    quote: str = Field(max_length=300)  # verbatim span; checked in code against the page text


class Claim(BaseModel):
    id: str
    text: str
    citations: list[Citation] = []
    owner_agent: OwnerAgent
    section: str = ""  # report section the claim belongs to
    status: ClaimStatus = "pending"
    verifier_note: str | None = None


class Value(BaseModel):
    amount: float | None = None  # as printed, in original_unit; None if not disclosed
    page: int | None = None  # PDF page the number was read from


class FinancialYear(BaseModel):
    period_label: str  # e.g. "FY2025" or "6M Sep-2025"
    period_months: int = Field(default=12, ge=1, le=12)  # stubs are excluded from ratios
    revenue_from_operations: Value = Value()
    total_income: Value = Value()
    ebitda: Value = Value()  # usually in "Other Financial Information"
    profit_after_tax: Value = Value()
    total_assets: Value = Value()
    total_borrowings: Value = Value()
    net_worth: Value = Value()
    cash_from_operations: Value = Value()

    @property
    def is_full_year(self) -> bool:
        return self.period_months == 12


class FinancialStatements(BaseModel):
    basis: Literal["consolidated", "standalone"]
    original_unit: Unit
    years: list[FinancialYear] = Field(min_length=1, max_length=4)


class RedFlagInputs(BaseModel):
    promoter_shares_pledged_pct: float | None = None  # % of promoter holding
    unit: Unit | None = None  # unit of the two amounts below, as printed
    related_party_txn: Value = Value()  # latest full year
    contingent_liabilities: Value = Value()  # latest full year
    auditor_qualifications: list[str] = []  # qualifications or emphasis of matter
    citations: list[Citation] = []


class Risk(BaseModel):
    title: str
    category: Literal["business", "financial", "legal", "regulatory", "promoter", "market"]
    severity: Literal["high", "medium", "low"]
    summary: str
    citations: list[Citation] = []


class ResearchPlan(BaseModel):
    business_questions: list[str]
    financial_questions: list[str]
    risk_questions: list[str]


def upsert_by_id(old: list[Claim], new: list[Claim]) -> list[Claim]:
    """Reducer: rework replaces a claim with the same id instead of duplicating it."""
    merged = {c.id: c for c in old}
    merged.update({c.id: c for c in new})
    return list(merged.values())


def merge_dicts(old: dict, new: dict) -> dict:
    return {**old, **new}


class GraphState(BaseModel):
    doc_id: str
    request: str = "Full due-diligence report"
    company: str = ""
    plan: ResearchPlan | None = None
    financials: FinancialStatements | None = None
    red_flag_inputs: RedFlagInputs | None = None
    ratios: dict[str, float | None] = {}
    # Reducers let the three parallel agents write in the same step.
    risks: Annotated[list[Risk], operator.add] = []
    claims: Annotated[list[Claim], upsert_by_id] = []
    red_flags: list[Claim] = []
    conflicts: list[str] = []
    value_checks: dict[str, str] = {}  # "FY2025.revenue_from_operations" -> supported/unsupported
    retry_count: Annotated[dict[str, int], merge_dicts] = {}
    section_reviews: dict[str, Literal["approved", "edited", "rejected"]] = {}
    section_feedback: dict[str, str] = {}
    report_md: str | None = None
