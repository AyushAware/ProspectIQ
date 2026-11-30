"""Financial ratios as pure functions. Ratios are never computed by an LLM.

All inputs are ₹ crore. A ratio is None when an input is missing or a denominator is
zero or negative where that makes the ratio meaningless.
"""

from __future__ import annotations

from prospectiq.schemas import FinancialStatements, FinancialYear
from prospectiq.units import statements_in_crore


def _div(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den == 0:
        return None
    return num / den


def ebitda_margin(ebitda: float | None, revenue: float | None) -> float | None:
    return _div(ebitda, revenue)


def pat_margin(pat: float | None, revenue: float | None) -> float | None:
    return _div(pat, revenue)


def debt_to_equity(borrowings: float | None, net_worth: float | None) -> float | None:
    if net_worth is not None and net_worth <= 0:
        return None  # negative equity: ratio is not meaningful
    return _div(borrowings, net_worth)


def roe(
    pat: float | None, net_worth: float | None, prev_net_worth: float | None = None
) -> float | None:
    """Return on equity on average net worth when the prior year is known."""
    if net_worth is None:
        return None
    equity = (net_worth + prev_net_worth) / 2 if prev_net_worth is not None else net_worth
    if equity <= 0:
        return None
    return _div(pat, equity)


def cagr(first: float | None, last: float | None, years: float) -> float | None:
    if first is None or last is None or first <= 0 or last <= 0 or years <= 0:
        return None
    return (last / first) ** (1 / years) - 1


def cfo_to_pat(cfo: float | None, pat: float | None) -> float | None:
    if pat is not None and pat <= 0:
        return None
    return _div(cfo, pat)


def _fiscal_year_number(label: str) -> int | None:
    digits = "".join(ch for ch in label if ch.isdigit())
    return int(digits[-4:]) if len(digits) >= 4 else None


def full_years_oldest_first(fs: FinancialStatements) -> list[FinancialYear]:
    years = [y for y in fs.years if y.is_full_year]
    return sorted(years, key=lambda y: _fiscal_year_number(y.period_label) or 0)


def compute_ratios(fs: FinancialStatements) -> dict[str, float | None]:
    """Ratios for the latest full year plus revenue CAGR across full years."""
    years = full_years_oldest_first(statements_in_crore(fs))
    if not years:
        return {}
    latest = years[-1]
    prev = years[-2] if len(years) > 1 else None

    def a(year: FinancialYear | None, field: str) -> float | None:
        return getattr(year, field).amount if year is not None else None

    out: dict[str, float | None] = {
        "ebitda_margin": ebitda_margin(a(latest, "ebitda"), a(latest, "revenue_from_operations")),
        "pat_margin": pat_margin(
            a(latest, "profit_after_tax"), a(latest, "revenue_from_operations")
        ),
        "debt_to_equity": debt_to_equity(a(latest, "total_borrowings"), a(latest, "net_worth")),
        "roe": roe(a(latest, "profit_after_tax"), a(latest, "net_worth"), a(prev, "net_worth")),
        "cfo_to_pat": cfo_to_pat(a(latest, "cash_from_operations"), a(latest, "profit_after_tax")),
        "revenue_cagr": None,
    }
    if len(years) > 1:
        out["revenue_cagr"] = cagr(
            a(years[0], "revenue_from_operations"),
            a(latest, "revenue_from_operations"),
            len(years) - 1,
        )
    return {k: (round(v, 6) if v is not None else None) for k, v in out.items()}
