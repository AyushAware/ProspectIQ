import pytest

from prospectiq import ratios
from prospectiq.schemas import FinancialStatements, FinancialYear, Value


def year(label, months=12, **amounts):
    return FinancialYear(
        period_label=label,
        period_months=months,
        **{k: Value(amount=v, page=1) for k, v in amounts.items()},
    )


def test_basic_ratios():
    assert ratios.ebitda_margin(20, 100) == 0.2
    assert ratios.pat_margin(10, 100) == 0.1
    assert ratios.debt_to_equity(50, 200) == 0.25
    assert ratios.cfo_to_pat(15, 10) == 1.5


def test_missing_or_zero_inputs_give_none():
    assert ratios.ebitda_margin(None, 100) is None
    assert ratios.pat_margin(10, 0) is None
    assert ratios.debt_to_equity(50, -10) is None  # negative equity
    assert ratios.cfo_to_pat(15, -5) is None  # loss-making
    assert ratios.cagr(0, 100, 2) is None


def test_roe_uses_average_equity():
    assert ratios.roe(30, 200, 100) == pytest.approx(0.2)
    assert ratios.roe(30, 200) == pytest.approx(0.15)


def test_cagr():
    assert ratios.cagr(100, 121, 2) == pytest.approx(0.1)


def test_compute_ratios_skips_stub_and_converts_units():
    fs = FinancialStatements(
        basis="consolidated",
        original_unit="lakh",
        years=[
            year("6M Sep-2025", months=6, revenue_from_operations=99999.0),
            year(
                "FY2025",
                revenue_from_operations=12100.0,
                ebitda=2420.0,
                profit_after_tax=1210.0,
                net_worth=6000.0,
                total_borrowings=3000.0,
                cash_from_operations=1500.0,
            ),
            year("FY2024", revenue_from_operations=11000.0, net_worth=4000.0),
            year("FY2023", revenue_from_operations=10000.0),
        ],
    )
    r = ratios.compute_ratios(fs)
    assert r["ebitda_margin"] == pytest.approx(0.2)
    assert r["pat_margin"] == pytest.approx(0.1)
    assert r["debt_to_equity"] == pytest.approx(0.5)
    assert r["roe"] == pytest.approx(12.10 / 50.0)  # average of 60 and 40 crore
    assert r["cfo_to_pat"] == pytest.approx(1500 / 1210)
    assert r["revenue_cagr"] == pytest.approx(0.1)  # 100 -> 121 crore over 2 years


def test_compute_ratios_only_stub():
    fs = FinancialStatements(
        basis="standalone", original_unit="crore", years=[year("6M Sep-2025", months=6)]
    )
    assert ratios.compute_ratios(fs) == {}
