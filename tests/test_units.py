import pytest

from prospectiq.schemas import FinancialStatements, FinancialYear, Value
from prospectiq.units import (
    detect_unit,
    normalize_number_text,
    parse_amount,
    statements_in_crore,
    to_crore,
)


@pytest.mark.parametrize(
    ("caption", "unit"),
    [
        ("(₹ in lakhs, unless otherwise stated)", "lakh"),
        ("(₹ in million)", "million"),
        ("(Amount in ₹ crore)", "crore"),
        ("(Rs. in thousands)", "thousand"),
        ("(₹ in Lakhs)", "lakh"),
        ("All figures in INR millions except per share data", "million"),
        ("(in ₹ crores)", "crore"),
        ("Restated Statement of Assets and Liabilities", None),
    ],
)
def test_detect_unit(caption, unit):
    assert detect_unit(caption) == unit


@pytest.mark.parametrize(
    ("amount", "unit", "crore"),
    [
        (12345.0, "lakh", 123.45),
        (1234.5, "million", 123.45),
        (123.45, "crore", 123.45),
        (1234500.0, "thousand", 123.45),
        (None, "lakh", None),
    ],
)
def test_to_crore(amount, unit, crore):
    result = to_crore(amount, unit)
    assert result == (pytest.approx(crore) if crore is not None else None)


@pytest.mark.parametrize(
    ("text", "value"),
    [
        ("1,24,350.50", 124350.5),
        ("(1,243.5)", -1243.5),
        ("-", None),
        ("₹ 42", 42.0),
        ("-17.2", -17.2),
        ("abc", None),
        ("Nil", None),
    ],
)
def test_parse_amount(text, value):
    assert parse_amount(text) == value


def test_normalize_number_text_matches_formats():
    assert normalize_number_text("1,243.50") == normalize_number_text("1243.5") == "1243.5"


def test_statements_in_crore_keeps_pages_and_nulls():
    fs = FinancialStatements(
        basis="consolidated",
        original_unit="lakh",
        years=[
            FinancialYear(
                period_label="FY2025", revenue_from_operations=Value(amount=50000, page=210)
            )
        ],
    )
    out = statements_in_crore(fs)
    assert out.original_unit == "crore"
    assert out.years[0].revenue_from_operations == Value(amount=500.0, page=210)
    assert out.years[0].ebitda.amount is None  # not disclosed stays None, never 0
