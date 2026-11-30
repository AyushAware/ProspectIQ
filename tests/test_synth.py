import json

import pymupdf
import pytest

from eval.synth.company import generate_company
from eval.synth.render import build, fmt_amount


@pytest.mark.parametrize(
    ("value", "unit", "text"),
    [
        (12345678.9, "lakh", "1,23,45,678.90"),
        (12345.0, "lakh", "12,345.00"),
        (345.5, "crore", "345.50"),
        (1234567.0, "million", "1,234,567.00"),
        (-1243.5, "lakh", "(1,243.50)"),
        (None, "crore", "-"),
    ],
)
def test_fmt_amount(value, unit, text):
    assert fmt_amount(value, unit) == text


def test_generation_is_deterministic():
    assert generate_company(7).to_dict() == generate_company(7).to_dict()


def test_truth_pages_contain_printed_values(tmp_path):
    company = generate_company(1001)
    pdf_path, truth_path = build(company, tmp_path)
    truth = json.loads(truth_path.read_text())
    pages = [p.get_text() for p in pymupdf.open(pdf_path)]

    for row in truth["fields"]:
        if row["printed_amount"] is None:
            assert row["page"] is None
            continue
        printed = fmt_amount(row["printed_amount"], truth["unit"])
        assert printed in pages[row["page"] - 1], row

    for fact in truth["facts"]:
        page_text = " ".join(pages[fact["page"] - 1].split())
        assert fact["sentence"] in page_text
    assert len(truth["sections"]) == 12
    # printed page labels differ from PDF indexes by the front matter
    assert pages[truth["front_matter_pages"]].strip().startswith("1")
