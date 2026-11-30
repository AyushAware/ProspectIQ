import pytest

from prospectiq.agents import financial
from prospectiq.agents.common import AgentContext
from prospectiq.config import Settings
from prospectiq.units import statements_in_crore

OFFLINE = Settings(_env_file=None, embedding_backend="hashing", reranker_backend="none")


@pytest.mark.parametrize(
    ("header", "period"),
    [
        ("Fiscal 2025", ("FY2025", 12)),
        ("FY 2024", ("FY2024", 12)),
        ("FY24", ("FY2024", 12)),
        ("As at March 31, 2023", ("FY2023", 12)),
        ("Six months ended September 30, 2025", ("6M Sep-2025", 6)),
        ("Nine months ended December 31, 2024", ("9M Dec-2024", 9)),
        ("Particulars", None),
    ],
)
def test_parse_period(header, period):
    assert financial.parse_period(header) == period


@pytest.fixture(scope="module")
def extracted(parsed):
    out = {}
    for doc_id, (doc, chunks, truth) in parsed.items():
        ctx = AgentContext.build(doc, chunks, settings=OFFLINE)
        out[doc_id] = (financial.run(ctx), truth)
    return out


def test_matches_ground_truth(extracted):  # FR-7
    for fs, truth in extracted.values():
        assert fs.basis == truth["basis"]
        assert fs.original_unit == truth["unit"]
        assert [y.period_label for y in fs.years] == [p["key"] for p in truth["periods"]]
        by_period = {y.period_label: y for y in statements_in_crore(fs).years}
        for row in truth["fields"]:
            value = getattr(by_period[row["period"]], row["field"])
            if row["value_crore"] is None:
                assert value.amount is None  # not disclosed stays None, never 0
            else:
                assert value.amount == pytest.approx(row["value_crore"], rel=0.01)
                assert value.page == row["page"]


def test_stub_period_is_marked(extracted):
    fs, _ = extracted["synth-1000"]
    assert fs.years[0].period_months == 6
    assert all(y.period_months == 12 for y in fs.years[1:])
