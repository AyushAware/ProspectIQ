import pytest

from prospectiq import ratios, red_flags
from prospectiq.agents import business, financial, risk, verifier, writer
from prospectiq.agents.common import NOT_DISCLOSED, AgentContext
from prospectiq.config import Settings
from prospectiq.schemas import Citation, Claim, GraphState

OFFLINE = Settings(_env_file=None, embedding_backend="hashing", reranker_backend="none")


@pytest.fixture(scope="module")
def ctx_1000(parsed):
    doc, chunks, truth = parsed["synth-1000"]
    return AgentContext.build(doc, chunks, settings=OFFLINE), truth


def claim(text, page, quote, owner="business"):
    return Claim(
        id="c1",
        text=text,
        owner_agent=owner,
        citations=[Citation(doc_id="synth-1000", page=page, quote=quote)],
    )


def test_verifier_labels(ctx_1000):  # FR-11
    ctx, truth = ctx_1000
    fact = next(f for f in truth["facts"] if f["id"] == "business_customers")
    s, p = fact["sentence"], fact["page"]
    assert verifier.check_claim(ctx, claim(s, p, s))[0] == "supported"
    wrong_page = 1 if p != 1 else 2
    status, note = verifier.check_claim(ctx, claim(s, wrong_page, s))
    assert status == "unsupported" and f"page {p}" in note
    pct = s.split("contributed ")[1].split("%")[0]
    altered = s.replace(f"{pct}%", f"{float(pct) + 7:.1f}%")
    assert verifier.check_claim(ctx, claim(altered, p, s))[0] == "contradicted"
    assert verifier.check_claim(ctx, claim("Revenue doubled.", p, "made-up quote"))[0] == (
        "unsupported"
    )


def test_abstention_needs_no_citation(ctx_1000):
    ctx, _ = ctx_1000
    c = Claim(id="x", text=NOT_DISCLOSED, owner_agent="business")
    assert verifier.check_claim(ctx, c)[0] == "supported"


def test_rework_moves_citation_or_abstains(ctx_1000):
    ctx, truth = ctx_1000
    fact = truth["facts"][0]
    wrong = claim(fact["sentence"], 1, fact["sentence"])
    checked = verifier.verify_claims(ctx, [wrong])[0]
    fixed = verifier.rework_offline(ctx, checked)
    assert fixed.citations[0].page == fact["page"]
    assert verifier.check_claim(ctx, fixed)[0] == "supported"
    bogus = verifier.verify_claims(ctx, [claim("Invented.", 4, "not in the doc")])[0]
    assert verifier.rework_offline(ctx, bogus).text == NOT_DISCLOSED


def test_values_verified_on_their_pages(ctx_1000):
    ctx, _ = ctx_1000
    fs = financial.run(ctx)
    checks = verifier.verify_values(ctx.doc, fs)
    assert checks and set(checks.values()) == {"supported"}
    bad = fs.model_copy(deep=True)
    bad.years[1].revenue_from_operations.amount += 1234
    assert "unsupported" in verifier.verify_values(ctx.doc, bad).values()


def test_conflicting_revenue_detected(ctx_1000):  # FR-12
    ctx, _ = ctx_1000
    fs = financial.run(ctx)
    assert verifier.detect_conflicts(ctx.doc, fs) == []
    shifted = fs.model_copy(deep=True)
    fy25 = next(y for y in shifted.years if y.period_label == "FY2025")
    fy25.revenue_from_operations.amount *= 1.3
    conflicts = verifier.detect_conflicts(ctx.doc, shifted)
    assert conflicts and "FY2025" in conflicts[0]


def test_red_flags_match_truth_and_verify(parsed):  # FR-17
    for doc, chunks, truth in parsed.values():
        ctx = AgentContext.build(doc, chunks, settings=OFFLINE)
        fs = financial.run(ctx)
        _, _, inputs = risk.run(ctx)
        flags = verifier.verify_claims(ctx, red_flags.evaluate(doc, fs, inputs))
        assert all(f.citations and f.status == "supported" for f in flags), flags
        neg = [
            x
            for x in truth["fields"]
            if x["field"] == "cash_from_operations"
            and x["period_months"] == 12
            and x["value_crore"] is not None
            and x["value_crore"] < 0
        ]
        assert sum("Negative operating cash flow" in f.text for f in flags) == len(neg)
        assert any("pledged" in f.text for f in flags) == (
            truth["red_flags"]["promoter_pledge_pct"] > 0
        )


def test_report_has_all_sections_and_resolving_citations(ctx_1000):  # FR-15
    ctx, _ = ctx_1000
    fs = financial.run(ctx)
    risks, risk_claims, inputs = risk.run(ctx)
    claims = business.run(ctx, business.DEFAULT_PLAN.business_questions) + risk_claims
    state = GraphState(
        doc_id=ctx.doc.doc_id,
        financials=fs,
        ratios=ratios.compute_ratios(fs),
        risks=risks,
        claims=verifier.verify_claims(ctx, claims),
        red_flags=verifier.verify_claims(ctx, red_flags.evaluate(ctx.doc, fs, inputs)),
        value_checks=verifier.verify_values(ctx.doc, fs),
    )
    md = writer.run(ctx, state, business.DEFAULT_PLAN.business_questions)
    for heading in (
        "Snapshot",
        "Business overview",
        "Financial performance",
        "Key risks",
        "Red flags",
        "Items needing manual review",
        "Disclaimer",
    ):
        assert heading in md
    assert writer.DISCLAIMER in md
    assert "[p. " in md and writer.unresolved_citations(md, ctx.doc) == []
    assert "buy" not in md.lower().split()  # no recommendation language
    assert "OUTSTANDING LITIGATION" not in md


def test_detect_company(ctx_1000):
    ctx, truth = ctx_1000
    assert writer.detect_company(ctx.doc) == truth["company"]
