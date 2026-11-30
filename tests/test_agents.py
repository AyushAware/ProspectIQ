import pytest

from prospectiq.agents import business, risk
from prospectiq.agents.common import (
    NOT_DISCLOSED,
    AgentContext,
    numbers_in,
    quote_on_page,
    sentences,
)
from prospectiq.config import Settings

OFFLINE = Settings(_env_file=None, embedding_backend="hashing", reranker_backend="none")


@pytest.fixture(scope="module")
def contexts(parsed):
    return {
        doc_id: (AgentContext.build(doc, chunks, settings=OFFLINE), truth)
        for doc_id, (doc, chunks, truth) in parsed.items()
    }


def test_numbers_in_handles_indian_grouping_and_brackets():
    assert numbers_in("Revenue of Rs. 1,24,350.50 lakhs and loss of (1,243.5)") == {
        124350.5,
        -1243.5,
    }


def test_sentences_drop_run_in_headings():
    assert sentences("OUR PROMOTERS The Promoters of our Company are A and B.") == [
        "The Promoters of our Company are A and B."
    ]


def test_risks_are_cited_and_ranked(contexts):  # FR-9
    for ctx, truth in contexts.values():
        risks, claims, _ = risk.run(ctx)
        assert 5 <= len(risks) <= 10
        order = [risk.SEVERITY_ORDER[r.severity] for r in risks]
        assert order == sorted(order)
        for r in risks:
            assert r.citations
            assert quote_on_page(ctx.doc, r.citations[0].page, r.citations[0].quote)
        truth_titles = {t["title"] for t in truth["risks"]}
        assert {r.title for r in risks} <= truth_titles
        assert any("legal proceedings" in c.text for c in claims)


def test_negative_cash_flow_risk_is_high(contexts):
    ctx, _ = contexts["synth-1000"]
    risks, _, _ = risk.run(ctx)
    cash = next(r for r in risks if "negative cash flows" in r.title)
    assert cash.severity == "high"
    assert cash.category == "financial"


def test_red_flag_inputs_match_truth(contexts):
    for ctx, truth in contexts.values():
        _, _, inputs = risk.run(ctx)
        rf = truth["red_flags"]
        assert inputs.promoter_shares_pledged_pct == rf["promoter_pledge_pct"]
        assert inputs.unit == truth["unit"]
        from prospectiq.units import to_crore

        assert to_crore(inputs.related_party_txn.amount, inputs.unit) == pytest.approx(
            rf["rpt_crore"], rel=0.01
        )
        assert to_crore(inputs.contingent_liabilities.amount, inputs.unit) == pytest.approx(
            rf["contingent_crore"], rel=0.01
        )
        assert bool(inputs.auditor_qualifications) == bool(rf["auditor_qualifications"])


def test_business_claims_are_cited_or_abstain(contexts):  # FR-10
    for ctx, _ in contexts.values():
        claims = business.run(ctx, business.DEFAULT_PLAN.business_questions)
        answered = [c for c in claims if c.text != NOT_DISCLOSED]
        assert len(answered) >= 5
        for c in answered:
            assert quote_on_page(ctx.doc, c.citations[0].page, c.citations[0].quote)


def test_qa_answers_and_abstains(contexts):  # FR-16
    ctx, truth = contexts["synth-1001"]
    fact = next(f for f in truth["facts"] if f["id"] == "promoters")
    a = business.answer(ctx, fact["question"])
    assert fact["answer"] in a.answer
    assert a.citations[0].page == fact["page"]
    assert business.answer(ctx, "What is the dividend policy?").answer == NOT_DISCLOSED


def test_split_question_section_tag():
    assert business.split_question("Who are the promoters? [Our Promoters]") == (
        "Who are the promoters?",
        "Our Promoters",
    )
    assert business.split_question("Plain question?") == ("Plain question?", None)
