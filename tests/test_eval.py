import json
import random

import pytest

from eval import metrics
from eval.synth import golden


def test_recall_and_mrr():
    ranks = [1, 3, None, 6]
    assert metrics.recall_at_k(ranks, 5) == 0.5
    assert metrics.mrr(ranks) == pytest.approx((1 + 1 / 3 + 1 / 6) / 4)


def test_page_hit_uses_chunk_page_ranges():
    assert metrics.page_hit([(1, 2), (5, 7)], [6]) == 2
    assert metrics.page_hit([(1, 2)], [9]) is None


def test_extraction_scores_count_hallucinations():
    pairs = [(10.0, 10.05), (5.0, 7.0), (None, 3.0), (2.0, None), (None, None)]
    s = metrics.extraction_scores(pairs)
    assert s["extraction_precision"] == pytest.approx(1 / 3)
    assert s["extraction_recall"] == pytest.approx(1 / 3)
    assert s["hallucination_rate"] == pytest.approx(1 / 2)


def test_agreement_reports_per_label_recall():
    s = metrics.agreement(
        ["supported", "unsupported", "supported"], ["supported", "contradicted", "supported"]
    )
    assert s["agreement"] == pytest.approx(2 / 3)
    assert s["recall_supported"] == 1.0
    assert s["recall_contradicted"] == 0.0


def test_percentile():
    assert metrics.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert metrics.percentile([5], 0.95) == 5


def test_perturb_changes_a_number_but_not_years():
    rng = random.Random(0)
    s = "Our top 10 customers contributed 31.2% of revenue in Fiscal 2025."
    for _ in range(20):
        out = golden._perturb(s, rng)
        assert out != s and "2025" in out
    assert golden._perturb("No numbers here at all.", rng) is None


def test_golden_files_are_consistent():
    retrieval = golden.read_jsonl(golden.EVAL_DIR / "golden_retrieval.jsonl")
    claims = golden.read_jsonl(golden.EVAL_DIR / "golden_claims.jsonl")
    assert len(retrieval) == 200
    assert sum(not r["answerable"] for r in retrieval) == 20
    assert all(r["answer_pages"] for r in retrieval if r["answerable"])
    assert {r["label"] for r in claims} == {"supported", "contradicted", "unsupported"}
    test_docs = set(golden.doc_ids()[-golden.N_TEST :])
    assert all((r["split"] == "test") == (r["doc_id"] in test_docs) for r in retrieval)


def test_golden_labels_hold_on_rendered_pdf(synth_docs):
    """Claim labels are true by construction on a freshly rendered document."""
    import pymupdf

    from prospectiq.agents.common import norm

    pdf, truth = synth_docs[1]
    pages = [norm(p.get_text()) for p in pymupdf.open(pdf)]
    rows = golden.claim_rows([truth], random.Random(1), per_label=50)
    for r in rows:
        on_page = norm(r["quote"]) in pages[r["cited_page"] - 1]
        if r["label"] == "unsupported":
            assert not on_page
        else:
            assert on_page
        if r["label"] == "contradicted":
            assert r["claim"] != r["quote"]
    assert json.dumps(rows)  # serializable
