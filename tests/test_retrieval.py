import pytest

from prospectiq.config import Settings
from prospectiq.retrieval import Retriever, rrf, tokenize


def offline_settings(**kw) -> Settings:
    return Settings(_env_file=None, embedding_backend="hashing", reranker_backend="none", **kw)


@pytest.fixture(scope="module")
def retriever(parsed):
    r = Retriever(offline_settings(), use_reranker=False)
    for _, chunks, _ in parsed.values():
        r.add(chunks)
    return r


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert max(scores, key=scores.get) in {"a", "b"}
    assert scores["a"] == scores["b"] > scores["c"] > 0


def test_tokenize_drops_stopwords():
    assert tokenize("What is the Revenue of the Company?") == ["revenue", "company"]


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid"])
def test_fact_page_in_top5(retriever, parsed, mode):
    hits_total, found = 0, 0
    for doc_id, (_, _, truth) in parsed.items():
        for fact in truth["facts"]:
            hits = retriever.search(fact["question"], doc_id, k=5, mode=mode)
            assert all(h.chunk.doc_id == doc_id for h in hits)
            hits_total += 1
            found += any(h.chunk.page_start <= fact["page"] <= h.chunk.page_end for h in hits)
    floor = {"bm25": 0.7, "dense": 0.5, "hybrid": 0.7}[mode]
    assert found / hits_total >= floor


def test_section_filter(retriever):
    hits = retriever.search("risk of losing customers", "synth-1001", section="Risk Factors")
    assert hits
    assert {h.chunk.section for h in hits} == {"Risk Factors"}  # FR-5


def test_table_found_by_card(retriever):
    hits = retriever.search("restated statement of profit and loss revenue", "synth-1001")
    assert any(h.chunk.chunk_type == "table" for h in hits)
