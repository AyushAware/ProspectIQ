import pytest

from prospectiq.agents.common import AgentContext
from prospectiq.config import Settings
from prospectiq.graph import Command, build_graph, sqlite_checkpointer
from prospectiq.pipeline import resume_report, run_report
from prospectiq.schemas import GraphState


@pytest.fixture
def settings(tmp_path):
    return Settings(
        _env_file=None,
        embedding_backend="hashing",
        reranker_backend="none",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )


def test_auto_review_produces_verified_report(synth_docs, settings):
    pdf, truth = synth_docs[0]
    result = run_report(pdf, truth["doc_id"], review="auto", settings=settings)
    state: GraphState = result["state"]
    assert state.report_md and "## 7. Disclaimer" in state.report_md
    assert state.financials is not None and state.ratios
    assert len(state.risks) >= 5  # parallel branches merged through the reducer
    assert {c.owner_agent for c in state.claims} == {"business", "risk"}
    assert all(c.status != "pending" for c in state.claims)
    assert len({c.id for c in state.claims}) == len(state.claims)  # no duplicates
    assert set(state.section_reviews.values()) == {"approved"}


def test_interrupt_and_resume_from_checkpoint(synth_docs, settings):  # FR-14
    pdf, truth = synth_docs[1]
    doc_id = truth["doc_id"]
    first = run_report(pdf, doc_id, review="interactive", thread_id="t1", settings=settings)
    assert "interrupt" in first
    payload = first["interrupt"]
    assert "Key risks" in payload["sections"]
    business_claim = next(
        c for c in payload["claims"] if c["owner_agent"] == "business" and c["citations"]
    )
    fact = next(
        f for f in truth["facts"] if f["id"] == "employees" or f["id"] == "business_employees"
    )

    # resume in a fresh graph (as after a restart): state comes from the SQLite checkpoint
    decision = {
        "reviews": {"Key risks": "rejected"},
        "edits": {business_claim["id"]: fact["sentence"]},
    }
    done = resume_report(pdf, doc_id, "t1", decision, settings=settings)
    state: GraphState = done["state"]
    edited = next(c for c in state.claims if c.id == business_claim["id"])
    assert edited.text == fact["sentence"]
    assert edited.status == "supported"  # edited claim went back through the verifier
    assert edited.citations[0].page == fact["page"]
    assert "Section rejected by the reviewer" in state.report_md


def test_rework_loop_terminates(synth_docs, settings, parsed):  # FR-13
    doc, chunks, _ = parsed[truth_id := synth_docs[0][1]["doc_id"]]
    ctx = AgentContext.build(doc, chunks, settings=settings)
    graph = build_graph(ctx, "auto", sqlite_checkpointer(settings.cache_dir / "cp.sqlite"))

    # sabotage: every business citation points at page 1, so verification fails first
    from prospectiq.agents import business

    original = business.run

    def broken(c, questions):
        claims = original(c, questions)
        return [
            x.model_copy(
                update={"citations": [cit.model_copy(update={"page": 1}) for cit in x.citations]}
            )
            for x in claims
        ]

    business.run = broken
    try:
        graph.invoke(GraphState(doc_id=truth_id), {"configurable": {"thread_id": "rw"}})
    finally:
        business.run = original
    state = GraphState.model_validate(graph.get_state({"configurable": {"thread_id": "rw"}}).values)
    assert state.report_md
    business_claims = [c for c in state.claims if c.owner_agent == "business"]
    assert all(c.status == "supported" for c in business_claims)  # moved to the right page
    assert max(state.retry_count.values()) <= settings.max_rework_retries
    assert Command  # re-exported for API callers
