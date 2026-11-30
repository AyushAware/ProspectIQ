"""End-to-end entry points: ingest a PDF, run the report graph, resume after review."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from prospectiq.agents.common import AgentContext
from prospectiq.config import Settings, get_settings
from prospectiq.graph import Command, ReviewMode, build_graph, sqlite_checkpointer
from prospectiq.ingest import ingest_pdf
from prospectiq.llm import LLMClient
from prospectiq.retrieval import Retriever
from prospectiq.schemas import GraphState
from prospectiq.tracing import report_trace, score

_CONTEXTS: dict[tuple[str, int], AgentContext] = {}


def context_for(
    pdf_path: Path | str,
    doc_id: str,
    settings: Settings | None = None,
    retriever: Retriever | None = None,
) -> AgentContext:
    """Parse (cached on disk) and index a document once per process."""
    s = settings or get_settings()
    key = (doc_id, id(s))
    if key not in _CONTEXTS:
        doc, chunks = ingest_pdf(pdf_path, doc_id, out_dir=s.processed_dir)
        r = retriever or Retriever(s)
        r.add(chunks)
        _CONTEXTS[key] = AgentContext(doc, chunks, r, LLMClient(s), s)
    return _CONTEXTS[key]


def checkpoint_path(settings: Settings) -> Path:
    return settings.cache_dir / "checkpoints.sqlite"


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}, "recursion_limit": 50}


def run_report(
    pdf_path: Path | str,
    doc_id: str | None = None,
    review: ReviewMode = "auto",
    thread_id: str | None = None,
    settings: Settings | None = None,
    request: str = "Full due-diligence report",
) -> dict[str, Any]:
    """Run the graph. Returns {"state": GraphState} or {"interrupt": payload, "thread_id"}."""
    s = settings or get_settings()
    doc_id = doc_id or Path(pdf_path).stem
    ctx = context_for(pdf_path, doc_id, s)
    thread_id = thread_id or f"{doc_id}:{review}"
    graph = build_graph(ctx, review, sqlite_checkpointer(checkpoint_path(s)))
    meta = {"config": s.llm_provider, "model": s.llm_model, "review": review}
    with report_trace(doc_id, meta, s):
        graph.invoke(GraphState(doc_id=doc_id, request=request), _config(thread_id))
        return _result(graph, thread_id, s)


def resume_report(
    pdf_path: Path | str,
    doc_id: str,
    thread_id: str,
    decision: dict[str, Any],
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Resume an interrupted report from its checkpoint with the reviewer's decision."""
    s = settings or get_settings()
    ctx = context_for(pdf_path, doc_id, s)
    graph = build_graph(ctx, "interactive", sqlite_checkpointer(checkpoint_path(s)))
    with report_trace(doc_id, {"resumed": True}, s):
        graph.invoke(Command(resume=decision), _config(thread_id))
        return _result(graph, thread_id, s)


def _result(graph, thread_id: str, settings: Settings) -> dict[str, Any]:
    snapshot = graph.get_state(_config(thread_id))
    if snapshot.next:
        payload = snapshot.tasks[0].interrupts[0].value if snapshot.tasks else {}
        return {"interrupt": payload, "thread_id": thread_id}
    state = GraphState.model_validate(snapshot.values)
    claims = state.claims
    if claims:
        supported = sum(c.status == "supported" for c in claims) / len(claims)
        score("claims_supported", supported, settings)
    return {"state": state, "thread_id": thread_id}
