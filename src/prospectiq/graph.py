"""LangGraph wiring for one due-diligence report.

plan -> (business | financial | risk, in parallel) -> verify -> [rework -> verify]*
     -> human_review (interrupt; resumable from the SQLite checkpoint) -> write

Nothing reaches the report without passing the verifier and the review step. Failed
claims loop back through rework at most `max_rework_retries` times, then are flagged.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Literal

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from prospectiq import ratios, red_flags
from prospectiq.agents import business, financial, risk, verifier, writer
from prospectiq.agents.common import AgentContext, citation_for
from prospectiq.llm import Prompt
from prospectiq.logging_utils import get_logger, log_duration
from prospectiq.schemas import Claim, GraphState
from prospectiq.tracing import traced

log = get_logger(__name__)
ReviewMode = Literal["auto", "interactive"]


def build_graph(ctx: AgentContext, review: ReviewMode = "auto", checkpointer=None):
    s = ctx.settings
    max_retries = s.max_rework_retries

    def node(name: str):
        def deco(fn):
            @traced(name, s)
            def run(state: GraphState) -> dict[str, Any]:
                with log_duration(log, "graph.node", node=name, doc_id=state.doc_id) as stats:
                    update = fn(state)
                    stats["keys"] = sorted(update)
                return update

            return run

        return deco

    @node("plan")
    def plan_node(state: GraphState) -> dict[str, Any]:
        return {
            "plan": business.plan(ctx, state.request),
            "company": state.company or writer.detect_company(ctx.doc),
        }

    @node("business")
    def business_node(state: GraphState) -> dict[str, Any]:
        return {"claims": business.run(ctx, state.plan.business_questions)}

    @node("financial")
    def financial_node(state: GraphState) -> dict[str, Any]:
        fs = financial.run(ctx)
        update: dict[str, Any] = {"financials": fs}
        if fs is not None:
            update["ratios"] = ratios.compute_ratios(fs)
        return update

    @node("risk")
    def risk_node(state: GraphState) -> dict[str, Any]:
        risks, claims, inputs = risk.run(ctx, state.plan.risk_questions)
        return {"risks": risks, "claims": claims, "red_flag_inputs": inputs}

    @node("verify")
    def verify_node(state: GraphState) -> dict[str, Any]:
        pending = [c for c in state.claims if c.status == "pending"]
        update: dict[str, Any] = {"claims": verifier.verify_claims(ctx, pending)}
        if state.financials is not None and not state.value_checks:
            update["value_checks"] = verifier.verify_values(ctx.doc, state.financials)
            update["conflicts"] = verifier.detect_conflicts(ctx.doc, state.financials)
        if not state.red_flags:
            flags = red_flags.evaluate(ctx.doc, state.financials, state.red_flag_inputs)
            update["red_flags"] = verifier.verify_claims(ctx, flags)
        return update

    def failed(state: GraphState) -> list[Claim]:
        return [
            c
            for c in state.claims
            if c.status in ("unsupported", "contradicted")
            and state.retry_count.get(c.id, 0) < max_retries
        ]

    @node("rework")
    def rework_node(state: GraphState) -> dict[str, Any]:
        todo = failed(state)
        retries = {c.id: state.retry_count.get(c.id, 0) + 1 for c in todo}
        if ctx.llm.offline:
            fixed = [verifier.rework_offline(ctx, c) for c in todo]
        else:
            hits = []
            for c in todo:
                hits += ctx.retriever.search(c.text, ctx.doc.doc_id, k=3)
            out = ctx.llm.complete_json(
                Prompt("rework"),
                business.ClaimList,
                failed_claims_with_reasons="\n".join(
                    f"{c.id}: {c.text} (reason: {c.verifier_note})" for c in todo
                ),
                new_context="\n\n".join(
                    f'<context page="{h.chunk.page_start}">\n{h.chunk.text}\n</context>'
                    for h in hits
                ),
            )
            by_id = {c.id: c for c in todo}
            fixed = [
                c.model_copy(
                    update={
                        "status": "pending",
                        "owner_agent": by_id[c.id].owner_agent,
                        "section": by_id[c.id].section,
                    }
                )
                for c in out.claims
                if c.id in by_id
            ]
        return {"claims": fixed, "retry_count": retries}

    @node("human_review")
    def review_node(state: GraphState) -> dict[str, Any]:
        sections = sorted(
            {c.section for c in [*state.claims, *state.red_flags]} | {"Financial performance"}
        )
        if review == "auto":
            return {"section_reviews": dict.fromkeys(sections, "approved")}
        decision = interrupt(
            {
                "doc_id": state.doc_id,
                "sections": sections,
                "claims": [c.model_dump() for c in state.claims],
                "red_flags": [c.model_dump() for c in state.red_flags],
                "instructions": "Resume with {'reviews': {section: approved|edited|rejected}, "
                "'edits': {claim_id: new text}, 'feedback': {section: note}}",
            }
        )
        reviews = {sec: "approved" for sec in sections} | decision.get("reviews", {})
        edits: dict[str, str] = decision.get("edits", {})
        by_id = {c.id: c for c in state.claims}
        edited = []
        for claim_id, text in edits.items():
            if claim_id in by_id:
                old = by_id[claim_id]
                fallback = old.citations[0].page if old.citations else 1
                cites = [citation_for(ctx.doc, text, fallback)] if old.citations else []
                edited.append(
                    old.model_copy(
                        update={
                            "text": text,
                            "citations": cites,
                            "status": "pending",
                            "verifier_note": "edited by reviewer",
                        }
                    )
                )
        return {
            "section_reviews": reviews,
            "section_feedback": decision.get("feedback", {}),
            "claims": edited,
        }

    @node("write")
    def write_node(state: GraphState) -> dict[str, Any]:
        return {"report_md": writer.run(ctx, state, state.plan.business_questions)}

    def after_verify(state: GraphState) -> str:
        if failed(state):
            return "rework"
        return "write" if state.section_reviews else "human_review"

    def after_review(state: GraphState) -> str:
        return "verify" if any(c.status == "pending" for c in state.claims) else "write"

    g = StateGraph(GraphState)
    for name, fn in [
        ("plan", plan_node),
        ("business", business_node),
        ("financial", financial_node),
        ("risk", risk_node),
        ("verify", verify_node),
        ("rework", rework_node),
        ("human_review", review_node),
        ("write", write_node),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "plan")
    for specialist in ("business", "financial", "risk"):
        g.add_edge("plan", specialist)
    g.add_edge(["business", "financial", "risk"], "verify")
    g.add_conditional_edges("verify", after_verify, ["rework", "human_review", "write"])
    g.add_edge("rework", "verify")
    g.add_conditional_edges("human_review", after_review, ["verify", "write"])
    g.add_edge("write", END)
    return g.compile(checkpointer=checkpointer)


_STATE_TYPES = [
    ("prospectiq.schemas", name)
    for name in (
        "GraphState",
        "ResearchPlan",
        "FinancialStatements",
        "FinancialYear",
        "Value",
        "RedFlagInputs",
        "Risk",
        "Claim",
        "Citation",
    )
]


def sqlite_checkpointer(path: Path) -> SqliteSaver:
    path.parent.mkdir(parents=True, exist_ok=True)
    serde = JsonPlusSerializer(allowed_msgpack_modules=_STATE_TYPES)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False), serde=serde)


__all__ = ["Command", "build_graph", "sqlite_checkpointer"]
