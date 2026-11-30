"""Planner, business analyst and follow-up Q&A agents."""

from __future__ import annotations

import re

from pydantic import BaseModel

from prospectiq.agents.common import (
    NOT_DISCLOSED,
    AgentContext,
    best_sentence,
    citation_for,
    format_context,
    stems,
)
from prospectiq.ingest.sections import SECTIONS
from prospectiq.llm import Prompt
from prospectiq.schemas import Citation, Claim, ResearchPlan

DEFAULT_PLAN = ResearchPlan(
    business_questions=[
        "What business is the company engaged in? [Summary of the Offer Document]",
        "Which is the largest business segment by revenue? [Our Business]",
        "What share of revenue came from the top 10 customers? [Our Business]",
        "How many permanent employees does the company have? [Our Business]",
        "Who are the promoters of the company? [Our Promoters]",
        "What is the size of the fresh issue? [Summary of the Offer Document]",
        "How will the net proceeds be utilised? [Objects of the Offer]",
    ],
    financial_questions=[
        "What was revenue from operations in each fiscal year? [Restated Financial Information]",
        "What was the restated profit for each year? [Restated Financial Information]",
        "What are total borrowings and net worth? [Restated Financial Information]",
        "What was net cash flow from operating activities? [Restated Financial Information]",
    ],
    risk_questions=[
        "What are the most material company-specific risks? [Risk Factors]",
        "How many outstanding legal proceedings are there? [Outstanding Litigation]",
        "Are promoter shares pledged? [Capital Structure]",
        "What are the contingent liabilities? [Restated Financial Information]",
    ],
)
_SECTION_TAG = re.compile(r"\[([^\]]+)\]\s*$")
ABSTAIN_BELOW = 0.6  # minimum share of question words found in the answer sentence


class ClaimList(BaseModel):
    claims: list[Claim]


class QAAnswer(BaseModel):
    answer: str
    citations: list[Citation] = []


def plan(ctx: AgentContext, request: str) -> ResearchPlan:
    if ctx.llm.offline:
        return DEFAULT_PLAN
    sections = sorted({p.section for p in ctx.doc.pages})
    return ctx.llm.complete_json(
        Prompt("planner"), ResearchPlan, request=request, section_list=", ".join(sections)
    )


def split_question(question: str) -> tuple[str, str | None]:
    m = _SECTION_TAG.search(question)
    if not m or m.group(1) not in SECTIONS:
        return question, None
    return question[: m.start()].strip(), m.group(1)


def answer_offline(ctx: AgentContext, question: str, k: int = 5) -> QAAnswer:
    text, section = split_question(question)
    if stems(text) - ctx.vocabulary:
        return QAAnswer(answer=NOT_DISCLOSED)  # a key term never appears in the document
    hits = ctx.retriever.search(text, ctx.doc.doc_id, k=k, section=section)
    if not hits and section:
        hits = ctx.retriever.search(text, ctx.doc.doc_id, k=k)
    picked = best_sentence(text, [h.chunk for h in hits if h.chunk.chunk_type == "prose"])
    if picked is None or picked[2] < ABSTAIN_BELOW:
        return QAAnswer(answer=NOT_DISCLOSED)
    sentence, chunk, _ = picked
    return QAAnswer(answer=sentence, citations=[citation_for(ctx.doc, sentence, chunk.page_start)])


def answer(ctx: AgentContext, question: str) -> QAAnswer:
    """Follow-up Q&A (FR-16): a cited answer or "Not disclosed in the document"."""
    if ctx.llm.offline:
        return answer_offline(ctx, question)
    hits = ctx.retriever.search(question, ctx.doc.doc_id)
    return ctx.llm.complete_json(
        Prompt("qa"),
        QAAnswer,
        question=question,
        doc_id=ctx.doc.doc_id,
        top5_chunks=format_context([h.chunk for h in hits]),
    )


def run(ctx: AgentContext, questions: list[str]) -> list[Claim]:
    if ctx.llm.offline:
        claims = []
        for i, q in enumerate(questions, start=1):
            a = answer_offline(ctx, q)
            claims.append(
                Claim(
                    id=f"business-{i}",
                    text=a.answer,
                    citations=a.citations,
                    owner_agent="business",
                    section="Business overview",
                )
            )
        return claims
    hits = []
    for q in questions:
        text, section = split_question(q)
        hits += ctx.retriever.search(text, ctx.doc.doc_id, section=section)
    unique = list({h.chunk.id: h.chunk for h in hits}.values())
    out = ctx.llm.complete_json(
        Prompt("business"),
        ClaimList,
        doc_id=ctx.doc.doc_id,
        context=format_context(unique),
        business_questions="\n".join(questions),
    )
    return [
        c.model_copy(
            update={
                "id": f"business-{i}",
                "owner_agent": "business",
                "section": "Business overview",
            }
        )
        for i, c in enumerate(out.claims, start=1)
    ]
