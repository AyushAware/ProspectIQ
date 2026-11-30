"""FastAPI backend.

uv run uvicorn prospectiq.api:app --reload
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, UploadFile
from pydantic import BaseModel

from prospectiq import __version__
from prospectiq.agents import business
from prospectiq.config import get_settings
from prospectiq.graph import ReviewMode
from prospectiq.pipeline import context_for, resume_report, run_report

app = FastAPI(title="ProspectIQ", version=__version__)
_SAFE_ID = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")


def pdf_dirs() -> list[Path]:
    s = get_settings()
    return [s.raw_dir / "uploads", s.raw_dir, s.synthetic_dir]


def find_pdf(doc_id: str) -> Path:
    if not _SAFE_ID.match(doc_id):
        raise HTTPException(400, "invalid doc_id")
    for d in pdf_dirs():
        if (p := d / f"{doc_id}.pdf").exists():
            return p
    raise HTTPException(404, f"document {doc_id} not found")


class ReviewDecision(BaseModel):
    thread_id: str
    reviews: dict[str, str] = {}
    edits: dict[str, str] = {}
    feedback: dict[str, str] = {}


class Question(BaseModel):
    question: str


def _serialize(result: dict[str, Any]) -> dict[str, Any]:
    if "interrupt" in result:
        return {"status": "awaiting_review", **result}
    state = result["state"]
    return {
        "status": "done",
        "thread_id": result["thread_id"],
        "report_md": state.report_md,
        "claims": [c.model_dump() for c in state.claims],
        "red_flags": [c.model_dump() for c in state.red_flags],
        "ratios": state.ratios,
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "llm_provider": get_settings().llm_provider, "version": __version__}


@app.get("/documents")
def documents() -> list[str]:
    return sorted({p.stem for d in pdf_dirs() if d.exists() for p in d.glob("*.pdf")})


@app.post("/documents")
async def upload(file: UploadFile) -> dict[str, str]:
    name = Path(file.filename or "upload.pdf").stem
    doc_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", name)[:80].strip("-") or "upload"
    data = await file.read()
    if not data.startswith(b"%PDF"):
        raise HTTPException(400, "not a PDF")
    target = pdf_dirs()[0] / f"{doc_id}.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {"doc_id": doc_id}


@app.post("/reports/{doc_id}")
def create_report(doc_id: str, review: ReviewMode = "auto") -> dict[str, Any]:
    return _serialize(run_report(find_pdf(doc_id), doc_id, review=review))


@app.post("/reports/{doc_id}/resume")
def resume(doc_id: str, decision: ReviewDecision) -> dict[str, Any]:
    payload = decision.model_dump(exclude={"thread_id"})
    return _serialize(resume_report(find_pdf(doc_id), doc_id, decision.thread_id, payload))


@app.post("/qa/{doc_id}")
def ask(doc_id: str, q: Question) -> dict[str, Any]:
    ctx = context_for(find_pdf(doc_id), doc_id)
    return business.answer(ctx, q.question).model_dump()
