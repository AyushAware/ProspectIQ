"""ProspectIQ demo UI.

uv run streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import re
import uuid
from pathlib import Path

import streamlit as st

from prospectiq.agents import business
from prospectiq.agents.common import NOT_DISCLOSED
from prospectiq.config import get_settings
from prospectiq.pipeline import context_for, resume_report, run_report

STATUS_ICON = {"supported": "✅", "unsupported": "⚠️", "contradicted": "❌", "pending": "…"}

st.set_page_config(page_title="ProspectIQ", page_icon="📑", layout="wide")
settings = get_settings()


def pdf_dirs() -> list[Path]:
    return [settings.raw_dir / "uploads", settings.raw_dir, settings.synthetic_dir]


def available_docs() -> dict[str, Path]:
    docs: dict[str, Path] = {}
    for d in pdf_dirs():
        if d.exists():
            for p in sorted(d.glob("*.pdf")):
                docs.setdefault(p.stem, p)
    return docs


st.title("ProspectIQ")
st.caption(
    "Cited due-diligence reports for Indian IPO prospectuses (SEBI DRHP/RHP). "
    "Every claim is checked against its page before it reaches the report."
)

with st.sidebar:
    st.subheader("Document")
    uploaded = st.file_uploader("Upload a DRHP/RHP PDF", type=["pdf"])
    if uploaded is not None:
        doc_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(uploaded.name).stem)[:80] or "upload"
        target = pdf_dirs()[0] / f"{doc_id}.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(uploaded.getvalue())
    docs = available_docs()
    if not docs:
        st.info("No PDFs yet. Upload one, or run `python -m eval.synth.build` for samples.")
        st.stop()
    doc_id = st.selectbox("Choose a filing", list(docs))
    pdf_path = docs[doc_id]
    st.caption(
        f"LLM provider: `{settings.llm_provider}`"
        + (" (deterministic, no API calls)" if settings.llm_provider == "offline" else "")
    )

state = st.session_state
if state.get("doc_id") != doc_id:
    state.clear()
    state.doc_id = doc_id

tab_report, tab_qa = st.tabs(["Report", "Ask a question"])

with tab_report:
    if st.button("Generate draft", type="primary"):
        with st.spinner("Parsing, retrieving, extracting and verifying..."):
            thread = f"{doc_id}:{uuid.uuid4().hex[:8]}"
            result = run_report(pdf_path, doc_id, review="interactive", thread_id=thread)
        state.thread_id = result["thread_id"]
        state.review = result.get("interrupt")
        state.final = result.get("state")

    if state.get("review") and not state.get("final"):
        payload = state.review
        st.subheader("Review the draft")
        st.caption(
            "Approve, edit or reject each section. Edited claims go back through the "
            "verifier before the report is written."
        )
        decisions, edits = {}, {}
        claims = payload["claims"] + payload["red_flags"]
        for section in payload["sections"]:
            with st.expander(section, expanded=section != "Financial performance"):
                decisions[section] = st.radio(
                    "Decision",
                    ["approved", "edited", "rejected"],
                    horizontal=True,
                    key=f"decision:{section}",
                )
                for c in [c for c in claims if c["section"] == section]:
                    pages = ", ".join(str(x["page"]) for x in c["citations"]) or "-"
                    label = f"{STATUS_ICON.get(c['status'], '')} {c['id']} (p. {pages})"
                    if decisions[section] == "edited" and c["owner_agent"] != "red_flags":
                        new = st.text_area(label, c["text"], key=f"edit:{c['id']}")
                        if new != c["text"]:
                            edits[c["id"]] = new
                    else:
                        st.markdown(f"**{label}**  \n{c['text']}")
                        if c.get("verifier_note") and c["status"] != "supported":
                            st.caption(c["verifier_note"])
        if st.button("Finalize report", type="primary"):
            with st.spinner("Re-verifying edits and writing the report..."):
                done = resume_report(
                    pdf_path, doc_id, state.thread_id, {"reviews": decisions, "edits": edits}
                )
            state.final = done.get("state")
            st.rerun()  # hide the review panel once the report exists

    if state.get("final"):
        report = state.final.report_md or ""
        st.download_button("Download Markdown", report, file_name=f"{doc_id}-report.md")
        st.markdown(report)

with tab_qa:
    question = st.text_input(
        "Question", placeholder="What percentage of promoter shares is pledged?"
    )
    if question:
        with st.spinner("Searching the document..."):
            answer = business.answer(context_for(pdf_path, doc_id), question)
        if answer.answer.startswith(NOT_DISCLOSED):
            st.warning(answer.answer)
        else:
            st.success(answer.answer)
            for c in answer.citations:
                printed = f" (printed page {c.printed_page})" if c.printed_page else ""
                st.caption(f"Source: PDF page {c.page}{printed}: “{c.quote}”")
