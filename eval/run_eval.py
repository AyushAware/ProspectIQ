"""Run the evaluation suites and log one MLflow run per suite/configuration.

    uv run python -m eval.run_eval --suite all
    uv run python -m eval.run_eval --suite retrieval --ablation       # dense/bm25/hybrid/+rerank
    uv run python -m eval.run_eval --suite retrieval --ci             # CI: hashing, 20 questions

Exit code is non-zero when a --fail-under threshold is missed.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from eval import metrics
from eval.synth.golden import EVAL_DIR, ensure_corpus, read_jsonl
from prospectiq.agents import business, financial, risk, verifier
from prospectiq.agents.common import NOT_DISCLOSED, AgentContext, quote_on_page
from prospectiq.config import Settings, get_settings
from prospectiq.ingest import ingest_pdf
from prospectiq.llm import PROMPTS_DIR, Prompt
from prospectiq.pipeline import run_report
from prospectiq.retrieval import Retriever
from prospectiq.schemas import Citation, Claim
from prospectiq.units import statements_in_crore

logging.getLogger("prospectiq").setLevel(logging.WARNING)
SUITES = ("retrieval", "extraction", "verifier", "qa", "reports")


class Corpus:
    """Synthetic PDFs, parsed once, indexed once per retrieval configuration."""

    def __init__(self, settings: Settings, doc_ids: set[str] | None = None):
        self.settings = settings
        truths = ensure_corpus(settings.synthetic_dir)
        self.truths = {t["doc_id"]: t for t in truths if not doc_ids or t["doc_id"] in doc_ids}
        self.parsed = {
            d: ingest_pdf(settings.synthetic_dir / f"{d}.pdf", d, settings.processed_dir)
            for d in self.truths
        }
        self._retriever: Retriever | None = None

    @property
    def retriever(self) -> Retriever:
        if self._retriever is None:
            self._retriever = Retriever(self.settings, collection="eval")
            for _, chunks in self.parsed.values():
                self._retriever.add(chunks)
        return self._retriever

    def ctx(self, doc_id: str) -> AgentContext:
        doc, chunks = self.parsed[doc_id]
        return AgentContext.build(doc, chunks, retriever=self.retriever, settings=self.settings)


def _filter(rows: list[dict], split: str, limit: int | None) -> list[dict]:
    rows = [r for r in rows if split == "all" or r["split"] == split]
    return rows[:limit] if limit else rows


def eval_retrieval(corpus: Corpus, rows: list[dict], mode: str) -> tuple[dict, list[dict]]:
    answerable = [r for r in rows if r["answerable"]]
    ranks, details, latencies = [], [], []
    for r in answerable:
        t0 = time.perf_counter()
        hits = corpus.retriever.search(r["question"], r["doc_id"], k=5, mode=mode)
        latencies.append(time.perf_counter() - t0)
        rank = metrics.page_hit(
            [(h.chunk.page_start, h.chunk.page_end) for h in hits], r["answer_pages"]
        )
        ranks.append(rank)
        details.append(
            {
                "id": r["id"],
                "question": r["question"],
                "rank": rank,
                "top_pages": [h.chunk.page_start for h in hits],
            }
        )
    return {
        "recall_at_5": metrics.recall_at_k(ranks, 5),
        "mrr": metrics.mrr(ranks),
        "retrieval_p50_ms": 1000 * metrics.percentile(latencies, 0.5),
        "n_questions": len(answerable),
    }, details


def eval_extraction(corpus: Corpus, rows: list[dict]) -> tuple[dict, list[dict]]:
    predictions: dict[str, Any] = {}
    for doc_id in {r["doc_id"] for r in rows}:
        fs = financial.run(corpus.ctx(doc_id))
        predictions[doc_id] = (
            {y.period_label: y for y in statements_in_crore(fs).years} if fs else {}
        )
    pairs, details = [], []
    for r in rows:
        year = predictions[r["doc_id"]].get(r["fiscal_year"])
        value = getattr(year, r["field"]) if year else None
        pred = value.amount if value else None
        true = float(r["value_crore"]) if r["value_crore"] not in ("", None) else None
        pairs.append((pred, true))
        details.append(
            {
                **r,
                "predicted": pred,
                "page_ok": (value.page if value else None)
                == (int(r["page"]) if r["page"] else None),
            }
        )
    scores = metrics.extraction_scores(pairs)
    scores["page_accuracy"] = sum(d["page_ok"] for d in details) / len(details)
    scores["n_fields"] = len(rows)
    return scores, details


def eval_verifier(corpus: Corpus, rows: list[dict]) -> tuple[dict, list[dict]]:
    predicted, gold, details = [], [], []
    for i, r in enumerate(rows):
        ctx = corpus.ctx(r["doc_id"])
        claim = Claim(
            id=f"g{i}",
            text=r["claim"],
            owner_agent="business",
            citations=[Citation(doc_id=r["doc_id"], page=r["cited_page"], quote=r["quote"])],
        )
        status, note = verifier.check_claim(ctx, claim)
        predicted.append(status)
        gold.append(r["label"])
        details.append({**r, "predicted": status, "note": note})
    scores = metrics.agreement(predicted, gold)
    return {"verifier_" + k: v for k, v in scores.items()} | {"n_claims": len(rows)}, details


def eval_qa(corpus: Corpus, rows: list[dict]) -> tuple[dict, list[dict]]:
    correct = cited_ok = abstain_ok = 0
    answerable = [r for r in rows if r["answerable"]]
    unanswerable = [r for r in rows if not r["answerable"]]
    details = []
    for r in rows:
        ctx = corpus.ctx(r["doc_id"])
        a = business.answer(ctx, r["question"])
        abstained = a.answer.startswith(NOT_DISCLOSED)
        if r["answerable"]:
            ok = not abstained and str(r["answer"]).lower() in a.answer.lower()
            correct += ok
            cited_ok += bool(a.citations) and quote_on_page(
                ctx.doc, a.citations[0].page, a.citations[0].quote
            )
        else:
            abstain_ok += abstained
        details.append(
            {
                "id": r["id"],
                "question": r["question"],
                "answer": a.answer,
                "gold": r["answer"],
                "abstained": abstained,
            }
        )
    return {
        "qa_accuracy": correct / len(answerable) if answerable else 0.0,
        "qa_citation_valid": cited_ok / len(answerable) if answerable else 0.0,
        "abstention_accuracy": abstain_ok / len(unanswerable) if unanswerable else 0.0,
        "qa_hallucination_rate": 1 - abstain_ok / len(unanswerable) if unanswerable else 0.0,
    }, details


def eval_reports(corpus: Corpus, doc_ids: list[str]) -> tuple[dict, list[dict]]:
    """Draft-claim citation faithfulness (code check, before the verifier) and latency."""
    latencies, details = [], []
    draft_ok = draft_total = 0
    supported_final = final_total = 0
    for doc_id in doc_ids:
        ctx = corpus.ctx(doc_id)
        draft = business.run(ctx, business.DEFAULT_PLAN.business_questions) + risk.run(ctx)[1]
        for c in draft:
            if c.citations:
                draft_total += 1
                draft_ok += all(quote_on_page(ctx.doc, x.page, x.quote) for x in c.citations)
        t0 = time.perf_counter()
        state = run_report(
            corpus.settings.synthetic_dir / f"{doc_id}.pdf",
            doc_id,
            settings=corpus.settings,
            thread_id=f"eval:{doc_id}:{time.time()}",
        )["state"]
        latencies.append(time.perf_counter() - t0)
        final_total += len(state.claims)
        supported_final += sum(c.status == "supported" for c in state.claims)
        details.append(
            {
                "doc_id": doc_id,
                "seconds": round(latencies[-1], 2),
                "claims": len(state.claims),
                "red_flags": len(state.red_flags),
            }
        )
    return {
        "citation_faithfulness": draft_ok / draft_total if draft_total else 0.0,
        "final_claims_supported": supported_final / final_total if final_total else 0.0,
        "report_p50_s": metrics.percentile(latencies, 0.5),
        "report_p95_s": metrics.percentile(latencies, 0.95),
        "n_reports": len(doc_ids),
    }, details


def prompt_versions() -> dict[str, str]:
    return {f"prompt_{p.stem}": Prompt(p.stem).version for p in sorted(PROMPTS_DIR.glob("*.md"))}


def log_run(name: str, params: dict, scores: dict, details: list[dict], use_mlflow: bool) -> None:
    print(f"\n== {name}")
    for k, v in scores.items():
        print(f"  {k:28s} {v:.4f}" if isinstance(v, float) else f"  {k:28s} {v}")
    if not use_mlflow:
        return
    import mlflow

    s = get_settings()
    mlflow.set_tracking_uri(s.mlflow_tracking_uri)
    mlflow.set_experiment("prospectiq-eval")
    with mlflow.start_run(run_name=name):
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in scores.items()})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / f"{name}.csv"
            if details:
                with path.open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(details[0]))
                    writer.writeheader()
                    writer.writerows(
                        {
                            k: json.dumps(v) if isinstance(v, list | dict) else v
                            for k, v in d.items()
                        }
                        for d in details
                    )
                mlflow.log_artifact(str(path))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--suite", choices=[*SUITES, "all"], default="all")
    ap.add_argument("--split", choices=["tune", "test", "all"], default="all")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument(
        "--mode", default="hybrid_rerank", choices=["dense", "bm25", "hybrid", "hybrid_rerank"]
    )
    ap.add_argument("--ablation", action="store_true", help="retrieval: run all four modes")
    ap.add_argument("--reports", type=int, default=5, help="number of end-to-end reports")
    ap.add_argument(
        "--ci", action="store_true", help="hashing embedder, no reranker, no MLflow, 20 questions"
    )
    ap.add_argument("--no-mlflow", action="store_true")
    ap.add_argument(
        "--fail-under",
        action="append",
        default=[],
        help="metric=threshold, e.g. recall_at_5=0.8 (repeatable)",
    )
    args = ap.parse_args(argv)

    base = get_settings()
    overrides: dict[str, Any] = {"qdrant_url": ""}
    if args.ci:
        overrides |= {"embedding_backend": "hashing", "reranker_backend": "none"}
        args.limit = args.limit or 20
        args.no_mlflow = True
    settings = base.model_copy(update=overrides)
    suites = SUITES if args.suite == "all" else (args.suite,)
    params = {
        "embedding_model": settings.embedding_model
        if settings.embedding_backend != "hashing"
        else "hashing",
        "reranker": settings.reranker_model if settings.reranker_backend != "none" else "none",
        "chunk_tokens": settings.chunk_tokens,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model if settings.llm_provider != "offline" else "offline",
        "split": args.split,
        **prompt_versions(),
    }

    retrieval_rows = _filter(
        read_jsonl(EVAL_DIR / "golden_retrieval.jsonl"), args.split, args.limit
    )
    with (EVAL_DIR / "golden_extraction.csv").open() as f:
        extraction = _filter(list(csv.DictReader(f)), args.split, args.limit)
    claims = _filter(read_jsonl(EVAL_DIR / "golden_claims.jsonl"), args.split, args.limit)
    needed = {r["doc_id"] for r in retrieval_rows} if suites == ("retrieval",) else None
    corpus = Corpus(settings, needed)

    results: dict[str, float] = {}
    for suite in suites:
        if suite == "retrieval":
            modes = ["dense", "bm25", "hybrid", "hybrid_rerank"] if args.ablation else [args.mode]
            for mode in modes:
                if mode == "hybrid_rerank" and corpus.retriever.reranker is None:
                    mode = "hybrid"
                scores, details = eval_retrieval(corpus, retrieval_rows, mode)
                log_run(
                    f"retrieval-{mode}",
                    params | {"mode": mode},
                    scores,
                    details,
                    not args.no_mlflow,
                )
                results |= scores
        elif suite == "extraction":
            scores, details = eval_extraction(corpus, extraction)
            log_run("extraction", params, scores, details, not args.no_mlflow)
            results |= scores
        elif suite == "verifier":
            scores, details = eval_verifier(corpus, claims)
            log_run("verifier", params, scores, details, not args.no_mlflow)
            results |= scores
        elif suite == "qa":
            scores, details = eval_qa(corpus, retrieval_rows)
            log_run("qa", params, scores, details, not args.no_mlflow)
            results |= scores
        elif suite == "reports":
            doc_ids = sorted(corpus.truths)[-args.reports :]
            scores, details = eval_reports(corpus, doc_ids)
            log_run("reports", params, scores, details, not args.no_mlflow)
            results |= scores

    failed = []
    for spec in args.fail_under:
        name, threshold = spec.split("=")
        if results.get(name, 0.0) < float(threshold):
            failed.append(f"{name}={results.get(name, 0.0):.3f} < {threshold}")
    if failed:
        print("\nFAILED: " + "; ".join(failed))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
