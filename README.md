# ProspectIQ

AI-powered IPO research and intelligence platform. ProspectIQ reads an Indian IPO prospectus (SEBI DRHP/RHP) and produces a due-diligence report in which every claim cites a page and is checked against that page before it reaches the report.

It runs end to end **without any API key**: the default `offline` mode uses deterministic table parsing, hybrid retrieval and rule-based checks. Switching to Groq, Gemini, OpenAI or Ollama is a one-line config change.

## What it does

- Parses a DRHP into page-tagged text and tables, maps headings to the SEBI section list, and normalizes lakh/million/crore to ₹ crore.
- Extracts three years of restated financials (plus any stub period) with the source page of every value; ratios are computed in code, never by the LLM.
- Ranks the top risks, summarizes litigation, and raises rule-based red flags (promoter pledge, negative operating cash flow, related-party transactions, contingent liabilities, auditor remarks, 5x jumps).
- Verifies every claim: the quote must appear on the cited page, and numbers must match. Failed claims go through a rework loop (max 2 retries), then are listed for manual review.
- Pauses for human review (approve / edit / reject per section) and resumes from a SQLite checkpoint.
- Answers follow-up questions with a cited sentence, or "Not disclosed in the document".

## Architecture

```text
PDF ─▶ parse (PyMuPDF + pdfplumber) ─▶ sections ─▶ chunks ─▶ BM25 + bge-small (Qdrant) ─▶ RRF ─▶ cross-encoder
                                                                    │
LangGraph:  plan ─▶ business ┐                                      │ top-5 context
                 ─▶ financial├─▶ verify ─▶ rework (≤2) ─▶ verify ─▶ human_review (interrupt) ─▶ write
                 ─▶ risk     ┘     ▲ quotes on page, numbers in quote, values on page, conflicts, red flags
```

Observability: every node is a Langfuse span (self-hosted); every eval run is an MLflow run with params, metrics and per-item CSVs.

## Quick start

Prerequisites (macOS): Homebrew, then `brew install uv colima docker docker-compose docker-buildx`.

```bash
uv sync                                     # Python 3.12 env in .venv
uv run python -m eval.synth.build --n 25    # synthetic DRHP-style PDFs in data/synthetic
uv run streamlit run app/streamlit_app.py   # demo UI at http://localhost:8501
```

Command line and API:

```bash
uv run prospectiq report data/synthetic/synth-1000.pdf
uv run prospectiq ask data/synthetic/synth-1000.pdf "Who are the promoters of the company?"
uv run uvicorn prospectiq.api:app --reload  # POST /reports/{doc_id}, /reports/{doc_id}/resume, /qa/{doc_id}
```

### Local services (Langfuse, MLflow, Qdrant)

```bash
colima start --cpu 6 --memory 12 --disk 80 --vm-type vz
scripts/gen_env.sh          # .env with random secrets
docker compose up -d
```

| Service | URL | Login |
| --- | --- | --- |
| Langfuse | http://localhost:3000 | `LANGFUSE_ADMIN_EMAIL` / `LANGFUSE_ADMIN_PASSWORD` from `.env` |
| MLflow | http://localhost:5001 | none |
| Qdrant | http://localhost:6333/dashboard | none |

All ports bind to 127.0.0.1. With `QDRANT_URL` empty, Qdrant runs in-process instead.

### Using an LLM (optional)

Set in `.env`, for example:

```bash
LLM_PROVIDER=groq
LLM_MODEL=groq/llama-3.3-70b-versatile
GROQ_API_KEY=...
```

Responses are cached on disk under `.cache/llm`, so reruns cost nothing. Prompts live in `prompts/*.md` and each eval run records their versions.

### Real filings

Add rows to `data/manifest.csv` (doc_id, company, filing_type, filing_date, sector, page_count, source_url) from sebi.gov.in, then:

```bash
uv run python -m prospectiq.ingest.download   # 2 s between requests, never re-downloads
```

## Evaluation

Golden datasets are synthetic, with labels known by construction, so nothing is hand-labelled: questions are written from sentences placed on known pages, every value is exactly what the renderer printed, and claims are perturbed (a number changed by 10–50%) or cited to the wrong section. The last 5 of 25 documents are held out.

```bash
uv run python -m eval.synth.golden                       # rebuild golden files (committed)
uv run python -m eval.run_eval --suite all --ablation    # logs to MLflow
uv run python -m eval.run_eval --suite retrieval --ci    # fast CI subset, no downloads
```

Results on the synthetic corpus (offline mode, bge-small + MiniLM cross-encoder on CPU):

| Metric | Value | Measured on |
| --- | --- | --- |
| Recall@5 / MRR, dense only | 0.889 / 0.836 | 180 questions |
| Recall@5 / MRR, BM25 only | 1.000 / 0.962 | 180 questions |
| Recall@5 / MRR, hybrid (RRF) | 1.000 / 0.954 | 180 questions |
| Recall@5 / MRR, hybrid + reranker | 1.000 / 0.994 | 180 questions |
| Extraction precision / recall | 1.000 / 1.000 | 664 fields |
| Hallucination rate (extraction) | 0.000 | 21 undisclosed fields |
| Verifier agreement | 1.000 | 300 claims |
| Q&A accuracy / valid citations | 0.944 / 0.950 | 180 questions |
| Abstention accuracy | 1.000 | 20 unanswerable questions |
| Draft citation faithfulness | 1.000 | 5 reports |
| Report latency p50 / p95 | 0.8 s / 1.0 s | 5 reports, models already loaded |

These are upper bounds: rendered PDFs are cleaner than real filings, and the offline extractors were developed against the same generator. Real DRHPs (multi-page tables, merged cells, varied wording) will score lower; measuring them is the next step.

## Project layout

```text
src/prospectiq/   ingest/ retrieval/ agents/ graph.py pipeline.py schemas.py ratios.py units.py red_flags.py llm.py api.py cli.py
eval/             synth/ (generator, golden builder) metrics.py run_eval.py golden_*.{jsonl,csv}
prompts/          one versioned prompt per agent
app/              Streamlit demo
tests/            pytest (106 tests, 82% coverage)
```

## Disclaimer

Reports summarize the prospectus and are not investment advice.
