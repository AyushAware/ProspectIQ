# ProspectIQ

AI-powered IPO research and intelligence platform. ProspectIQ reads an Indian IPO prospectus (SEBI DRHP/RHP) and produces a due-diligence report in which every claim cites a page, verified against the source before it reaches the report.

> Status: environment set up; pipeline not built yet. The design lives in the PRD.

## Stack

Python 3.12 (uv) · LangGraph · LiteLLM (Groq / Gemini free tiers) · PyMuPDF, pdfplumber, Docling · bge-small + BM25 + cross-encoder reranker on Qdrant · Pydantic v2 · Langfuse (self-hosted) · MLflow · FastAPI + Streamlit.

## Local setup

Prerequisites (macOS): Homebrew, then `brew install uv colima docker docker-compose docker-buildx`.

```bash
colima start --cpu 6 --memory 12 --disk 80 --vm-type vz   # Docker runtime
uv sync                                                    # Python 3.12 env in .venv
scripts/gen_env.sh                                         # .env with random secrets
docker compose up -d                                       # Qdrant, MLflow, Langfuse
```

Then add `GROQ_API_KEY` and/or `GEMINI_API_KEY` to `.env`.

| Service | URL | Login |
| --- | --- | --- |
| Langfuse | http://localhost:3000 | `LANGFUSE_ADMIN_EMAIL` / `LANGFUSE_ADMIN_PASSWORD` from `.env` |
| MLflow | http://localhost:5001 | none |
| Qdrant | http://localhost:6333/dashboard | none |

All ports bind to 127.0.0.1. Stop with `docker compose down` (add `-v` to wipe data).

## Disclaimer

Reports summarize the prospectus and are not investment advice.
