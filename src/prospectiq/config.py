"""Runtime configuration, read from environment variables and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    # Paths
    data_dir: Path = ROOT / "data"
    cache_dir: Path = ROOT / ".cache"

    # LLM. "offline" runs the whole pipeline with deterministic extractors and no API calls.
    llm_provider: Literal["offline", "groq", "gemini", "openai", "ollama"] = "offline"
    llm_model: str = "groq/llama-3.3-70b-versatile"
    llm_judge_model: str = "gemini/gemini-2.5-flash"
    llm_temperature: float = 0.0
    llm_max_retries: int = 2
    groq_api_key: str = ""
    gemini_api_key: str = ""
    openai_api_key: str = ""

    # Retrieval
    embedding_backend: Literal["sentence-transformers", "hashing"] = "sentence-transformers"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_backend: Literal["cross-encoder", "none"] = "cross-encoder"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    chunk_tokens: int = Field(default=400, ge=100, le=480)
    chunk_overlap: float = 0.15
    hybrid_candidates: int = 20
    top_k: int = 5
    qdrant_url: str = ""  # empty = in-process local mode under cache_dir

    # Observability
    mlflow_tracking_uri: str = "http://localhost:5001"
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""

    # Pipeline
    max_rework_retries: int = 2

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def synthetic_dir(self) -> Path:
        return self.data_dir / "synthetic"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def tracing_enabled(self) -> bool:
        return bool(self.langfuse_public_key and self.langfuse_secret_key)


@lru_cache
def get_settings() -> Settings:
    return Settings()
