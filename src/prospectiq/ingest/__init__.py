"""Ingestion: PDF -> parsed document -> chunks, cached under data/processed."""

from __future__ import annotations

from pathlib import Path

import polars as pl

from prospectiq.config import get_settings
from prospectiq.ingest.chunk import chunk_document
from prospectiq.ingest.models import Chunk, ParsedDoc
from prospectiq.ingest.parse import parse_pdf


def processed_paths(doc_id: str, out_dir: Path | None = None) -> tuple[Path, Path]:
    out_dir = out_dir or get_settings().processed_dir
    return out_dir / f"{doc_id}.doc.json", out_dir / f"{doc_id}.chunks.parquet"


def ingest_pdf(
    path: Path | str, doc_id: str, out_dir: Path | None = None, force: bool = False
) -> tuple[ParsedDoc, list[Chunk]]:
    """Parse and chunk a PDF once; later calls load the cached result."""
    settings = get_settings()
    doc_path, chunks_path = processed_paths(doc_id, out_dir)
    if doc_path.exists() and chunks_path.exists() and not force:
        return load_processed(doc_id, out_dir)
    doc = parse_pdf(path, doc_id)
    chunks = chunk_document(doc, settings.chunk_tokens, settings.chunk_overlap)
    doc_path.parent.mkdir(parents=True, exist_ok=True)
    doc_path.write_text(doc.model_dump_json())
    pl.DataFrame([c.model_dump() for c in chunks]).write_parquet(chunks_path)
    return doc, chunks


def load_processed(doc_id: str, out_dir: Path | None = None) -> tuple[ParsedDoc, list[Chunk]]:
    doc_path, chunks_path = processed_paths(doc_id, out_dir)
    doc = ParsedDoc.model_validate_json(doc_path.read_text())
    chunks = [Chunk(**row) for row in pl.read_parquet(chunks_path).to_dicts()]
    return doc, chunks


__all__ = ["Chunk", "ParsedDoc", "chunk_document", "ingest_pdf", "load_processed", "parse_pdf"]
