"""Data models for parsed documents and chunks."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from prospectiq.schemas import Unit


class TextBlock(BaseModel):
    page: int  # 1-based PDF page index
    text: str
    bbox: tuple[float, float, float, float]


class ParsedTable(BaseModel):
    page: int
    title: str  # e.g. "Restated Consolidated Statement of Profit and Loss"
    caption: str  # text just above the table, usually carries the unit
    unit: Unit | None
    header: list[str]
    rows: list[list[str]]

    def to_markdown(self) -> str:
        def clean(cell: str) -> str:
            return " ".join(cell.split()).replace("|", "/")

        lines = [
            "| " + " | ".join(clean(h) for h in self.header) + " |",
            "| " + " | ".join("---" for _ in self.header) + " |",
        ]
        lines += ["| " + " | ".join(clean(c) for c in row) + " |" for row in self.rows]
        return "\n".join(lines)


class PageInfo(BaseModel):
    page: int
    printed_label: str | None
    section: str
    text: str


class ParsedDoc(BaseModel):
    doc_id: str
    source: str
    pages: list[PageInfo]
    blocks: list[TextBlock]
    tables: list[ParsedTable]

    def page_text(self, page: int) -> str:
        return self.pages[page - 1].text

    def section_of(self, page: int) -> str:
        return self.pages[page - 1].section


class Chunk(BaseModel):
    id: str
    doc_id: str
    section: str
    chunk_type: Literal["prose", "table"]
    page_start: int
    page_end: int
    printed_page_start: str | None
    unit: Unit | None = None
    text: str  # what the LLM reads (full table Markdown for tables)
    index_text: str  # what gets embedded and BM25-indexed (a short table card for tables)
