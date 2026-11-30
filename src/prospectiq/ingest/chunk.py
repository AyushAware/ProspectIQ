"""Section-aware chunking.

Prose: windows of ~`chunk_tokens` tokens with overlap, never crossing a section
boundary. Tables: never split; the full Markdown goes to the LLM, while a short
"table card" (title, unit, section, headers, row labels) is what gets indexed, because
the embedding model and reranker read at most 512 tokens.
"""

from __future__ import annotations

import re

from prospectiq.ingest.models import Chunk, ParsedDoc, ParsedTable

_TOKEN = re.compile(r"\w+|[^\w\s]")
CARD_TOKEN_LIMIT = 450


def count_tokens(text: str) -> int:
    """Approximate WordPiece token count (words and punctuation)."""
    return len(_TOKEN.findall(text))


def _truncate_tokens(text: str, limit: int) -> str:
    words = text.split()
    out: list[str] = []
    for w in words:
        if count_tokens(" ".join([*out, w])) > limit:
            break
        out.append(w)
    return " ".join(out)


def table_card(table: ParsedTable, section: str) -> str:
    row_labels = "; ".join(r[0] for r in table.rows if r and r[0])
    parts = [
        f"Table: {table.title}" if table.title else "Table",
        f"Section: {section}",
        f"Unit: {table.caption or table.unit or 'not stated'}",
        f"Columns: {', '.join(h for h in table.header if h)}",
        f"Rows: {row_labels}",
    ]
    return _truncate_tokens("\n".join(parts), CARD_TOKEN_LIMIT)


def chunk_document(doc: ParsedDoc, chunk_tokens: int = 400, overlap: float = 0.15) -> list[Chunk]:
    chunks: list[Chunk] = []

    # Prose: words tagged with their page, grouped into runs of one section.
    # Each word carries its page; the last word of a block keeps a newline so sentence
    # splitting never joins a heading or caption to the text after it.
    runs: list[tuple[str, list[tuple[str, int]]]] = []
    for block in doc.blocks:
        section = doc.section_of(block.page)
        words = [(w, block.page) for w in block.text.split()]
        if words:
            words[-1] = (words[-1][0] + "\n", block.page)
        if runs and runs[-1][0] == section:
            runs[-1][1].extend(words)
        else:
            runs.append((section, words))

    step_tokens = max(1, int(chunk_tokens * (1 - overlap)))
    for section, words in runs:
        start = 0
        while start < len(words):
            end, tokens = start, 0
            while end < len(words) and tokens + count_tokens(words[end][0]) <= chunk_tokens:
                tokens += count_tokens(words[end][0])
                end += 1
            end = max(end, start + 1)
            window = words[start:end]
            text = " ".join(w for w, _ in window).replace("\n ", "\n").strip()
            p0, p1 = window[0][1], window[-1][1]
            chunks.append(
                Chunk(
                    id=f"{doc.doc_id}:p{p0}:{len(chunks)}",
                    doc_id=doc.doc_id,
                    section=section,
                    chunk_type="prose",
                    page_start=p0,
                    page_end=p1,
                    printed_page_start=doc.pages[p0 - 1].printed_label,
                    text=text,
                    index_text=text,
                )
            )
            if end >= len(words):
                break
            # advance by step_tokens worth of words so consecutive chunks overlap
            advanced, nxt = 0, start
            while nxt < end and advanced < step_tokens:
                advanced += count_tokens(words[nxt][0])
                nxt += 1
            start = max(nxt, start + 1)

    for table in doc.tables:
        section = doc.section_of(table.page)
        heading = "\n".join(x for x in (table.title, table.caption) if x)
        chunks.append(
            Chunk(
                id=f"{doc.doc_id}:t{table.page}:{len(chunks)}",
                doc_id=doc.doc_id,
                section=section,
                chunk_type="table",
                page_start=table.page,
                page_end=table.page,
                printed_page_start=doc.pages[table.page - 1].printed_label,
                unit=table.unit,
                text=f"{heading}\n\n{table.to_markdown()}".strip(),
                index_text=table_card(table, section),
            )
        )
    return chunks
