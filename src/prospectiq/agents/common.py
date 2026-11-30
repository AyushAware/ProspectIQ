"""Helpers shared by the agents: text normalization, quote location, sentence picking."""

from __future__ import annotations

import re
from dataclasses import dataclass

from prospectiq.config import Settings, get_settings
from prospectiq.ingest.models import Chunk, ParsedDoc
from prospectiq.llm import LLMClient
from prospectiq.retrieval import Retriever, tokenize
from prospectiq.schemas import Citation
from prospectiq.units import parse_amount

NOT_DISCLOSED = "Not disclosed in the document"
_WS = re.compile(r"\s+")
_NUMBER = re.compile(r"\(?-?\d[\d,]*(?:\.\d+)?\)?%?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])")


@dataclass
class AgentContext:
    doc: ParsedDoc
    chunks: list[Chunk]
    retriever: Retriever
    llm: LLMClient
    settings: Settings
    _vocab: set[str] | None = None

    @property
    def vocabulary(self) -> set[str]:
        """Stems of every word in the document (cached)."""
        if self._vocab is None:
            self._vocab = stems(" ".join(c.text for c in self.chunks))
        return self._vocab

    @classmethod
    def build(cls, doc, chunks, retriever=None, llm=None, settings=None) -> AgentContext:
        settings = settings or get_settings()
        if retriever is None:
            retriever = Retriever(settings)
            retriever.add(chunks)
        return cls(doc, chunks, retriever, llm or LLMClient(settings), settings)


def norm(text: str) -> str:
    text = text.replace("­", "").replace("’", "'").replace("“", '"').replace("”", '"')
    text = re.sub(r"(\w)-\s+(\w)", r"\1\2", text)  # join words hyphenated at line breaks
    return _WS.sub(" ", text).strip()


def numbers_in(text: str) -> set[float]:
    """All numbers in a text, parsed ("1,24,350.50" -> 124350.5); years included."""
    out = set()
    for m in _NUMBER.finditer(text):
        token = m.group(0).rstrip("%")
        if token.count("(") != token.count(")"):
            token = token.strip("()")
        value = parse_amount(token)
        if value is not None:
            out.add(round(value, 4))
    return out


def quote_on_page(doc: ParsedDoc, page: int, quote: str) -> bool:
    if not 1 <= page <= len(doc.pages):
        return False
    return norm(quote) in norm(doc.page_text(page))


def locate_quote(doc: ParsedDoc, quote: str) -> int | None:
    target = norm(quote)
    for p in doc.pages:
        if target in norm(p.text):
            return p.page
    return None


def citation_for(doc: ParsedDoc, quote: str, fallback_page: int) -> Citation:
    quote = norm(quote)[:300]
    page = locate_quote(doc, quote) or fallback_page
    return Citation(
        doc_id=doc.doc_id,
        page=page,
        printed_page=doc.pages[page - 1].printed_label,
        quote=quote,
    )


_LEADING_HEADING = re.compile(r"^(?:[\divx]{1,4}\s+)?(?:[A-Z][A-Z'&\-]+\s+){1,12}(?=[A-Z][a-z])")
_QUESTION_WORDS = frozenset(
    "how does do did what which who whom when where why there any each much many share "
    "company s value came come percentage percent size name amount number figure".split()
)


def sentences(text: str) -> list[str]:
    """Sentences within each line/block; a block boundary always ends a sentence."""
    out = []
    for line in text.split("\n"):
        for sent in _SENTENCE.split(norm(line)):
            sent = _LEADING_HEADING.sub("", sent.strip())  # drop a section heading run-in
            if len(sent) > 20:
                out.append(sent)
    return out


_QUANTITY = re.compile(r"how (many|much)|what (share|percentage|size|value|amount)|\bsize\b", re.I)


def stems(text: str) -> set[str]:
    """Crude stems so "utilised" matches "utilise" and "employees" matches "employee"."""
    return {w[:6] for w in tokenize(text) if w not in _QUESTION_WORDS}


def best_sentence(question: str, chunks: list[Chunk]) -> tuple[str, Chunk, float] | None:
    """Sentence with the highest share of the question's content words."""
    q = stems(question)
    if not q:
        return None
    wants_number = bool(_QUANTITY.search(question))
    best = None
    for rank, chunk in enumerate(chunks):
        for sent in sentences(chunk.text):
            words = stems(sent)
            overlap = len(q & words) / len(q)
            bonus = 0.05 if wants_number and numbers_in(sent) else 0.0
            density = len(q & words) / max(len(words), 1)  # favour focused sentences
            score = overlap + bonus + 0.1 * density - 0.002 * rank
            if best is None or score > best[2]:
                best = (sent, chunk, score)
    return best


def format_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(
        f'<context page="{c.page_start}" section="{c.section}">\n{c.text}\n</context>'
        for c in chunks
    )
