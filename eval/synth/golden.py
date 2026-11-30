"""Build the three golden datasets from synthetic ground truth. No manual labels.

    uv run python -m eval.synth.golden

Labels are known by construction:
- retrieval: each question comes from a sentence placed on a known page; unanswerable
  questions ask about items the generator never wrote (or masked, e.g. undisclosed EBITDA);
- extraction: every value is exactly what the renderer printed, on the page it printed it;
- claims: supported = the sentence itself; contradicted = the same sentence with a number
  changed by 10-50%; unsupported = the sentence cited to a page in another section.
"""

from __future__ import annotations

import csv
import json
import random
import re
from pathlib import Path

from eval.synth.company import generate_company
from eval.synth.render import build
from prospectiq.config import ROOT, get_settings

EVAL_DIR = ROOT / "eval"
FIRST_SEED, N_DOCS, N_TEST = 1000, 25, 5  # the last N_TEST docs are held out
ABSENT_TOPICS = [
    "What is the company's dividend policy?",
    "What is the company's market share in India?",
    "Who is the chief financial officer of the company?",
    "What is the price band for the offer?",
    "Which credit rating agency has rated the company's debt?",
    "How many manufacturing plants does the company operate abroad?",
    "What was the company's research and development expenditure?",
    "What is the name of the registrar to the offer?",
]
_PCT_OR_NUM = re.compile(r"\d[\d,]*(?:\.\d+)?")


def doc_ids() -> list[str]:
    return [f"synth-{s:04d}" for s in range(FIRST_SEED, FIRST_SEED + N_DOCS)]


def split_of(doc_id: str) -> str:
    return "test" if doc_id in doc_ids()[-N_TEST:] else "tune"


def ensure_corpus(out_dir: Path) -> list[dict]:
    truths = []
    for seed in range(FIRST_SEED, FIRST_SEED + N_DOCS):
        truth_path = out_dir / f"synth-{seed:04d}.truth.json"
        if not truth_path.exists() or not truth_path.with_suffix("").with_suffix(".pdf").exists():
            build(generate_company(seed), out_dir)
        truths.append(json.loads(truth_path.read_text()))
    return truths


def retrieval_rows(
    truths: list[dict], rng: random.Random, n_answerable: int = 180, n_unanswerable: int = 20
) -> list[dict]:
    answerable = [
        {
            "id": f"{t['doc_id']}:{f['id']}",
            "doc_id": t["doc_id"],
            "question": f["question"],
            "answer": f["answer"],
            "answer_pages": [f["page"]],
            "section": f["section"],
            "answerable": True,
            "split": split_of(t["doc_id"]),
        }
        for t in truths
        for f in t["facts"]
    ]
    rng.shuffle(answerable)
    unanswerable = []
    for t in truths:
        ebitda_missing = all(
            x["printed_amount"] is None for x in t["fields"] if x["field"] == "ebitda"
        )
        if ebitda_missing:
            unanswerable.append(("What was EBITDA in Fiscal 2025?", t))
        unanswerable += [(q, t) for q in rng.sample(ABSENT_TOPICS, 2)]
    rng.shuffle(unanswerable)
    unanswerable_rows = [
        {
            "id": f"{t['doc_id']}:absent-{i}",
            "doc_id": t["doc_id"],
            "question": q,
            "answer": None,
            "answer_pages": [],
            "section": None,
            "answerable": False,
            "split": split_of(t["doc_id"]),
        }
        for i, (q, t) in enumerate(unanswerable[:n_unanswerable])
    ]
    return sorted(answerable[:n_answerable] + unanswerable_rows, key=lambda r: r["id"])


def extraction_rows(truths: list[dict]) -> list[dict]:
    return [
        {
            "doc_id": t["doc_id"],
            "source": "synthetic",
            "split": split_of(t["doc_id"]),
            "fiscal_year": x["period"],
            "period_months": x["period_months"],
            "field": x["field"],
            "value_crore": x["value_crore"],
            "page": x["page"],
        }
        for t in truths
        for x in t["fields"]
    ]


def _perturb(sentence: str, rng: random.Random) -> str | None:
    numbers = [
        m for m in _PCT_OR_NUM.finditer(sentence) if not re.fullmatch(r"(19|20)\d\d", m.group(0))
    ]  # leave years alone
    if not numbers:
        return None
    m = rng.choice(numbers)
    raw = m.group(0).replace(",", "")
    value = float(raw) * (1 + rng.choice([-1, 1]) * rng.uniform(0.10, 0.50))
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    new = f"{value:.{decimals}f}" if decimals else str(max(1, round(value)))
    if new == raw:
        return None
    return sentence[: m.start()] + new + sentence[m.end() :]


def claim_rows(truths: list[dict], rng: random.Random, per_label: int = 100) -> list[dict]:
    supported, contradicted, unsupported = [], [], []
    for t in truths:
        sections = {s["start_page"]: s["section"] for s in t["sections"]}
        pages_by_section: dict[str, list[int]] = {}
        current = None
        for page in range(1, t["page_count"] + 1):
            current = sections.get(page, current)
            if current:
                pages_by_section.setdefault(current, []).append(page)
        for f in t["facts"]:
            base = {
                "doc_id": t["doc_id"],
                "split": split_of(t["doc_id"]),
                "fact_id": f["id"],
                "quote": f["sentence"],
            }
            supported.append(
                {**base, "claim": f["sentence"], "cited_page": f["page"], "label": "supported"}
            )
            if (altered := _perturb(f["sentence"], rng)) is not None:
                contradicted.append(
                    {**base, "claim": altered, "cited_page": f["page"], "label": "contradicted"}
                )
            fact_section = next(
                (s for s, pages in pages_by_section.items() if f["page"] in pages), None
            )
            other = [p for s, pages in pages_by_section.items() if s != fact_section for p in pages]
            unsupported.append(
                {
                    **base,
                    "claim": f["sentence"],
                    "cited_page": rng.choice(other),
                    "label": "unsupported",
                }
            )
    out = []
    for rows in (supported, contradicted, unsupported):
        rng.shuffle(rows)
        out += rows[:per_label]
    return out


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    truths = ensure_corpus(get_settings().synthetic_dir)
    rng = random.Random(42)
    retrieval = retrieval_rows(truths, rng)
    write_jsonl(EVAL_DIR / "golden_retrieval.jsonl", retrieval)
    extraction = extraction_rows(truths)
    with (EVAL_DIR / "golden_extraction.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(extraction[0]))
        writer.writeheader()
        writer.writerows(extraction)
    claims = claim_rows(truths, rng)
    write_jsonl(EVAL_DIR / "golden_claims.jsonl", claims)
    print(
        f"retrieval {len(retrieval)} (unanswerable "
        f"{sum(not r['answerable'] for r in retrieval)}), extraction {len(extraction)} "
        f"(not disclosed {sum(r['value_crore'] is None for r in extraction)}), "
        f"claims {len(claims)}"
    )


if __name__ == "__main__":
    main()
