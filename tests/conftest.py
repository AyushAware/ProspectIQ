import json
from pathlib import Path

import pytest

from eval.synth.company import generate_company
from eval.synth.render import build

# 1000: stub period, million, standalone, EBITDA not disclosed
# 1001: lakh, consolidated, EBITDA disclosed
SEEDS = (1000, 1001)


@pytest.fixture(scope="session")
def synth_dir(tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("synth")
    for seed in SEEDS:
        build(generate_company(seed), out)
    return out


@pytest.fixture(scope="session")
def synth_docs(synth_dir):
    """[(pdf_path, truth_dict)] for the synthetic fixtures."""
    out = []
    for seed in SEEDS:
        doc_id = f"synth-{seed:04d}"
        truth = json.loads((synth_dir / f"{doc_id}.truth.json").read_text())
        out.append((synth_dir / f"{doc_id}.pdf", truth))
    return out


@pytest.fixture(scope="session")
def parsed(synth_docs):
    from prospectiq.ingest import chunk_document, parse_pdf

    out = {}
    for pdf, truth in synth_docs:
        doc = parse_pdf(pdf, truth["doc_id"])
        out[truth["doc_id"]] = (doc, chunk_document(doc), truth)
    return out
