import pytest
from fastapi.testclient import TestClient

from prospectiq import api
from prospectiq.config import Settings


@pytest.fixture
def client(tmp_path, monkeypatch, synth_docs):
    s = Settings(
        _env_file=None,
        embedding_backend="hashing",
        reranker_backend="none",
        data_dir=tmp_path / "data",
        cache_dir=tmp_path / "cache",
    )
    for module in ("prospectiq.api", "prospectiq.pipeline"):
        monkeypatch.setattr(f"{module}.get_settings", lambda: s)
    (s.synthetic_dir).mkdir(parents=True)
    pdf, truth = synth_docs[1]
    (s.synthetic_dir / f"{truth['doc_id']}.pdf").write_bytes(pdf.read_bytes())
    return TestClient(api.app), truth


def test_health_and_documents(client):
    c, truth = client
    assert c.get("/health").json()["llm_provider"] == "offline"
    assert truth["doc_id"] in c.get("/documents").json()


def test_upload_rejects_non_pdf(client):
    c, _ = client
    r = c.post("/documents", files={"file": ("x.pdf", b"hello", "application/pdf")})
    assert r.status_code == 400


def test_invalid_doc_id(client):
    c, _ = client
    assert c.post("/qa/..%2Fetc", json={"question": "x"}).status_code in (400, 404)
    assert c.post("/reports/missing-doc").status_code == 404


def test_review_flow_and_qa(client):
    c, truth = client
    doc_id = truth["doc_id"]
    first = c.post(f"/reports/{doc_id}", params={"review": "interactive"}).json()
    assert first["status"] == "awaiting_review"
    done = c.post(
        f"/reports/{doc_id}/resume", json={"thread_id": first["thread_id"], "reviews": {}}
    ).json()
    assert done["status"] == "done"
    assert "## 7. Disclaimer" in done["report_md"]
    fact = next(f for f in truth["facts"] if f["id"] == "promoters")
    a = c.post(f"/qa/{doc_id}", json={"question": fact["question"]}).json()
    assert fact["answer"] in a["answer"]
    assert a["citations"][0]["page"] == fact["page"]
