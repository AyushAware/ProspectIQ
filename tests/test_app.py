from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


@pytest.fixture
def app_env(tmp_path, monkeypatch, synth_docs):
    from prospectiq import config

    monkeypatch.setenv("EMBEDDING_BACKEND", "hashing")
    monkeypatch.setenv("RERANKER_BACKEND", "none")
    monkeypatch.setenv("QDRANT_URL", "")
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "")
    monkeypatch.setenv("DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("CACHE_DIR", str(tmp_path / "cache"))
    config.get_settings.cache_clear()
    synth = tmp_path / "data" / "synthetic"
    synth.mkdir(parents=True)
    pdf, truth = synth_docs[0]
    (synth / pdf.name).write_bytes(pdf.read_bytes())
    yield truth
    config.get_settings.cache_clear()


def test_generate_review_and_finalize(app_env):
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception
    assert at.selectbox[0].value == app_env["doc_id"]
    at.button[0].click().run()  # Generate draft
    assert not at.exception
    assert any("Review the draft" in s.value for s in at.subheader)
    at.radio(key="decision:Key risks").set_value("rejected").run()
    finalize = next(b for b in at.button if b.label == "Finalize report")
    finalize.click().run()
    assert not at.exception
    text = "\n".join(m.value for m in at.markdown)
    assert "Due-diligence report" in text
    assert "Section rejected by the reviewer" in text
