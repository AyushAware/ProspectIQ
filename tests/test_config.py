from prospectiq.config import Settings


def test_defaults_run_offline(monkeypatch):
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    s = Settings(_env_file=None)
    assert s.llm_provider == "offline"
    assert s.chunk_tokens < 512  # embedding model and reranker read at most 512 tokens
    assert s.raw_dir == s.data_dir / "raw"


def test_tracing_needs_both_keys():
    assert not Settings(_env_file=None, langfuse_public_key="pk").tracing_enabled
    both = Settings(_env_file=None, langfuse_public_key="pk", langfuse_secret_key="sk")
    assert both.tracing_enabled
