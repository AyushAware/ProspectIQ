import json

import pytest
from pydantic import BaseModel

from prospectiq.config import Settings
from prospectiq.llm import LLMClient, OfflineModeError, Prompt, extract_json


class Answer(BaseModel):
    answer: str
    page: int


def test_prompt_render_keeps_json_braces():
    p = Prompt("verifier")
    text = p.render(claim_text="Revenue grew", page="12", page_text="...")
    assert "Claim: Revenue grew" in text
    assert '{"status": "supported"' in text  # JSON example untouched
    assert len(p.version) == 10


@pytest.mark.parametrize(
    "raw",
    ['{"a": 1}', '```json\n{"a": 1}\n```', 'Here you go: {"a": 1} hope it helps'],
)
def test_extract_json(raw):
    assert json.loads(extract_json(raw)) == {"a": 1}


def test_offline_mode_makes_no_calls(tmp_path):
    client = LLMClient(Settings(_env_file=None, cache_dir=tmp_path))
    assert client.offline
    with pytest.raises(OfflineModeError):
        client.complete_json(Prompt("qa"), Answer, question="q", top5_chunks="", doc_id="d")


def test_validation_error_is_fed_back(tmp_path, monkeypatch):
    client = LLMClient(Settings(_env_file=None, cache_dir=tmp_path, llm_provider="groq"))
    replies = iter(['{"answer": "x"}', '{"answer": "x", "page": 3}'])
    seen = []

    def fake_complete(messages, temperature):
        seen.append(messages)
        return next(replies)

    monkeypatch.setattr(client, "_complete", fake_complete)
    out = client.complete_json(Prompt("qa"), Answer, question="q", top5_chunks="", doc_id="d")
    assert out == Answer(answer="x", page=3)
    assert "failed validation" in seen[1][-1]["content"]


def test_responses_are_cached_on_disk(tmp_path, monkeypatch):
    import litellm

    client = LLMClient(Settings(_env_file=None, cache_dir=tmp_path, llm_provider="groq"))
    calls = []

    class Msg:
        content = '{"answer": "y", "page": 1}'

    class Resp:
        choices = (type("C", (), {"message": Msg}),)
        usage = None

    def fake_completion(**kwargs):
        calls.append(kwargs)
        return Resp()

    monkeypatch.setattr(litellm, "completion", fake_completion)
    for _ in range(2):
        client.complete_json(Prompt("qa"), Answer, question="q", top5_chunks="", doc_id="d")
    assert len(calls) == 1
    assert len(list((tmp_path / "llm").glob("*.json"))) == 1
