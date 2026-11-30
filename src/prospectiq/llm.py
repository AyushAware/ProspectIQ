"""Provider-agnostic LLM client with a disk cache and schema-validated JSON output.

`llm_provider = "offline"` (the default) makes no calls: agents use their deterministic
extractors instead. Any other provider goes through LiteLLM, so switching between
Groq, Gemini, OpenAI and Ollama is a config change only.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel, ValidationError

from prospectiq.config import ROOT, Settings, get_settings
from prospectiq.logging_utils import get_logger, log_duration

log = get_logger(__name__)
T = TypeVar("T", bound=BaseModel)
PROMPTS_DIR = ROOT / "prompts"
_VAR = re.compile(r"\{([a-z_0-9]+)\}")


class OfflineModeError(RuntimeError):
    """Raised when an LLM call is attempted while llm_provider is "offline"."""


class Prompt:
    def __init__(self, name: str, prompts_dir: Path = PROMPTS_DIR):
        self.name = name
        self.template = (prompts_dir / f"{name}.md").read_text()
        self.version = hashlib.sha256(self.template.encode()).hexdigest()[:10]

    def render(self, **variables: str) -> str:
        """Fill {placeholders}; JSON braces in the template are left alone."""

        def sub(m: re.Match[str]) -> str:
            key = m.group(1)
            return str(variables[key]) if key in variables else m.group(0)

        return _VAR.sub(sub, self.template)


def _hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()


def extract_json(text: str) -> str:
    """Strip Markdown fences or prose around a JSON object."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("{"), text.rfind("}")
    return text[start : end + 1] if start != -1 and end > start else text


class LLMClient:
    def __init__(self, settings: Settings | None = None, model: str | None = None):
        self.settings = settings or get_settings()
        self.model = model or self.settings.llm_model
        self.cache_dir = self.settings.cache_dir / "llm"
        self._preamble = Prompt("preamble")

    @property
    def offline(self) -> bool:
        return self.settings.llm_provider == "offline"

    def _complete(self, messages: list[dict], temperature: float) -> str:
        if self.offline:
            raise OfflineModeError("llm_provider is 'offline'")
        key = _hash(self.model, str(temperature), json.dumps(messages, sort_keys=True))
        path = self.cache_dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text())["content"]

        import litellm  # imported lazily: slow import, unused offline

        for attempt in range(5):
            try:
                resp = litellm.completion(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    response_format={"type": "json_object"},
                    seed=7,
                )
                break
            except litellm.RateLimitError:
                wait = 2**attempt * 5
                log.warning("llm.rate_limited", extra={"model": self.model, "wait_s": wait})
                time.sleep(wait)
        else:
            raise RuntimeError(f"{self.model}: still rate limited after retries")
        content = resp.choices[0].message.content or ""
        usage = getattr(resp, "usage", None)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "model": self.model,
                    "content": content,
                    "tokens_in": getattr(usage, "prompt_tokens", None),
                    "tokens_out": getattr(usage, "completion_tokens", None),
                }
            )
        )
        return content

    def complete_json(
        self,
        prompt: Prompt,
        schema: type[T],
        temperature: float | None = None,
        **variables: str,
    ) -> T:
        """Render a prompt, call the model and validate against `schema`.

        A failed validation is retried with the error fed back (max `llm_max_retries`).
        """
        temperature = self.settings.llm_temperature if temperature is None else temperature
        schema_json = json.dumps(schema.model_json_schema())
        user = prompt.render(schema=schema_json, **variables)
        messages = [
            {"role": "system", "content": self._preamble.template},
            {"role": "user", "content": user},
        ]
        last_error = ""
        with log_duration(
            log, "llm.complete_json", prompt=prompt.name, prompt_version=prompt.version
        ) as stats:
            for attempt in range(self.settings.llm_max_retries + 1):
                raw = self._complete(messages, temperature)
                try:
                    result = schema.model_validate_json(extract_json(raw))
                    stats.update(retry_count=attempt)
                    return result
                except ValidationError as e:
                    last_error = str(e)[:2000]
                    messages = [
                        *messages,
                        {"role": "assistant", "content": raw},
                        {
                            "role": "user",
                            "content": "Your JSON failed validation:\n"
                            f"{last_error}\nReturn corrected JSON only.",
                        },
                    ]
            stats.update(retry_count=self.settings.llm_max_retries, validation_errors=last_error)
        raise ValueError(f"{prompt.name}: invalid JSON after retries: {last_error}")
