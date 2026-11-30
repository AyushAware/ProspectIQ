"""Optional Langfuse tracing. Every helper is a no-op when Langfuse keys are not set."""

from __future__ import annotations

import subprocess
from collections.abc import Callable, Iterator
from contextlib import contextmanager, nullcontext
from functools import lru_cache
from typing import Any

import httpx

from prospectiq.config import ROOT, Settings, get_settings
from prospectiq.logging_utils import get_logger

log = get_logger(__name__)


@lru_cache
def _client(public_key: str, secret_key: str, host: str):
    from langfuse import Langfuse

    return Langfuse(public_key=public_key, secret_key=secret_key, host=host)


def client(settings: Settings | None = None):
    s = settings or get_settings()
    if not s.tracing_enabled:
        return None
    return _client(s.langfuse_public_key, s.langfuse_secret_key, s.langfuse_host)


@lru_cache
def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def traced(name: str, settings: Settings | None = None) -> Callable[[Callable], Callable]:
    """Decorate a graph node so it shows up as a span (inputs are not captured: too large)."""

    def wrap(fn: Callable) -> Callable:
        if client(settings) is None:
            return fn
        from langfuse import observe

        return observe(name=name, capture_input=False, capture_output=False)(fn)

    return wrap


@contextmanager
def report_trace(
    doc_id: str, metadata: dict[str, Any], settings: Settings | None = None
) -> Iterator[Any]:
    lf = client(settings)
    if lf is None:
        with nullcontext() as span:
            yield span
        return
    meta = {"doc_id": doc_id, "git_commit": git_commit(), **metadata}
    with lf.start_as_current_observation(name="report", as_type="agent", metadata=meta) as span:
        yield span
    lf.flush()


def score(name: str, value: float, settings: Settings | None = None) -> None:
    """Attach a numeric score to the current trace.

    Posted straight to the REST endpoint: SDK 5.x batches scores as an array, which the
    self-hosted v3 server rejects.
    """
    s = settings or get_settings()
    lf = client(s)
    if lf is None:
        return
    try:
        trace_id = lf.get_current_trace_id()
        if not trace_id:
            return
        httpx.post(
            f"{s.langfuse_host}/api/public/scores",
            auth=(s.langfuse_public_key, s.langfuse_secret_key),
            json={"traceId": trace_id, "name": name, "value": value, "dataType": "NUMERIC"},
            timeout=5,
        ).raise_for_status()
    except Exception:  # tracing must never break a report
        log.warning("tracing.score_failed", extra={"score": name})
