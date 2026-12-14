"""Shared fixtures: a scripted fake chat model and a DB-availability check."""

from collections.abc import Callable, Iterator
from typing import Any

import psycopg
import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from app.config import get_settings


class FakeLLM:
    """Stands in for a chat model. ``replies`` are consumed in order by plain/bind_tools calls;
    ``structured`` maps a pydantic schema name to the object (or callable) to return."""

    def __init__(
        self,
        replies: list[AIMessage] | None = None,
        structured: dict[str, Any] | None = None,
        fail: Exception | None = None,
    ) -> None:
        self.replies = list(replies or [])
        self.structured = structured or {}
        self.fail = fail
        self.calls: list[Any] = []

    def _next(self, messages: Any) -> AIMessage:
        self.calls.append(messages)
        if self.fail:
            raise self.fail
        return self.replies.pop(0)

    def invoke(self, messages: Any) -> AIMessage:
        return self._next(messages)

    def with_retry(self, **_: Any) -> "FakeLLM":
        return self

    def bind_tools(self, tools: Any) -> "FakeLLM":
        return self

    def with_structured_output(self, schema: type) -> RunnableLambda:
        def run(messages: Any) -> Any:
            if self.fail:
                raise self.fail
            value = self.structured[schema.__name__]
            return value(messages) if callable(value) else value

        return RunnableLambda(run)


@pytest.fixture
def fake_llm(monkeypatch: pytest.MonkeyPatch) -> Callable[..., FakeLLM]:
    """Factory: patch every get_chat_model import with a FakeLLM and return it."""

    def make(**kwargs: Any) -> FakeLLM:
        llm = FakeLLM(**kwargs)
        for mod in ("app.agent.graph", "app.tools.sensor_db"):
            monkeypatch.setattr(f"{mod}.get_chat_model", lambda: llm)
        return llm

    return make


def _db_available() -> bool:
    try:
        with psycopg.connect(get_settings().database_url, connect_timeout=2) as conn:
            row = conn.execute("SELECT count(*) FROM readings").fetchone()
            return bool(row and row[0])
    except Exception:
        return False


@pytest.fixture(scope="session")
def require_db() -> Iterator[None]:
    """Skip tests that need the ingested database when it is not running."""
    if not _db_available():
        pytest.skip("Postgres with ingested data not available (run `python -m app.ingest`)")
    yield
