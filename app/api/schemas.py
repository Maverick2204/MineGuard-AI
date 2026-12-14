"""Request/response models of the HTTP API."""

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    """One user message in a conversation."""

    session_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    message: str = Field(min_length=1, max_length=2000)


class Citation(BaseModel):
    """A source backing the answer: a document page, a SQL query or a sensor series."""

    type: str
    tool: str
    cited: bool = Field(description="True if the answer refers to it explicitly")
    source: str | None = None
    title: str | None = None
    page: int | None = None
    section: str | None = None
    clause: str | None = None
    snippet: str | None = None
    sql: str | None = None
    row_count: int | None = None
    node_id: int | None = None
    sensor: str | None = None
    shift_id: int | None = None
    from_: str | None = Field(default=None, alias="from")
    to: str | None = None

    model_config = {"populate_by_name": True, "serialize_by_alias": True}


class ToolCall(BaseModel):
    """One tool invocation made by the agent."""

    name: str
    args: dict[str, Any]
    output: str | None
    error: bool


class ChatResponse(BaseModel):
    """The grounded answer with its evidence."""

    answer: str
    citations: list[Citation]
    tool_calls: list[ToolCall]
    latency_ms: int
    intent: str | None = None
    grounding: dict[str, Any] = {}
    tokens: dict[str, int] = {}


class SeriesPoint(BaseModel):
    """One minute of one sensor."""

    ts: datetime
    value: float | None
    true_value: float
    faulty: bool
    alarm: bool


class SeriesResponse(BaseModel):
    """A sensor time series for charting."""

    node_id: int
    sensor: str
    unit: str
    limit: float
    direction: str
    points: list[SeriesPoint]
