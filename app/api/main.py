"""FastAPI app: chat (JSON and SSE), health and sensor series endpoints."""

import json
import logging
import time
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.callbacks import UsageMetadataCallbackHandler
from langchain_core.messages import AIMessageChunk, HumanMessage
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from app.agent.graph import build_graph, turn_summary
from app.agent.llm import LLMUnavailableError, model_name
from app.api.schemas import ChatRequest, ChatResponse, SeriesResponse
from app.config import get_settings
from app.db import connect, connect_readonly
from app.logging_setup import configure_logging

log = logging.getLogger("app.api")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Open the checkpoint connection pool and compile the graph once per process."""
    configure_logging()
    pool = ConnectionPool(
        get_settings().database_url,
        max_size=10,
        open=True,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
    )
    saver = PostgresSaver(pool)  # type: ignore[arg-type]
    saver.setup()
    app.state.graph = build_graph(saver)
    yield
    pool.close()


app = FastAPI(title="MineGuard AI", version="0.1.0", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """One structured log line per request with status and latency."""
    start = time.perf_counter()
    request_id = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
    response = await call_next(request)
    response.headers["x-request-id"] = request_id
    log.info(
        "request",
        extra={
            "data": {
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status": response.status_code,
                "latency_ms": round((time.perf_counter() - start) * 1000),
            }
        },
    )
    return response


@app.exception_handler(LLMUnavailableError)
async def llm_unavailable(_: Request, exc: LLMUnavailableError) -> JSONResponse:
    """Provider failed after retries: tell the user clearly instead of a 500."""
    log.error("llm unavailable", extra={"data": {"error": str(exc)}})
    return JSONResponse(
        status_code=503,
        content={
            "detail": "The language model is temporarily unavailable (rate limit or timeout). "
            "Please try again in a minute."
        },
    )


def _usage(cb: UsageMetadataCallbackHandler) -> dict[str, int]:
    usage = cb.usage_metadata.values()
    return {
        "input_tokens": sum(u["input_tokens"] for u in usage),
        "output_tokens": sum(u["output_tokens"] for u in usage),
        "total_tokens": sum(u["total_tokens"] for u in usage),
    }


def _log_chat(req: ChatRequest, summary: dict[str, Any], latency_ms: int, tokens: dict[str, int]) -> None:
    log.info(
        "chat",
        extra={
            "data": {
                "session_id": req.session_id,
                "latency_ms": latency_ms,
                "tokens": tokens,
                "intent": summary["intent"],
                "tool_calls": [c["name"] for c in summary["tool_calls"]],
                "unsupported_claims": len(summary["grounding"].get("unsupported_claims", [])),
            }
        },
    )


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest, request: Request) -> dict[str, Any]:
    """Run one agent turn and return the grounded answer with citations and tool calls."""
    start = time.perf_counter()
    cb = UsageMetadataCallbackHandler()
    config = {"configurable": {"thread_id": req.session_id}, "callbacks": [cb]}
    state = request.app.state.graph.invoke({"messages": [HumanMessage(req.message)]}, config)
    summary = turn_summary(state)
    latency_ms = round((time.perf_counter() - start) * 1000)
    tokens = _usage(cb)
    _log_chat(req, summary, latency_ms, tokens)
    return {**summary, "latency_ms": latency_ms, "tokens": tokens}


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@app.post("/chat/stream")
def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    """SSE: `token` events while the agent drafts, `step` events per graph node, then one `final`
    event with the grounded answer (which may differ from the streamed draft) and citations."""
    graph = request.app.state.graph

    def events() -> Iterator[str]:
        start = time.perf_counter()
        cb = UsageMetadataCallbackHandler()
        config = {"configurable": {"thread_id": req.session_id}, "callbacks": [cb]}
        try:
            for mode, chunk in graph.stream(
                {"messages": [HumanMessage(req.message)]}, config, stream_mode=["messages", "updates"]
            ):
                if mode == "messages":
                    msg, meta = chunk
                    if meta.get("langgraph_node") == "agent" and isinstance(msg, AIMessageChunk) and msg.content:
                        yield _sse("token", {"text": msg.content})
                else:
                    for node, update in chunk.items():
                        calls = [
                            tc["name"]
                            for m in (update or {}).get("messages", [])
                            for tc in getattr(m, "tool_calls", [])
                        ]
                        yield _sse("step", {"node": node, "tool_calls": calls})
            summary = turn_summary(graph.get_state(config).values)
            latency_ms = round((time.perf_counter() - start) * 1000)
            tokens = _usage(cb)
            _log_chat(req, summary, latency_ms, tokens)
            yield _sse("final", {**summary, "latency_ms": latency_ms, "tokens": tokens})
        except LLMUnavailableError as e:
            log.error("llm unavailable", extra={"data": {"error": str(e)}})
            yield _sse("error", {"detail": "The language model is temporarily unavailable. Please try again."})

    return StreamingResponse(
        events(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.get("/health")
def health() -> dict[str, Any]:
    """Liveness + readiness: database reachable, data and documents loaded, LLM configured."""
    try:
        with connect() as conn:
            readings = conn.execute("SELECT count(*) FROM readings").fetchone()
            chunks = conn.execute("SELECT count(*) FROM langchain_pg_embedding").fetchone()
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"database unavailable: {type(e).__name__}") from e
    s = get_settings()
    return {
        "status": "ok",
        "readings": readings[0] if readings else 0,
        "doc_chunks": chunks[0] if chunks else 0,
        "llm": f"{s.llm_provider}/{model_name()}",
        "retrieval_mode": s.retrieval_mode,
        "grounding_check": s.grounding_check,
    }


@app.get("/sensors/{node_id}/series", response_model=SeriesResponse)
def sensor_series(
    node_id: int,
    gas: str = Query(min_length=1, max_length=20),
    from_: datetime | None = Query(default=None, alias="from"),
    to: datetime | None = None,
) -> dict[str, Any]:
    """Readings of one sensor on one node. Defaults to the node's most recent shift; max 24 hours."""
    if not 1 <= node_id <= 10:
        raise HTTPException(status_code=404, detail="node_id must be 1-10")
    with connect_readonly() as conn:
        sensor = conn.execute("SELECT unit, alarm_limit, direction FROM sensors WHERE sensor = %s", (gas,)).fetchone()
        if sensor is None:
            raise HTTPException(status_code=422, detail=f"unknown sensor {gas!r}")
        if from_ is None or to is None:
            shift = conn.execute(
                "SELECT start_ts, end_ts FROM shifts WHERE node_id = %s "
                "AND (%s::timestamp IS NULL OR start_ts <= %s) ORDER BY shift_id DESC LIMIT 1",
                (node_id, to or from_, to or from_),
            ).fetchone()
            if shift is None:
                raise HTTPException(status_code=404, detail="no shift for that node and time")
            from_, to = from_ or shift[0], to or shift[1]
        if to - from_ > timedelta(hours=24) or to < from_:
            raise HTTPException(status_code=422, detail="time range must be 0-24 hours")
        rows = conn.execute(
            "SELECT ts, value, true_value, is_faulty, alarm FROM v_readings WHERE node_id = %s AND sensor = %s "
            "AND ts BETWEEN %s AND %s ORDER BY ts",
            (node_id, gas, from_, to),
        ).fetchall()
    return {
        "node_id": node_id,
        "sensor": gas,
        "unit": sensor[0],
        "limit": sensor[1],
        "direction": sensor[2],
        "points": [{"ts": r[0], "value": r[1], "true_value": r[2], "faulty": r[3], "alarm": r[4]} for r in rows],
    }
