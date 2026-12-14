"""LangGraph StateGraph: route -> agent <-> tools (max N steps) -> grounding check -> finalize."""

import json
import logging
import math
import re
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode
from pydantic import BaseModel

from app.agent import prompts
from app.agent.llm import LLMUnavailableError, get_chat_model, invoke_llm
from app.config import get_settings
from app.tools.forecast import forecast_crossing
from app.tools.regulations import search_regulations
from app.tools.sensor_db import query_sensor_db
from app.tools.thresholds import check_thresholds

log = logging.getLogger(__name__)

Intent = Literal["regulation", "sensor_data", "multi", "out_of_scope"]
ALL_TOOLS: list[BaseTool] = [search_regulations, check_thresholds, query_sensor_db, forecast_crossing]
TOOLSETS: dict[str, list[BaseTool]] = {
    "regulation": [search_regulations, check_thresholds],
    "sensor_data": [query_sensor_db, forecast_crossing, check_thresholds],
    "multi": ALL_TOOLS,
}
HISTORY_TURNS = 3  # earlier turns kept in the prompt so follow-up questions work
EVIDENCE_CHARS = 12000  # per tool output in the grounding prompt (5 retrieved chunks fit whole)


class AgentState(TypedDict, total=False):
    """Graph state. ``messages`` persists across turns via the checkpointer; the rest is per turn."""

    messages: Annotated[list[AnyMessage], add_messages]
    intent: Intent
    steps: int
    grounding: dict[str, Any]
    citations: list[dict[str, Any]]


class Route(BaseModel):
    """Router output."""

    intent: Intent


class Grounding(BaseModel):
    """Grounding-judge output: numbers of the sentences the evidence does not support."""

    unsupported: list[int]


def recent_history(messages: list[AnyMessage], turns: int = HISTORY_TURNS) -> list[AnyMessage]:
    """The last ``turns`` user turns (each starting at a HumanMessage), so tool calls stay paired."""
    starts = [i for i, m in enumerate(messages) if isinstance(m, HumanMessage)]
    return messages[starts[-min(turns, len(starts))] :] if starts else messages


def current_turn(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Messages after (and including) the latest user message."""
    return recent_history(messages, 1)


def route(state: AgentState) -> dict[str, Any]:
    """Classify intent; answer out-of-scope messages directly. Falls back to 'multi' if parsing fails."""
    history = recent_history(state["messages"], 2)
    try:
        llm = get_chat_model().with_structured_output(Route)
        intent = invoke_llm(llm, [SystemMessage(prompts.ROUTE_PROMPT), *history]).intent
    except LLMUnavailableError:
        raise
    except Exception:  # malformed structured output from small models: do not block the user
        log.warning("router output unparseable; defaulting to multi", exc_info=True)
        intent = "multi"
    update: dict[str, Any] = {"intent": intent, "steps": 0, "grounding": {}, "citations": []}
    if intent == "out_of_scope":
        update["messages"] = [AIMessage(prompts.OUT_OF_SCOPE)]
    return update


def agent(state: AgentState) -> dict[str, Any]:
    """Let the model pick tools (or answer). After ``agent_max_steps`` tool rounds it must answer."""
    s = get_settings()
    intent = state.get("intent", "multi")
    system = SystemMessage(prompts.AGENT_PROMPT.replace("{intent_hint}", prompts.INTENT_HINTS.get(intent, "")))
    history = recent_history(state["messages"])
    steps = state.get("steps", 0)
    if steps >= s.agent_max_steps:
        reply = invoke_llm(get_chat_model(), [system, *history, HumanMessage(prompts.FORCE_ANSWER)])
        reply = AIMessage(content=reply.content)  # drop any further tool calls
    else:
        reply = invoke_llm(get_chat_model().bind_tools(TOOLSETS.get(intent, ALL_TOOLS)), [system, *history])
    return {"messages": [reply], "steps": steps + (1 if reply.tool_calls else 0)}


def after_agent(state: AgentState) -> str:
    """Go to tools if the model asked for any, else to the grounding check."""
    last = state["messages"][-1]
    return "tools" if isinstance(last, AIMessage) and last.tool_calls else "ground"


def _tool_error(e: Exception) -> str:
    if isinstance(e, LLMUnavailableError):
        raise e
    return f"Tool error: {type(e).__name__}: {e}. Fix the arguments or try another tool."


def evidence_text(messages: list[AnyMessage]) -> str:
    """Tool outputs from the recent history, numbered, truncated for the grounding prompt."""
    outputs = [m for m in recent_history(messages) if isinstance(m, ToolMessage)]
    return "\n\n".join(f"[{i}] {m.name}: {str(m.content)[:EVIDENCE_CHARS]}" for i, m in enumerate(outputs, 1))


SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(*-])|\n+")  # a trailing [citation] stays attached
NUMBER = re.compile(r"(?<![A-Za-z\d.])\d+(?:\.\d+)?")  # skips formula digits: CH4, PM2.5, H2S
BRACKETED = re.compile(r"\[[^\]]*\]")  # inline citations like [Coal Mines Regulations, 2017 (DGMS), p. 86]


def split_sentences(text: str) -> list[str]:
    """Sentences (or list items) of an answer; citations stay attached to their sentence."""
    return [s.strip() for s in SENTENCE_SPLIT.split(text) if s.strip()]


def unsupported_numbers(sentence: str, pool: list[float]) -> list[str]:
    """Numbers in ``sentence`` (outside citations) that match no number in the evidence, allowing the
    sentence to round (8 matches 8.2, 9.9 matches 9.92)."""
    missing = []
    for tok in NUMBER.findall(BRACKETED.sub("", sentence)):
        decimals = len(tok.split(".")[1]) if "." in tok else 0
        value = float(tok)
        if not any(math.isclose(round(e, decimals), value, abs_tol=1e-9) for e in pool):
            missing.append(tok)
    return missing


def ground(state: AgentState) -> dict[str, Any]:
    """Check the draft sentence by sentence and drop what the evidence does not support.

    Numbers are verified deterministically against the tool outputs and the question. Sentences
    without numbers (qualitative claims such as "this complies") are judged by the LLM. If nothing
    supported remains, the answer becomes "I don't have a source for that."
    """
    draft = state["messages"][-1]
    text = str(draft.content).strip()
    if not get_settings().grounding_check or text == prompts.NO_SOURCE:
        return {}
    evidence = evidence_text(state["messages"])
    if not evidence:
        return {
            "messages": [AIMessage(prompts.NO_SOURCE, id=draft.id)],
            "grounding": {"checked": True, "unsupported_claims": ["(no tool evidence for any claim)"]},
        }
    question = next((str(m.content) for m in reversed(state["messages"]) if isinstance(m, HumanMessage)), "")
    pool = [float(n) for n in NUMBER.findall(evidence + " " + question)]
    sentences = split_sentences(text)
    numeric = {i: unsupported_numbers(s, pool) for i, s in enumerate(sentences) if NUMBER.search(BRACKETED.sub("", s))}

    # the refusal sentence itself is never "unsupported"
    qualitative = [i for i in range(len(sentences)) if i not in numeric and prompts.NO_SOURCE not in sentences[i]]
    flagged: set[int] = set()
    if qualitative:
        listing = "\n".join(f"{i}. {sentences[i]}" for i in qualitative)
        prompt = prompts.GROUNDING_PROMPT.replace("{evidence}", evidence).replace("{sentences}", listing)
        try:
            verdict: Grounding = invoke_llm(get_chat_model().with_structured_output(Grounding), [HumanMessage(prompt)])
            flagged = {i for i in verdict.unsupported if i in qualitative}
        except LLMUnavailableError:
            raise
        except Exception:
            log.warning("grounding verdict unparseable; keeping qualitative sentences", exc_info=True)

    removed = [i for i, missing in numeric.items() if missing] + sorted(flagged)
    info = {
        "checked": True,
        "unsupported_claims": [sentences[i] for i in sorted(removed)],
        "unsupported_numbers": sorted({n for missing in numeric.values() for n in missing}),
    }
    if not removed:
        return {"grounding": info}
    kept = [s for i, s in enumerate(sentences) if i not in removed]
    answer = " ".join(kept) if any(NUMBER.search(s) or "[" in s for s in kept) else prompts.NO_SOURCE
    return {"messages": [AIMessage(answer, id=draft.id)], "grounding": info}


PAGE_REF = re.compile(r"p(?:age|\.)?\s*(\d+)", re.I)


def finalize(state: AgentState) -> dict[str, Any]:
    """Collect structured citations from this turn's tool artifacts; flag those the answer refers to."""
    turn = current_turn(state["messages"])
    answer = str(turn[-1].content) if turn else ""
    pages = {int(p) for p in PAGE_REF.findall(answer)}
    seen: set[str] = set()
    citations = []
    for m in turn:
        if isinstance(m, ToolMessage) and isinstance(m.artifact, list):
            for c in m.artifact:
                key = json.dumps(c, sort_keys=True, default=str)
                if key in seen:
                    continue
                seen.add(key)
                cited = c["type"] != "document" or c.get("page") in pages
                citations.append({**c, "tool": m.name, "cited": cited})
    citations.sort(key=lambda c: not c["cited"])
    return {"citations": citations}


def build_graph(checkpointer: BaseCheckpointSaver[Any] | None = None) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Compile the agent graph (pass a checkpointer to persist conversations per session)."""
    g = StateGraph(AgentState)
    g.add_node("route", route)
    g.add_node("agent", agent)
    g.add_node("tools", ToolNode(ALL_TOOLS, handle_tool_errors=_tool_error))
    g.add_node("ground", ground)
    g.add_node("finalize", finalize)
    g.add_edge(START, "route")
    g.add_conditional_edges(
        "route", lambda s: "finalize" if s["intent"] == "out_of_scope" else "agent", ["agent", "finalize"]
    )
    g.add_conditional_edges("agent", after_agent, ["tools", "ground"])
    g.add_edge("tools", "agent")
    g.add_edge("ground", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)


def turn_summary(state: dict[str, Any]) -> dict[str, Any]:
    """Answer, citations and tool calls of the latest turn, in API shape."""
    turn = current_turn(state["messages"])
    outputs = {m.tool_call_id: m for m in turn if isinstance(m, ToolMessage)}
    calls = []
    for m in turn:
        if isinstance(m, AIMessage):
            for tc in m.tool_calls:
                out = outputs.get(tc["id"] or "")
                calls.append(
                    {
                        "name": tc["name"],
                        "args": tc["args"],
                        "output": str(out.content)[:4000] if out else None,
                        "error": bool(out and out.status == "error"),
                    }
                )
    return {
        "answer": str(turn[-1].content) if turn else "",
        "citations": state.get("citations", []),
        "tool_calls": calls,
        "intent": state.get("intent"),
        "grounding": state.get("grounding", {}),
    }
