"""LangGraph StateGraph: route -> agent <-> tools (max N steps) -> grounding check -> finalize."""

import json
import logging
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
EVIDENCE_CHARS = 2500  # per tool output, in the grounding prompt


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
    """Grounding-check output."""

    unsupported_claims: list[str]
    revised_answer: str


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


def ground(state: AgentState) -> dict[str, Any]:
    """Verify the draft against tool evidence; remove unsupported claims or refuse."""
    draft = state["messages"][-1]
    if not get_settings().grounding_check:
        return {}
    evidence = evidence_text(state["messages"])
    if not evidence:
        if str(draft.content).strip() == prompts.NO_SOURCE:
            return {"grounding": {"checked": True, "unsupported_claims": []}}
        return {
            "messages": [AIMessage(prompts.NO_SOURCE, id=draft.id)],
            "grounding": {"checked": True, "unsupported_claims": ["(no tool evidence for any claim)"]},
        }
    prompt = prompts.GROUNDING_PROMPT.replace("{evidence}", evidence).replace("{draft}", str(draft.content))
    try:
        result: Grounding = invoke_llm(get_chat_model().with_structured_output(Grounding), [HumanMessage(prompt)])
    except LLMUnavailableError:
        raise
    except Exception:
        log.warning("grounding output unparseable; keeping draft", exc_info=True)
        return {"grounding": {"checked": False, "unsupported_claims": []}}
    info = {"checked": True, "unsupported_claims": result.unsupported_claims}
    if result.unsupported_claims and result.revised_answer.strip():
        return {"messages": [AIMessage(result.revised_answer.strip(), id=draft.id)], "grounding": info}
    return {"grounding": info}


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
