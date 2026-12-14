"""Integration tests of /chat through the real LangGraph graph, with a scripted fake LLM."""

from collections.abc import Callable, Iterator

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import Grounding, Route, build_graph
from app.agent.prompts import NO_SOURCE, OUT_OF_SCOPE
from app.api.main import app
from tests.conftest import FakeLLM


@pytest.fixture
def client() -> Iterator[TestClient]:
    # No `with`: skips the lifespan (Postgres checkpointer); an in-memory checkpointer is used instead.
    app.state.graph = build_graph(InMemorySaver())
    yield TestClient(app)


def _tool_call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id, "type": "tool_call"}])


def test_chat_runs_tool_and_returns_citations(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    answer = (
        "1.4% CH4 exceeds the 1.25% limit: cut off electric supply in the district "
        "[Coal Mines Regulations, 2017 (DGMS), p. 93]."
    )
    llm = fake_llm(
        replies=[_tool_call("check_thresholds", {"gas": "CH4", "value": 1.4}), AIMessage(answer)],
        structured={
            "Route": Route(intent="regulation"),
            "Grounding": Grounding(unsupported=[]),
        },
    )
    r = client.post("/chat", json={"session_id": "t1", "message": "CH4 is 1.4%, what must we do?"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["answer"] == answer
    assert [c["name"] for c in body["tool_calls"]] == ["check_thresholds"]
    assert '"status": "exceeds"' in body["tool_calls"][0]["output"]
    cited = [c for c in body["citations"] if c["cited"]]
    assert cited and cited[0]["source"] == "coal_mines_regulations_2017.pdf" and cited[0]["page"] == 93
    assert body["intent"] == "regulation"
    assert body["latency_ms"] >= 0
    assert len(llm.calls) == 2


def test_grounding_removes_unsupported_sentences(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    draft = (
        "The CH4 limit is 1.25% [Coal Mines Regulations, 2017 (DGMS), p. 93]. "
        "Miners get a bonus for reporting gas. "
        "The fine is 7000 rupees."
    )
    fake_llm(
        replies=[_tool_call("check_thresholds", {"gas": "CH4", "value": 1.0}), AIMessage(draft)],
        # the judge only sees the qualitative sentence (index 1) and flags it
        structured={"Route": Route(intent="regulation"), "Grounding": Grounding(unsupported=[1])},
    )
    body = client.post("/chat", json={"session_id": "t2", "message": "CH4 limit?"}).json()
    assert body["answer"] == "The CH4 limit is 1.25% [Coal Mines Regulations, 2017 (DGMS), p. 93]."
    assert body["grounding"]["unsupported_numbers"] == ["7000"]  # caught deterministically
    assert len(body["grounding"]["unsupported_claims"]) == 2


def test_grounding_refuses_when_nothing_supported_remains(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    fake_llm(
        replies=[_tool_call("check_thresholds", {"gas": "CO", "value": 10}), AIMessage("The fine is 7000 rupees.")],
        structured={"Route": Route(intent="regulation"), "Grounding": Grounding(unsupported=[])},
    )
    body = client.post("/chat", json={"session_id": "t2b", "message": "What is the fine?"}).json()
    assert body["answer"] == NO_SOURCE


def test_answer_without_any_tool_evidence_is_refused(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    fake_llm(
        replies=[AIMessage("The fine for a methane breach is 5 lakh rupees.")],
        structured={"Route": Route(intent="regulation")},
    )
    body = client.post("/chat", json={"session_id": "t3", "message": "What is the fine?"}).json()
    assert body["answer"] == NO_SOURCE
    assert body["tool_calls"] == []


def test_out_of_scope_skips_tools(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    llm = fake_llm(structured={"Route": Route(intent="out_of_scope")})
    body = client.post("/chat", json={"session_id": "t4", "message": "Best pizza in town?"}).json()
    assert body["answer"] == OUT_OF_SCOPE
    assert llm.calls == []


def test_tool_loop_is_capped(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    loop = [_tool_call("check_thresholds", {"gas": "CO", "value": 10}, f"c{i}") for i in range(5)]
    fake_llm(
        replies=[*loop, AIMessage("CO 10 ppm is within the 50 ppm limit [p. 93].")],
        structured={
            "Route": Route(intent="regulation"),
            "Grounding": lambda _: Grounding(unsupported=[]),
        },
    )
    body = client.post("/chat", json={"session_id": "t5", "message": "CO 10 ppm ok?"}).json()
    assert len(body["tool_calls"]) == 5
    assert body["answer"].startswith("CO 10 ppm")


def test_follow_up_sees_previous_turn(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    ans = "Within limits [p. 86]."
    llm = fake_llm(
        replies=[_tool_call("check_thresholds", {"gas": "O2", "value": 20.5}), AIMessage(ans), AIMessage(ans)],
        structured={"Route": Route(intent="multi"), "Grounding": Grounding(unsupported=[])},
    )
    client.post("/chat", json={"session_id": "t6", "message": "O2 is 20.5%, ok?"})
    client.post("/chat", json={"session_id": "t6", "message": "And what was the value again?"})
    second_prompt = llm.calls[-1]
    assert any("O2 is 20.5%" in str(m.content) for m in second_prompt)


def test_llm_outage_returns_503(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    fake_llm(fail=TimeoutError("provider timed out"))
    r = client.post("/chat", json={"session_id": "t7", "message": "hello"})
    assert r.status_code == 503
    assert "temporarily unavailable" in r.json()["detail"]


@pytest.mark.parametrize(
    "payload",
    [
        {"session_id": "", "message": "x"},
        {"session_id": "a b", "message": "x"},
        {"session_id": "ok", "message": ""},
        {"message": "x"},
    ],
)
def test_rejects_invalid_requests(client: TestClient, payload: dict) -> None:
    assert client.post("/chat", json=payload).status_code == 422


def test_stream_emits_final_event(client: TestClient, fake_llm: Callable[..., FakeLLM]) -> None:
    ans = "Within limits [p. 86]."
    fake_llm(
        replies=[_tool_call("check_thresholds", {"gas": "O2", "value": 20.5}), AIMessage(ans)],
        structured={
            "Route": Route(intent="regulation"),
            "Grounding": Grounding(unsupported=[]),
        },
    )
    with client.stream("POST", "/chat/stream", json={"session_id": "t8", "message": "O2 20.5%?"}) as r:
        text = "".join(r.iter_text())
    assert "event: step" in text
    assert "event: final" in text and "Within limits" in text
