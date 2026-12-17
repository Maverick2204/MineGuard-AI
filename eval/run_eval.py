"""Evaluate MineGuard on eval/golden_set.jsonl and write eval/results.md.

Two configurations are compared on the same questions, model and data:
  baseline  = plain vector retrieval, no grounding check
  full      = hybrid retrieval (pgvector + BM25 + RRF, with query expansion) + grounding check

Metrics: retrieval hit@5 / MRR@5 (retriever only, no LLM), tool-selection accuracy, SQL execution
accuracy, key-fact accuracy, refusal accuracy, false-refusal rate, RAGAS faithfulness and answer
relevancy (configured LLM as judge, bge embeddings), p50/p95 latency.

Usage: python -m eval.run_eval [--configs baseline full] [--limit N] [--ids R01 S03] [--no-ragas]
"""

import argparse
import json
import math
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import numpy as np
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.graph import build_graph, turn_summary
from app.agent.llm import get_chat_model, model_name
from app.agent.prompts import NO_SOURCE, OUT_OF_SCOPE
from app.config import get_settings
from app.logging_setup import configure_logging
from app.retrieval import get_embeddings, retrieve
from app.tools.regulations import expand_query
from app.tools.sensor_db import run_readonly
from app.tools.sql_guard import guard_sql

EVAL_DIR = Path(__file__).parent
CONFIGS = {
    "baseline": {"retrieval_mode": "vector", "grounding_check": False},
    "full": {"retrieval_mode": "hybrid", "grounding_check": True},
}
REFUSAL = re.compile(
    r"don.t have a source|do not have a source|no (?:data|record|information|such)"
    r"|not (?:available|recorded|in (?:the|my))|cannot find|could not find|couldn.t find"
    r"|does not exist|doesn.t exist|only help with",
    re.I,
)


def load_golden(ids: list[str] | None, limit: int | None) -> list[dict[str, Any]]:
    """Golden questions, optionally filtered by id or truncated (stratified: first N of each category)."""
    rows = [json.loads(line) for line in (EVAL_DIR / "golden_set.jsonl").read_text().splitlines() if line.strip()]
    if ids:
        return [r for r in rows if r["id"] in ids]
    if limit:
        cats: dict[str, list[dict[str, Any]]] = {}
        for r in rows:
            cats.setdefault(r["category"], []).append(r)
        per = max(1, limit // len(cats))
        rows = [r for group in cats.values() for r in group[:per]][:limit]
    return rows


def fact_present(fact: str, answer: str) -> bool:
    """A key fact (alternatives separated by '|') appears in the answer, case-insensitive, as a whole token."""
    text = answer.lower().replace(",", "")
    return any(re.search(rf"(?<![\w.]){re.escape(alt.lower())}(?![\w])", text) for alt in fact.split("|"))


def is_refusal(answer: str) -> bool:
    """Did the agent decline to answer?"""
    return answer.strip() in (NO_SOURCE, OUT_OF_SCOPE) or bool(REFUSAL.search(answer))


def _flatten(rows: list[list[Any]]) -> set[str]:
    out = set()
    for row in rows:
        for v in row:
            if isinstance(v, float):
                out.add(f"{v:.2f}")
            elif isinstance(v, int) and not isinstance(v, bool):
                out.add(f"{float(v):.2f}")
            else:
                out.add(str(v).lower()[:16])  # timestamps compared to the minute
    return out


def sql_execution_match(reference_sql: str, agent_sqls: list[str]) -> bool:
    """Every value of the reference result appears in the result of one of the agent's queries."""
    _, ref_rows = run_readonly(guard_sql(reference_sql, 1000))
    expected = _flatten(ref_rows)
    for sql in agent_sqls:
        try:
            _, rows = run_readonly(sql)
        except Exception:
            continue
        if expected <= _flatten(rows):
            return True
    return False


def retrieval_metrics(questions: list[dict[str, Any]], mode: str) -> dict[str, float]:
    """hit@5 and MRR@5 of the retriever alone on the raw question text."""
    hits, rr = [], []
    for q in questions:
        expected = {(s["source"], s["page"]) for s in q["expected_sources"]}
        query = expand_query(q["question"]) if mode == "hybrid" else q["question"]
        ranked = [(h.metadata["source"], h.metadata.get("page")) for h in retrieve(query, k=5, mode=mode)]
        rank = next((i for i, key in enumerate(ranked, 1) if key in expected), None)
        hits.append(rank is not None)
        rr.append(1 / rank if rank else 0.0)
    return {"hit@5": float(np.mean(hits)), "mrr@5": float(np.mean(rr))}


def tools_ok(expected: list[str], called: list[str]) -> bool:
    """Each expected tool slot ('a|b' = either) was called at least once."""
    return all(any(t in called for t in slot.split("|")) for slot in expected)


def run_agent(questions: list[dict[str, Any]], config_name: str) -> list[dict[str, Any]]:
    """Ask every question in a fresh session; record answer, tools, citations and latency."""
    graph = build_graph(InMemorySaver())
    results = []
    for i, q in enumerate(questions, 1):
        cfg = {"configurable": {"thread_id": f"eval-{config_name}-{uuid.uuid4().hex[:8]}"}}
        start = time.perf_counter()
        try:
            state = graph.invoke({"messages": [HumanMessage(q["question"])]}, cfg)
            summary = turn_summary(state)
            error = None
        except Exception as e:  # keep evaluating; count as a failed answer
            summary = {"answer": "", "citations": [], "tool_calls": [], "intent": None, "grounding": {}}
            error = f"{type(e).__name__}: {e}"
        latency = time.perf_counter() - start
        r = {**q, **summary, "latency_s": round(latency, 2), "error": error}
        called = [c["name"] for c in r["tool_calls"]]
        r["tools_ok"] = tools_ok(q["expected_tools"], called) if q["category"] != "unanswerable" else None
        r["facts_ok"] = all(fact_present(f, r["answer"]) for f in q["key_facts"]) if q["key_facts"] else None
        r["refused"] = is_refusal(r["answer"])
        if q.get("reference_sql"):
            agent_sqls = [
                json.loads(c["output"]).get("sql", "")
                for c in r["tool_calls"]
                if c["name"] == "query_sensor_db" and c["output"] and not c["error"]
            ]
            r["sql_ok"] = sql_execution_match(q["reference_sql"], [s for s in agent_sqls if s])
        print(
            f"[{config_name} {i}/{len(questions)}] {q['id']} {latency:5.1f}s tools={called} "
            f"facts={r['facts_ok']} refused={r['refused']} err={error}",
            flush=True,
        )
        results.append(r)
    return results


def ragas_scores(results: list[dict[str, Any]]) -> dict[str, float]:
    """RAGAS faithfulness + answer relevancy on answered questions, judged by the configured LLM."""
    from ragas import EvaluationDataset, RunConfig, SingleTurnSample, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import Faithfulness, ResponseRelevancy

    samples = [
        SingleTurnSample(
            user_input=r["question"],
            response=r["answer"],
            retrieved_contexts=[c["output"][:3000] for c in r["tool_calls"] if c["output"]],
        )
        for r in results
        if r["category"] != "unanswerable" and r["answer"] and not r["refused"] and r["tool_calls"]
    ]
    if not samples:
        return {}
    llm = LangchainLLMWrapper(get_chat_model())
    emb = LangchainEmbeddingsWrapper(get_embeddings())
    out = evaluate(
        EvaluationDataset(samples=samples),
        metrics=[Faithfulness(llm=llm), ResponseRelevancy(llm=llm, embeddings=emb, strictness=1)],
        run_config=RunConfig(max_workers=1, timeout=600, max_retries=3),
        show_progress=False,
    )
    df = out.to_pandas()
    scores = {}
    for col, name in (("faithfulness", "faithfulness"), ("answer_relevancy", "answer_relevancy")):
        vals = [v for v in df[col].tolist() if isinstance(v, float) and not math.isnan(v)]
        scores[name] = float(np.mean(vals)) if vals else float("nan")
        scores[f"{name}_n"] = len(vals)
    return scores


def summarize(results: list[dict[str, Any]], retrieval: dict[str, float], ragas: dict[str, float]) -> dict[str, Any]:
    """Aggregate per-question results into the metrics table."""

    def rate(key: str, rows: list[dict[str, Any]]) -> float:
        vals = [r[key] for r in rows if r.get(key) is not None]
        return float(np.mean(vals)) if vals else float("nan")

    answerable = [r for r in results if r["category"] != "unanswerable"]
    unanswerable = [r for r in results if r["category"] == "unanswerable"]
    lat = [r["latency_s"] for r in results]
    return {
        **retrieval,
        "tool_selection_acc": rate("tools_ok", answerable),
        "sql_execution_acc": rate("sql_ok", results),
        "key_fact_acc": rate("facts_ok", answerable),
        "refusal_acc": float(np.mean([r["refused"] for r in unanswerable])) if unanswerable else float("nan"),
        "false_refusal_rate": float(np.mean([r["refused"] for r in answerable])) if answerable else float("nan"),
        **ragas,
        "latency_p50_s": float(np.percentile(lat, 50)),
        "latency_p95_s": float(np.percentile(lat, 95)),
        "errors": sum(1 for r in results if r["error"]),
        "n": len(results),
        "by_category": {
            cat: {"n": len(rows), "key_fact_acc": rate("facts_ok", rows), "tool_selection_acc": rate("tools_ok", rows)}
            for cat in ("regulation", "sensor", "multi")
            if (rows := [r for r in results if r["category"] == cat])
        },
    }


ROWS = [
    ("Retrieval hit@5 (regulation Qs, retriever only)", "hit@5"),
    ("Retrieval MRR@5", "mrr@5"),
    ("Tool-selection accuracy", "tool_selection_acc"),
    ("SQL execution accuracy", "sql_execution_acc"),
    ("Key-fact accuracy (answerable Qs)", "key_fact_acc"),
    ("Faithfulness (RAGAS)", "faithfulness"),
    ("Answer relevancy (RAGAS)", "answer_relevancy"),
    ("Refusal accuracy (unanswerable Qs)", "refusal_acc"),
    ("False-refusal rate (answerable Qs, lower is better)", "false_refusal_rate"),
    ("Latency p50 (s)", "latency_p50_s"),
    ("Latency p95 (s)", "latency_p95_s"),
    ("Tokens per question (mean, from Langfuse)", "tokens_mean"),
    ("Cost per question, USD (mean, from Langfuse)", "cost_mean_usd"),
]


def _fmt(v: Any) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "n/a"
    return f"{v:.2f}" if isinstance(v, float) else str(v)


def write_markdown(summaries: dict[str, dict[str, Any]], n_questions: int, path: Path) -> None:
    """Results table: one column per configuration."""
    s = get_settings()
    names = list(summaries)
    lines = [
        "# Evaluation results",
        "",
        f"Golden set: {n_questions} questions (`eval/golden_set.jsonl`). LLM: `{s.llm_provider}/{model_name()}` "
        f"(agent and RAGAS judge), embeddings: `{s.embedding_model}`. Generated {time.strftime('%Y-%m-%d %H:%M')} "
        f"with `uv run python -m eval.run_eval {' '.join(sys.argv[1:])}`.",
        "",
        "- **baseline**: plain pgvector similarity search, no grounding check "
        "(the router's out-of-scope reply and the prompt's own refusals still apply)",
        "- **full**: hybrid retrieval (pgvector + BM25, reciprocal rank fusion, query expansion) + grounding check",
        "",
        "| Metric | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    lines += [f"| {label} | " + " | ".join(_fmt(summaries[n].get(key)) for n in names) + " |" for label, key in ROWS]
    lines += [
        "",
        "Key-fact accuracy by category:",
        "",
        "| Category | " + " | ".join(names) + " |",
        "|---|" + "---|" * len(names),
    ]
    for cat in ("regulation", "sensor", "multi"):
        cells = [_fmt(summaries[n]["by_category"].get(cat, {}).get("key_fact_acc")) for n in names]
        lines.append(f"| {cat} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "Errors (exceptions during a run): " + ", ".join(f"{n}={summaries[n]['errors']}" for n in names),
        "",
        "Per-question outputs: `eval/results_<config>.jsonl`.",
        "",
    ]
    path.write_text("\n".join(lines))


def main() -> None:
    """Run the configured evaluations and write the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", nargs="+", default=list(CONFIGS), choices=list(CONFIGS))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--ids", nargs="+", default=None)
    parser.add_argument("--no-ragas", action="store_true")
    parser.add_argument("--out", type=Path, default=EVAL_DIR / "results.md")
    args = parser.parse_args()
    configure_logging()

    questions = load_golden(args.ids, args.limit)
    with_sources = [q for q in questions if q.get("expected_sources")]
    settings = get_settings()
    summaries = {}
    for name in args.configs:
        for key, value in CONFIGS[name].items():
            setattr(settings, key, value)
        results = run_agent(questions, name)
        (EVAL_DIR / f"results_{name}.jsonl").write_text(
            "\n".join(json.dumps(r, default=str, ensure_ascii=False) for r in results) + "\n"
        )
        retrieval = retrieval_metrics(with_sources, settings.retrieval_mode) if with_sources else {}
        ragas = {} if args.no_ragas else ragas_scores(results)
        summaries[name] = summarize(results, retrieval, ragas)
        print(json.dumps({name: summaries[name]}, indent=2), flush=True)
    write_markdown(summaries, len(questions), args.out)
    print(f"wrote {args.out}")
    if any(s["errors"] == s["n"] for s in summaries.values()):
        sys.exit(1)  # every question failed: the LLM is unreachable


if __name__ == "__main__":
    main()
