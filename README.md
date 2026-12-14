# MineGuard AI: an agentic RAG copilot for underground mine safety

[![CI](https://github.com/Maverick2204/MineGuard-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/Maverick2204/MineGuard-AI/actions/workflows/ci.yml)

A shift supervisor asks questions in plain English, such as *"What was the lowest oxygen reading in
shift 62, and does it comply with the regulations?"*. A LangGraph agent decides which tools to call.
It combines labelled gas-sensor data in Postgres with India's Coal Mines Regulations 2017, DGMS
notifications and sensor datasheets, and answers **with citations**: the document and page, or the
exact SQL it ran. A grounding check removes any claim that no tool output supports. If nothing
supports an answer, it says *"I don't have a source for that."*

The sensor data comes from [CoalMineSim](https://github.com/pravin-y-pawar/CoalMineSim): 250 eight-hour
shifts, 13 sensors (CH4, CO, CO2, O2, H2S, SO2, NH3, NO, NO2, PM2.5, PM10, temperature, humidity) and
5 scenarios (normal, methane leak, ventilation failure, combustion, dust event). Every reading is
labelled with whether it was faulty (drift, spike, stuck, missing, invalid) and whether the *true*
air was hazardous. This lets the copilot answer questions a real mine log cannot, like *"was a real
hazard missed because a sensor was faulty?"*.

![screenshot placeholder](docs/img/screenshot.png)
<!-- Replace with a screenshot or GIF of the UI: docker compose up, open http://localhost:8080 -->

## Contents

- [Architecture](#architecture)
- [How the agent works](#how-the-agent-works)
- [Evaluation](#evaluation)
- [Run it locally](#run-it-locally)
- [API](#api)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Limitations](#limitations)
- [Project layout](#project-layout)

## Architecture

```mermaid
flowchart LR
    UI["React + Vite UI<br/>chat · citations · chart"] -->|"/api (SSE)"| NGINX[nginx]
    NGINX --> API["FastAPI<br/>/chat · /chat/stream · /health · /sensors"]
    API --> G

    subgraph G["LangGraph StateGraph"]
        direction LR
        R[route] --> A[agent]
        A -->|tool calls| T[tools]
        T -->|max 5 rounds| A
        A --> GC[grounding check]
        GC --> F[finalize<br/>citations]
    end

    T --> Q["query_sensor_db<br/>text-to-SQL"]
    T --> C["check_thresholds<br/>deterministic rules"]
    T --> FC["forecast_crossing<br/>trend fit"]
    T --> S["search_regulations<br/>hybrid retrieval"]

    Q -->|"sqlglot guard →<br/>read-only role"| PG[(PostgreSQL 16)]
    FC --> PG
    S -->|"pgvector + BM25 → RRF"| PG
    C --> Y[thresholds.yaml<br/>limits + citations]
    G <-->|checkpointer| PG
    A -.-> LLM["LLM: Groq · Gemini · Ollama"]
```

One Postgres 16 instance holds everything: the normalised sensor tables (`nodes`, `sensors`,
`shifts`, `readings` with 1.56 M rows, `fault_events`), the document vectors (pgvector, via
`langchain-postgres`), and the LangGraph conversation checkpoints.

**Ingestion** (`python -m app.ingest`, idempotent):
- *Sensors:* the CoalMineSim CSVs are melted to long format, joined with fault bits and hazard
  labels, and bulk-loaded with `COPY` inside one transaction. Loading is skipped if the row counts
  already match.
- *Documents:* PDF → per-page text → cleaning → token-based chunking. Cleaning removes Gazette
  running headers and drops Hindi pages whose legacy font extracts as gibberish. Chunks never cross
  a page, so every chunk has one exact page number. They are embedded with `BAAI/bge-small-en-v1.5`
  locally and upserted into pgvector. Each chunk's id is a SHA-256 of (file, page, text), so
  re-running adds nothing new, and chunks from removed text are deleted.

## How the agent works

The graph is built explicitly with LangGraph's `StateGraph` ([app/agent/graph.py](app/agent/graph.py)),
not as a black-box executor, so every step can be inspected:

| Node | What it does |
|---|---|
| `route` | The LLM classifies intent with structured output: `regulation`, `sensor_data`, `multi` or `out_of_scope`. Out-of-scope messages get a fixed reply without any tool call. The intent decides which tools are bound, since fewer tools means better tool choice for smaller models. |
| `agent` | A tool-calling LLM with a system prompt that requires every fact to come from a tool. It loops with `tools` for at most **5 rounds**, then is forced to answer. |
| `tools` | LangGraph `ToolNode`. Tool errors go back to the model as messages so it can correct itself, but an LLM outage is re-raised. |
| `ground` | Checks the draft sentence by sentence. **Numbers are verified deterministically**: every number must match one in the tool outputs or the question, allowing rounding (8 ↔ 8.2) and skipping formula digits like CH4. **Qualitative sentences**, such as "so it does not comply", go to an LLM judge that returns only the indices of unsupported sentences. The code, not the LLM, deletes the flagged sentences. If nothing substantive remains, or no tool ran at all, the answer becomes *"I don't have a source for that."* |
| `finalize` | Builds structured citations from the tools' artifacts (document + page, SQL, sensor series) and flags the ones the answer explicitly refers to. |

Conversation state is persisted per `session_id` by the Postgres checkpointer, so follow-up
questions work. The last 3 turns, with their tool results, are kept in the prompt.

### Tools ([app/tools/](app/tools/))

| Tool | How | Safety |
|---|---|---|
| `query_sensor_db(question)` | Text-to-SQL. The LLM writes SQL against a documented semantic view `v_readings` (node, shift, reading, true value, alarm, hazard, fault types). If the SQL fails, the model gets one self-correction attempt with the error. Returns rows plus the SQL as a citation. | sqlglot parse: exactly one statement, `SELECT`/set operations only, no DML/DDL/`INTO`/`FOR UPDATE`/`COPY`/`SET`, table allow-list, function deny-list (`pg_*`, `dblink`, …), automatic `LIMIT` capped at 200. Executed as a **read-only Postgres role** that can only `SELECT` the sensor tables, in a read-only session with a 5 s `statement_timeout`. |
| `check_thresholds(gas, value)` | Pure Python over [config/thresholds.yaml](config/thresholds.yaml): tiered CH4 rules (0.75 %, 0.8 %, 1.25 %) plus CO2, O2, CO and H2S. Each rule cites document, page and clause. **No LLM.** | Pydantic-validated gas enum and value range |
| `forecast_crossing(node_id, gas, …)` | Fits linear and exponential (log-linear) trends to the recent non-faulty readings, keeps the better R², and solves for time-to-limit. Reports R², confidence and the excluded faulty readings. Deterministic and unit-tested. | Bounded inputs; refuses with fewer than 10 points; no extrapolation beyond one shift |
| `search_regulations(query)` | Hybrid retrieval: pgvector cosine top-20 and BM25 top-20, merged with **reciprocal rank fusion** (k = 60), top 5 returned with document title and page. The query is expanded with the words regulations use (*CH4 → inflammable gas*, *1.25 % → one and a quarter per cent*). | — |

Back-tested on shifts where the gas really did cross later, the forecast predicted the crossing at
minute 223 vs. actual 229 (CH4, methane leak), 339 vs. 331 (CH4, ventilation failure) and 162 vs. 160
(CO, combustion).

## Evaluation

`python -m eval.run_eval` runs the [golden set](eval/golden_set.jsonl) of **45 questions**: 15 about
regulations, 15 sensor/SQL, 10 multi-tool and 5 unanswerable. Every question has key facts, the
expected tools, and either the expected source pages or a reference SQL query. All facts were
computed from the data or read from the documents.

It compares two configurations with the same model, prompts and data:
**(a) baseline**, plain pgvector similarity with no grounding check, and **(b) improved**, hybrid
retrieval with query expansion plus the grounding check.

_Results are generated into [eval/results.md](eval/results.md) by `python -m eval.run_eval`._

Metric definitions:
- **hit@5 / MRR@5**: the retriever alone on the raw question. A hit means an expected (document, page) is in the top 5.
- **Tool selection**: every expected tool was called. Alternatives are allowed, e.g. `check_thresholds|search_regulations`.
- **SQL execution accuracy**: every value in the reference query's result appears in the result of one of the agent's queries. This is column-order and alias agnostic.
- **Key-fact accuracy**: all key facts appear in the answer (case-insensitive, whole token, with alternatives).
- **Faithfulness / answer relevancy**: RAGAS, with the configured LLM as judge, tool outputs as contexts, and bge embeddings.
- **Refusal accuracy**: the 5 unanswerable questions are refused. **False-refusal rate**: answerable questions that were refused.

## Run it locally

With Docker (needs a free [Groq](https://console.groq.com/keys) or [Gemini](https://aistudio.google.com/apikey) key):

```bash
cp .env.example .env              # put GROQ_API_KEY=... in it
docker compose up --build         # first start ingests data and documents (~2 min)
open http://localhost:8080        # API docs: http://localhost:8000/docs
```

With no API key, use a local model: set `LLM_PROVIDER=ollama` and run
`docker compose --profile local-llm up --build`, then
`docker compose exec ollama ollama pull qwen3:8b`.

Without Docker (Python 3.11 and [uv](https://docs.astral.sh/uv/)):

```bash
docker run -d -p 5432:5432 -e POSTGRES_USER=mineguard -e POSTGRES_PASSWORD=mineguard pgvector/pgvector:pg16
uv sync --all-groups && uv run python -m app.ingest      # DATABASE_URL in .env
uv run uvicorn app.api.main:app --reload                  # API on :8000
cd frontend && npm install && npm run dev                 # UI on :5173
```

Tests and checks: `uv run pytest` (99 tests; DB tests skip when Postgres is not running),
`uv run ruff check .`, `uv run mypy app`. AWS deployment: see [DEPLOY.md](DEPLOY.md).

## API

| Endpoint | |
|---|---|
| `POST /chat` `{session_id, message}` | `{answer, citations[], tool_calls[], latency_ms, intent, grounding, tokens}` |
| `POST /chat/stream` | Server-sent events: `token` (draft tokens), `step` (graph node + tools), `final` (grounded answer + citations), `error` |
| `GET /health` | DB reachable, readings and chunk counts, LLM in use |
| `GET /sensors/{node_id}/series?gas=&from=&to=` | Readings, true values, fault and alarm flags (defaults to the node's latest shift, max 24 h) |

Every request writes one structured JSON log line (request id, path, status, latency). Every chat
also logs the session, intent, tool calls, tokens used (summed across all LLM calls, including the
ones inside tools) and the number of unsupported claims removed. When the LLM fails, the call is
retried 3 times with jittered exponential backoff and then returns `503` with a clear message.

## Design decisions and trade-offs

- **Explicit `StateGraph` instead of an agent executor**: every node is a plain function that can be tested with a fake LLM (see [tests/test_api.py](tests/test_api.py)), and the tool loop has a hard cap.
- **Postgres for everything**: one database for sensor tables, vectors and checkpoints means one backup, one connection string and transactional ingestion. A dedicated vector DB is not needed at ~440 chunks.
- **Chunks of 500 tokens, not 800**: `bge-small-en-v1.5` truncates input at 512 tokens, so anything past that in an 800-token chunk would never be embedded. Chunks are counted with the embedding model's own tokenizer, with 80 tokens of overlap.
- **BM25 alongside vectors**: regulations are full of exact terms and numbers ("0.75", "Reg. 169", "one and a quarter") that dense embeddings blur. RRF merges the two rank lists without tuning score scales. BM25 runs in memory (rank-bm25) because the corpus is small. Postgres full-text search is the swap-in for a larger corpus.
- **A semantic view for text-to-SQL**: `v_readings` pre-joins node, shift, limits, alarm and fault flags, so the LLM writes simple single-table queries. The schema stays normalised underneath.
- **Defence in depth for LLM-written SQL**: the parser guard, a read-only role, a read-only session and a timeout. Each layer would stop a bad query on its own.
- **Deterministic tools where an LLM isn't needed**: thresholds and forecasting are plain Python with cited sources, so they are exact and unit-testable.
- **Grounding split into a deterministic and an LLM part**: my first version asked the LLM to list unsupported claims and rewrite the answer. On an 8B local model it produced false positives and replaced correct, cited answers with refusals. Numbers are the facts that matter most in a safety answer, and they can be checked exactly. Only the qualitative sentences go to the judge, which outputs short JSON (indices only), so the check is also faster. The trade-off: a sentence whose numbers are all correct but whose conclusion is wrong is not caught.
- **Local embeddings, pluggable LLM**: embeddings cost nothing and work offline (the model is baked into the image). The LLM is one env var: Groq, Gemini or Ollama.

## Limitations

- The sensor data is **simulated**. The node mapping (`node = shift % 10 + 1`) is an assumption made at ingestion, because CoalMineSim has no physical nodes. Every node's last five shifts are dust events, because the benchmark is generated in scenario blocks.
- Fault labels come from the simulator. The forecast drops readings labelled faulty, which a real deployment would have to detect itself.
- CMR 2017 gives no numeric limits for CO or H2S. CO uses the DGMS 50 ppm withdrawal rule from the 2018 gazette notification; H2S uses the NIOSH ceiling that CoalMineSim cites.
- The scanned DGMS circulars compilation is not ingested (it needs OCR). Hindi pages of the gazette are dropped.
- The LLM half of the grounding check uses the same model as the agent, so a weak model can miss or over-flag qualitative claims. RAGAS shares this judge bias.
- The query-expansion synonym list is hand-written for this corpus.
- There is no authentication or per-user rate limiting. See the hardening checklist in [DEPLOY.md](DEPLOY.md).

## Project layout

```
app/
  api/        FastAPI app, request/response schemas
  agent/      LangGraph graph, prompts, LLM factory with retry/backoff
  tools/      query_sensor_db, sql_guard, check_thresholds, forecast_crossing, search_regulations
  ingest/     sensor CSV loader, document pipeline, CLI (python -m app.ingest)
  db/         schema.sql (tables + v_readings view), connections, read-only role setup
  retrieval.py  embeddings, PGVector store, BM25 index, reciprocal rank fusion
config/thresholds.yaml   gas limits with document/page citations
data/       CoalMineSim benchmark (gzipped CSVs) + provenance
docs/       regulation PDFs, datasheets, CoalMineSim docs (see docs/SOURCES.md)
eval/       golden_set.jsonl, run_eval.py, results.md
tests/      unit, integration (mocked LLM) and DB tests
frontend/   React + Vite + TypeScript UI, nginx config
infra/terraform/   EC2 + security group
```

## Credits

Sensor data: P. Y. Pawar, N. Narang and K. R. Anupama, *CoalMineSim: a ground-truth simulator of
faulty gas and dust sensors in underground coal mines*, v2.5.0, 2026 (MIT code, CC BY 4.0 data).
Document sources are listed in [docs/SOURCES.md](docs/SOURCES.md).
