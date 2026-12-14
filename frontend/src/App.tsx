import { useEffect, useRef, useState } from "react";
import Chart from "./Chart";
import { fetchSeries, seriesFromSql, streamChat, type ChatResult, type Citation, type Series } from "./api";

interface Turn {
  question: string;
  draft: string;
  steps: string[];
  result?: ChatResult;
  error?: string;
}

const EXAMPLES = [
  "What does the regulation require when CH4 crosses 1.25%?",
  "Which sensors showed faulty readings in shift 12, and were any real hazards missed?",
  "Using the last 20 minutes, is methane on node 4 trending toward its limit as of minute 215 of shift 103?",
  "What was the lowest oxygen reading in shift 62, and does it comply with the regulations?",
];

function newSession(): string {
  const id = crypto.randomUUID();
  localStorage.setItem("mineguard-session", id);
  return id;
}

function citationLabel(c: Citation): string {
  if (c.type === "document") {
    const where = c.page ? `p. ${c.page}` : c.section ? `§ ${c.section}` : "";
    return `${c.title ?? c.source}${where ? `, ${where}` : ""}${c.clause ? ` (${c.clause})` : ""}`;
  }
  if (c.type === "series") return `Sensor series: node ${c.node_id}, ${c.sensor}, shift ${c.shift_id}`;
  return `SQL query (${c.row_count} rows)`;
}

export default function App() {
  const [session, setSession] = useState(() => localStorage.getItem("mineguard-session") ?? newSession());
  const [turns, setTurns] = useState<Turn[]>([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [series, setSeries] = useState<Series | null>(null);
  const bottom = useRef<HTMLDivElement>(null);

  useEffect(() => bottom.current?.scrollIntoView({ behavior: "smooth" }), [turns]);

  const latest = [...turns].reverse().find((t) => t.result)?.result;

  async function updateChart(result: ChatResult) {
    const seriesCitation = result.citations.find((c) => c.type === "series");
    if (seriesCitation) return setSeries(await fetchSeries(seriesCitation));
    const fromSql = result.tool_calls.map(seriesFromSql).find((s) => s !== null);
    if (fromSql) setSeries(fromSql);
  }

  async function ask(question: string) {
    if (!question.trim() || busy) return;
    setBusy(true);
    setInput("");
    const idx = turns.length;
    const patch = (p: Partial<Turn>) =>
      setTurns((ts) => ts.map((t, i) => (i === idx ? { ...t, ...p, steps: p.steps ?? t.steps } : t)));
    setTurns((ts) => [...ts, { question, draft: "", steps: [] }]);
    try {
      let draft = "";
      const steps: string[] = [];
      await streamChat(session, question, (e) => {
        if (e.event === "token") {
          draft += e.data.text;
          patch({ draft });
        } else if (e.event === "step") {
          steps.push(e.data.tool_calls.length ? `${e.data.node}: ${e.data.tool_calls.join(", ")}` : e.data.node);
          patch({ steps: [...steps] });
        } else if (e.event === "final") {
          patch({ result: e.data });
          void updateChart(e.data);
        } else {
          patch({ error: e.data.detail });
        }
      });
    } catch (err) {
      patch({ error: `Request failed: ${String(err)}` });
    } finally {
      setBusy(false);
    }
  }

  return (
    <div className="app">
      <header>
        <h1>MineGuard AI</h1>
        <span className="muted">Safety copilot for underground coal mines</span>
        <button
          className="secondary"
          onClick={() => {
            setSession(newSession());
            setTurns([]);
            setSeries(null);
          }}
        >
          New conversation
        </button>
      </header>

      <main className="chat" aria-live="polite">
        {turns.length === 0 && (
          <div className="examples">
            <p className="muted">Ask about sensor data, alarms, faults, trends or the regulations. For example:</p>
            {EXAMPLES.map((q) => (
              <button key={q} className="example" onClick={() => ask(q)}>
                {q}
              </button>
            ))}
          </div>
        )}
        {turns.map((t, i) => (
          <section key={i} className="turn">
            <div className="question">{t.question}</div>
            <div className="answer">
              {t.error ? (
                <p className="error">{t.error}</p>
              ) : t.result ? (
                <>
                  <p>{t.result.answer}</p>
                  <p className="meta">
                    {(t.result.latency_ms / 1000).toFixed(1)} s · {t.result.tool_calls.length} tool call(s)
                    {t.result.tokens?.total_tokens ? ` · ${t.result.tokens.total_tokens} tokens` : ""}
                    {t.result.grounding?.unsupported_claims?.length
                      ? ` · grounding check removed ${t.result.grounding.unsupported_claims.length} unsupported claim(s)`
                      : ""}
                  </p>
                </>
              ) : (
                <>
                  <p className="draft">{t.draft || "Thinking…"}</p>
                  {t.steps.length > 0 && <p className="meta">{t.steps.join(" → ")}</p>}
                </>
              )}
            </div>
          </section>
        ))}
        <div ref={bottom} />
      </main>

      <form
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          void ask(input);
        }}
      >
        <label htmlFor="q" className="sr-only">
          Question
        </label>
        <input
          id="q"
          value={input}
          onChange={(e) => setInput(e.target.value)}
          placeholder="e.g. Why did shift 103 raise a methane alarm?"
          disabled={busy}
          maxLength={2000}
        />
        <button type="submit" disabled={busy || !input.trim()}>
          {busy ? "Working…" : "Ask"}
        </button>
      </form>

      <aside className="side">
        <h2>Sources</h2>
        {!latest && <p className="muted">Citations for the latest answer appear here.</p>}
        <ul className="citations">
          {latest?.citations.map((c, i) => (
            <li key={i} className={c.cited ? "cited" : ""}>
              <strong>{citationLabel(c)}</strong>
              {c.sql && <pre>{c.sql}</pre>}
              {c.snippet && <p className="snippet">{c.snippet}</p>}
            </li>
          ))}
        </ul>

        <h2>Sensor chart</h2>
        {series ? <Chart series={series} /> : <p className="muted">Charts the sensor series the agent used.</p>}

        {latest && latest.tool_calls.length > 0 && (
          <details>
            <summary>Tool calls ({latest.tool_calls.length})</summary>
            {latest.tool_calls.map((c, i) => (
              <div key={i} className="toolcall">
                <code>
                  {c.name}({JSON.stringify(c.args)})
                </code>
                {c.error && <span className="error"> error</span>}
              </div>
            ))}
          </details>
        )}
      </aside>
    </div>
  );
}
