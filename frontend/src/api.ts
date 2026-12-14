// Typed client for the MineGuard API (served under /api by Vite in dev and nginx in production).

export interface Citation {
  type: "document" | "sql" | "series";
  tool: string;
  cited: boolean;
  source?: string;
  title?: string;
  page?: number | null;
  section?: string | null;
  clause?: string;
  snippet?: string;
  sql?: string;
  row_count?: number;
  node_id?: number;
  sensor?: string;
  shift_id?: number;
  from?: string;
  to?: string;
}

export interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  output: string | null;
  error: boolean;
}

export interface ChatResult {
  answer: string;
  citations: Citation[];
  tool_calls: ToolCall[];
  latency_ms: number;
  intent?: string;
  grounding?: { checked?: boolean; unsupported_claims?: string[] };
  tokens?: Record<string, number>;
}

export interface SeriesPoint {
  ts: string;
  value: number | null;
  true_value?: number;
  faulty?: boolean;
  alarm?: boolean;
}

export interface Series {
  label: string;
  unit: string;
  limit?: number;
  points: SeriesPoint[];
}

export type StreamEvent =
  | { event: "token"; data: { text: string } }
  | { event: "step"; data: { node: string; tool_calls: string[] } }
  | { event: "final"; data: ChatResult }
  | { event: "error"; data: { detail: string } };

/** POST /chat/stream and call onEvent for every server-sent event. */
export async function streamChat(
  sessionId: string,
  message: string,
  onEvent: (e: StreamEvent) => void,
): Promise<void> {
  const res = await fetch("/api/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ session_id: sessionId, message }),
  });
  if (!res.ok || !res.body) {
    const detail = await res.json().catch(() => ({ detail: res.statusText }));
    onEvent({ event: "error", data: { detail: String(detail.detail ?? res.statusText) } });
    return;
  }
  const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop() ?? "";
    for (const block of blocks) {
      const event = /^event: (.*)$/m.exec(block)?.[1];
      const data = /^data: (.*)$/m.exec(block)?.[1];
      if (event && data) onEvent({ event, data: JSON.parse(data) } as StreamEvent);
    }
  }
}

/** Sensor series for a chart, from GET /sensors/{node}/series. */
export async function fetchSeries(c: Citation): Promise<Series | null> {
  const params = new URLSearchParams({ gas: c.sensor ?? "" });
  if (c.from) params.set("from", c.from);
  if (c.to) params.set("to", c.to);
  const res = await fetch(`/api/sensors/${c.node_id}/series?${params}`);
  if (!res.ok) return null;
  const body = await res.json();
  return {
    label: `Node ${body.node_id} · ${body.sensor}${c.shift_id !== undefined ? ` · shift ${c.shift_id}` : ""}`,
    unit: body.unit,
    limit: body.limit,
    points: body.points,
  };
}

/** If a SQL tool result has a timestamp column and one numeric column, chart it directly. */
export function seriesFromSql(call: ToolCall): Series | null {
  if (call.name !== "query_sensor_db" || !call.output) return null;
  try {
    const out = JSON.parse(call.output) as { columns?: string[]; rows?: unknown[][] };
    const cols = out.columns ?? [];
    const ts = cols.findIndex((c) => c === "ts" || c.includes("time"));
    const val = cols.findIndex((_c, i) => i !== ts && typeof out.rows?.[0]?.[i] === "number");
    if (ts < 0 || val < 0 || (out.rows?.length ?? 0) < 3) return null;
    return {
      label: `Query result: ${cols[val]}`,
      unit: "",
      points: (out.rows ?? []).map((r) => ({ ts: String(r[ts]), value: r[val] as number })),
    };
  } catch {
    return null;
  }
}
