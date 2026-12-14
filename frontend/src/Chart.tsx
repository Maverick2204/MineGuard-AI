import type { Series } from "./api";

const W = 520;
const H = 200;
const PAD = { l: 44, r: 12, t: 12, b: 28 };

/** Small SVG line chart: sensor reading, true value (dashed), alarm limit, faulty readings marked. */
export default function Chart({ series }: { series: Series }) {
  const pts = series.points.filter((p) => p.value !== null || p.true_value !== undefined);
  if (pts.length < 2) return <p className="muted">Not enough data to chart.</p>;

  const times = pts.map((p) => new Date(p.ts.replace(" ", "T")).getTime());
  const values = pts.flatMap((p) => [p.value, p.true_value]).filter((v): v is number => v != null);
  if (series.limit !== undefined) values.push(series.limit);
  const [t0, t1] = [Math.min(...times), Math.max(...times)];
  const [v0, v1] = [Math.min(...values), Math.max(...values)];
  const x = (t: number) => PAD.l + ((t - t0) / (t1 - t0 || 1)) * (W - PAD.l - PAD.r);
  const y = (v: number) => H - PAD.b - ((v - v0) / (v1 - v0 || 1)) * (H - PAD.t - PAD.b);

  const path = (get: (i: number) => number | null | undefined) => {
    let d = "";
    let pen = false;
    pts.forEach((_, i) => {
      const v = get(i);
      if (v == null) {
        pen = false;
        return;
      }
      d += `${pen ? "L" : "M"}${x(times[i]).toFixed(1)},${y(v).toFixed(1)}`;
      pen = true;
    });
    return d;
  };
  const fmtTime = (t: number) => new Date(t).toTimeString().slice(0, 5);
  const hasTruth = pts.some((p) => p.true_value !== undefined);

  return (
    <figure className="chart">
      <figcaption>
        {series.label} {series.unit && `(${series.unit})`}
      </figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${series.label} time series`}>
        <line x1={PAD.l} x2={PAD.l} y1={PAD.t} y2={H - PAD.b} className="axis" />
        <line x1={PAD.l} x2={W - PAD.r} y1={H - PAD.b} y2={H - PAD.b} className="axis" />
        <text x={PAD.l - 6} y={y(v1) + 4} className="tick" textAnchor="end">{v1.toPrecision(3)}</text>
        <text x={PAD.l - 6} y={y(v0) + 4} className="tick" textAnchor="end">{v0.toPrecision(3)}</text>
        <text x={PAD.l} y={H - 8} className="tick">{fmtTime(t0)}</text>
        <text x={W - PAD.r} y={H - 8} className="tick" textAnchor="end">{fmtTime(t1)}</text>
        {series.limit !== undefined && (
          <>
            <line x1={PAD.l} x2={W - PAD.r} y1={y(series.limit)} y2={y(series.limit)} className="limit" />
            <text x={W - PAD.r} y={y(series.limit) - 4} className="tick limit-label" textAnchor="end">
              limit {series.limit}
            </text>
          </>
        )}
        {hasTruth && <path d={path((i) => pts[i].true_value)} className="truth" />}
        <path d={path((i) => pts[i].value)} className="reading" />
        {pts.map((p, i) =>
          p.faulty && p.value != null ? (
            <circle key={i} cx={x(times[i])} cy={y(p.value)} r={2.5} className="faulty" />
          ) : null,
        )}
      </svg>
      <div className="legend">
        <span className="lg reading">reading</span>
        {hasTruth && <span className="lg truth">true value</span>}
        {pts.some((p) => p.faulty) && <span className="lg faulty">faulty reading</span>}
      </div>
    </figure>
  );
}
