import { report } from "@/lib/report";

const W = 600;
const H = 340;
const M = { l: 52, r: 150, t: 16, b: 44 };
const MAX = 0.3;

const x = (a: number) => M.l + (a / MAX) * (W - M.l - M.r);
const y = (v: number) => H - M.b - (Math.min(v, MAX) / MAX) * (H - M.t - M.b);

export function FdrChart() {
  const pts = report.curves[report.main];
  const raw = report.baselines.argmax.all.fdp_mean;
  const thr = report.baselines.threshold.all.fdp_mean;
  const band =
    pts.map((p) => `${x(p.alpha)},${y(p.all_fdp_p95)}`).join(" ") +
    " " +
    [...pts].reverse().map((p) => `${x(p.alpha)},${y(p.all_fdp_p05)}`).join(" ");
  const mean = pts.map((p) => `${x(p.alpha)},${y(p.all_fdp_mean)}`).join(" ");
  const ticks = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3];

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label="Real false-flag rate against the promised alpha">
      {ticks.map((t) => (
        <g key={t}>
          <line x1={M.l} x2={W - M.r} y1={y(t)} y2={y(t)} stroke="var(--color-line)" />
          <text x={M.l - 8} y={y(t) + 4} textAnchor="end" fontSize="12" fill="var(--color-muted)">
            {Math.round(t * 100)}%
          </text>
          <text x={x(t)} y={H - M.b + 18} textAnchor="middle" fontSize="12" fill="var(--color-muted)">
            {t.toFixed(2)}
          </text>
        </g>
      ))}
      <text x={(M.l + W - M.r) / 2} y={H - 6} textAnchor="middle" fontSize="12" fill="var(--color-muted)">
        Risk budget α (promised false-flag rate)
      </text>
      <text
        transform={`translate(14 ${(M.t + H - M.b) / 2}) rotate(-90)`}
        textAnchor="middle"
        fontSize="12"
        fill="var(--color-muted)"
      >
        Real false-flag rate
      </text>

      <line x1={x(0)} y1={y(0)} x2={x(MAX)} y2={y(MAX)} stroke="var(--color-faint)" strokeDasharray="4 4" />
      <text x={x(MAX) + 8} y={y(MAX) + 4} fontSize="12" fill="var(--color-muted)">
        Promise (= α)
      </text>

      <polygon points={band} fill="var(--color-accent-soft)" />
      <polyline points={mean} fill="none" stroke="var(--color-accent)" strokeWidth="2" />
      {pts
        .filter((p) => [0.05, 0.1, 0.2].some((a) => Math.abs(a - p.alpha) < 1e-9))
        .map((p) => (
          <circle key={p.alpha} cx={x(p.alpha)} cy={y(p.all_fdp_mean)} r="3.5" fill="var(--color-accent)" />
        ))}
      <text x={x(0.16) + 10} y={y(0.12)} fontSize="12" fill="var(--color-accent)">
        With the cap (mean of {report.n_splits} splits)
      </text>

      <line x1={x(0)} x2={x(MAX)} y1={y(raw)} y2={y(raw)} stroke="var(--color-ink)" strokeWidth="1.5" />
      <text x={x(MAX) + 8} y={y(raw) - 2} fontSize="12" fill="var(--color-ink)">
        No cap: {(raw * 100).toFixed(1)}%
      </text>
      <text x={x(MAX) + 8} y={y(raw) + 13} fontSize="12" fill="var(--color-muted)">
        (0.5 cut-off: {(thr * 100).toFixed(1)}%)
      </text>
    </svg>
  );
}
