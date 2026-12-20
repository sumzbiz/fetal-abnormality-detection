// Small SVG charts for the Model performance page. Thin marks, hairline grid, text in text inks,
// one series colour (blue) and a one-hue blue ramp for magnitudes; values are labelled or shown
// on hover, and every number comes from the evaluation reports.

import { useState, type ReactNode } from "react";

// Colours come from the theme (styles.css), so the charts follow the light and dark themes.
const SERIES = "var(--series)";
const SERIES_2 = "var(--series-2)";
const INK = "var(--ink)";
const INK_2 = "var(--ink-2)";
const INK_3 = "var(--ink-3)";
const GRID = "var(--chart-grid)";
const AXIS = "var(--line-strong)";
const SURFACE = "var(--panel)";
const RAMP_STEPS = 8; // --ramp-0 (least) to --ramp-7 (most), one hue

export function rampColour(t: number): string {
  const x = Math.max(0, Math.min(1, t)) * (RAMP_STEPS - 1);
  const i = Math.floor(x);
  const j = Math.min(RAMP_STEPS - 1, i + 1);
  const f = Math.round((x - i) * 1000) / 10;
  return `color-mix(in srgb, var(--ramp-${j}) ${f}%, var(--ramp-${i}))`;
}

/* ---------------------------------------------------------------- hover tooltip */

export function useTip() {
  const [tip, setTip] = useState<{ x: number; y: number; content: ReactNode } | null>(null);
  const show = (e: React.MouseEvent | React.FocusEvent, content: ReactNode) => {
    if ("clientX" in e) setTip({ x: e.clientX, y: e.clientY, content });
    else {
      const r = (e.target as Element).getBoundingClientRect();
      setTip({ x: r.right, y: r.top, content });
    }
  };
  const hide = () => setTip(null);
  const node = tip ? (
    <div className="chart-tip" style={{ left: tip.x + 14, top: tip.y + 12 }} role="tooltip">
      {tip.content}
    </div>
  ) : null;
  return { show, hide, node };
}

/* ---------------------------------------------------------------- confusion matrix */

export function ConfusionMatrix({ names, matrix }: { names: string[]; matrix: number[][] }) {
  const { show, hide, node } = useTip();
  // Columns are numbered as the rows, so no rotated labels are needed and the matrix fits its card.
  const k = names.length;
  const cell = 25;
  const left = 206;
  const top = 8;
  const bottom = 24;
  const width = left + k * cell + 4;
  const height = top + k * cell + bottom;
  const support = matrix.map((row) => row.reduce((a, b) => a + b, 0));
  return (
    <div style={{ overflowX: "auto" }}>
      <svg width={width} height={height} role="img" aria-label="Confusion matrix on the test set">
        {names.map((n, i) => (
          <g key={`r${i}`}>
            <text x={2} y={top + i * cell + cell / 2 + 4} fontSize="11" fill={INK_3}>
              {i + 1}
            </text>
            <text x={left - 8} y={top + i * cell + cell / 2 + 4} textAnchor="end" fontSize="12" fill={support[i] > 0 ? INK : INK_3}>
              {n} {support[i] > 0 ? `(${support[i].toFixed(0)})` : ""}
            </text>
          </g>
        ))}
        {names.map((n, j) => (
          <text key={`c${j}`} x={left + j * cell + cell / 2} y={top + k * cell + 16} textAnchor="middle" fontSize="11" fill={INK_2}>
            <title>{n}</title>
            {j + 1}
          </text>
        ))}
        {matrix.map((row, i) =>
          row.map((v, j) => {
            const share = support[i] > 0 ? v / support[i] : 0;
            const empty = support[i] === 0;
            return (
              <g key={`${i}-${j}`}>
                <rect
                  x={left + j * cell + 1}
                  y={top + i * cell + 1}
                  width={cell - 2}
                  height={cell - 2}
                  rx={3}
                  fill={empty ? "var(--chart-empty)" : v > 0 ? rampColour(0.12 + share * 0.88) : "var(--chart-zero)"}
                  stroke={i === j ? INK_3 : "none"}
                  strokeWidth={i === j ? 1 : 0}
                  tabIndex={v > 0 ? 0 : -1}
                  onMouseMove={(e) =>
                    show(
                      e,
                      empty ? (
                        <>{names[i]}: no test pictures</>
                      ) : (
                        <>
                          True <b>{names[i]}</b>, suggested <b>{names[j]}</b>
                          <br />
                          {(share * 100).toFixed(0)}% of the class ({v.toFixed(2)} of {support[i].toFixed(0)} pictures)
                        </>
                      ),
                    )
                  }
                  onFocus={(e) => show(e, <>{names[i]} → {names[j]}: {(share * 100).toFixed(0)}%</>)}
                  onMouseLeave={hide}
                  onBlur={hide}
                />
                {v > 0 && share >= 0.995 - 1e-9 && (
                  <text x={left + j * cell + cell / 2} y={top + i * cell + cell / 2 + 4} textAnchor="middle" fontSize="10" fill="var(--ramp-on-hi)" pointerEvents="none">
                    ✓
                  </text>
                )}
              </g>
            );
          }),
        )}
      </svg>
      <p className="small muted" style={{ marginTop: 4 }}>
        Rows: true class (test pictures). Columns: model suggestion, numbered as the rows. Darker = larger share of
        the row.
      </p>
      {node}
    </div>
  );
}

/* ---------------------------------------------------------------- share matrix for a few classes */

/** Rows are true classes; each cell shows its share of the row and its count. */
export function ShareMatrix({
  names,
  matrix,
  rowsLabel,
  colsLabel,
  unit = "images",
}: {
  names: string[];
  matrix: number[][];
  rowsLabel: string;
  colsLabel: string;
  unit?: string;
}) {
  const { show, hide, node } = useTip();
  const k = names.length;
  const cell = 96;
  const left = 124;
  const top = 4;
  const width = left + k * cell + 4;
  const height = top + k * cell + 28;
  const support = matrix.map((row) => row.reduce((a, b) => a + b, 0));
  return (
    <div style={{ overflowX: "auto" }}>
      <svg width={width} height={height} role="img" aria-label={`Matrix of ${rowsLabel} against ${colsLabel}`}>
        {names.map((nm, i) => (
          <text key={`r${i}`} x={left - 10} y={top + i * cell + cell / 2 + 4} textAnchor="end" fontSize="12.5" fill={INK}>
            {nm}
          </text>
        ))}
        {names.map((nm, j) => (
          <text key={`c${j}`} x={left + j * cell + cell / 2} y={top + k * cell + 18} textAnchor="middle" fontSize="11" fill={INK_2}>
            {nm}
          </text>
        ))}
        {matrix.map((row, i) =>
          row.map((v, j) => {
            const share = support[i] > 0 ? v / support[i] : 0;
            const ink = share > 0.55 ? "var(--ramp-on-hi)" : "var(--ramp-on-lo)";
            const cx = left + j * cell + cell / 2;
            const cy = top + i * cell + cell / 2;
            const tip = (
              <>
                True <b>{names[i]}</b>, named <b>{names[j]}</b>
                <br />
                {(share * 100).toFixed(1)}% of the row ({v.toFixed(0)} of {support[i].toFixed(0)} {unit})
              </>
            );
            return (
              <g key={`${i}-${j}`}>
                <rect
                  x={left + j * cell + 1}
                  y={top + i * cell + 1}
                  width={cell - 2}
                  height={cell - 2}
                  rx={4}
                  fill={v > 0 ? rampColour(0.06 + share * 0.94) : "var(--chart-zero)"}
                  stroke={i === j ? INK_3 : "none"}
                  strokeWidth={i === j ? 1 : 0}
                  tabIndex={0}
                  onMouseMove={(e) => show(e, tip)}
                  onFocus={(e) => show(e, tip)}
                  onMouseLeave={hide}
                  onBlur={hide}
                />
                <text x={cx} y={cy + 1} textAnchor="middle" fontSize="15" fontWeight="620" fill={ink} pointerEvents="none">
                  {(share * 100).toFixed(0)}%
                </text>
                <text x={cx} y={cy + 18} textAnchor="middle" fontSize="11" fill={ink} opacity={0.85} pointerEvents="none">
                  {v.toFixed(0)}
                </text>
              </g>
            );
          }),
        )}
      </svg>
      <p className="small muted" style={{ marginTop: 4 }}>
        Rows: {rowsLabel}. Columns: {colsLabel}.
      </p>
      {node}
    </div>
  );
}

/* ---------------------------------------------------------------- horizontal bars with labels */

export function BarRows({
  rows,
  max = 1,
  format = (v: number) => `${Math.round(v * 100)}%`,
}: {
  rows: { label: string; value: number | null; count?: string; note?: string }[];
  max?: number;
  format?: (v: number) => string;
}) {
  return (
    <div className="bar-rows">
      {rows.map((r) => (
        <div className="bar-row" key={r.label}>
          <span>
            {r.label} {r.count && <span className="count">{r.count}</span>}
          </span>
          {r.value === null ? (
            <span className="nm">{r.note ?? "not measurable"}</span>
          ) : (
            <span className="track" aria-hidden="true">
              <i style={{ width: `${Math.max(0.6, (r.value / max) * 100)}%` }} />
            </span>
          )}
          <span className="num" style={{ textAlign: "right" }}>
            {r.value === null ? "" : format(r.value)}
          </span>
        </div>
      ))}
    </div>
  );
}

/* ---------------------------------------------------------------- reliability diagram */

export function Reliability({
  diagram,
  title,
}: {
  diagram: { bin_lower: number[]; bin_upper: number[]; accuracy: number[]; confidence: number[]; weight: number[] };
  title: string;
}) {
  const { show, hide, node } = useTip();
  const w = 520;
  const h = 300;
  const pad = { l: 44, r: 14, t: 30, b: 40 };
  const x = (v: number) => pad.l + v * (w - pad.l - pad.r);
  const y = (v: number) => h - pad.b - v * (h - pad.t - pad.b);
  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} role="img" aria-label={title}>
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} stroke={GRID} />
            <text x={pad.l - 6} y={y(t) + 4} fontSize="10.5" textAnchor="end" fill={INK_3}>
              {Math.round(t * 100)}%
            </text>
            <text x={x(t)} y={h - pad.b + 15} fontSize="10.5" textAnchor="middle" fill={INK_3}>
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}
        <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} stroke={INK_3} strokeWidth="1.5" strokeDasharray="6 4" />
        {diagram.accuracy.map((acc, i) => {
          const x0 = x(diagram.bin_lower[i]) + 1.5;
          const x1 = x(diagram.bin_upper[i]) - 1.5;
          return (
            <rect
              key={i}
              x={x0}
              y={y(acc)}
              width={Math.max(2, x1 - x0)}
              height={Math.max(0, y(0) - y(acc))}
              rx={2}
              fill={SERIES}
              onMouseMove={(e) =>
                show(
                  e,
                  <>
                    Confidence {(diagram.bin_lower[i] * 100).toFixed(0)}–{(diagram.bin_upper[i] * 100).toFixed(0)}%
                    <br />
                    Accuracy {(acc * 100).toFixed(0)}% over {diagram.weight[i].toFixed(1)} pictures
                  </>,
                )
              }
              onMouseLeave={hide}
            />
          );
        })}
        <line x1={pad.l} x2={w - pad.r} y1={y(0)} y2={y(0)} stroke={AXIS} />
        <text x={8} y={14} fontSize="11" fill={INK_2}>
          Share of pictures suggested correctly
        </text>
        <text x={(pad.l + w - pad.r) / 2} y={h - 4} fontSize="11" textAnchor="middle" fill={INK_2}>
          Confidence of the top class
        </text>
      </svg>
      {node}
    </div>
  );
}

/* ---------------------------------------------------------------- referral trade-off */

export function ThresholdCurve({
  curve,
  chosen,
}: {
  curve: { threshold: number; sensitivity: number; normal_referred: number }[];
  chosen: number;
}) {
  const { show, hide, node } = useTip();
  const w = 520;
  const h = 250;
  const pad = { l: 40, r: 16, t: 14, b: 36 };
  const x = (v: number) => pad.l + v * (w - pad.l - pad.r);
  const y = (v: number) => h - pad.b - v * (h - pad.t - pad.b);
  const path = (key: "sensitivity" | "normal_referred") =>
    curve.map((p, i) => `${i ? "L" : "M"}${x(p.threshold).toFixed(1)},${y(p[key]).toFixed(1)}`).join(" ");
  const at = curve.reduce((best, p) => (Math.abs(p.threshold - chosen) < Math.abs(best.threshold - chosen) ? p : best), curve[0]);
  const endS = curve[curve.length - 1];
  // Sensitivity label: above its line, or below it when the line runs along the top.
  const sY = y(curve[0].sensitivity);
  const sLabelY = sY - 8 < pad.t + 12 ? sY + 16 : sY - 8;
  // Normal-referred label: right of the point where that curve crosses 50 %, below the curve.
  const half = curve.find((p) => p.normal_referred >= 0.5);
  const nLabel = half
    ? { x: x(half.threshold) + 10, y: y(0.5) + 4, anchor: "start" as const }
    : { x: x(1) - 4, y: y(endS.normal_referred) - 8, anchor: "end" as const };
  return (
    <div style={{ position: "relative" }}>
      <svg
        width="100%"
        viewBox={`0 0 ${w} ${h}`}
        role="img"
        aria-label="Referral trade-off on the validation set"
        onMouseMove={(e) => {
          const box = (e.currentTarget as SVGSVGElement).getBoundingClientRect();
          const t = ((e.clientX - box.left) / box.width * w - pad.l) / (w - pad.l - pad.r);
          if (t < 0 || t > 1) return hide();
          const p = curve.reduce((b, q) => (Math.abs(q.threshold - t) < Math.abs(b.threshold - t) ? q : b), curve[0]);
          show(
            e,
            <>
              Threshold {(p.threshold * 100).toFixed(0)}%
              <br />
              Abnormal referred {(p.sensitivity * 100).toFixed(0)}%, normal referred {(p.normal_referred * 100).toFixed(0)}%
            </>,
          );
        }}
        onMouseLeave={hide}
      >
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={w - pad.r} y1={y(t)} y2={y(t)} stroke={GRID} />
            <text x={pad.l - 6} y={y(t) + 4} fontSize="10.5" textAnchor="end" fill={INK_3}>
              {Math.round(t * 100)}%
            </text>
            <text x={x(t)} y={h - pad.b + 15} fontSize="10.5" textAnchor="middle" fill={INK_3}>
              {Math.round(t * 100)}%
            </text>
          </g>
        ))}
        <line x1={x(chosen)} x2={x(chosen)} y1={pad.t} y2={y(0)} stroke={INK_3} strokeWidth="1.5" strokeDasharray="6 4" />
        <text x={x(chosen) + 5} y={pad.t + 10} fontSize="11" fill={INK_2}>
          chosen {Math.round(chosen * 100)}%
        </text>
        <path d={path("sensitivity")} fill="none" stroke={SERIES} strokeWidth="2" strokeLinejoin="round" />
        <path d={path("normal_referred")} fill="none" stroke={SERIES_2} strokeWidth="2" strokeLinejoin="round" />
        <circle cx={x(at.threshold)} cy={y(at.sensitivity)} r="4.5" fill={SERIES} stroke={SURFACE} strokeWidth="2" />
        <circle cx={x(at.threshold)} cy={y(at.normal_referred)} r="4.5" fill={SERIES_2} stroke={SURFACE} strokeWidth="2" />
        <text x={x(0) + 6} y={sLabelY} fontSize="11" fill={INK}>
          abnormal scans referred
        </text>
        <text x={nLabel.x} y={nLabel.y} fontSize="11" textAnchor={nLabel.anchor} fill={INK}>
          normal scans referred
        </text>
        <line x1={pad.l} x2={w - pad.r} y1={y(0)} y2={y(0)} stroke={AXIS} />
        <text x={(pad.l + w - pad.r) / 2} y={h - 4} fontSize="11" textAnchor="middle" fill={INK_2}>
          Threshold on the confidence of a "normal" suggestion
        </text>
      </svg>
      {node}
    </div>
  );
}

/* ---------------------------------------------------------------- model comparison (validation) */

export function ComparisonDots({
  rows,
}: {
  rows: { label: string; mean: number; sd: number; seeds: number[]; chosen: boolean; latency?: number }[];
}) {
  const { show, hide, node } = useTip();
  const w = 560;
  const rowH = 34;
  const left = 190;
  const right = 120;
  const h = rows.length * rowH + 30;
  const top = Math.max(...rows.flatMap((r) => [...r.seeds, r.mean + r.sd]));
  const xmax = Math.min(1, Math.max(0.5, Math.ceil((top + 0.05) * 10) / 10));
  const ticks = Array.from({ length: Math.round(xmax / 0.1) + 1 }, (_, i) => i / 10);
  const x = (v: number) => left + (Math.min(v, xmax) / xmax) * (w - left - right);
  return (
    <div>
      <svg width="100%" viewBox={`0 0 ${w} ${h}`} role="img" aria-label="Validation macro-F1 by architecture">
        {ticks.map((t) => (
          <g key={t}>
            <line x1={x(t)} x2={x(t)} y1={4} y2={h - 24} stroke={GRID} />
            <text x={x(t)} y={h - 8} fontSize="10.5" textAnchor="middle" fill={INK_3}>
              {t.toFixed(1)}
            </text>
          </g>
        ))}
        {rows.map((r, i) => {
          const cy = 4 + i * rowH + rowH / 2;
          return (
            <g key={r.label}>
              <text x={left - 10} y={cy + 4} textAnchor="end" fontSize="12.5" fill={INK} fontWeight={r.chosen ? 650 : 400}>
                {r.label}
              </text>
              <rect x={x(0)} y={cy - 5} width={Math.max(1, x(r.mean) - x(0))} height={10} rx={3} fill={r.chosen ? SERIES : "var(--ramp-2)"} />
              <line x1={x(Math.max(0, r.mean - r.sd))} x2={x(r.mean + r.sd)} y1={cy} y2={cy} stroke={INK} strokeWidth="1.5" />
              {r.seeds.map((s, j) => (
                <circle
                  key={j}
                  cx={x(s)}
                  cy={cy}
                  r={4}
                  fill={INK}
                  stroke={SURFACE}
                  strokeWidth="2"
                  onMouseMove={(e) => show(e, <>{r.label}, seed {j}: {s.toFixed(3)}</>)}
                  onMouseLeave={hide}
                />
              ))}
              <text x={w - right + 10} y={cy + 4} fontSize="12" fill={INK} className="num">
                {r.mean.toFixed(3)} ± {r.sd.toFixed(3)}
              </text>
            </g>
          );
        })}
      </svg>
      {node}
    </div>
  );
}
