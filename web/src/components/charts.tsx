import { useLayoutEffect, useRef, useState } from 'react'
import { histogram, scale, ticks } from '../lib/math'

/** Measure a container so SVG text is never scaled. */
function useWidth() {
  const ref = useRef<HTMLDivElement>(null)
  const [width, setWidth] = useState(0)
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry!.contentRect.width))
    observer.observe(ref.current!)
    return () => observer.disconnect()
  }, [])
  return [ref, width] as const
}

const compact = (value: number) =>
  Math.abs(value) >= 10_000 ? `${Number((value / 1000).toFixed(1))}K` : value.toLocaleString('en', { maximumFractionDigits: 2 })

export interface Series {
  name: string
  colour: string
  x: number[]
  y: number[]
  band?: { low: number[]; high: number[] }
}

interface LineChartProps {
  title: string
  series: Series[]
  xLabel: string
  yLabel: string
  height?: number
  references?: { name: string; y: number }[]
  /** Fix the x range, so a live chart does not rescale while it fills. */
  xMax?: number
  yMin?: number
  yMax?: number
  format?: (value: number) => string
  empty?: string
}

export function LineChart({ title, series, xLabel, yLabel, height = 240, references = [], xMax, yMin, yMax, format = (v) => v.toFixed(2), empty = 'No data yet' }: LineChartProps) {
  const tickLabel = format(0).endsWith('%') ? format : compact
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const [left, right, top, bottom] = [44, 16, 12, 38]

  const xs = [...new Set(series.flatMap((s) => s.x))].sort((a, b) => a - b)
  const all = [...series.flatMap((s) => [...s.y, ...(s.band?.low ?? []), ...(s.band?.high ?? [])]), ...references.map((r) => r.y)]
  const lowX = xs[0] ?? 0
  const highX = xMax ?? xs.at(-1) ?? 1
  const minimum = Math.min(yMin ?? Infinity, ...all)
  const maximum = Math.max(yMax ?? -Infinity, ...all)
  const margin = (maximum - minimum || 1) * 0.06
  const lowY = all.length ? (minimum === yMin ? minimum : minimum - margin) : 0
  const highY = all.length ? maximum + margin : 1
  const x = scale(Math.min(lowX, highX), highX, left, width - right)
  const y = scale(lowY, highY, height - bottom, top)
  const line = (px: number[], py: number[]) => px.map((v, i) => `${i ? 'L' : 'M'}${x(v).toFixed(1)} ${y(py[i]!).toFixed(1)}`).join('')

  const nearest = (clientX: number, box: DOMRect) => {
    const at = clientX - box.left
    return xs.reduce((best, v, i) => (Math.abs(x(v) - at) < Math.abs(x(xs[best]!) - at) ? i : best), 0)
  }
  const at = hover === null ? undefined : xs[Math.min(hover, xs.length - 1)]

  return (
    <figure className="chart">
      <figcaption>
        <span className="chart-title">{title}</span>
        {series.length > 1 && (
          <ul className="legend">
            {series.map((s) => (
              <li key={s.name}><i style={{ background: s.colour }} />{s.name}</li>
            ))}
          </ul>
        )}
      </figcaption>
      <div ref={ref} className="chart-plot" style={{ height }}>
        {width > 0 && (
          <svg
            width={width} height={height} tabIndex={xs.length ? 0 : -1} role="img"
            aria-label={`${title}. ${yLabel} by ${xLabel}. Use the arrow keys to read values, or open the data table.`}
            onPointerMove={(e) => xs.length && setHover(nearest(e.clientX, e.currentTarget.getBoundingClientRect()))}
            onPointerLeave={() => setHover(null)}
            onBlur={() => setHover(null)}
            onKeyDown={(e) => {
              const move = { ArrowRight: 1, ArrowLeft: -1 }[e.key]
              if (!move || !xs.length) return
              e.preventDefault()
              setHover((i) => Math.min(Math.max((i ?? (move > 0 ? -1 : xs.length)) + move, 0), xs.length - 1))
            }}
          >
            {ticks(lowY, highY, 4).map((v) => (
              <g key={v}>
                <line className="grid" x1={left} x2={width - right} y1={y(v)} y2={y(v)} />
                <text className="tick" x={left - 8} y={y(v) + 4} textAnchor="end">{tickLabel(v)}</text>
              </g>
            ))}
            {ticks(Math.min(lowX, highX), highX, Math.max(2, Math.floor(width / 110))).map((v) => (
              <text key={v} className="tick" x={x(v)} y={height - bottom + 17} textAnchor="middle">{compact(v)}</text>
            ))}
            <text className="axis" x={left} y={height - 4}>{xLabel}</text>
            {references.map((r) => (
              <g key={r.name}>
                <line className="reference" x1={left} x2={width - right} y1={y(r.y)} y2={y(r.y)} />
                <text className="reference-label" x={width - right} y={y(r.y) - 5} textAnchor="end">{r.name} {format(r.y)}</text>
              </g>
            ))}
            {series.map((s) => s.band && (
              <path key={s.name} d={`${line(s.x, s.band.high)}${line([...s.x].reverse(), [...s.band.low].reverse()).replace('M', 'L')}Z`} fill={s.colour} opacity="0.14" />
            ))}
            {at !== undefined && <line className="crosshair" x1={x(at)} x2={x(at)} y1={top} y2={height - bottom} />}
            {series.map((s) => (
              <g key={s.name}>
                <path d={line(s.x, s.y)} className="line" stroke={s.colour} />
                {s.x.length > 0 && <circle cx={x(s.x.at(-1)!)} cy={y(s.y.at(-1)!)} r="4" fill={s.colour} className="dot" />}
              </g>
            ))}
          </svg>
        )}
        {!xs.length && <p className="chart-empty">{empty}</p>}
        {at !== undefined && (
          <div className="tip" style={x(at) > width / 2 ? { right: width - x(at) + 12, top: 8 } : { left: x(at) + 12, top: 8 }}>
            <span>{xLabel} {at.toLocaleString('en')}</span>
            {series.map((s) => {
              const i = s.x.indexOf(at)
              return i < 0 ? null : (
                <span key={s.name} className="tip-row"><i style={{ background: s.colour }} /><strong>{format(s.y[i]!)}</strong>{s.name}</span>
              )
            })}
          </div>
        )}
      </div>
      {xs.length > 0 && (
        <details className="data-table">
          <summary>Show data</summary>
          <div className="table-scroll">
            <table>
              <thead><tr><th scope="col">{xLabel}</th>{series.map((s) => <th scope="col" key={s.name}>{s.name}</th>)}</tr></thead>
              <tbody>
                {xs.map((v) => (
                  <tr key={v}><th scope="row">{v.toLocaleString('en')}</th>{series.map((s) => {
                    const i = s.x.indexOf(v)
                    return <td key={s.name}>{i < 0 ? '' : format(s.y[i]!)}</td>
                  })}</tr>
                ))}
              </tbody>
            </table>
          </div>
        </details>
      )}
    </figure>
  )
}

export interface DotRow {
  name: string
  value: number
  low: number
  high: number
  colour: string
  points?: number[]
}

/** Estimates with confidence intervals, one row each. */
export function IntervalPlot({ title, rows, xLabel, note }: { title: string; rows: DotRow[]; xLabel: string; note?: string }) {
  const [ref, width] = useWidth()
  const [hover, setHover] = useState<number | null>(null)
  const [left, right, rowHeight] = [Math.min(170, width * 0.38), 48, 32]
  const values = rows.flatMap((r) => [r.low, r.high, ...(r.points ?? [])])
  const [low, high] = [Math.min(0, ...values), Math.max(...values)]
  const x = scale(low, high, left + 8, width - right)
  const height = rows.length * rowHeight + 36
  const shown = hover === null ? undefined : rows[hover]
  return (
    <figure className="chart">
      <figcaption><span className="chart-title">{title}</span></figcaption>
      <div ref={ref} className="chart-plot" style={{ height }}>
        {width > 0 && (
          <svg width={width} height={height} role="group" aria-label={title} onPointerLeave={() => setHover(null)}>
            {ticks(low, high, Math.max(2, Math.floor((width - left) / 90))).map((v) => (
              <g key={v}>
                <line className="grid" x1={x(v)} x2={x(v)} y1={0} y2={height - 34} />
                <text className="tick" x={x(v)} y={height - 20} textAnchor="middle">{compact(v)}</text>
              </g>
            ))}
            <text className="axis" x={left + 8} y={height - 3}>{xLabel}</text>
            {rows.map((r, i) => {
              const cy = i * rowHeight + rowHeight / 2
              return (
                <g key={r.name} tabIndex={0} role="img" className="interval-row"
                  aria-label={`${r.name}: ${r.value.toFixed(2)}, 95% interval ${r.low.toFixed(2)} to ${r.high.toFixed(2)}`}
                  onPointerEnter={() => setHover(i)} onFocus={() => setHover(i)} onBlur={() => setHover(null)}>
                  <rect x={0} y={i * rowHeight} width={width} height={rowHeight} className="hit" />
                  <text className="row-label" x={left - 4} y={cy + 4} textAnchor="end">{r.name}</text>
                  <line x1={x(r.low)} x2={x(r.high)} y1={cy} y2={cy} stroke={r.colour} strokeWidth="2" />
                  {r.points?.map((p, k) => <circle key={k} cx={x(p)} cy={cy} r="2.5" fill={r.colour} opacity="0.45" />)}
                  <circle cx={x(r.value)} cy={cy} r="5" fill={r.colour} className="dot" />
                  <text className="value-label" x={x(Math.max(r.high, ...(r.points ?? []))) + 9} y={cy + 4}>{r.value.toFixed(2)}</text>
                </g>
              )
            })}
          </svg>
        )}
        {shown && (
          <div className="tip" style={{ right: 8, top: Math.min(hover! * rowHeight + rowHeight, height - 62) }}>
            <strong>{shown.value.toFixed(2)}</strong>
            <span>{shown.name}</span>
            <span>95% interval {shown.low.toFixed(2)} to {shown.high.toFixed(2)}</span>
          </div>
        )}
      </div>
      {note && <p className="chart-note">{note}</p>}
    </figure>
  )
}

/** Overlaid outlines of several distributions on shared bins. */
export function Distributions({ title, groups, xLabel }: { title: string; groups: { name: string; colour: string; values: number[] }[]; xLabel: string }) {
  const everything = groups.flatMap((g) => g.values)
  const low = Math.floor(Math.min(...everything))
  const high = Math.ceil(Math.max(...everything))
  const bins = Math.max(6, Math.min(24, high - low))
  const width = (high - low) / bins
  const centres = Array.from({ length: bins }, (_, i) => Number((low + (i + 0.5) * width).toFixed(2)))
  return (
    <LineChart
      title={title} xLabel={xLabel} yLabel="Share of listeners" yMin={0} height={220}
      format={(v) => `${(v * 100).toFixed(0)}%`}
      series={groups.map((g) => ({
        name: g.name, colour: g.colour, x: centres,
        y: histogram(g.values, low, high, bins).map((c) => c / g.values.length),
      }))}
    />
  )
}
