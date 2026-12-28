import { useRef } from 'react'
import { clamp } from '../lib/math'

interface Props {
  label: string
  low: string
  high: string
  value: number | null
  onChange: (value: number | null) => void
  /** Whether the knob can be left to the agent. */
  auto?: boolean
}

const SWEEP = 270
const angle = (value: number) => -SWEEP / 2 + value * SWEEP

/** A rotary control. Drag vertically, scroll with arrow keys; "Auto" hands it to the agent. */
export function Knob({ label, low, high, value, onChange, auto = true }: Props) {
  const drag = useRef<{ y: number; from: number } | null>(null)
  const shown = value ?? 0.5
  const set = (next: number) => onChange(Math.round(clamp(next, 0, 1) * 20) / 20)

  const onKeyDown = (event: React.KeyboardEvent) => {
    const steps: Record<string, number> = { ArrowUp: 0.05, ArrowRight: 0.05, ArrowDown: -0.05, ArrowLeft: -0.05, PageUp: 0.2, PageDown: -0.2 }
    if (event.key in steps) set(shown + steps[event.key]!)
    else if (event.key === 'Home') set(0)
    else if (event.key === 'End') set(1)
    else return
    event.preventDefault()
  }

  const text = value === null ? 'Agent picks' : value < 0.35 ? low : value > 0.65 ? high : 'Middle'
  return (
    <div className="knob">
      <span className="knob-label">{label}</span>
      <div
        className={value === null ? 'knob-dial is-auto' : 'knob-dial'}
        role="slider"
        tabIndex={0}
        aria-label={`${label}, from ${low} to ${high}`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(shown * 100)}
        aria-valuetext={text}
        onKeyDown={onKeyDown}
        onPointerDown={(event) => {
          event.currentTarget.setPointerCapture(event.pointerId)
          drag.current = { y: event.clientY, from: shown }
        }}
        onPointerMove={(event) => {
          if (drag.current) set(drag.current.from + (drag.current.y - event.clientY) / 130)
        }}
        onPointerUp={() => (drag.current = null)}
        onPointerCancel={() => (drag.current = null)}
      >
        <svg viewBox="0 0 64 64" aria-hidden="true">
          {Array.from({ length: 11 }, (_, i) => (
            <line key={i} x1="32" y1="2" x2="32" y2={i % 5 === 0 ? 7 : 5} className="knob-tick" transform={`rotate(${angle(i / 10)} 32 32)`} />
          ))}
          <circle cx="32" cy="32" r="22" className="knob-body" />
          <circle cx="32" cy="32" r="17.5" className="knob-cap" />
          <line x1="32" y1="12.5" x2="32" y2="22" className="knob-pointer" transform={`rotate(${angle(shown)} 32 32)`} />
        </svg>
      </div>
      <span className="knob-value">{text}</span>
      {auto && (
        <button type="button" className="knob-auto" aria-pressed={value === null} aria-label={`Leave ${label.toLowerCase()} to the agent`} onClick={() => onChange(value === null ? 0.5 : null)}>
          Auto
        </button>
      )}
    </div>
  )
}
