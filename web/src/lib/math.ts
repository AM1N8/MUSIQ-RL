export const clamp = (value: number, low: number, high: number) => Math.min(high, Math.max(low, value))

export const mean = (values: number[]) =>
  values.length ? values.reduce((sum, value) => sum + value, 0) / values.length : 0

/** Round tick positions covering [low, high]. */
export function ticks(low: number, high: number, count = 5): number[] {
  if (!(high > low)) return [low]
  const rough = (high - low) / count
  const power = 10 ** Math.floor(Math.log10(rough))
  const step = [1, 2, 2.5, 5, 10].map((m) => m * power).find((s) => s >= rough) ?? 10 * power
  const found: number[] = []
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + step * 1e-9; k++) {
    found.push(Number((k * step).toPrecision(12)))
  }
  return found
}

export const scale = (d0: number, d1: number, r0: number, r1: number) => (value: number) =>
  d1 === d0 ? (r0 + r1) / 2 : r0 + ((value - d0) / (d1 - d0)) * (r1 - r0)

/** Counts of `values` in equal bins over [low, high]; values outside go to the end bins. */
export function histogram(values: number[], low: number, high: number, bins: number): number[] {
  const counts = new Array<number>(bins).fill(0)
  for (const value of values) {
    counts[clamp(Math.floor(((value - low) / (high - low)) * bins), 0, bins - 1)]!++
  }
  return counts
}

const RAMP = [
  [30, 38, 43],
  [64, 54, 40],
  [134, 92, 38],
  [214, 143, 46],
  [255, 214, 138],
] as const

/** The display's amber ramp, dark to bright, for t in [0, 1]. */
export function glow(t: number): [number, number, number] {
  const at = clamp(t, 0, 1) * (RAMP.length - 1)
  const i = Math.min(Math.floor(at), RAMP.length - 2)
  const mix = (c: 0 | 1 | 2) => Math.round(RAMP[i]![c] + (at - i) * (RAMP[i + 1]![c] - RAMP[i]![c]))
  return [mix(0), mix(1), mix(2)]
}

export const minutes = (seconds: number) =>
  `${Math.floor(seconds / 60)}:${String(Math.round(seconds % 60)).padStart(2, '0')}`

export const percent = (value: number) => `${Math.round(value * 100)}%`

export const signed = (value: number, digits = 1) => {
  const text = Math.abs(value).toFixed(digits)
  if (Number(text) === 0) return text
  return `${value < 0 ? '−' : '+'}${text}`
}
