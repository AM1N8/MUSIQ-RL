import { useEffect, useMemo, useRef, useState } from 'react'
import { useApp, reducedMotion } from '../lib/app'
import { glow } from '../lib/math'
import type { Play, Track } from '../lib/types'

const PAD = 26
/** Push labels apart vertically until none overlap. Widths are estimated from their length. */
function separate(labels: { text: string; x: number; y: number }[]) {
  const placed: { text: string; x: number; y: number }[] = []
  for (const label of [...labels].sort((a, b) => a.y - b.y)) {
    const spot = { ...label }
    const hits = (other: typeof spot) =>
      Math.abs(other.x - spot.x) < (other.text.length + spot.text.length) * 3.3 + 8 && Math.abs(other.y - spot.y) < 15
    for (let guard = 0; guard < 20 && placed.some(hits); guard++) spot.y += 5
    placed.push(spot)
  }
  return placed
}

const MARK_COLOURS = ['#e2604f', '#e2604f', '#9aa1a3', '#1fa39a', '#1fa39a']

/** Where a family's tracks are densest, so labels sit on a cluster and not between two. */
function labelSpots(tracks: Track[], families: string[]) {
  return families.map((family) => {
    const own = tracks.filter((t) => t.family === family)
    const sample = own.filter((_, i) => i % 3 === 0)
    let best = own[0]!
    let most = -1
    for (const a of sample) {
      const near = own.filter((b) => (a.x - b.x) ** 2 + (a.y - b.y) ** 2 < 0.004).length
      if (near > most) [best, most] = [a, near]
    }
    return { family, x: best.x, y: best.y }
  })
}

interface Props {
  /** The agent's score of every track as a 0-255 percentile. */
  landscape: number[]
  history: Play[]
  current: number
}

/** Every track in the catalog, placed by sound and lit by the agent's current opinion of it. */
export function MusicMap({ landscape, history, current }: Props) {
  const { tracks, families } = useApp()
  const canvas = useRef<HTMLCanvasElement>(null)
  const shown = useRef<Float32Array | null>(null)
  const [size, setSize] = useState({ width: 0, height: 0 })
  const [hover, setHover] = useState<number | null>(null)
  const spots = useMemo(() => labelSpots(tracks, families), [tracks, families])

  const place = (track: Track) => ({
    x: PAD + track.x * (size.width - 2 * PAD),
    y: PAD + track.y * (size.height - 2 * PAD),
  })

  useEffect(() => {
    const element = canvas.current!.parentElement!
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry!.contentRect
      setSize({ width, height })
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [])

  useEffect(() => {
    const element = canvas.current!
    const { width, height } = size
    if (!width) return
    const ratio = Math.min(devicePixelRatio || 1, 2)
    element.width = width * ratio
    element.height = height * ratio
    const context = element.getContext('2d')!
    context.setTransform(ratio, 0, 0, ratio, 0, 0)
    const from = shown.current?.slice() ?? Float32Array.from(landscape)
    const now = new Float32Array(landscape.length)
    const order = landscape.map((_, i) => i).sort((a, b) => landscape[a]! - landscape[b]!)
    const spot = tracks.map(place)
    const started = performance.now()
    const duration = reducedMotion() ? 0 : 650
    let frame = 0

    const draw = (time: number) => {
      const t = duration ? Math.min((time - started) / duration, 1) : 1
      const eased = 1 - (1 - t) ** 3
      context.clearRect(0, 0, width, height)
      for (const i of order) {
        now[i] = from[i]! + (landscape[i]! - from[i]!) * eased
        // Percentiles are uniform; the power keeps most of the map dark and the top lit.
        const level = (now[i]! / 255) ** 5
        const [r, g, b] = glow(0.12 + 0.88 * level)
        const { x, y } = spot[i]!
        if (level > 0.75) {
          context.fillStyle = `rgba(${r},${g},${b},0.13)`
          context.beginPath()
          context.arc(x, y, 8, 0, 7)
          context.fill()
        }
        context.fillStyle = `rgb(${r},${g},${b})`
        context.beginPath()
        context.arc(x, y, 1.5 + level * 1.4, 0, 7)
        context.fill()
      }
      shown.current = now
      if (t < 1) frame = requestAnimationFrame(draw)
    }
    frame = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(frame)
    // `place` depends only on `size`.
  }, [landscape, size, tracks])

  const trail = history.map((play) => ({ ...play, ...place(tracks[play.track]!) }))
  const here = place(tracks[current]!)
  const path = [...trail, here].slice(-9)
  const hovered = hover === null ? null : tracks[hover]!

  const labels = separate(
    spots.map(({ family, x, y }) => ({
      text: family,
      x: Math.min(Math.max(PAD + x * (size.width - 2 * PAD), 48), size.width - 60),
      y: PAD + y * (size.height - 2 * PAD) - 10,
    })),
  )

  const findNearest = (event: React.PointerEvent) => {
    const box = event.currentTarget.getBoundingClientRect()
    const [px, py] = [event.clientX - box.left, event.clientY - box.top]
    let best = -1
    let distance = 18 ** 2
    tracks.forEach((track, i) => {
      const { x, y } = place(track)
      const d = (x - px) ** 2 + (y - py) ** 2
      if (d < distance) [best, distance] = [i, d]
    })
    setHover(best < 0 ? null : best)
  }

  return (
    <div className="map" onPointerMove={findNearest} onPointerLeave={() => setHover(null)}>
      <canvas ref={canvas} role="img" aria-label="Map of the catalog. Brighter tracks are ones the agent currently rates higher for you." />
      {size.width > 0 && (
        <svg className="map-overlay" width={size.width} height={size.height} aria-hidden="true">
          {size.width > 420 && labels.map(({ text, x, y }) => <text key={text} className="map-label" x={x} y={y}>{text}</text>)}
          <polyline className="map-trail" points={path.map((p) => `${p.x},${p.y}`).join(' ')} />
          {trail.map((play, i) => (
            <circle key={i} cx={play.x} cy={play.y} r="5" fill={MARK_COLOURS[play.feedback]} className="map-played" />
          ))}
          <g className="map-here" transform={`translate(${here.x} ${here.y})`}>
            <circle r="13" className="map-pulse" />
            <circle r="7" className="map-ring" />
            <circle r="2.5" className="map-core" />
          </g>
          {hovered && <circle cx={place(hovered).x} cy={place(hovered).y} r="6" className="map-hover" />}
        </svg>
      )}
      {hovered && (
        <div className="tip" style={{ left: Math.min(place(hovered).x + 14, size.width - 210), top: Math.min(place(hovered).y + 14, size.height - 84) }}>
          <strong>{hovered.title}</strong>
          <span>{hovered.artists}</span>
          <span>{hovered.genre}, rated above {Math.round((landscape[hovered.index]! / 255) * 100)}% of tracks</span>
        </div>
      )}
    </div>
  )
}
