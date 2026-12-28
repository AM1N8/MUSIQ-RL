import { useMemo } from 'react'
import { sleeveColours, soundprint } from '../lib/soundprint'
import type { Track } from '../lib/types'

/** Cover art drawn from the track's audio features; see lib/soundprint.ts. */
export function Sleeve({ track, className = '' }: { track: Track; className?: string }) {
  const { path, colours, turn } = useMemo(() => {
    const spokes = soundprint(track)
    const path = spokes
      .map((length, i) => {
        const angle = (i / spokes.length) * 2 * Math.PI - Math.PI / 2
        const from = 13
        const to = 16 + length * 28
        const [x, y] = [Math.cos(angle), Math.sin(angle)]
        return `M${(50 + x * from).toFixed(1)} ${(50 + y * from).toFixed(1)}L${(50 + x * to).toFixed(1)} ${(50 + y * to).toFixed(1)}`
      })
      .join('')
    return { path, colours: sleeveColours(track), turn: (track.index * 47) % 360 }
  }, [track])
  return (
    <svg className={`sleeve ${className}`} viewBox="0 0 100 100" role="img" aria-label={`Sound print of ${track.title}`}>
      <rect width="100" height="100" fill={colours.paper} />
      <path d={path} stroke={colours.ink} strokeWidth="1.1" strokeLinecap="round" transform={`rotate(${turn} 50 50)`} />
      <circle cx="50" cy="50" r="8.5" fill={colours.spot} />
      <circle cx="50" cy="50" r="1.4" fill={colours.paper} />
    </svg>
  )
}
