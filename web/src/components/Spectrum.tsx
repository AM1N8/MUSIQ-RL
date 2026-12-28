import { useState } from 'react'
import { useApp } from '../lib/app'
import { signed } from '../lib/math'
import type { Recommendation } from '../lib/types'

/** The agent's shortlist as a spectrum analyser: one bar per candidate, best first. */
export function Spectrum({ pick }: { pick: Recommendation }) {
  const { tracks } = useApp()
  const [hover, setHover] = useState<number | null>(null)
  const totals = pick.slate.map((c) => c.score + c.steering)
  const low = Math.min(...totals)
  const high = Math.max(...totals)
  const inspected = pick.slate[hover ?? -1]
  const offChart = !pick.slate.some((c) => c.track === pick.track)
  return (
    <div className="spectrum" onPointerLeave={() => setHover(null)}>
      <div className="spectrum-bars">
        {pick.slate.map((candidate, i) => {
          const height = 10 + 90 * ((totals[i]! - low) / (high - low || 1))
          const playing = candidate.track === pick.track
          return (
            <div key={candidate.track} className="spectrum-slot" onPointerEnter={() => setHover(i)}>
              <div className={playing ? 'spectrum-bar is-playing' : 'spectrum-bar'} style={{ height: `${height}%` }} />
            </div>
          )
        })}
      </div>
      <p className="spectrum-caption">
        {inspected ? (
          <>
            <strong>{tracks[inspected.track]!.title}</strong> by {tracks[inspected.track]!.artists}. Score {signed(inspected.score)}
            {inspected.steering !== 0 && <>, knobs {signed(inspected.steering)}</>}, {(inspected.chance * 100).toFixed(1)}% chance of being played.
          </>
        ) : (
          <>
            {pick.rank === 1 ? `Playing the top pick of ${pick.slate_size} candidates.` : `Playing number ${pick.rank} of ${pick.slate_size}, to try something new.`}
            {offChart && ' It is beyond the 48 shown.'}
          </>
        )}
      </p>
    </div>
  )
}
