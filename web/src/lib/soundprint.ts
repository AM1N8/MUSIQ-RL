import type { Track } from './types'
import { AUDIO_FEATURES } from './types'

const SPOKES = 96

/** Each audio feature on a 0-1 scale. */
export function normalisedAudio(track: Track): number[] {
  return AUDIO_FEATURES.map((name) => {
    const value = track.audio[name]
    if (name === 'tempo') return Math.min(Math.max((value - 60) / 140, 0), 1)
    if (name === 'loudness') return Math.min(Math.max((value + 30) / 30, 0), 1)
    return value
  })
}

/**
 * Spoke lengths (0-1) of a track's sound print. Every feature drives one harmonic of the
 * outline, so tracks that sound alike look alike.
 */
export function soundprint(track: Track): number[] {
  const features = normalisedAudio(track)
  const raw = Array.from({ length: SPOKES }, (_, i) => {
    const angle = (i / SPOKES) * 2 * Math.PI
    return features.reduce((sum, value, k) => sum + value * Math.cos((k + 2) * angle + k * 1.7), 0)
  })
  const low = Math.min(...raw)
  const high = Math.max(...raw)
  return raw.map((value) => (value - low) / (high - low || 1))
}

/** Sleeve colours: valence sets the hue from cold to warm, energy the contrast. */
export function sleeveColours(track: Track): { paper: string; ink: string; spot: string } {
  const { valence, energy, acousticness } = track.audio
  const hue = 235 - valence * 205 // blue when sad, orange-red when happy
  const chroma = 0.05 + energy * 0.09
  return {
    paper: `oklch(${0.5 + acousticness * 0.3} ${chroma} ${hue})`,
    ink: `oklch(${acousticness > 0.5 ? 0.22 : 0.95} 0.03 ${hue})`,
    spot: `oklch(${acousticness > 0.5 ? 0.45 : 0.82} ${0.11 + energy * 0.06} ${(hue + 150) % 360})`,
  }
}
