import { describe, expect, it } from 'vitest'
import { glow, histogram, minutes, scale, signed, ticks } from './math'
import { soundprint } from './soundprint'
import type { Track } from './types'

describe('ticks', () => {
  it('covers the range with round numbers', () => {
    expect(ticks(0, 10)).toEqual([0, 2, 4, 6, 8, 10])
    expect(ticks(-0.3, 0.3, 3)).toEqual([-0.2, 0, 0.2])
  })
  it('survives an empty range', () => expect(ticks(3, 3)).toEqual([3]))
})

describe('scale', () => {
  it('maps linearly, and to the middle when the domain is a point', () => {
    expect(scale(0, 10, 100, 0)(2.5)).toBe(75)
    expect(scale(4, 4, 0, 10)(4)).toBe(5)
  })
})

describe('histogram', () => {
  it('keeps every value, including outliers and the upper edge', () => {
    expect(histogram([-9, 0, 0.5, 1, 9], 0, 1, 2)).toEqual([2, 3])
  })
})

describe('formatting', () => {
  it('writes durations', () => expect(minutes(185)).toBe('3:05'))
  it('never writes a signed zero', () => {
    expect(signed(-0.04)).toBe('0.0')
    expect(signed(-1.25, 2)).toBe('−1.25')
  })
})

describe('glow', () => {
  it('gets steadily brighter', () => {
    const light = [0, 0.25, 0.5, 0.75, 1].map((t) => glow(t).reduce((a, b) => a + b))
    expect(light).toEqual([...light].sort((a, b) => a - b))
  })
})

describe('soundprint', () => {
  const audio = {
    danceability: 0.7, energy: 0.8, valence: 0.5, tempo: 120, loudness: -6,
    acousticness: 0.1, instrumentalness: 0, speechiness: 0.05, liveness: 0.1,
  }
  const track = { audio } as Track
  it('is normalised and deterministic', () => {
    const print = soundprint(track)
    expect(Math.min(...print)).toBe(0)
    expect(Math.max(...print)).toBe(1)
    expect(soundprint(track)).toEqual(print)
  })
  it('is similar for similar tracks and not for different ones', () => {
    const distance = (a: number[], b: number[]) => a.reduce((s, v, i) => s + Math.abs(v - b[i]!), 0)
    const near = { audio: { ...audio, energy: 0.78 } } as Track
    const far = { audio: { ...audio, energy: 0.1, acousticness: 0.95, instrumentalness: 0.9 } } as Track
    expect(distance(soundprint(track), soundprint(near))).toBeLessThan(
      distance(soundprint(track), soundprint(far)) / 4,
    )
  })
})
