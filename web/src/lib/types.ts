export const FEEDBACK = ['dislike', 'skip', 'partial', 'full', 'like'] as const
export type Feedback = (typeof FEEDBACK)[number]

export interface Track {
  index: number
  trackId: string
  title: string
  artists: string
  album: string
  genre: string
  family: string
  duration: number
  explicit: boolean
  popularity: number
  x: number
  y: number
  audio: Record<AudioFeature, number>
}

export const AUDIO_FEATURES = [
  'danceability', 'energy', 'valence', 'tempo', 'loudness',
  'acousticness', 'instrumentalness', 'speechiness', 'liveness',
] as const
export type AudioFeature = (typeof AUDIO_FEATURES)[number]

export interface Catalog {
  tracks: Track[]
  families: string[]
}

export interface AgentInfo {
  name: string
  title: string
  kind: 'learned' | 'bandit' | 'rule' | 'reference'
  summary: string
  parameters: number
  explains: boolean
  plans: boolean
}

export interface Preferences {
  families: string[]
  muted: string[]
  allow_explicit: boolean
  energy: number | null
  mood: number | null
  fame: number | null
  discovery: number
  hour: number
}

export interface Contribution {
  key: string
  label: string
  value: number
}

export interface Candidate {
  track: number
  score: number
  steering: number
  chance: number
}

export interface Evidence {
  track: number
  similarity: number
}

export interface Recommendation {
  track: number
  rank: number
  slate_size: number
  contributions: Contribution[]
  liked: Evidence | null
  skipped: Evidence | null
  slate: Candidate[]
}

export interface Play {
  track: number
  feedback: number
}

export interface SessionView {
  id: string
  agent: string
  preferences: Preferences
  played: number
  history: Play[]
  recommendation: Recommendation
  landscape: number[]
  reward?: number
}

export interface SimulatedPlay extends Play {
  reward: number
  appeal: number
  boredom: number
}

export interface SimulatedSession {
  agent: string
  plays: SimulatedPlay[]
  left_early: boolean
  total: number
}

export interface Simulation {
  listener: { anchors: number[]; strength: number[]; hour: number; stated: boolean }
  sessions: SimulatedSession[]
}

export interface Summary {
  return: number
  length: number
  skip_rate: number
  like_rate: number
  diversity: number
  coverage: number
  ndcg: number
}

export interface Comparison extends Summary {
  agent: string
  returns: number[]
}

export interface TrainingParams {
  algorithm: 'ppo' | 'a2c' | 'dqn'
  steps: number
  gamma: number
  learning_rate: number
  entropy: number
  epsilon_end: number
  satiation: number
  seed: number
}

export interface TrainingEvent extends Summary {
  step: number
  total: number
  seconds: number
  loss?: number
  entropy?: number
  epsilon?: number
}

export interface HistoryResponse {
  sessions: {
    id: string
    created_at: string
    agent: string
    events: { position: number; at: string; track: number | null; feedback: number; reward: number; reason: string | null }[]
  }[]
  feedback: number[]
  taste: { family: string; plays: number; reward: number }[]
}

export interface BenchmarkRow extends Summary {
  agent: string
  kind: AgentInfo['kind']
  title: string
  seeds: number
  low: number
  high: number
  per_seed: number[]
  reward_by_position: number[]
  alive_by_position: number[]
}

export interface Benchmark {
  listeners: number
  seeds: number
  rows: BenchmarkRow[]
}

export interface AblationGroup {
  key: string
  title: string
  rows: { label: string; return: number; low: number; high: number; length: number; skip_rate: number; per_seed: number[] }[]
}

export type Curves = Record<string, { step: number[]; mean: number[]; low: number[]; high: number[] }>
