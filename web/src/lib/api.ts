import type {
  AgentInfo, AblationGroup, Benchmark, Catalog, Comparison, Curves, Feedback, HistoryResponse,
  Preferences, SessionView, Simulation, Track, TrainingEvent, TrainingParams,
} from './types'
import { AUDIO_FEATURES } from './types'

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message)
  }
}

function describe(detail: unknown, status: number): string {
  if (typeof detail === 'string') return detail
  // FastAPI validation errors are a list of {loc, msg}.
  if (Array.isArray(detail) && detail[0]?.msg) return String(detail[0].msg)
  return `The server answered with an error (${status}).`
}

async function call<T>(method: string, path: string, body?: unknown): Promise<T> {
  let response: Response
  try {
    response = await fetch(`/api${path}`, {
      method,
      headers: body === undefined ? undefined : { 'Content-Type': 'application/json' },
      body: body === undefined ? undefined : JSON.stringify(body),
    })
  } catch {
    throw new ApiError('Cannot reach the server. Is `musiq serve` still running?', 0)
  }
  if (!response.ok) {
    const payload = await response.json().catch(() => null)
    throw new ApiError(describe(payload?.detail, response.status), response.status)
  }
  return response.status === 204 ? (undefined as T) : response.json()
}

type Column = (string | number)[]

export async function fetchCatalog(): Promise<Catalog> {
  const { families, columns } = await call<{ families: string[]; columns: Record<string, Column> }>(
    'GET', '/catalog',
  )
  const at = (name: string, i: number) => columns[name]![i]!
  const tracks: Track[] = columns.track_id!.map((id, i) => ({
    index: i,
    trackId: String(id),
    title: String(at('title', i)),
    artists: String(at('artists', i)),
    album: String(at('album', i)),
    genre: String(at('genre', i)),
    family: String(at('family', i)),
    duration: Number(at('duration_s', i)),
    explicit: Boolean(at('explicit', i)),
    popularity: Number(at('popularity', i)),
    x: Number(at('map_x', i)),
    y: Number(at('map_y', i)),
    audio: Object.fromEntries(AUDIO_FEATURES.map((f) => [f, Number(at(f, i))])) as Track['audio'],
  }))
  return { tracks, families }
}

export const api = {
  agents: () => call<AgentInfo[]>('GET', '/agents'),
  startSession: (agent: string, preferences: Partial<Preferences>) =>
    call<SessionView>('POST', '/sessions', { agent, preferences }),
  session: (id: string) => call<SessionView>('GET', `/sessions/${id}`),
  react: (id: string, track: number, feedback: Feedback) =>
    call<SessionView>('POST', `/sessions/${id}/reactions`, { track, feedback }),
  steer: (id: string, patch: { agent?: string; preferences?: Preferences }) =>
    call<SessionView>('PATCH', `/sessions/${id}`, patch),
  history: () => call<HistoryResponse>('GET', '/history'),
  clearHistory: () => call<{ deleted: number }>('DELETE', '/history'),
  simulate: (agents: string[], seed: number, families: string[]) =>
    call<Simulation>('POST', '/simulations', { agents, seed, families }),
  compare: (agents: string[], seed: number, listeners: number) =>
    call<Comparison[]>('POST', '/comparisons', { agents, seed, listeners }),
  train: (params: TrainingParams) => call<{ id: string }>('POST', '/training', params),
  stopTraining: () => call<void>('DELETE', '/training'),
  benchmark: () => call<Benchmark>('GET', '/results/benchmark'),
  ablations: () => call<AblationGroup[]>('GET', '/results/ablations'),
  curves: () => call<Curves>('GET', '/results/curves'),
}

/** Follow a training run. Returns a function that stops listening (not the run itself). */
export function followTraining(
  id: string,
  onEvent: (event: TrainingEvent) => void,
  onEnd: (status: string, error: string | null) => void,
): () => void {
  const source = new EventSource(`/api/training/${id}/events`)
  let seen = -1
  source.onmessage = (message) => {
    const event = JSON.parse(message.data) as TrainingEvent
    // After a dropped connection the server replays the run from its start.
    if (event.step > seen) {
      seen = event.step
      onEvent(event)
    }
  }
  source.addEventListener('end', (message) => {
    source.close()
    const { status, error } = JSON.parse((message as MessageEvent).data)
    onEnd(status, error)
  })
  source.onerror = () => {
    if (source.readyState === EventSource.CLOSED) onEnd('failed', 'Lost the connection to the server.')
  }
  return () => source.close()
}
