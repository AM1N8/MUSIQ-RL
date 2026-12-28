import { useEffect, useRef, useState } from 'react'
import { LineChart } from '../components/charts'
import { api, followTraining } from '../lib/api'
import { message, navigate, useApp, useLoad } from '../lib/app'
import { percent } from '../lib/math'
import type { TrainingEvent, TrainingParams } from '../lib/types'

const DEFAULTS: TrainingParams = {
  algorithm: 'ppo', steps: 40_000, gamma: 0.9, learning_rate: 0.001, entropy: 0.01, epsilon_end: 0.05, satiation: 1.0, seed: 0,
}
const ALGORITHMS = {
  ppo: 'Tries variations of its policy and keeps, cautiously, what earned more.',
  a2c: 'Like PPO, but takes one bolder step per batch of experience.',
  dqn: 'Predicts the long-run reward of each track, and plays the best prediction.',
}

interface SliderProps {
  label: string
  help: string
  value: number
  min: number
  max: number
  step: number
  format?: (value: number) => string
  disabled: boolean
  onChange: (value: number) => void
}

function Slider({ label, help, value, min, max, step, format = String, disabled, onChange }: SliderProps) {
  return (
    <label className="slider">
      <span>{label}<output>{format(value)}</output></span>
      <input type="range" min={min} max={max} step={step} value={value} disabled={disabled} onChange={(e) => onChange(Number(e.target.value))} />
      <small>{help}</small>
    </label>
  )
}

export function Lab() {
  const { refreshAgents } = useApp()
  const { data: benchmark } = useLoad(api.benchmark)
  const [params, setParams] = useState(DEFAULTS)
  const [events, setEvents] = useState<TrainingEvent[]>([])
  const [ran, setRan] = useState<TrainingParams>()
  const [status, setStatus] = useState<'idle' | 'running' | 'done' | 'stopped' | 'failed'>('idle')
  const [error, setError] = useState<string>()
  const unfollow = useRef<() => void>(undefined)
  useEffect(() => () => unfollow.current?.(), [])

  const running = status === 'running'
  const set = (patch: Partial<TrainingParams>) => setParams((p) => ({ ...p, ...patch }))

  const start = async () => {
    setError(undefined)
    try {
      const { id } = await api.train(params)
      setEvents([])
      setRan(params)
      setStatus('running')
      unfollow.current = followTraining(
        id,
        (event) => setEvents((old) => [...old, event]),
        (end, problem) => {
          setStatus(end as 'done')
          if (problem) setError(problem)
          void refreshAgents()
        },
      )
    } catch (e) {
      setError(message(e))
    }
  }

  const latest = events.at(-1)
  const first = events[0]
  const x = events.map((e) => e.step)
  const series = (name: string, y: number[]) => [{ name, colour: 'var(--slot-1)', x: x.slice(0, y.length), y }]
  // The bundled baselines were measured with the default listeners, so only compare like with like.
  const comparable = (ran ?? params).satiation === DEFAULTS.satiation
  const references = comparable
    ? (benchmark?.rows ?? []).filter((r) => ['random', 'content_fresh'].includes(r.agent)).map((r) => ({ name: r.title, y: r.return }))
    : []
  const usesEpsilon = (ran ?? params).algorithm === 'dqn'

  return (
    <div className="page">
      <header className="page-head">
        <h1>Train an agent and watch it learn</h1>
        <p>This runs real training on your machine: the agent starts knowing nothing and plays tracks to simulated listeners. When it is done you can listen to it yourself.</p>
      </header>
      <div className="lab">
        <form onSubmit={(e) => { e.preventDefault(); void start() }}>
          <fieldset className="switch" disabled={running}>
            <legend>Algorithm</legend>
            {(Object.keys(ALGORITHMS) as TrainingParams['algorithm'][]).map((name) => (
              <label key={name}><input type="radio" name="algorithm" checked={params.algorithm === name} onChange={() => set({ algorithm: name })} />{name.toUpperCase()}</label>
            ))}
          </fieldset>
          <p className="hint">{ALGORITHMS[params.algorithm]}</p>
          <Slider label="Tracks to play" help="More practice, longer run." value={params.steps} min={10_000} max={150_000} step={10_000} format={(v) => v.toLocaleString('en')} disabled={running} onChange={(steps) => set({ steps })} />
          <Slider label="Foresight (γ)" help="0 cares only about the next reaction; higher values plan for the rest of the session." value={params.gamma} min={0} max={0.98} step={0.02} format={(v) => v.toFixed(2)} disabled={running} onChange={(gamma) => set({ gamma })} />
          <Slider label="Learning rate" help="Size of each correction. Too high and learning gets erratic." value={Math.log10(params.learning_rate)} min={-4} max={-2} step={0.25} format={(v) => (10 ** v).toPrecision(1)} disabled={running} onChange={(v) => set({ learning_rate: Number((10 ** v).toPrecision(3)) })} />
          {params.algorithm === 'dqn' ? (
            <Slider label="Final exploration (ε)" help="Share of tracks still picked at random after the warm-up phase." value={params.epsilon_end} min={0} max={0.5} step={0.05} format={percent} disabled={running} onChange={(epsilon_end) => set({ epsilon_end })} />
          ) : (
            <Slider label="Curiosity (entropy bonus)" help="Reward for keeping options open. Too low and it settles early." value={params.entropy} min={0} max={0.1} step={0.005} format={(v) => v.toFixed(3)} disabled={running} onChange={(entropy) => set({ entropy })} />
          )}
          <Slider label="How easily listeners get bored" help="Changes the world, not the agent. At 0, repetition is free." value={params.satiation} min={0} max={3} step={0.2} format={(v) => v.toFixed(1)} disabled={running} onChange={(satiation) => set({ satiation })} />
          <div className="actions">
            {running
              ? <button type="button" className="button" onClick={() => void api.stopTraining()}>Stop</button>
              : <button type="submit" className="button is-primary">{events.length ? 'Train again' : 'Start training'}</button>}
            {!running && events.length > 0 && status !== 'failed' && (
              <>
                <button type="button" className="button" onClick={() => navigate('/?agent=lab')}>Listen to it</button>
                <button type="button" className="button" onClick={() => navigate('/versus?agent=lab')}>Compare it</button>
              </>
            )}
          </div>
          {error && <p className="error" role="alert">{error}</p>}
        </form>

        <section className="glass" aria-label="Training progress">
          <div className="readouts" aria-live="off">
            <div><span>Reward per session</span><strong>{latest ? latest.return.toFixed(2) : '–'}</strong><small>{first && latest && latest !== first ? `started at ${first.return.toFixed(2)}` : 'on 300 test listeners'}</small></div>
            <div><span>Tracks before leaving</span><strong>{latest ? latest.length.toFixed(1) : '–'}</strong><small>of 30 at most</small></div>
            <div><span>Skipped</span><strong>{latest ? percent(latest.skip_rate) : '–'}</strong><small>{latest ? `${percent(latest.like_rate)} loved` : 'of tracks played'}</small></div>
            <div><span>Progress</span><strong>{latest ? percent(latest.step / latest.total) : '–'}</strong><small>{latest ? `${latest.seconds.toFixed(0)} seconds` : 'about a minute'}</small></div>
          </div>
          <progress max={latest?.total ?? 1} value={latest?.step ?? 0} aria-label="Training progress" />
          <LineChart title="Reward per session on listeners it has never met" xLabel="Tracks played in training" yLabel="Reward per session" series={events.length ? series('This run', events.map((e) => e.return)) : []} references={references} xMax={(ran ?? params).steps} height={290} empty="Start training to draw this curve" />
          <div className="chart-pair">
            <LineChart title="Share of tracks skipped" xLabel="Tracks played" yLabel="Skip rate" series={events.length ? series('Skip rate', events.map((e) => e.skip_rate)) : []} xMax={(ran ?? params).steps} yMin={0} format={percent} height={180} />
            <LineChart
              title={usesEpsilon ? 'Exploration rate (ε)' : 'Policy entropy: how undecided it is'} xLabel="Tracks played" yLabel={usesEpsilon ? 'Epsilon' : 'Entropy'} xMax={(ran ?? params).steps} yMin={0} height={180}
              series={events.length > 1 ? [{
                name: usesEpsilon ? 'Epsilon' : 'Entropy', colour: 'var(--slot-1)',
                x: events.filter((e) => (usesEpsilon ? e.epsilon : e.entropy) !== undefined).map((e) => e.step),
                y: events.flatMap((e) => (usesEpsilon ? e.epsilon : e.entropy) ?? []),
              }] : []}
            />
          </div>
        </section>
      </div>
    </div>
  )
}
