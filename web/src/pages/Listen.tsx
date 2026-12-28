import { useCallback, useEffect, useRef, useState } from 'react'
import { Knob } from '../components/Knob'
import { REACTIONS, ReactionMark, reactionName } from '../components/Marks'
import { Meter } from '../components/Meter'
import { MusicMap } from '../components/MusicMap'
import { Sleeve } from '../components/Sleeve'
import { Spectrum } from '../components/Spectrum'
import { Why } from '../components/Why'
import { api, ApiError } from '../lib/api'
import { message, useApp } from '../lib/app'
import { mean, minutes, signed } from '../lib/math'
import { FEEDBACK, type Feedback, type Preferences, type SessionView } from '../lib/types'

const SAVED = 'musiq.session'
const REWARD = [-1, -0.4, 0, 0.4, 1]

export function Listen() {
  const { tracks, families, agents } = useApp()
  const [view, setView] = useState<SessionView>()
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string>()
  const [previewing, setPreviewing] = useState(false)
  const [draft, setDraft] = useState<Preferences>()
  // Preferences the server has not been told about yet, and the timer that will tell it.
  const unsent = useRef<{ timer: ReturnType<typeof setTimeout>; preferences: Preferences }>(undefined)

  const show = useCallback((next: SessionView) => {
    localStorage.setItem(SAVED, next.id)
    setView((old) => {
      if (old?.recommendation.track !== next.recommendation.track) setPreviewing(false)
      return next
    })
    setDraft(next.preferences)
  }, [])

  const run = useCallback(async (work: () => Promise<SessionView>) => {
    setBusy(true)
    setError(undefined)
    try {
      show(await work())
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(false)
    }
  }, [show])

  const start = useCallback(
    (agent: string, preferences: Partial<Preferences> = {}) =>
      run(() => api.startSession(agent, { ...preferences, hour: new Date().getHours() })),
    [run],
  )

  // Resume the last session, or open a fresh one.
  useEffect(() => {
    const wanted = new URLSearchParams(location.search).get('agent')
    const first = agents.find((a) => a.name === wanted) ?? agents.find((a) => a.name === 'ppo') ?? agents.find((a) => a.kind === 'bandit')!
    const saved = localStorage.getItem(SAVED)
    if (wanted || !saved) {
      history.replaceState(null, '', '/')
      void start(first.name)
      return
    }
    void run(async () => {
      try {
        return await api.session(saved)
      } catch (e) {
        if (e instanceof ApiError && e.status === 404) return api.startSession(first.name, { hour: new Date().getHours() })
        throw e
      }
    })
    // Only on arrival at the page.
  }, [])

  const react = useCallback(
    (feedback: Feedback) => {
      if (!view || busy) return
      const steering = unsent.current
      clearTimeout(steering?.timer)
      unsent.current = undefined
      void run(async () => {
        const next = await api.react(view.id, view.recommendation.track, feedback)
        return steering ? api.steer(view.id, { preferences: steering.preferences }) : next
      })
    },
    [view, busy, run],
  )

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.ctrlKey || event.metaKey || event.altKey || event.repeat) return
      const reaction = REACTIONS.find((r) => r.hotkey === event.key.toUpperCase())
      if (reaction && !(event.target instanceof HTMLSelectElement)) react(reaction.key)
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [react])

  /** Knobs update at once; the agent is asked when they come to rest. */
  const steer = (patch: Partial<Preferences>) => {
    if (!view || !draft) return
    const preferences = { ...draft, ...patch }
    setDraft(preferences)
    clearTimeout(unsent.current?.timer)
    const timer = setTimeout(() => {
      unsent.current = undefined
      void run(() => api.steer(view.id, { preferences }))
    }, 350)
    unsent.current = { timer, preferences }
  }

  if (!view || !draft) {
    return (
      <div className="notice" role="status">
        <p>{error ?? 'Warming up…'}</p>
        {error && <button type="button" className="button" onClick={() => start('bandit')}>Start a new session</button>}
      </div>
    )
  }

  const pick = view.recommendation
  const track = tracks[pick.track]!
  const agent = agents.find((a) => a.name === view.agent)
  const rewards = view.history.map((play) => REWARD[play.feedback]!)
  const cycle = (family: string) => {
    const { families: chosen, muted } = draft
    if (chosen.includes(family)) steer({ families: chosen.filter((f) => f !== family), muted: [...muted, family] })
    else if (muted.includes(family)) steer({ muted: muted.filter((f) => f !== family) })
    else steer({ families: [...chosen, family] })
  }

  return (
    <div className="listen">
      <section className="deck" aria-label="Now playing">
        <Sleeve track={track} />
        <div className="now" aria-live="polite">
          <h1>{track.title}</h1>
          <p>{track.artists}</p>
          <p className="now-meta">{track.genre} · {minutes(track.duration)}{track.explicit && ' · explicit'}</p>
        </div>
        {previewing ? (
          <iframe
            className="player" title={`Spotify player: ${track.title}`} loading="lazy"
            src={`https://open.spotify.com/embed/track/${track.trackId}?theme=0`}
            allow="autoplay; encrypted-media" sandbox="allow-scripts allow-same-origin allow-popups"
          />
        ) : (
          <button type="button" className="button player-button" onClick={() => setPreviewing(true)}>
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1l9 5-9 5z" fill="currentColor" /></svg>
            Open Spotify player
          </button>
        )}
        <div className="reactions" role="group" aria-label="Your reaction">
          {REACTIONS.map((r) => (
            <button key={r.key} type="button" className={`reaction reaction-${r.key}`} disabled={busy} onClick={() => react(r.key)} title={`${r.label} (${r.hotkey})`}>
              <ReactionMark feedback={FEEDBACK.indexOf(r.key)} size={20} />
              {r.label}
            </button>
          ))}
        </div>
        {error && <p className="error" role="alert">{error}</p>}
      </section>

      <section className="glass tuner" aria-label="What the agent hears">
        <header>
          <h2>What the agent thinks you want next</h2>
          <span className="scale"><i /> low to high</span>
        </header>
        <MusicMap landscape={view.landscape} history={view.history} current={pick.track} />
        <Spectrum pick={pick} />
      </section>

      <section className="side">
        <div className="agent-picker">
          <label htmlFor="agent">Recommender</label>
          <select id="agent" value={view.agent} disabled={busy} onChange={(e) => run(() => api.steer(view.id, { agent: e.target.value }))}>
            {agents.filter((a) => a.kind !== 'reference').map((a) => <option key={a.name} value={a.name}>{a.title}</option>)}
          </select>
          <p>{agent?.summary}</p>
        </div>
        <h2>Why this track</h2>
        <Why pick={pick} explains={agent?.explains ?? false} />
        <div className="glass meter-window">
          <Meter value={mean(rewards.slice(-5))} label="Reward, last 5 tracks" />
          <Meter value={mean(rewards)} label="Reward, this session" />
        </div>
      </section>

      <section className="controls" aria-label="Tuning">
        <div className="knobs">
          <Knob label="Energy" low="Calm" high="Intense" value={draft.energy} onChange={(energy) => steer({ energy })} />
          <Knob label="Mood" low="Dark" high="Bright" value={draft.mood} onChange={(mood) => steer({ mood })} />
          <Knob label="Fame" low="Deep cuts" high="Hits" value={draft.fame} onChange={(fame) => steer({ fame })} />
          <Knob label="Discovery" low="Safe" high="Roam" value={draft.discovery} auto={false} onChange={(discovery) => steer({ discovery: discovery ?? 0 })} />
        </div>
        <div className="genres">
          <div className="genres-head">
            <p id="genres-help">Press a genre once to favour it, twice to mute it.</p>
            <label><input type="checkbox" checked={draft.allow_explicit} onChange={(e) => steer({ allow_explicit: e.target.checked })} /> Allow explicit lyrics</label>
          </div>
          <div role="group" aria-label="Genres" aria-describedby="genres-help">
            {families.map((family) => {
              const state = draft.families.includes(family) ? 'favoured' : draft.muted.includes(family) ? 'muted' : 'neutral'
              return (
                <button key={family} type="button" className={`chip is-${state}`} aria-label={`${family}, ${state}`} onClick={() => cycle(family)}>
                  {family}
                </button>
              )
            })}
          </div>
        </div>
      </section>

      <section className="tape" aria-label="This session">
        <header>
          <h2>This session</h2>
          <span>{view.played === 0 ? 'React to the first track to begin' : `${view.played} ${view.played === 1 ? 'track' : 'tracks'}, total reward ${signed(rewards.reduce((a, b) => a + b, 0))}${view.played > 30 ? ' over the last 30' : ''}`}</span>
          <button type="button" className="quiet" disabled={busy} onClick={() => start(view.agent, { ...draft })}>New session</button>
        </header>
        <ol>
          {[...view.history].reverse().map((play, i) => (
            <li key={view.played - i}>
              <Sleeve track={tracks[play.track]!} />
              <span className="tape-title">{tracks[play.track]!.title}</span>
              <span className="tape-mark"><ReactionMark feedback={play.feedback} size={14} />{reactionName(play.feedback)}</span>
            </li>
          ))}
        </ol>
      </section>
    </div>
  )
}
