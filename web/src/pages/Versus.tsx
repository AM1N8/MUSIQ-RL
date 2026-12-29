import { useEffect, useState } from 'react'
import { Distributions, LineChart } from '../components/charts'
import { ReactionMark, reactionName, REACTIONS } from '../components/Marks'
import { api } from '../lib/api'
import { message, reducedMotion, SLOTS, useApp } from '../lib/app'
import { percent, signed } from '../lib/math'
import { FEEDBACK, type Comparison, type Simulation } from '../lib/types'

const LISTENERS = 400

export function Versus() {
  const { agents, families, tracks, agentTitle } = useApp()
  const has = (name: string) => agents.some((a) => a.name === name)
  const [chosen, setChosen] = useState<string[]>(() => {
    const wanted = new URLSearchParams(location.search).get('agent')
    const lineup = [wanted, 'ppo', 'bandit', 'content'].filter((n): n is string => !!n && has(n))
    return [...new Set(lineup)].slice(0, 3)
  })
  const [tastes, setTastes] = useState<string[]>([])
  const [seed, setSeed] = useState(2)
  const [game, setGame] = useState<Simulation>()
  const [shown, setShown] = useState(0)
  const [focus, setFocus] = useState<{ lane: number; step: number }>()
  const [crowd, setCrowd] = useState<Comparison[]>()
  const [busy, setBusy] = useState<'one' | 'many'>()
  const [error, setError] = useState<string>()
  const longest = game ? Math.max(...game.sessions.map((s) => s.plays.length)) : 0

  const deal = async (nextSeed: number, line = chosen, taste = tastes) => {
    setBusy('one')
    setError(undefined)
    try {
      const result = await api.simulate(line, nextSeed, taste)
      setSeed(nextSeed)
      setGame(result)
      setFocus(undefined)
      setShown(reducedMotion() ? 99 : 1)
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(undefined)
    }
  }
  useEffect(() => void deal(seed), [])

  useEffect(() => {
    if (!game || shown >= longest) return
    const timer = setTimeout(() => setShown((s) => s + 1), 170)
    return () => clearTimeout(timer)
  }, [game, shown, longest])

  const poll = async () => {
    setBusy('many')
    setError(undefined)
    try {
      setCrowd(await api.compare(chosen, seed, LISTENERS))
    } catch (e) {
      setError(message(e))
    } finally {
      setBusy(undefined)
    }
  }

  const pickAgent = (slot: number, name: string) => {
    const next = chosen.map((c, i) => (i === slot ? name : c === name ? chosen[slot]! : c))
    setChosen(next)
    setCrowd(undefined)
    void deal(seed, next)
  }
  const toggleTaste = (family: string) => {
    const next = tastes.includes(family) ? tastes.filter((t) => t !== family) : [...tastes, family].slice(-3)
    setTastes(next)
    void deal(seed, chosen, next)
  }

  const inspected = focus && game?.sessions[focus.lane]?.plays[focus.step]
  const running = (lane: number) => {
    let total = 0
    return game!.sessions[lane]!.plays.slice(0, shown).map((p) => (total += p.reward))
  }

  return (
    <div className="page">
      <header className="page-head">
        <h1>Same listener, different recommenders</h1>
        <p>A simulated listener has a hidden taste, gets bored of repetition, and leaves when annoyed or worn out. Each recommender only sees the reactions.</p>
      </header>

      <div className="toolbar">
        <fieldset>
          <legend>Give the listener a secret taste (up to 3)</legend>
          {families.map((family) => (
            <button key={family} type="button" className={tastes.includes(family) ? 'chip is-favoured' : 'chip'} aria-pressed={tastes.includes(family)} onClick={() => toggleTaste(family)}>{family}</button>
          ))}
        </fieldset>
        <button type="button" className="button" disabled={!!busy} onClick={() => deal(Math.floor(Math.random() * 1e6))}>New listener</button>
      </div>
      {error && <p className="error" role="alert">{error}</p>}

      {game && (
        <section className="glass arena">
          <p className="listener">
            They secretly like{' '}
            {game.listener.anchors.map((t, i) => (
              <span key={i}>{i > 0 && (i === game.listener.anchors.length - 1 ? ' and ' : ', ')}<strong>{tracks[t]!.artists.split(', ')[0]}</strong> ({tracks[t]!.genre})</span>
            ))}
            . {game.listener.stated ? 'They gave a vague hint of this up front.' : 'They told the recommenders nothing.'}
          </p>
          <ul className="legend reactions-legend">
            {REACTIONS.map((r) => <li key={r.key}><ReactionMark feedback={FEEDBACK.indexOf(r.key)} size={14} />{r.short}</li>)}
          </ul>
          {game.sessions.map((session, lane) => {
            const totals = running(lane)
            const over = shown >= session.plays.length
            return (
              <div className="lane" key={lane}>
                <div className="lane-head">
                  <i style={{ background: SLOTS[lane] }} />
                  <select aria-label={`Recommender ${lane + 1}`} value={chosen[lane]} disabled={!!busy} onChange={(e) => pickAgent(lane, e.target.value)}>
                    {agents.map((a) => <option key={a.name} value={a.name}>{a.title}</option>)}
                  </select>
                </div>
                <ol className="lane-plays">
                  {session.plays.slice(0, shown).map((play, step) => (
                    <li key={step}>
                      <button
                        type="button" className={focus?.lane === lane && focus.step === step ? 'cell is-focused' : 'cell'}
                        aria-label={`Track ${step + 1}: ${tracks[play.track]!.title}, ${reactionName(play.feedback)}`}
                        onPointerEnter={() => setFocus({ lane, step })} onFocus={() => setFocus({ lane, step })} onClick={() => setFocus({ lane, step })}
                      ><ReactionMark feedback={play.feedback} /></button>
                    </li>
                  ))}
                </ol>
                <div className="lane-total">
                  <strong>{signed(totals.at(-1) ?? 0)}</strong>
                  <span>{!over ? 'listening' : session.left_early ? `left after ${session.plays.length}` : 'stayed to the end'}</span>
                </div>
              </div>
            )
          })}
          <p className="inspect" aria-live="polite">
            {inspected ? (
              <><strong>{tracks[inspected.track]!.title}</strong> by {tracks[inspected.track]!.artists}, {tracks[inspected.track]!.genre}. {reactionName(inspected.feedback)}. Fresh, they would rate it {signed(inspected.appeal)}; boredom from similar tracks took off {inspected.boredom.toFixed(1)}.</>
            ) : 'Point at a track to see what the listener really thought.'}
          </p>
          <LineChart
            title="Reward collected so far" xLabel="Track" yLabel="Total reward" xMax={Math.max(longest, 8)} height={220} format={(v) => signed(v)}
            series={game.sessions.map((s, lane) => {
              const y = running(lane)
              return { name: agentTitle(s.agent), colour: SLOTS[lane]!, x: y.map((_, i) => i + 1), y }
            })}
          />
        </section>
      )}

      <section className="glass">
        <header>
          <h2>One listener is mostly luck. Ask {LISTENERS}.</h2>
          <button type="button" className="button" disabled={!!busy} onClick={poll}>{busy === 'many' ? 'Playing sessions…' : `Play to ${LISTENERS} listeners`}</button>
        </header>
        {crowd && (
          <>
            <table className="figures">
              <thead><tr><th scope="col">Recommender</th><th scope="col">Reward per session</th><th scope="col">Tracks heard</th><th scope="col">Skipped</th><th scope="col">Loved</th><th scope="col">Variety</th></tr></thead>
              <tbody>
                {crowd.map((c, i) => (
                  <tr key={c.agent}>
                    <th scope="row"><i style={{ background: SLOTS[i] }} />{agentTitle(c.agent)}</th>
                    <td><strong>{signed(c.return, 2)}</strong></td><td>{c.length.toFixed(1)}</td><td>{percent(c.skip_rate)}</td><td>{percent(c.like_rate)}</td><td>{c.diversity.toFixed(2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <Distributions title="Spread of session rewards" xLabel="Reward per session" groups={crowd.map((c, i) => ({ name: agentTitle(c.agent), colour: SLOTS[i]!, values: c.returns }))} />
          </>
        )}
      </section>
    </div>
  )
}
