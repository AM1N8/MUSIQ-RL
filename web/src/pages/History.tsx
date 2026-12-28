import { useCallback, useEffect, useState } from 'react'
import { ReactionMark, reactionName, REACTIONS } from '../components/Marks'
import { Sleeve } from '../components/Sleeve'
import { api } from '../lib/api'
import { message, navigate, useApp } from '../lib/app'
import { signed } from '../lib/math'
import { FEEDBACK, type HistoryResponse } from '../lib/types'

const when = new Intl.DateTimeFormat('en', { dateStyle: 'medium', timeStyle: 'short' })

export function HistoryPage() {
  const { tracks, agentTitle } = useApp()
  const [data, setData] = useState<HistoryResponse>()
  const [error, setError] = useState<string>()
  const [confirming, setConfirming] = useState(false)
  const load = useCallback(() => {
    api.history().then(setData, (e) => setError(message(e)))
  }, [])
  useEffect(load, [load])

  if (error) return <div className="notice" role="alert"><p>{error}</p></div>
  if (!data) return <p className="notice" role="status">Loading your history…</p>
  if (!data.sessions.length) {
    return (
      <div className="notice">
        <h1>Nothing here yet</h1>
        <p>Every track you react to is kept here, on this computer only.</p>
        <button type="button" className="button is-primary" onClick={() => navigate('/')}>Start listening</button>
      </div>
    )
  }

  const total = data.feedback.reduce((a, b) => a + b, 0)
  const download = () => {
    const link = document.createElement('a')
    link.href = URL.createObjectURL(new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' }))
    link.download = 'musiq-history.json'
    link.click()
    URL.revokeObjectURL(link.href)
  }
  const clear = async () => {
    try {
      await api.clearHistory()
      localStorage.removeItem('musiq.session')
      setConfirming(false)
      load()
    } catch (e) {
      setError(message(e))
    }
  }

  return (
    <div className="page">
      <header className="page-head with-actions">
        <h1>{total} {total === 1 ? 'reaction' : 'reactions'} in {data.sessions.length} {data.sessions.length === 1 ? 'session' : 'sessions'}</h1>
        <div className="actions">
          <button type="button" className="button" onClick={download}>Download as JSON</button>
          {confirming ? (
            <>
              <button type="button" className="button is-primary" onClick={clear}>Delete all history</button>
              <button type="button" className="button" onClick={() => setConfirming(false)}>Keep it</button>
            </>
          ) : <button type="button" className="button" onClick={() => setConfirming(true)}>Clear history…</button>}
        </div>
      </header>

      <div className="history-summary">
        <section className="glass">
          <h2>How you reacted</h2>
          <div className="split" role="img" aria-label={REACTIONS.map((r) => `${r.short}: ${data.feedback[FEEDBACK.indexOf(r.key)]}`).join(', ')}>
            {REACTIONS.map((r) => {
              const count = data.feedback[FEEDBACK.indexOf(r.key)]!
              return count > 0 && <span key={r.key} className={`split-${r.key}`} style={{ flexGrow: count }} />
            })}
          </div>
          <ul className="legend">
            {REACTIONS.map((r) => <li key={r.key}><ReactionMark feedback={FEEDBACK.indexOf(r.key)} size={14} />{r.short} <span className="number">{data.feedback[FEEDBACK.indexOf(r.key)]}</span></li>)}
          </ul>
        </section>
        <section className="glass">
          <h2>Average reward by genre</h2>
          <table className="why-table on-glass">
            <tbody>
              {data.taste.map((t) => (
                <tr key={t.family}>
                  <th scope="row">{t.family}</th>
                  <td className="why-bar"><span className={t.reward < 0 ? 'is-against' : 'is-for'} style={{ width: `${Math.abs(t.reward) * 50}%` }} /></td>
                  <td className="number">{signed(t.reward)}</td>
                  <td className="number faint">{t.plays} {t.plays === 1 ? 'track' : 'tracks'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </section>
      </div>

      {data.sessions.map((session, i) => (
        <details className="past" key={session.id} open={i === 0}>
          <summary>
            <span>{when.format(new Date(session.created_at))}</span>
            <span>{agentTitle(session.agent)}</span>
            <span>{session.events.length} {session.events.length === 1 ? 'track' : 'tracks'}</span>
            <span className="past-strip">{session.events.slice(-24).map((e) => <ReactionMark key={e.position} feedback={e.feedback} size={12} />)}</span>
            <span className="number">{signed(session.events.reduce((sum, e) => sum + e.reward, 0))}</span>
          </summary>
          <ol>
            {session.events.map((event) => {
              const track = event.track === null ? null : tracks[event.track]
              return (
                <li key={event.position}>
                  {track ? <Sleeve track={track} /> : <span className="sleeve" />}
                  <span className="past-title">{track ? <><strong>{track.title}</strong> {track.artists}</> : 'No longer in the catalog'}</span>
                  <span>{event.reason ?? ''}</span>
                  <span className="tape-mark"><ReactionMark feedback={event.feedback} size={14} />{reactionName(event.feedback)}</span>
                </li>
              )
            })}
          </ol>
        </details>
      ))}
    </div>
  )
}
