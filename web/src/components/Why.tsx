import { useApp } from '../lib/app'
import { signed } from '../lib/math'
import type { Recommendation } from '../lib/types'

/** What moved this track's score, taken from the model itself. */
export function Why({ pick, explains }: { pick: Recommendation; explains: boolean }) {
  const { tracks } = useApp()
  const rows = pick.contributions.filter((c) => Math.abs(c.value) >= 0.02).slice(0, 6)
  const widest = Math.max(1, ...rows.map((c) => Math.abs(c.value)))
  return (
    <div className="why">
      {rows.length > 0 ? (
        <table className="why-table">
          <caption className="visually-hidden">Contribution of each factor to the score</caption>
          <tbody>
            {rows.map((c) => (
              <tr key={c.key}>
                <th scope="row">{c.label}</th>
                <td className="why-bar">
                  <span className={c.value < 0 ? 'is-against' : 'is-for'} style={{ width: `${(Math.abs(c.value) / widest) * 50}%` }} />
                </td>
                <td className="number">{signed(c.value)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      ) : (
        <p>{explains ? 'Nothing sets this track apart from the rest of the shortlist yet. React to a few tracks first.' : 'This recommender cannot explain individual picks. Try PPO, DQN or the bandit.'}</p>
      )}
      {(pick.liked || pick.skipped) && (
        <dl className="why-evidence">
          {pick.liked && (
            <>
              <dt>Most like, of what you enjoyed</dt>
              <dd>{tracks[pick.liked.track]!.title}<span className="number">{Math.round(pick.liked.similarity * 100)}% alike</span></dd>
            </>
          )}
          {pick.skipped && (
            <>
              <dt>Most like, of what you skipped</dt>
              <dd>{tracks[pick.skipped.track]!.title}<span className="number">{Math.round(pick.skipped.similarity * 100)}% alike</span></dd>
            </>
          )}
        </dl>
      )}
    </div>
  )
}
