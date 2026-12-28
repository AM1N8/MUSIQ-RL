import { IntervalPlot, LineChart } from '../components/charts'
import { api } from '../lib/api'
import { SLOTS, useLoad } from '../lib/app'
import { percent } from '../lib/math'
import type { BenchmarkRow } from '../lib/types'

const KIND_COLOUR: Record<BenchmarkRow['kind'], string> = {
  learned: 'var(--slot-1)', bandit: 'var(--slot-2)', rule: 'var(--glass-ink-2)', reference: 'var(--slot-3)',
}
const KIND_NAME: Record<BenchmarkRow['kind'], string> = {
  learned: 'Trained with RL', bandit: 'Bandit, learns per session', rule: 'Fixed rule', reference: 'Cheats, for reference',
}

// One per family: policy gradient, value-based, continuous action.
const CURVES = [['ppo', SLOTS[0]!], ['dqn', SLOTS[1]!], ['sac', SLOTS[2]!]] as const

export function Results() {
  const benchmark = useLoad(api.benchmark)
  const ablations = useLoad(api.ablations)
  const curves = useLoad(api.curves)
  if (benchmark.error) return <div className="notice" role="alert"><p>{benchmark.error}</p></div>
  if (!benchmark.data) return <p className="notice" role="status">Loading results…</p>

  const { rows, listeners, seeds } = benchmark.data
  const ranked = [...rows].sort((a, b) => b.return - a.return)
  const row = (name: string) => rows.find((r) => r.agent === name)
  const best = ranked.find((r) => r.kind === 'learned')
  const rule = ranked.find((r) => r.kind === 'rule')
  const bandit = row('bandit')
  const lineup = [best, bandit, rule].filter((r): r is BenchmarkRow => !!r)
  // Averages over a handful of remaining listeners are noise, so stop where 1 in 20 is left.
  const positions = Math.min(...lineup.map((r) => r.alive_by_position.filter((share) => share >= 0.05).length))
  const learners = CURVES.flatMap(([name, colour]) => {
    const curve = curves.data?.[name]
    return curve ? [{ name: row(name)?.title ?? name, colour, x: curve.step, y: curve.mean, band: { low: curve.low, high: curve.high } }] : []
  })

  return (
    <div className="page">
      <header className="page-head">
        <h1>Does the learning pay off?</h1>
        {best && bandit && rule && (
          <p>
            {best.title} earns {best.return.toFixed(2)} reward per session. The bandit, which needs no training, earns {bandit.return.toFixed(2)}, and the best hand-written rule {rule.return.toFixed(2)}. All of it is measured on {listeners.toLocaleString('en')} simulated listeners that no agent trained on, with {seeds} training runs per learned agent. It says nothing yet about real people.
          </p>
        )}
      </header>

      <section className="glass">
        <IntervalPlot
          title="Reward per session" xLabel="Mean total reward, with 95% interval"
          rows={ranked.map((r) => ({ name: r.title, value: r.return, low: r.low, high: r.high, colour: KIND_COLOUR[r.kind], points: r.per_seed.length > 1 ? r.per_seed : undefined }))}
          note="Small dots are individual training runs."
        />
        <ul className="legend">
          {(Object.keys(KIND_NAME) as BenchmarkRow['kind'][]).map((k) => <li key={k}><i style={{ background: KIND_COLOUR[k] }} />{KIND_NAME[k]}</li>)}
        </ul>
        <div className="table-scroll">
          <table className="figures">
            <thead><tr><th scope="col">Recommender</th><th scope="col">Reward</th><th scope="col">95% interval</th><th scope="col">Tracks heard</th><th scope="col">Skipped</th><th scope="col">Loved</th><th scope="col">Variety</th><th scope="col">Catalog used</th><th scope="col">NDCG@10</th></tr></thead>
            <tbody>
              {ranked.map((r) => (
                <tr key={r.agent}><th scope="row"><i style={{ background: KIND_COLOUR[r.kind] }} />{r.title}</th><td><strong>{r.return.toFixed(2)}</strong></td><td>{r.low.toFixed(2)} to {r.high.toFixed(2)}</td><td>{r.length.toFixed(1)}</td><td>{percent(r.skip_rate)}</td><td>{percent(r.like_rate)}</td><td>{r.diversity.toFixed(2)}</td><td>{percent(r.coverage)}</td><td>{r.ndcg.toFixed(2)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>

      <section className="glass chart-pair">
        <LineChart
          title="Listeners still there" xLabel="Track in the session" yLabel="Share of listeners" yMin={0} format={percent} height={260}
          series={lineup.map((r) => ({ name: r.title, colour: KIND_COLOUR[r.kind], x: r.alive_by_position.map((_, k) => k + 1), y: r.alive_by_position }))}
        />
        <LineChart
          title="Reward by position: learning the listener as it goes" xLabel="Track in the session" yLabel="Mean reward" height={260}
          series={lineup.map((r) => ({ name: r.title, colour: KIND_COLOUR[r.kind], x: r.reward_by_position.slice(0, positions).map((_, k) => k + 1), y: r.reward_by_position.slice(0, positions) }))}
        />
      </section>

      {learners.length > 0 && (
        <section className="glass">
          <LineChart
            title="Learning curves, mean and range over training runs" xLabel="Tracks played in training" yLabel="Validation reward" height={280}
            references={rule ? [{ name: rule.title, y: rule.return }] : []}
            series={learners}
          />
        </section>
      )}

      {ablations.data && (
        <section className="glass ablations">
          {ablations.data.map((group) => (
            <IntervalPlot key={group.key} title={group.title} xLabel="Reward per session" rows={group.rows.map((r) => ({ name: r.label, value: r.return, low: r.low, high: r.high, colour: 'var(--slot-1)', points: r.per_seed }))} />
          ))}
        </section>
      )}
    </div>
  )
}
