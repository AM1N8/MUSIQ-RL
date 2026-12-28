import { useCallback, useEffect, useMemo, useState } from 'react'
import { api, fetchCatalog } from './lib/api'
import { AppContext, message, navigate, PAGES, usePath, type AppData } from './lib/app'
import type { AgentInfo, Catalog } from './lib/types'
import { HistoryPage } from './pages/History'
import { Lab } from './pages/Lab'
import { Listen } from './pages/Listen'
import { Results } from './pages/Results'
import { Versus } from './pages/Versus'

const VIEWS: Record<string, () => React.ReactNode> = {
  '/': Listen,
  '/versus': Versus,
  '/lab': Lab,
  '/results': Results,
  '/history': HistoryPage,
}

function useFinish() {
  const [finish, setFinish] = useState(() => localStorage.getItem('musiq.finish') ?? 'silver')
  useEffect(() => {
    document.documentElement.dataset.finish = finish
    localStorage.setItem('musiq.finish', finish)
  }, [finish])
  return [finish, () => setFinish((f) => (f === 'silver' ? 'black' : 'silver'))] as const
}

export function App() {
  const path = usePath()
  const [finish, toggleFinish] = useFinish()
  const [catalog, setCatalog] = useState<Catalog>()
  const [agents, setAgents] = useState<AgentInfo[]>([])
  const [error, setError] = useState<string>()

  const refreshAgents = useCallback(async () => setAgents(await api.agents()), [])
  const load = useCallback(() => {
    setError(undefined)
    Promise.all([fetchCatalog().then(setCatalog), refreshAgents()]).catch((e) => setError(message(e)))
  }, [refreshAgents])
  useEffect(load, [load])

  useEffect(() => {
    const page = PAGES.find((p) => p.path === path)
    document.title = page && path !== '/' ? `${page.label} · MUSIQ` : 'MUSIQ'
  }, [path])

  const data = useMemo<AppData | null>(
    () =>
      catalog && agents.length
        ? { ...catalog, agents, refreshAgents, agentTitle: (name) => agents.find((a) => a.name === name)?.title ?? name }
        : null,
    [catalog, agents, refreshAgents],
  )
  const View = VIEWS[path]

  return (
    <>
      <header className="faceplate">
        <a className="wordmark" href="/" onClick={(e) => { e.preventDefault(); navigate('/') }}>MUSIQ</a>
        <nav aria-label="Pages">
          {PAGES.map((page) => (
            <a key={page.path} href={page.path} aria-current={path === page.path ? 'page' : undefined} onClick={(e) => { e.preventDefault(); navigate(page.path) }}>
              {page.label}
            </a>
          ))}
        </nav>
        <button type="button" className="quiet" onClick={toggleFinish}>{finish === 'silver' ? 'Black finish' : 'Silver finish'}</button>
      </header>
      <main>
        {error ? (
          <div className="notice" role="alert">
            <p>{error}</p>
            <button type="button" className="button" onClick={load}>Try again</button>
          </div>
        ) : !data ? (
          <p className="notice" role="status">Loading the catalog…</p>
        ) : (
          <AppContext.Provider value={data}>
            {View ? <View /> : <div className="notice"><p>There is no page here.</p><button type="button" className="button" onClick={() => navigate('/')}>Go to Listen</button></div>}
          </AppContext.Provider>
        )}
      </main>
    </>
  )
}
