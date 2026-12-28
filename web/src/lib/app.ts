import { createContext, useContext, useEffect, useState } from 'react'
import type { AgentInfo, Catalog } from './types'

export interface AppData extends Catalog {
  agents: AgentInfo[]
  refreshAgents: () => Promise<void>
  agentTitle: (name: string) => string
}

export const AppContext = createContext<AppData | null>(null)

export function useApp(): AppData {
  const data = useContext(AppContext)
  if (!data) throw new Error('useApp must be used inside <AppContext>')
  return data
}

export const PAGES = [
  { path: '/', label: 'Listen' },
  { path: '/versus', label: 'Versus' },
  { path: '/lab', label: 'Lab' },
  { path: '/results', label: 'Results' },
  { path: '/history', label: 'History' },
] as const

export function navigate(path: string) {
  if (path !== location.pathname + location.search) history.pushState(null, '', path)
  dispatchEvent(new PopStateEvent('popstate'))
}

export function usePath(): string {
  const [path, setPath] = useState(location.pathname)
  useEffect(() => {
    const update = () => setPath(location.pathname)
    addEventListener('popstate', update)
    return () => removeEventListener('popstate', update)
  }, [])
  return path
}

export const reducedMotion = () => matchMedia('(prefers-reduced-motion: reduce)').matches

export const message = (error: unknown) =>
  error instanceof Error ? error.message : 'Something went wrong.'

/** Fixed colour slots for agents compared side by side, validated for colour blindness. */
export const SLOTS = ['var(--slot-1)', 'var(--slot-2)', 'var(--slot-3)'] as const

/** Load once on mount. */
export function useLoad<T>(load: () => Promise<T>): { data?: T; error?: string } {
  const [state, setState] = useState<{ data?: T; error?: string }>({})
  useEffect(() => {
    let live = true
    load().then(
      (data) => live && setState({ data }),
      (error) => live && setState({ error: message(error) }),
    )
    return () => {
      live = false
    }
    // The loader is expected to be a stable module-level function.
  }, [load])
  return state
}
