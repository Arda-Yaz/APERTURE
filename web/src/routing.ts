import { useEffect, useState } from 'react'

export type Route = { page: string; query: URLSearchParams }
export function href(page: string, params: Record<string, string | null | undefined> = {}) {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(params)) if (value) query.set(key, value)
  return '#/' + page + (query.size ? '?' + query.toString() : '')
}
export function navigate(page: string, params?: Record<string, string | null | undefined>) {
  location.hash = href(page, params)
}
function readRoute(): Route {
  const [page, search] = location.hash.replace(/^#\/?/, '').split('?', 2)
  return { page: page || 'overview', query: new URLSearchParams(search) }
}
export function useRoute() {
  const [route, setRoute] = useState(readRoute)
  useEffect(() => {
    const update = () => setRoute(readRoute())
    window.addEventListener('hashchange', update)
    return () => window.removeEventListener('hashchange', update)
  }, [])
  return route
}
