import { useCallback, useEffect, useRef, useState } from 'react'
import { ApiError, key, post, type RecordedSource } from './api'

type RunPointer = { session_id: string; run_id: string }
type RunRequest = { session_id?: string; source?: RecordedSource; message: string; mode?: 'chat' | 'draft'; goal_id?: string; goal_action?: 'resume' | 'run'; cycles?: number }
type RunEvent = {
  id: number; type: string;
  data: { episode_id?: string; turn_id?: string; message?: string; answer?: string; tool?: string; target?: string; preview?: string; permission_id?: string; allowed?: boolean; status?: string }
}
export type Permission = { id: string; tool: string; target: string; preview?: string }
export type ActiveRun = RunPointer & {
  request: RunRequest; events: RunEvent[]; episode?: string; turn?: string; error?: string; readOnly: boolean; restoredFrom?: string;
  answer?: string; phase: 'processing' | 'stopping' | 'completed' | 'failed' | 'stopped'; permission?: Permission
}

const runStorageKey = 'aperture.latestRun'
type SavedRun = RunPointer & { version: 1; origin: string; goal_id?: string }

function savedRun(): SavedRun | undefined {
  try {
    const value = JSON.parse(sessionStorage.getItem(runStorageKey) ?? 'null')
    if (value?.version === 1 && typeof value.session_id === 'string' && typeof value.run_id === 'string'
      && typeof value.origin === 'string') {
      return { version: 1, session_id: value.session_id, run_id: value.run_id, origin: value.origin,
        goal_id: typeof value.goal_id === 'string' ? value.goal_id : undefined }
    }
  } catch { /* Browser storage may be disabled. */ }
}

function rememberRun(value?: SavedRun) {
  try {
    if (value) sessionStorage.setItem(runStorageKey, JSON.stringify(value))
    else sessionStorage.removeItem(runStorageKey)
  } catch { /* Browser storage may be disabled. */ }
}

function runPath(pointer: RunPointer) {
  return '/runs/' + key(pointer.session_id) + '/' + key(pointer.run_id)
}

export function runInProgress(phase?: ActiveRun['phase']) {
  return phase === 'processing' || phase === 'stopping'
}

export function useRunner(onFinished: () => void) {
  const [run, setRun] = useState<ActiveRun>()
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [unavailableSession, setUnavailableSession] = useState<string>()
  const stream = useRef<EventSource | null>(null)
  const busy = useRef(false)
  const finished = useRef(onFinished)
  useEffect(() => { finished.current = onFinished }, [onFinished])

  const connect = useCallback((pointer: RunPointer, request: RunRequest, restoredFrom?: string) => {
    stream.current?.close()
    busy.current = true
    const readOnly = restoredFrom !== undefined
    setRun({ ...pointer, request, phase: 'processing', events: [], readOnly, restoredFrom })

    function subscribe(observing: boolean) {
      const channel = new EventSource('/api' + runPath(pointer) + '/events' + (observing ? '?observe=1' : ''))
      stream.current = channel
      channel.onmessage = (event: MessageEvent<string>) => {
        if (stream.current !== channel) return
        const record = JSON.parse(event.data) as RunEvent
        const terminal = record.type === 'completed' || record.type === 'failed' || record.type === 'stopped'
        if (terminal) {
          channel.close()
          rememberRun()
          busy.current = false
          finished.current()
        }
        setRun(current => {
          if (!current || current.run_id !== pointer.run_id || current.events.some(item => item.id === record.id)) return current
          let permission = current.permission
          if (!observing && record.type === 'permission' && record.data.permission_id) {
            permission = { id: record.data.permission_id, tool: record.data.tool || 'Tool', target: record.data.target || '', preview: record.data.preview }
          }
          const stopping = record.type === 'status' && record.data.status === 'stopping'
          if (terminal || stopping || record.type === 'permission_resolved') permission = undefined
          const phase = record.type === 'completed' || record.type === 'failed' || record.type === 'stopped'
            ? record.type
            : stopping ? 'stopping' : current.phase
          return {
            ...current,
            events: [...current.events, record],
            episode: record.data.episode_id || current.episode,
            turn: record.data.turn_id || current.turn,
            answer: record.data.answer ?? current.answer,
            error: phase === 'failed' ? record.data.message || 'The run failed.' : undefined,
            phase,
            permission,
          }
        })
      }
      channel.onerror = () => {
        if (stream.current !== channel) return
        if (!observing) {
          channel.close()
          setRun(current => current?.run_id === pointer.run_id ? { ...current, readOnly: true, permission: undefined } : current)
          subscribe(true)
          return
        }
        if (channel.readyState !== EventSource.CLOSED) return
        busy.current = false
        rememberRun()
        setRun(current => current?.run_id === pointer.run_id ? { ...current, permission: undefined, phase: 'failed', error: 'This run is no longer available for live viewing.' } : current)
        finished.current()
      }
    }

    subscribe(readOnly)
  }, [])

  useEffect(() => {
    const pointer = savedRun()
    if (pointer) connect(pointer, { message: '', goal_id: pointer.goal_id }, pointer.origin)
    else rememberRun()
    return () => stream.current?.close()
  }, [connect])

  async function start(request: RunRequest) {
    if (busy.current) return false
    busy.current = true
    setStarting(true)
    setError('')
    const origin = window.location.hash
    try {
      const pointer = await post<RunPointer>('/runs', request)
      rememberRun({ ...pointer, version: 1, origin, goal_id: request.goal_id })
      connect(pointer, request)
      return true
    } catch (failure) {
      if (request.session_id && failure instanceof ApiError && failure.status === 404) {
        setUnavailableSession(request.session_id)
      }
      setError(failure instanceof Error ? failure.message : 'The run could not be started.')
      busy.current = false
      return false
    } finally { setStarting(false) }
  }

  async function decide(allow: boolean) {
    if (!run?.permission || run.readOnly) return
    await post(runPath(run) + '/permissions/' + key(run.permission.id), { allow })
    setRun(current => current && current.permission?.id === run.permission?.id ? { ...current, permission: undefined } : current)
  }

  async function stop() {
    if (!run || run.readOnly || run.phase !== 'processing') return
    await post(runPath(run) + '/stop', {})
    setRun(current => current?.run_id === run.run_id && current.phase === 'processing'
      ? { ...current, phase: 'stopping', permission: undefined } : current)
  }

  return { start, decide, stop, run, unavailableSession, starting, error, isBusy: starting || runInProgress(run?.phase) }
}
export type Runner = ReturnType<typeof useRunner>
