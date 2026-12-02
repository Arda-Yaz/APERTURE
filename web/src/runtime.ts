import { useEffect, useRef, useState } from 'react'
import { key, post } from './api'

type RunPointer = { session_id: string; run_id: string }
type RunRequest = { session_id?: string; message: string; goal_id?: string; goal_action?: 'resume' | 'run'; cycles?: number }
type RunEvent = {
  id: string | number; type: string;
  data: { episode_id?: string; turn_id?: string; message?: string; answer?: string; tool?: string; target?: string; preview?: string; permission_id?: string; allowed?: boolean; status?: string }
}
export type Permission = { id: string; tool: string; target: string; preview?: string }
export type ActiveRun = RunPointer & {
  request: RunRequest; events: RunEvent[]; episode?: string; turn?: string; error?: string;
  answer?: string; phase: 'processing' | 'completed' | 'failed'; permission?: Permission
}

export function useRunner(onFinished: () => void) {
  const [run, setRun] = useState<ActiveRun>()
  const [starting, setStarting] = useState(false)
  const [error, setError] = useState('')
  const [liveSessions, setLiveSessions] = useState<Record<string, string>>({})
  const stream = useRef<EventSource | null>(null)
  const busy = useRef(false)
  const finished = useRef(onFinished)
  useEffect(() => { finished.current = onFinished }, [onFinished])
  useEffect(() => () => stream.current?.close(), [])

  async function start(request: RunRequest) {
    if (busy.current) return false
    busy.current = true
    setStarting(true)
    setError('')
    try {
      const pointer = await post<RunPointer>('/runs', request)
      setRun({ ...pointer, request, phase: 'processing', events: [] })
      const channel = new EventSource('/api/runs/' + key(pointer.session_id) + '/' + key(pointer.run_id) + '/events')
      stream.current = channel
      const consume = (event: MessageEvent<string>) => {
        const record = JSON.parse(event.data) as RunEvent
        const episode = record.data.episode_id
        if (episode && !request.goal_id) {
          setLiveSessions(current => current[episode] === pointer.session_id ? current : { ...current, [episode]: pointer.session_id })
        }
        const complete = record.type === 'completed'
        const failed = record.type === 'failed'
        if (complete || failed) {
          channel.close()
          busy.current = false
          finished.current()
        }
        setRun(current => {
          if (!current || current.run_id !== pointer.run_id || current.events.some(item => item.id === record.id)) return current
          let permission = current.permission
          if (record.type === 'permission' && record.data.permission_id) {
            permission = { id: record.data.permission_id, tool: record.data.tool || 'Tool', target: record.data.target || '', preview: record.data.preview }
          }
          if (complete || failed || record.type === 'permission_resolved') permission = undefined
          return {
            ...current,
            events: [...current.events, record],
            episode: record.data.episode_id || current.episode,
            turn: record.data.turn_id || current.turn,
            answer: record.data.answer ?? current.answer,
            error: failed ? record.data.message || 'The run failed.' : undefined,
            phase: complete ? 'completed' : failed ? 'failed' : 'processing',
            permission,
          }
        })
      }
      channel.onmessage = consume
      channel.onerror = () => {
        if (channel.readyState !== EventSource.CLOSED) return
        busy.current = false
        setRun(current => current?.run_id === pointer.run_id ? { ...current, permission: undefined, phase: 'failed', error: 'The connection to this run was closed.' } : current)
        finished.current()
      }
      return true
    } catch (failure) {
      setError(failure instanceof Error ? failure.message : 'The run could not be started.')
      busy.current = false
      return false
    } finally { setStarting(false) }
  }

  async function decide(allow: boolean) {
    if (!run?.permission) return
    await post('/runs/' + key(run.session_id) + '/' + key(run.run_id) + '/permissions/' + key(run.permission.id), { allow })
    setRun(current => current && current.permission?.id === run.permission?.id ? { ...current, permission: undefined } : current)
  }
  return { start, decide, run, liveSessions, starting, error, isBusy: starting || run?.phase === 'processing' }
}
export type Runner = ReturnType<typeof useRunner>
