import { useEffect, useState } from 'react'

export type Rows<T> = { items: T[]; available: boolean; total: number }
export type RecordedSource = { episode_id: string; turn_id: string }
export type Session = { id: string; started_at: string | null; preview?: string | null; metadata?: { source?: RecordedSource } }
export type Turn = { id: string; turn_id: string; created_at?: string; content: string }
export type EventRecord = {
  id: string; episode_id: string; turn_id: string | null; event_type: string;
  event_class: string | null; actor?: string; content?: string; created_at?: string; seq?: number | null;
  metadata?: Record<string, unknown>; tool_name?: string; status?: string
}
export type Memory = {
  id: string; content: string; category: string; subject: string; source?: string;
  status: string; created_at?: string; updated_at?: string; valid_from?: string;
  valid_until?: string; supersedes_memory_id?: string; event_ids: string[]
}
export type Proposal = {
  id: string; content: string; category: string; subject?: string; status: string;
  created_at?: string; updated_at?: string; decided_at?: string; importance?: number;
  supersedes_memory_id?: string; target_content?: string | null
}
export type Goal = {
  id: string; objective: string; status: string; progress?: string; next_action?: string;
  created_at?: string; updated_at?: string
}
export type GoalAction = {
  id: string; tool_name: string; status: string; result?: unknown;
  created_at?: string; call_event_id?: string; result_event_id?: string; resolution?: string
}
export type TraceReference = { memory_id: string; subject?: string; category?: string; evidence_event_ids?: string[]; valid_from?: string; valid_until?: string }
export type Trace = Record<string, unknown>
export type TurnDetail = {
  events: EventRecord[]; replies: { event: EventRecord; trace: Trace | null }[]; sources: EventRecord[];
  can_continue: boolean
  historical_excerpts: { event_id: string; reply_id: string; snippet: string; speaker?: string; tool_status?: string }[]
  indexed_memories: Record<string, { category: string | null; related_ids: string[] }>
}
export type OverviewData = {
  health: { total: number | null; status: Record<string, number>; owners: Record<string, number>; proposals: Record<string, number> | null; provenance: { records_with_sources: number; fully_resolved_records: number; total_records: number; resolved_links: number; total_links: number } | null };
  episode_count: number | null; categories: Record<string, number>; recent_events: EventRecord[]; recent_memories: Memory[]; evaluation_count: number
}
export type SettingsData = {
  inference: { status: string; model?: string };
  models: Record<string, { endpoint: string; model: string; timeout_seconds: number; retries: number; num_predict: number }>;
  permission_profile: string; require_memory_approval: boolean; experimental: Record<string, boolean>
}
export type Evaluation = {
  id: string; title: string; mode?: string; date?: string; model?: string; complete?: boolean | null;
  groups?: { label: string; metrics: {label: string; value: number | string | null; denominator?: number; numerator?: number}[] }[];
}
export type Graph = {
  nodes: { id: string; type: string; label: string }[];
  edges: { source: string; target: string; type: string }[];
  available: boolean
}

export class ApiError extends Error {
  constructor(message: string, readonly status: number) { super(message) }
}

async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch('/api' + path, { cache: 'no-store', ...init })
  if (response.ok) return response.json()
  const body = await response.json().catch(() => null)
  throw new ApiError(typeof body?.detail === 'string' ? body.detail : 'The workspace service could not process this request.', response.status)
}

export async function post<T>(path: string, payload: unknown): Promise<T> {
  const { token } = await api<{ token: string }>('/bootstrap')
  return api<T>(path, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', 'X-Aperture-Token': token },
    body: JSON.stringify(payload),
  })
}

export function useApi<T>(path: string | null, revision = 0) {
  const [state, setState] = useState<{ path: string | null; revision: number; data?: T; error?: string }>()
  useEffect(() => {
    if (!path) return
    const controller = new AbortController()
    api<T>(path, { signal: controller.signal }).then(
      data => setState({ path, revision, data }),
      (error: Error) => { if (!controller.signal.aborted) setState({ path, revision, error: error.message }) },
    )
    return () => controller.abort()
  }, [path, revision])
  const current = state?.path === path && state?.revision === revision ? state : undefined
  return { data: current?.data, error: current?.error, loading: Boolean(path && !current) }
}

export function endpoint(path: string, parameters: Record<string, string | number | undefined>) {
  const query = new URLSearchParams()
  for (const [key, value] of Object.entries(parameters)) {
    if (value !== '' && value !== undefined) query.set(key, String(value))
  }
  return path + (query.size ? '?' + query.toString() : '')
}

export const key = encodeURIComponent
