import { useState } from 'react'
import { Search } from 'lucide-react'
import { endpoint, useApi } from './api'
import { Button, date, Feedback, label, LinkLine, Panel, Select, sourceHref, State } from './components'

type Match = {
  event_id: string
  episode_id: string
  turn_id: string | null
  event_type: 'user_message' | 'assistant_message' | 'tool_call' | 'tool_result'
  speaker: 'user' | 'aperture' | 'tool'
  created_at: string
  snippet: string
  snippet_truncated: boolean
}

type Result = { status: 'ok' | 'no_results' | 'unavailable'; matches: Match[]; message: string }

const speakerNames = { user: 'User', aperture: 'APERTURE', tool: 'Tool' }

export function ExperienceSearch({ revision, episode, onSource }: {
  revision: number; episode?: string | null; onSource: () => void
}) {
  const [query, setQuery] = useState('')
  const [speaker, setSpeaker] = useState('any')
  const [start, setStart] = useState('')
  const [end, setEnd] = useState('')
  const [onlySelected, setOnlySelected] = useState(false)
  const [path, setPath] = useState<string | null>(null)
  const [submission, setSubmission] = useState(0)
  const result = useApi<Result>(path, revision + submission)

  return <div className="experience-search">
    <Panel title={<><Search size={16} /> Recorded history</>}>
      <form className="experience-search-form" onSubmit={event => {
        event.preventDefault()
        if (!query.trim()) return
        setPath(endpoint('/experience/search', {
          q: query.trim(), speaker, date_from: start, date_to: end,
          episode_id: onlySelected ? episode ?? undefined : undefined,
        }))
        setSubmission(value => value + 1)
      }}>
        <label className="search experience-query"><Search size={16} /><input type="search" aria-label="Search recorded messages and tools" placeholder="Search recorded messages and tools" maxLength={160} value={query} onChange={event => setQuery(event.target.value)} /></label>
        <Select title="Speaker" value={speaker} onChange={setSpeaker} options={[[ 'any', 'Any speaker' ], ...Object.entries(speakerNames)]} />
        <label className="experience-date">From (UTC)<input className="select" type="date" value={start} onChange={event => setStart(event.target.value)} /></label>
        <label className="experience-date">To (UTC)<input className="select" type="date" value={end} onChange={event => setEnd(event.target.value)} /></label>
        {episode && <label className="experience-scope"><input type="checkbox" checked={onlySelected} onChange={event => setOnlySelected(event.target.checked)} /> Selected session only</label>}
        <Button type="submit" variant="primary" disabled={!query.trim()}>Search</Button>
      </form>
      <Feedback {...result} />
      {result.data?.status === 'unavailable' && <State kind="unavailable" title="Recorded history unavailable">{result.data.message}</State>}
      {result.data?.status === 'no_results' && <State title="No matching records">{result.data.message}</State>}
      {result.data?.status === 'ok' && <div className="experience-search-results">
        <small className="muted" role="status">{result.data.matches.length === 5 ? 'Five newest matches' : `${result.data.matches.length} matching records`}</small>
        {result.data.matches.map(match => <LinkLine key={match.event_id} to={sourceHref({ ...match, id: match.event_id })} onClick={onSource}
          title={<span className="experience-snippet">{match.snippet}{match.snippet_truncated && ' (excerpt)'}</span>}
          description={`${speakerNames[match.speaker]} · ${label(match.event_type)} · ${date(match.created_at)}`} />)}
      </div>}
    </Panel>
  </div>
}
