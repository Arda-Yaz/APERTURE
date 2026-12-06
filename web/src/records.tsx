import { useEffect, useState } from 'react'
import { ArrowRight, Database, Fingerprint, GitBranch, History, ListFilter } from 'lucide-react'
import { endpoint, key, useApi, type EventRecord, type Memory, type OverviewData, type Proposal, type Rows, type Session } from './api'
import { Badge, badgeTone, date, dateTime, Definition, EventCard, Facts, Feedback, Id, label, LinkLine, Links, PageHeading, Pagination, Panel, SearchBox, Select, SourceEvent, State } from './components'
import { href, navigate, type Route } from './routing'

const limit = 24

export function MemoryExplorer({ route, revision, overview }: { route: Route; revision: number; overview?: OverviewData }) {
  const selected = route.query.get('id')
  const status = route.query.get('status') ?? ''
  const [q, setQuery] = useState('')
  const [subject, setSubject] = useState('')
  const [category, setCategory] = useState('')
  const [offset, setOffset] = useState(0)
  const list = useApi<Rows<Memory>>(endpoint('/memories', { q, status, subject, category, limit, offset }), revision)
  const detail = useApi<{ memory: Memory; versions: Memory[]; sources: EventRecord[]; approvals: [Proposal, EventRecord | null][] }>(selected ? '/memories/' + key(selected) : null, revision)
  const memory = detail.data?.memory
  const filterOptions = (name: string, options?: Record<string, number>) => [['', name], ...Object.keys(options ?? {}).filter(item => item !== 'null').sort().map(item => [item, label(item)])] as [string, string][]
  return <>
    <PageHeading title="Memory explorer" description="Inspect persistent memory, ownership, source evidence, and historical versions." />
    <div className="split-view">
      <Panel title={<><Database size={17} /> Memory records</>} action={list.data && <span className="count">{list.data.total} records</span>}>
        <div className="toolbar"><SearchBox value={q} placeholder="Search memory records" onChange={value => { setQuery(value); setOffset(0) }} /><div className="filter-row"><ListFilter size={15} /><Select title="Memory status" value={status} options={filterOptions('All statuses', { active: 0, inactive: 0, superseded: 0, expired: 0 })} onChange={value => { setOffset(0); navigate('memories', { id: selected, status: value }) }} /><Select title="Owner" value={subject} options={filterOptions('All owners', overview?.health.owners)} onChange={value => { setSubject(value); setOffset(0) }} /><Select title="Category" value={category} options={filterOptions('All categories', overview?.categories)} onChange={value => { setCategory(value); setOffset(0) }} /></div></div>
        <Feedback {...list} />
        {list.data && (list.data.items.length ? <div className="record-list">
          {list.data.items.map(record => <a href={href('memories', { id: record.id, status })} key={record.id} className={'record-row' + (selected === record.id ? ' selected' : '')}><div><Badge tone="accent">{label(record.category)}</Badge><Badge tone={badgeTone(record.status)}>{label(record.status)}</Badge></div><strong>{record.content}</strong><small>{label(record.subject)} · {date(record.updated_at || record.created_at)}</small></a>)}
        </div> : <State kind={list.data.available ? 'empty' : 'unavailable'} title={list.data.available ? 'No matching records' : 'Memory store unavailable'}>Try another search or filter when records are available.</State>)}
        {list.data && <Pagination offset={offset} limit={limit} total={list.data.total} onChange={setOffset} />}
      </Panel>
      <Panel title={<><Fingerprint size={17} /> Record inspector</>} action={memory && <Badge tone={badgeTone(memory.status)}>{label(memory.status)}</Badge>}>
        <Feedback {...detail} />
        {!selected && <State title="Select a memory record">Its content, provenance, and historical versions will appear here.</State>}
        {memory && detail.data && <div className="detail-body">
          <div className="record-content">{memory.content}</div>
          <Facts facts={[[ 'Owner', label(memory.subject) ], [ 'Category', label(memory.category) ], [ 'Source kind', label(memory.source) ], [ 'Created', date(memory.created_at) ], [ 'Updated', date(memory.updated_at) ], [ 'Valid from', date(memory.valid_from) ], [ 'Valid until', memory.valid_until ? date(memory.valid_until) : 'Open' ], [ 'Record ID', <Id value={memory.id} /> ]]} />
          <Definition title="Source evidence"><Links>{detail.data.sources.map(event => <SourceEvent event={event} key={event.id} />)}</Links>{memory.event_ids.length > detail.data.sources.length && <p className="muted">Some source events could not be resolved.</p>}{!memory.event_ids.length && <p className="muted">This record has no source event IDs.</p>}</Definition>
          <Definition title="Version history"><div className="version-list">{detail.data.versions.map(version => <LinkLine key={version.id} to={href('memories', { id: version.id, status })} icon={GitBranch} title={version.content} description={label(version.status) + ' · ' + date(version.valid_from || version.created_at)} />)}</div>{!detail.data.versions.length && <p className="muted">No linked historical versions.</p>}</Definition>
          {!!detail.data.approvals.length && <Definition title="Approval history"><Links>{detail.data.approvals.map(([proposal, event]) => event ? <SourceEvent event={event} key={proposal.id} /> : <LinkLine to={href('approvals', { id: proposal.id, status: 'approved' })} key={proposal.id} title="Inspect approved proposal" description="Decision event unavailable" />)}</Links></Definition>}
        </div>}
      </Panel>
    </div>
  </>
}

export function Episodes({ route, revision }: { route: Route; revision: number }) {
  const selectedEvent = route.query.get('event')
  const [episodeOffset, setEpisodeOffset] = useState(0)
  const [eventPage, setEventPage] = useState({ episode: '', offset: 0 })
  const list = useApi<Rows<Session>>(endpoint('/episodes', { limit, offset: episodeOffset }), revision)
  const selected = route.query.get('id') ?? list.data?.items[0]?.id
  const [eventClass, setClass] = useState('')
  const eventOffset = eventPage.episode === selected ? eventPage.offset : 0
  const detail = useApi<{ episode: Session; events: EventRecord[]; total: number }>(selected ? endpoint('/episodes/' + key(selected), { event_class: eventClass, limit: 50, offset: eventOffset }) : null, revision)
  const events = detail.data?.events
  const eventMissing = Boolean(detail.data && selectedEvent && !events?.some(event => event.id === selectedEvent))
  const linked = useApi<EventRecord>(eventMissing && selectedEvent ? '/events/' + key(selectedEvent) : null, revision)
  useEffect(() => {
    if (selectedEvent) document.getElementById('event-' + selectedEvent)?.scrollIntoView({ block: 'nearest' })
  }, [detail.data, linked.data, selectedEvent, eventClass])
  return <>
    <PageHeading title="Episode timeline" description="Follow observed experiences, derived interpretations, and execution events in recorded order." />
    <div className="split-view timeline-view">
      <Panel title={<><History size={17} /> Episodes</>} action={list.data && <span className="count">{list.data.total}</span>}>
        <Feedback {...list} />
        {list.data?.items.map(item => <a className={'record-row compact-row' + (selected === item.id ? ' selected' : '')} href={href('episodes', { id: item.id })} key={item.id}><span><strong>{date(item.started_at, false)}</strong><small>{dateTime(item.started_at)}</small></span><ArrowRight size={15} /><Id value={item.id} /></a>)}
        {list.data && !list.data.items.length && <State kind={list.data.available ? 'empty' : 'unavailable'} title="No episodes available">New experience will appear as APERTURE records it.</State>}
        {list.data && <Pagination offset={episodeOffset} limit={limit} total={list.data.total} onChange={setEpisodeOffset} />}
      </Panel>
      <Panel title={<><History size={17} /> Event timeline</>} action={<Select title="Event class" value={eventClass} onChange={value => { setClass(value); setEventPage({ episode: selected ?? '', offset: 0 }) }} options={[[ '', 'All events' ], [ 'observed', 'Observed' ], [ 'derived', 'Derived' ], [ 'system', 'System' ]]} />}>
        <Feedback {...detail} />
        {!selected && <State title="Select an episode">Recorded events will appear in chronological order.</State>}
        {detail.data && <>
          <div className="timeline-context"><Id value={detail.data.episode.id} /><span>{detail.data.total} recorded events</span></div>
          {eventMissing && <div className="timeline"><h3>Linked event</h3><Feedback {...linked} />{linked.data && linked.data.episode_id === selected && <EventCard event={linked.data} selected />}</div>}
          {events?.length ? <div className="timeline">{events.map(event => <EventCard key={event.id} event={event} selected={selectedEvent === event.id} />)}</div> : <State title="No matching events">Choose a different class to inspect other recorded activity.</State>}
          <Pagination offset={eventOffset} limit={50} total={detail.data.total} onChange={offset => setEventPage({ episode: selected ?? '', offset })} />
        </>}
      </Panel>
    </div>
  </>
}
