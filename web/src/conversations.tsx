import { useEffect, useState } from 'react'
import { ArrowRight, ArrowUp, AudioWaveform, Braces, Command, Fingerprint, History, MessageSquare, Plus, Search, User } from 'lucide-react'
import { endpoint, key, useApi, type Rows, type Session, type Trace, type TraceReference, type Turn, type TurnDetail } from './api'
import { Badge, Button, DataUnavailable, date, dateTime, Definition, EventCard, Feedback, Id, label, LinkLine, Links, PageHeading, Pagination, Panel, SearchBox, SourceEvent, State } from './components'
import { href, navigate, type Route } from './routing'
import { runInProgress, type Runner } from './runtime'
import { ExperienceSearch } from './experience_search'

function TraceInspector({ trace, detail, replyId }: { trace: Trace | null; detail: TurnDetail; replyId: string }) {
  if (!trace) return <State kind="unavailable" title="No trace recorded for this response.">Older turns and some execution paths have no recorded retrieval evidence.</State>
  const context = Array.isArray(trace.context_memory) ? trace.context_memory as TraceReference[] : []
  const tools = Array.isArray(trace.tool_memory) ? trace.tool_memory as TraceReference[] : []
  const historical = Array.isArray(trace.historical_event_ids) ? trace.historical_event_ids : []
  const renderReferences = (references: TraceReference[]) => <Links>{references.map((reference, index) => {
    const stored = detail.indexed_memories[reference.memory_id]
    return <div key={reference.memory_id + index} className="trace-reference">
      {stored ? <LinkLine to={href('memories', { id: reference.memory_id })} title={<Id value={reference.memory_id} />} description={[reference.subject, reference.category].filter(Boolean).map(label).join(' · ')} icon={Fingerprint} />
        : <p><Id value={reference.memory_id} /> <small>Stored record unavailable</small></p>}
      {stored?.category && !reference.category && <small>Stored category · {label(stored.category)}</small>}
      {reference.valid_from && <small>Valid at retrieval from {date(reference.valid_from)}</small>}
      {reference.evidence_event_ids?.map(eventId => {
        const source = detail.sources.find(item => item.id === eventId)
        return source ? <SourceEvent event={source} key={eventId} /> : <p className="muted" key={eventId}>Source unavailable <Id value={eventId} /></p>
      })}
      {!!stored?.related_ids.length && <details><summary>Related memory versions</summary><Links>{stored.related_ids.map(id => <LinkLine key={id} to={href('memories', { id })} title={<Id value={id} />} icon={History} />)}</Links></details>}
    </div>
  })}</Links>
  return <div className="detail-body trace-body">
    <Badge tone="accent">Recorded model input</Badge>
    <p>The trace identifies records supplied to the actor. Response support has no recorded verification.</p>
    <Definition title="Retrieval path"><p>{typeof trace.retrieval_path === 'string' ? label(trace.retrieval_path) : 'No automatic retrieval path recorded.'}</p></Definition>
    <Definition title={'Automatic context · ' + context.length}>{context.length ? renderReferences(context) : <p className="muted">No memory records were supplied through automatic context.</p>}</Definition>
    <Definition title={'Tool-supplied memory · ' + tools.length}>{tools.length ? renderReferences(tools) : <p className="muted">No supplied memory search results recorded.</p>}</Definition>
    <Definition title="Historical excerpts supplied to the actor">{historical.length ? historical.map((eventId: string) => {
      const source = detail.sources.find(item => item.id === eventId)
      const excerpts = detail.historical_excerpts.filter(item => item.event_id === eventId && item.reply_id === replyId)
      return <div className="historical-excerpts" key={eventId}>
        {excerpts.length ? excerpts.map((excerpt, index) => <blockquote key={index}>{excerpt.snippet}{excerpt.speaker && <small>{label(excerpt.speaker)}{excerpt.tool_status && ' · ' + label(excerpt.tool_status)}</small>}</blockquote>) : <p className="muted">The supplied excerpt is unavailable.</p>}
        {source ? <LinkLine icon={Fingerprint} to={source.turn_id && ['user_message', 'assistant_message'].includes(source.event_type) ? href('conversations', { session: source.episode_id, turn: source.turn_id, event: source.id }) : href('episodes', { id: source.episode_id, event: source.id })} title="Open original source event" description={date(source.created_at)} /> : <p className="muted">Original source unavailable <Id value={eventId} /></p>}
      </div>
    }) : <p className="muted">No supplied historical results recorded.</p>}</Definition>
    {Array.isArray(trace.memory_searches) && !!trace.memory_searches.length && <details><summary>Recorded retrieval steps</summary><ul>{trace.memory_searches.map((search, index) => <li key={index}>{label(search.selection_path)} <Id value={search.tool_result_event_id} /></li>)}</ul></details>}
  </div>
}

export function Conversations({ route, revision, runner }: { route: Route; revision: number; runner: Runner }) {
  const [search, setSearch] = useState('')
  const [showExperienceSearch, setShowExperienceSearch] = useState(false)
  const [text, setText] = useState('')
  const [draftMode, setDraftMode] = useState(false)
  const [response, setResponse] = useState(0)
  const [offset, setOffset] = useState(0)
  const [trackRun, setTrackRun] = useState(false)
  const [branchFrom, setBranchFrom] = useState<{ episode_id: string; turn_id: string }>()
  const draft = route.query.get('new') === '1'
  const sessions = useApi<Rows<Session>>(endpoint('/sessions', { q: search, limit: 20, offset }), revision)
  const selected = draft ? null : route.query.get('session') ?? sessions.data?.items[0]?.id
  const session = useApi<{ session: Session; turns: Turn[] }>(selected ? '/sessions/' + key(selected) : null, revision)
  const turn = route.query.get('turn') ?? session.data?.turns.at(-1)?.turn_id
  const detail = useApi<TurnDetail>(selected && turn ? '/sessions/' + key(selected) + '/turns/' + key(turn) : null, revision)
  const availability = useApi<{ session_id: string | null }>(selected ? '/live-conversations/' + key(selected) : null, revision)
  const candidateSession = availability.data?.session_id
  const live = runner.run
  const liveSession = candidateSession && candidateSession !== runner.unavailableSession ? candidateSession : undefined
  const continueLive = Boolean(liveSession)
  const source = branchFrom && branchFrom.episode_id === selected && branchFrom.turn_id === turn ? branchFrom : undefined
  const original = session.data?.session.metadata?.source
  const watchingRestoredRun = live?.restoredFrom === window.location.hash && !live?.request.goal_id
  const useLive = trackRun || watchingRestoredRun || Boolean(selected && live?.episode === selected)
  const active = useLive ? live : undefined
  const composerEnabled = draft || continueLive || !selected || Boolean(source)
  const selectedEvent = route.query.get('event')

  useEffect(() => {
    if ((trackRun || watchingRestoredRun) && live?.episode && !runInProgress(live.phase)) {
      navigate('conversations', { session: live.episode, turn: live.turn })
      setTrackRun(false)
    }
  }, [trackRun, watchingRestoredRun, live?.episode, live?.phase, live?.turn])
  useEffect(() => { setResponse(0) }, [turn])
  useEffect(() => { setBranchFrom(undefined) }, [selected, turn])
  useEffect(() => {
    if (selectedEvent && detail.data) document.getElementById('event-' + selectedEvent)?.scrollIntoView({ block: 'nearest' })
  }, [selectedEvent, detail.data])

  const reply = detail.data?.replies[response] ?? detail.data?.replies[0]
  async function send() {
    if (!text.trim() || !composerEnabled || runner.isBusy) return
    if (await runner.start({ message: text, ...(draftMode ? { mode: 'draft' } : {}), ...(source ? { source } : liveSession ? { session_id: liveSession } : {}) })) {
      setTrackRun(true)
      setText('')
      setDraftMode(false)
      setBranchFrom(undefined)
    }
  }
  return <>
    <PageHeading title="Conversations" description="Inspect a turn and trace the evidence supplied to APERTURE.">
      <Button aria-expanded={showExperienceSearch} aria-controls="experience-search" onClick={() => setShowExperienceSearch(value => !value)}><Search size={17} /> Search history</Button>
      <Button variant="primary" disabled={runner.isBusy} onClick={() => { setText(''); setDraftMode(false); setTrackRun(false); setBranchFrom(undefined); navigate('conversations', { new: '1' }) }}><Plus size={17} /> New conversation</Button>
    </PageHeading>
    <div id="experience-search" hidden={!showExperienceSearch}>{showExperienceSearch && <ExperienceSearch revision={revision} episode={selected} onSource={() => setTrackRun(false)} />}</div>
    <div className="conversation-grid">
      <Panel title={<><History size={16} /> Session history</>} className="conversation-history">
        <div className="toolbar"><SearchBox value={search} onChange={value => { setSearch(value); setOffset(0) }} placeholder="Search conversations" /></div>
        <Feedback {...sessions} />
        {sessions.data?.items.map(item => <div key={item.id}>
          <a href={href('conversations', { session: item.id })} onClick={() => setTrackRun(false)} className={'record-row compact-row' + (selected === item.id ? ' selected' : '')}><span><strong>{date(item.started_at, false)}</strong><small>{dateTime(item.started_at)}</small></span><ArrowRight size={15} /><small className="line-clamp-2">{item.preview || item.id}</small></a>
          {selected === item.id && session.data?.turns.map(item => <a key={item.id} href={href('conversations', { session: selected, turn: item.turn_id })} className={'turn-row' + (turn === item.turn_id ? ' selected' : '')}><Command size={13} /><span>{item.content || 'Recorded turn'}</span></a>)}
        </div>)}
        {sessions.data && !sessions.data.items.length && <State kind={sessions.data.available ? 'empty' : 'unavailable'} title="No recorded sessions">Start a conversation or try another search.</State>}
        {sessions.data && <Pagination offset={offset} total={sessions.data.total} limit={20} onChange={setOffset} />}
      </Panel>
      <Panel title={<><MessageSquare size={16} /> {draft ? 'New conversation' : 'Conversation turn'}</>} className="conversation-center" action={selected && !continueLive ? <Badge>Recorded session</Badge> : <Badge tone="accent">Live workspace</Badge>}>
        <div className="messages">
          <Feedback {...session} />
          <Feedback {...detail} />
          {original && <LinkLine to={href('conversations', { session: original.episode_id, turn: original.turn_id })} title="Open source turn" />}
          {detail.data?.events.filter(event => event.event_type !== 'turn_evidence_trace').map(event => {
            const user = event.event_type === 'user_message'
            const reply = event.event_type === 'assistant_message'
            if (!user && !reply) return <EventCard event={event} key={event.id} selected={selectedEvent === event.id} />
            const Icon = user ? User : AudioWaveform
            return <article className={'message ' + (user ? 'message-user' : 'message-aperture') + (selectedEvent === event.id ? ' event-selected' : '')} id={'event-' + event.id} key={event.id}>
              <header><span className="message-icon"><Icon size={15} /></span><strong>{user ? 'User message' : 'APERTURE response'}</strong><time>{dateTime(event.created_at)}</time></header>
              <p>{event.content}</p>
              {reply && detail.data!.replies.length > 1 && <Button variant="quiet" onClick={() => setResponse(detail.data!.replies.findIndex(item => item.event.id === event.id))}><Fingerprint size={15} /> Inspect this response</Button>}
            </article>
          })}
          {!turn && !active && !session.loading && <State title={selected ? 'No recorded turns' : 'Start a conversation'}>{selected ? 'This episode has no inspectable user turns.' : 'Send a message to APERTURE through local inference.'}</State>}
          {active && runInProgress(active.phase) && <div className="live-activity">
            {active.request.message && <article className="message message-user"><header><User size={16} /><strong>User message</strong></header><p>{active.request.message}</p></article>}
            <Badge tone="warning">{active.phase === 'stopping' ? 'Stopping' : active.permission ? 'Awaiting permission' : 'Processing'}</Badge>
            {active.events.filter(event => ['tool_call', 'tool_result'].includes(event.type)).slice(-12).map(event => <div className="live-row" key={event.id}><Braces size={15} /> {label(event.type)} · {event.data.tool} {event.data.status && '· ' + label(event.data.status)}</div>)}
          </div>}
          {active?.phase === 'stopped' && <State title="Conversation stopped">Finished tool results are available in the recorded session.</State>}
          {active?.phase === 'failed' && <State kind="error" title="Conversation run failed">{active.error}</State>}
          {active?.phase === 'completed' && active.answer && (!active.turn || !detail.data?.replies.length) && <article className="message message-aperture"><header><AudioWaveform size={16} /><strong>APERTURE response</strong></header><p>{active.answer}</p></article>}
        </div>
        {selected && turn && detail.data?.can_continue && !source && <Button disabled={runner.isBusy} onClick={() => setBranchFrom({ episode_id: selected, turn_id: turn })}>Continue from this turn</Button>}
        {!composerEnabled && candidateSession && candidateSession === runner.unavailableSession && <p className="form-error" role="alert">This session ended. Continue from a recorded turn to keep its context.</p>}
        {composerEnabled && <form className="composer" onSubmit={event => { event.preventDefault(); void send() }}>
          {runner.error && <div className="form-error" role="alert">{runner.error}</div>}
          {source && <div>Continuing in a new conversation <Button variant="quiet" onClick={() => setBranchFrom(undefined)} disabled={runner.isBusy}>Cancel continuation</Button></div>}
          <div><textarea rows={2} aria-label="Message APERTURE" placeholder="Message APERTURE…" maxLength={16000} value={text} onChange={event => setText(event.target.value)} onKeyDown={event => { if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) { event.preventDefault(); if (!runner.isBusy) void send() } }} /><Button type="submit" variant="primary" size="icon" aria-label="Send message" disabled={!text.trim() || runner.isBusy}><ArrowUp size={18} /></Button></div>
          <span className="flex flex-wrap items-center gap-2">
            <Button variant={draftMode ? 'primary' : 'quiet'} aria-pressed={draftMode} disabled={runner.isBusy} onClick={() => setDraftMode(!draftMode)}>Write draft</Button>
            <small>{draftMode ? 'Next reply uses chat context without tools or automatic memory updates.' : 'Enter to send · Shift+Enter for a new line'}</small>
          </span>
        </form>}
      </Panel>
      <Panel title={<><Fingerprint size={17} /> Cognitive inspector</>} className="conversation-inspector">
        {detail.data && reply ? <TraceInspector trace={reply.trace} detail={detail.data} replyId={reply.event.id} /> : <State title="Select a response">Inspect recorded memory context and navigate to original sources.</State>}
        {detail.data && !detail.data.replies.length && <DataUnavailable>No APERTURE response was recorded for this turn.</DataUnavailable>}
      </Panel>
    </div>
  </>
}
