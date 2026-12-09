import { useEffect, useRef, useState } from 'react'
import { ArrowRight, CircleCheck, GitCompareArrows, Inbox, ShieldCheck, X } from 'lucide-react'
import { endpoint, key, post, useApi, type EventRecord, type Memory, type Proposal, type Rows } from './api'
import { Badge, badgeTone, Button, date, Definition, Dialog, Facts, Feedback, Id, label, LinkLine, Links, PageHeading, Pagination, Panel, Select, SourceEvent, State } from './components'
import { href, navigate, type Route } from './routing'

type ProposalDetail = { proposal: Proposal & { approved_content?: string | null }; target: Memory | null; result: Memory | null; sources: EventRecord[]; decision: EventRecord | null; stale_reason?: string | null; can_edit: boolean }

export function Approvals({ route, revision, refresh }: { route: Route; revision: number; refresh: () => void }) {
  const status = route.query.get('status') ?? 'pending'
  const [offset, setOffset] = useState(0)
  const list = useApi<Rows<Proposal>>(endpoint('/proposals', { status: status === 'all' ? '' : status, limit: 20, offset }), revision)
  const selected = route.query.get('id') ?? list.data?.items[0]?.id
  const detail = useApi<ProposalDetail>(selected ? '/proposals/' + key(selected) : null, revision)
  const proposal = detail.data?.proposal
  const [decision, setDecision] = useState<{ proposalId: string; content: string | null; action: 'approve' | 'reject'; editedContent?: string }>()
  const [working, setWorking] = useState(false)
  const [feedback, setFeedback] = useState<{ message: string; error?: boolean }>()
  const decisionActive = useRef(false)
  useEffect(() => {
    setDecision(current => current?.proposalId === selected ? current : undefined)
  }, [selected])
  async function decide() {
    if (!decision || decision.proposalId !== selected || decisionActive.current
      || decision.editedContent?.trim() === '') return
    const currentHash = window.location.hash
    decisionActive.current = true
    setWorking(true)
    setFeedback(undefined)
    try {
      await post('/proposals/' + key(decision.proposalId) + '/decision', {
        action: decision.action,
        ...(decision.editedContent === undefined ? {} : { edited_content: decision.editedContent.trim() }),
      })
      setFeedback({ message: decision.action === 'approve' ? 'Memory proposal approved.' : 'Memory proposal rejected.' })
      if (window.location.hash === currentHash) navigate('approvals', { id: decision.proposalId, status })
    } catch (error) {
      setFeedback({ message: error instanceof Error ? error.message : 'The decision could not be saved.', error: true })
    } finally {
      setDecision(undefined)
      setWorking(false)
      decisionActive.current = false
      refresh()
    }
  }
  return <>
    <PageHeading title="Approval queue" description="Review proposed memories against the original evidence before recording a decision." />
    {feedback && <div className={'inline-notice ' + (feedback.error ? 'form-error' : 'success-text')} role={feedback.error ? 'alert' : 'status'}>{feedback.error ? <X size={17} /> : <CircleCheck size={17} />} {feedback.message}</div>}
    <div className="split-view approval-view">
      <Panel title={<><Inbox size={17} /> Proposals</>} action={list.data && <span className="count">{list.data.total}</span>}>
        <div className="toolbar"><Select value={status} title="Proposal status" options={[[ 'all', 'All proposals' ], [ 'pending', 'Pending' ], [ 'approved', 'Approved' ], [ 'rejected', 'Rejected' ]]} onChange={value => { setOffset(0); navigate('approvals', { status: value }) }} /></div>
        <Feedback {...list} />
        {list.data?.items.map(item => <a className={'record-row' + (selected === item.id ? ' selected' : '')} href={href('approvals', { id: item.id, status })} key={item.id}><div><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge><Badge>{label(item.category)}</Badge></div><strong>{item.content}</strong><small>{date(item.created_at)}</small></a>)}
        {list.data && !list.data.items.length && <State kind={list.data.available ? 'empty' : 'unavailable'} title={list.data.available ? 'No matching proposals' : 'Proposal store unavailable'}>Choose another status or check back when proposals have been recorded.</State>}
        {list.data && <Pagination offset={offset} total={list.data.total} limit={20} onChange={setOffset} />}
      </Panel>
      <Panel title={<><GitCompareArrows size={17} /> Proposal review</>} action={proposal && <Badge tone={badgeTone(proposal.status)}>{label(proposal.status)}</Badge>}>
        <Feedback {...detail} />
        {!selected && <State title="Select a proposal">Inspect its evidence and compare the records before deciding.</State>}
        {proposal && detail.data && <div className="detail-body">
          <div className={'comparison ' + (proposal.supersedes_memory_id ? 'comparison-pair' : '')}>
            {proposal.supersedes_memory_id && <div><span className="comparison-label">Existing memory when proposed</span><p>{proposal.target_content ?? 'Original text unavailable'}</p>{detail.data.target && <a href={href('memories', { id: detail.data.target.id })} className="subtle-link">Inspect current record <ArrowRight size={13}/></a>}{proposal.target_content != null && detail.data.target && detail.data.target.content !== proposal.target_content && <small>The current record differs from this snapshot.</small>}</div>}
            <div className="comparison-proposed"><span className="comparison-label">{proposal.supersedes_memory_id ? 'Proposed replacement' : 'Proposed memory'}</span><p>{proposal.content}</p></div>
          </div>
          {proposal.approved_content != null && <Definition title="Approved wording"><p>{proposal.approved_content}</p></Definition>}
          <Facts facts={[[ 'Owner', label(proposal.subject) ], [ 'Category', label(proposal.category) ], [ 'Created', date(proposal.created_at) ], [ 'Decided', proposal.decided_at ? date(proposal.decided_at) : 'Pending' ], [ 'Proposal ID', <Id value={proposal.id} /> ]]} />
          <Definition title="Original evidence">
            {detail.data.sources.length ? <Links>{detail.data.sources.map(event => <SourceEvent event={event} key={event.id} />)}</Links> : <p className="muted">No original source event could be resolved.</p>}
          </Definition>
          {detail.data.decision && <Definition title="Recorded decision"><SourceEvent event={detail.data.decision} /></Definition>}
          {detail.data.result && <Definition title="Resulting record"><LinkLine to={href('memories', { id: detail.data.result.id })} title={detail.data.result.content} /></Definition>}
          {detail.data.stale_reason && <p className="form-error" role="status">{detail.data.stale_reason}</p>}
          {proposal.status === 'pending' && <div className="review-actions">
            <Button variant="danger" disabled={working} onClick={() => setDecision({ proposalId: proposal.id, content: proposal.content ?? null, action: 'reject' })}><X size={16}/> {detail.data.stale_reason ? 'Dismiss' : 'Reject'}</Button>
            {detail.data.can_edit && <Button disabled={working} onClick={() => setDecision({ proposalId: proposal.id, content: proposal.content ?? null, action: 'approve', editedContent: proposal.content ?? '' })}>Edit and approve</Button>}
            {!detail.data.stale_reason && <Button variant="primary" disabled={working} onClick={() => setDecision({ proposalId: proposal.id, content: proposal.content ?? null, action: 'approve' })}><ShieldCheck size={16}/> Approve</Button>}
          </div>}
        </div>}
      </Panel>
    </div>
    {decision && decision.proposalId === selected && <Dialog
      title={decision.editedContent !== undefined ? 'Edit and approve this proposal?' : decision.action === 'approve' ? 'Approve this proposal?' : 'Reject this proposal?'}
      description={decision.action === 'approve' ? 'The backend will validate the recorded evidence and apply the approved memory change.' : 'The proposal will be marked rejected and the decision will be recorded.'}
      onClose={() => { if (!working) setDecision(undefined) }}
    >
      {decision.editedContent !== undefined
        ? <label className="dialog-field">Approved wording<textarea rows={4} maxLength={2000} disabled={working} value={decision.editedContent}
          onChange={event => setDecision({ ...decision, editedContent: event.target.value })} /></label>
        : <p>{decision.content || <Id value={decision.proposalId} />}</p>}
      <div className="dialog-actions">
        <Button onClick={() => setDecision(undefined)} disabled={working}>Cancel</Button>
        <Button variant={decision.action === 'approve' ? 'primary' : 'danger'} onClick={() => void decide()} disabled={working || decision.editedContent?.trim() === ''}>{working ? 'Saving…' : decision.action === 'approve' ? 'Approve proposal' : 'Reject proposal'}</Button>
      </div>
    </Dialog>}
  </>
}
