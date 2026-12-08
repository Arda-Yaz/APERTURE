import { useEffect, useRef, useState } from 'react'
import { Activity, ArrowRight, Box, Flag, Gauge, Play, Settings2, ShieldCheck, Upload } from 'lucide-react'
import { endpoint, key, post, useApi, type Evaluation, type Goal, type GoalAction, type Rows, type SettingsData } from './api'
import { Badge, badgeTone, Button, date, Definition, Dialog, Facts, Feedback, Id, label, LinkLine, PageHeading, Pagination, Panel, Select, State } from './components'
import { href, navigate, type Route } from './routing'
import type { Runner } from './runtime'

type GoalChange = { kind: 'create' }
  | { kind: 'pause' | 'complete' | 'cancel'; goal: Goal }
  | { kind: 'resolve'; goal: Goal; action: GoalAction }

type GoalDetail = {
  goal: Goal; actions: GoalAction[]; evidence_episodes: Record<string, string>; resolvable_action_ids: string[]
}

type GoalExecution = { goalId: string } & (
  { kind: 'resume'; instruction: string } | { kind: 'run'; cycles: string }
)

const goalPageSize = 24

export function Goals({ route, revision, runner, refresh }: { route: Route; revision: number; runner: Runner; refresh: () => void }) {
  const [offset, setOffset] = useState(0)
  const list = useApi<Rows<Goal>>(endpoint('/goals', { limit: goalPageSize, offset }), revision)
  const selected = route.query.get('id') ?? list.data?.items[0]?.id
  const detail = useApi<GoalDetail>(selected ? '/goals/' + key(selected) : null, revision)
  const goalDetail = detail.data?.goal.id === selected ? detail.data : undefined
  const goal = goalDetail?.goal
  const [action, setAction] = useState<GoalExecution>()
  const [change, setChange] = useState<GoalChange>()
  const [objective, setObjective] = useState('')
  const [saving, setSaving] = useState(false)
  const [changeError, setChangeError] = useState('')
  const run = runner.run?.request.goal_id === selected ? runner.run : undefined
  const unfinished = goal?.status === 'active' || goal?.status === 'paused'
  const disabled = runner.isBusy || saving
  const latestResult = goalDetail?.actions.filter(item => item.result_event_id).at(-1)
  const unresolved = goalDetail?.actions.filter(item => goalDetail.resolvable_action_ids.includes(item.id)) ?? []

  useEffect(() => { setAction(undefined) }, [selected])

  async function execute() {
    if (!action || action.goalId !== goal?.id || !unfinished || disabled) return
    const payload = action.kind === 'resume'
      ? { goal_id: action.goalId, goal_action: action.kind, message: action.instruction }
      : { goal_id: action.goalId, goal_action: action.kind, message: '', cycles: Number(action.cycles) }
    if (await runner.start(payload)) {
      setAction(current => current === action ? undefined : current)
    }
  }

  function openChange(next: GoalChange) {
    setChangeError('')
    if (next.kind === 'create') setObjective('')
    setChange(next)
  }

  async function saveChange(resolution?: 'succeeded' | 'retry') {
    if (!change || disabled) return
    setSaving(true)
    setChangeError('')
    try {
      if (change.kind === 'create') {
        const created = await post<Goal>('/goals', { objective: objective.trim() })
        setOffset(0)
        navigate('goals', { id: created.id })
      } else if (change.kind === 'resolve') {
        await post('/goals/' + key(change.goal.id) + '/actions/' + key(change.action.id) + '/resolution', { resolution })
      } else {
        await post('/goals/' + key(change.goal.id) + '/transition', { action: change.kind })
      }
      setChange(undefined)
      refresh()
    } catch (failure) {
      setChangeError(failure instanceof Error ? failure.message : 'The goal could not be updated.')
    } finally {
      setSaving(false)
    }
  }

  function actionEvidence(title: string, eventId?: string) {
    if (!eventId) return null
    const episodeId = goalDetail?.evidence_episodes[eventId]
    return episodeId
      ? <LinkLine to={href('episodes', { id: episodeId, event: eventId })} title={title} />
      : <small>{title} unavailable <Id value={eventId} /></small>
  }

  return <>
    <PageHeading title="Goals and execution" description="Manage persistent work and review recorded tool actions.">
      <Button variant="primary" disabled={disabled} onClick={() => openChange({ kind: 'create' })}>New goal</Button>
    </PageHeading>
    <div className="split-view">
      <Panel title={<><Flag size={17} /> Persistent goals</>} action={list.data && <span className="count">{list.data.total} goals</span>}>
        <Feedback {...list} />
        {list.data?.items.map(item => <a className={'record-row' + (selected === item.id ? ' selected' : '')} href={href('goals', { id: item.id })} key={item.id}><div><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge></div><strong>{item.objective}</strong><small>{date(item.updated_at || item.created_at)}</small></a>)}
        {list.data && <Pagination offset={offset} limit={goalPageSize} total={list.data.total} onChange={next => {
          setOffset(next)
          navigate('goals')
        }} />}
        {list.data && !list.data.items.length && <State kind={list.data.available ? 'empty' : 'unavailable'} title="No persistent goals recorded">Recorded goals and their execution history will appear here.</State>}
      </Panel>
      <Panel title={<><Gauge size={17} /> Goal inspector</>} action={goal && <Badge tone={badgeTone(goal.status)}>{label(goal.status)}</Badge>}>
        <Feedback {...detail} />
        {!selected && <State title="Select a goal">Inspect checkpoints, action outcomes, and execution availability.</State>}
        {goal && goalDetail && <div className="detail-body">
          <div className="record-content">{goal.objective}</div>
          <Facts facts={[[ 'Goal ID', <Id value={goal.id} /> ], [ 'Created', date(goal.created_at) ], [ 'Last update', date(goal.updated_at) ]]} />
          <Definition title="Checkpoint"><p>{goal.progress || 'No progress checkpoint recorded.'}</p>{goal.next_action && <p className="muted">Next action · {goal.next_action}</p>}</Definition>
          <Definition title="Recorded actions">
            {goalDetail.actions.map(item => <article className="goal-action" key={item.id}>
              <div><strong>{label(item.tool_name)}</strong><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge></div>
              <small>{date(item.created_at)}</small>
              {item.result != null && <details><summary>Action result</summary><pre>{typeof item.result === 'string' ? item.result : JSON.stringify(item.result, null, 2)}</pre></details>}
              {actionEvidence('Tool call', item.call_event_id)}
              {actionEvidence('Tool result', item.result_event_id)}
              {item.resolution && <p className="muted">User resolution · {label(item.resolution)}</p>}
              {goalDetail.resolvable_action_ids.includes(item.id) && <Button disabled={disabled} onClick={() => openChange({ kind: 'resolve', goal, action: item })}>Resolve action</Button>}
            </article>)}
            {!goalDetail.actions.length && <p className="muted">No tool actions have been recorded.</p>}
          </Definition>
          {run && <Definition title="Latest execution"><Badge tone={badgeTone(run.phase)}>{label(run.phase)}</Badge>{run.answer && <p className="preserve-lines">{run.answer}</p>}{run.error && <p className="form-error" role="alert">{run.error}</p>}{run.episode && <a className="subtle-link" href={href('episodes', { id: run.episode })}>Open execution episode <ArrowRight size={14} /></a>}</Definition>}
          {unfinished && <div className="review-actions goal-controls">
            {goal.status === 'active' && <Button disabled={disabled} onClick={() => openChange({ kind: 'pause', goal })}>Pause</Button>}
            <Button disabled={disabled} onClick={() => openChange({ kind: 'complete', goal })}>Complete</Button>
            <Button disabled={disabled} onClick={() => openChange({ kind: 'cancel', goal })}>Cancel goal</Button>
            {goal.status === 'active' && <Button disabled={disabled} onClick={() => setAction({ kind: 'run', goalId: goal.id, cycles: '1' })}><Play size={15} /> Run cycles</Button>}
            <Button variant="primary" disabled={disabled} onClick={() => setAction({ kind: 'resume', goalId: goal.id, instruction: goal.next_action ?? '' })}><Play size={15} /> Resume goal</Button>
          </div>}
        </div>}
      </Panel>
    </div>
    {action && goal && action.goalId === goal.id && unfinished && <Dialog title={action.kind === 'run' ? 'Run goal cycles?' : 'Resume this goal?'} description="Tool permissions apply throughout execution." onClose={() => { if (!runner.starting) setAction(undefined) }}>
      <p className="record-content goal-dialog-objective">{goal.objective}</p>
      {action.kind === 'run'
        ? <label className="dialog-field">Execution cycles <Select title="Execution cycles" value={action.cycles} onChange={cycles => setAction({ ...action, cycles })} options={[[ '1', '1 cycle' ], [ '2', '2 cycles' ], [ '3', '3 cycles' ]]} /></label>
        : <>
          <div className="goal-resume-details">
            {latestResult && <Definition title="Latest recorded tool result">
              <p>{label(latestResult.tool_name)} · {label(latestResult.status)}</p>
              {actionEvidence('Open tool result', latestResult.result_event_id)}
            </Definition>}
            {!!unresolved.length && <Definition title="Actions to review">
              {unresolved.map(item => <div className="goal-action" key={item.id}>
                <div><strong>{label(item.tool_name)}</strong><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge></div>
                {actionEvidence('Open tool call', item.call_event_id)}
                {actionEvidence('Open tool result', item.result_event_id)}
                <Button disabled={disabled} onClick={() => { setAction(undefined); openChange({ kind: 'resolve', goal, action: item }) }}>Resolve action</Button>
              </div>)}
            </Definition>}
          </div>
          <label className="dialog-field">Resume instruction (optional)
            {goal.next_action && <small className="muted">Prefilled from the model’s recorded next step.</small>}
            <textarea value={action.instruction} rows={3} maxLength={16000} disabled={runner.starting} onChange={event => setAction({ ...action, instruction: event.target.value })} />
          </label>
        </>}
      {runner.error && <p className="form-error" role="alert">{runner.error}</p>}
      <div className="dialog-actions"><Button disabled={runner.starting} onClick={() => setAction(undefined)}>Cancel</Button><Button disabled={disabled} variant="primary" onClick={() => void execute()}>{runner.starting ? 'Starting…' : 'Start execution'}</Button></div>
    </Dialog>}
    {change && <Dialog
      title={change.kind === 'create' ? 'Create a goal' : change.kind === 'resolve' ? 'Resolve this action' : label(change.kind) + ' this goal?'}
      description={change.kind === 'create' ? 'A new goal is saved for explicit execution.'
        : change.kind === 'resolve' ? 'Inspect the recorded effects before confirming success or allowing a fresh attempt.'
          : change.kind === 'pause' ? 'You can resume this goal later.' : 'This closes the goal and keeps its history.'}
      onClose={() => { if (!saving) setChange(undefined) }}>
      {change.kind === 'create'
        ? <label className="dialog-field">Objective<textarea value={objective} rows={3} maxLength={8000} onChange={event => setObjective(event.target.value)} /></label>
        : <p className="record-content goal-dialog-objective">{change.goal.objective}</p>}
      {change.kind === 'resolve' && <>
        <p>{label(change.action.tool_name)} · <Id value={change.action.id} /></p>
        {actionEvidence('Open tool call', change.action.call_event_id)}
        {actionEvidence('Open tool result', change.action.result_event_id)}
      </>}
      {changeError && <p className="form-error" role="alert">{changeError}</p>}
      <div className="dialog-actions goal-dialog-actions">
        <Button disabled={saving} onClick={() => setChange(undefined)}>Back</Button>
        {change.kind === 'resolve' ? <>
          <Button disabled={disabled} onClick={() => void saveChange('retry')}>Allow a new attempt</Button>
          <Button variant="primary" disabled={disabled} onClick={() => void saveChange('succeeded')}>Confirm succeeded</Button>
        </> : <Button variant="primary" disabled={disabled || (change.kind === 'create' && !objective.trim())}
          onClick={() => void saveChange()}>{saving ? 'Saving…' : change.kind === 'create' ? 'Create goal' : label(change.kind) + ' goal'}</Button>}
      </div>
    </Dialog>}
  </>
}

export function Evaluations({ route, revision, refresh }: { route: Route; revision: number; refresh: () => void }) {
  const list = useApi<Rows<Evaluation>>('/evaluations', revision)
  const selected = route.query.get('id') ?? list.data?.items[0]?.id
  const detail = useApi<Evaluation>(selected ? '/evaluations/' + key(selected) : null, revision)
  const [error, setError] = useState('')
  const [importing, setImporting] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  async function load(file?: File) {
    if (!file) return
    setImporting(true)
    setError('')
    try {
      if (file.size > 5 * 1024 * 1024) throw new Error('Choose a JSON report up to 5 MiB.')
      const report = await post<Evaluation>('/evaluations/import', JSON.parse(await file.text()))
      if (report.id) navigate('evaluations', { id: report.id })
      refresh()
    } catch (failure) { setError(failure instanceof Error ? failure.message : 'This report could not be imported.') }
    finally { setImporting(false); if (fileInput.current) fileInput.current.value = '' }
  }
  return <>
    <PageHeading title="Evaluation center" description="Inspect archived measurements and the conditions under which they were recorded.">
      <input ref={fileInput} type="file" accept=".json,application/json" hidden onChange={event => void load(event.target.files?.[0])} />
      <Button onClick={() => fileInput.current?.click()} disabled={importing}><Upload size={16} /> {importing ? 'Importing…' : 'Import JSON report'}</Button>
    </PageHeading>
    {error && <div className="inline-notice form-error" role="alert">{error}</div>}
    <div className="split-view">
      <Panel title={<><Activity size={17} /> Available reports</>} action={list.data && <span className="count">{list.data.total} reports</span>}>
        <Feedback {...list} />
        {list.data?.items.map(item => <a className={'record-row' + (selected === item.id ? ' selected' : '')} href={href('evaluations', { id: item.id })} key={item.id}><div>{item.mode && <Badge tone="accent">{label(item.mode)}</Badge>}</div><strong>{item.title}</strong><small>{item.date ? date(item.date, false) : 'Undated report'}</small></a>)}
        {list.data && !list.data.items.length && <State title="No reports available">Import a supported evaluation report from this device.</State>}
      </Panel>
      <Panel title={<><Gauge size={17} /> Evaluation results</>}>
        <Feedback {...detail} />
        {!selected && <State title="Select a report">Metrics will appear with their recorded evaluation modes and denominators.</State>}
        {detail.data && <div className="detail-body evaluation-detail">
          <div><h2>{detail.data.title}</h2><Badge tone="accent">{label(detail.data.mode)}</Badge></div>
          <Facts facts={[[ 'Recorded', date(detail.data.date, false) ], [ 'Model', detail.data.model || 'Unspecified' ], [ 'Completion', <Badge tone={detail.data.complete === true ? 'success' : detail.data.complete === false ? 'warning' : 'neutral'}>{detail.data.complete === true ? 'Complete' : detail.data.complete === false ? 'Incomplete' : 'Unspecified'}</Badge> ]]} />
          {detail.data.groups?.map((group, index) => <Definition title={label(group.label)} key={group.label + index}>
            <table className="metric-table"><thead><tr><th>Metric</th><th>Value</th><th>Measured cases</th></tr></thead><tbody>{group.metrics.map((metric, i) => <tr key={metric.label + i}><td>{metric.label}</td><td>{typeof metric.value === 'number' ? metric.value.toLocaleString('en', { maximumFractionDigits: 4 }) : metric.value ?? 'Unavailable'}</td><td>{metric.denominator != null ? (metric.numerator != null ? metric.numerator + ' / ' : '') + metric.denominator : '—'}</td></tr>)}</tbody></table>
          </Definition>)}
          {!detail.data.groups?.length && <State title="No recognized measurements">This report contains no supported metric groups.</State>}
        </div>}
      </Panel>
    </div>
  </>
}

export function Settings({ data, error, loading }: { data?: SettingsData; error?: string; loading: boolean }) {
  return <>
    <PageHeading title="Settings" description="Inspect local inference configuration, permissions, and experimental feature status." />
    <Feedback error={error} loading={loading} />
    {data && <div className="overview-grid settings-grid">
      <Panel title={<><Settings2 size={17} /> Local inference</>} action={<Badge tone={badgeTone(data.inference.status)}>{label(data.inference.status)}</Badge>}>
        <div className="detail-body">{Object.entries(data.models).map(([name, model]) => <Definition title={label(name)} key={name}><Facts facts={[[ 'Model', model.model ], [ 'Endpoint', <Id value={model.endpoint} /> ], [ 'Timeout', model.timeout_seconds + ' sec' ], [ 'Retries', model.retries ], [ 'Token limit', model.num_predict ]]} /></Definition>)}</div>
      </Panel>
      <div className="settings-stack">
        <Panel title={<><ShieldCheck size={17} /> Authorization</>}>
          <div className="detail-body"><Facts facts={[[ 'Tool profile', label(data.permission_profile) ], [ 'Memory approval', data.require_memory_approval ? 'Required' : 'Automatic policy configured' ]]}/><p className="muted">Configuration is inherited from the local runtime.</p></div>
        </Panel>
        <Panel title={<><Box size={17} /> Experimental cognition</>}>
          <div className="detail-body"><Facts facts={Object.entries(data.experimental).map(([name, enabled]) => [label(name), <Badge tone={enabled ? 'success' : 'neutral'}>{enabled ? 'Enabled' : 'Disabled'}</Badge>])}/></div>
        </Panel>
        <Panel title="Workspace links"><LinkLine to={href('evaluations')} title="Inspect evaluation results" description="Archived local measurements" /></Panel>
      </div>
    </div>}
  </>
}
