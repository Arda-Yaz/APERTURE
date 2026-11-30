import { useRef, useState } from 'react'
import { Activity, ArrowRight, Box, Flag, Gauge, Play, Settings2, ShieldCheck, Upload } from 'lucide-react'
import { key, post, useApi, type Evaluation, type Goal, type GoalAction, type Rows, type SettingsData } from './api'
import { Badge, badgeTone, Button, date, Definition, Dialog, Facts, Feedback, Id, label, LinkLine, PageHeading, Panel, Select, State } from './components'
import { href, navigate, type Route } from './routing'
import type { Runner } from './runtime'

export function Goals({ route, revision, runner }: { route: Route; revision: number; runner: Runner }) {
  const list = useApi<Rows<Goal>>('/goals', revision)
  const selected = route.query.get('id') ?? list.data?.items[0]?.id
  const detail = useApi<{ goal: Goal; actions: GoalAction[] }>(selected ? '/goals/' + key(selected) : null, revision)
  const goal = detail.data?.goal
  const [action, setAction] = useState<'resume' | 'run'>()
  const [cycles, setCycles] = useState('1')
  const [instruction, setInstruction] = useState('')
  const run = runner.run?.request.goal_id === selected ? runner.run : undefined
  async function execute() {
    if (!goal || !action) return
    if (await runner.start({ goal_id: goal.id, goal_action: action, message: instruction, ...(action === 'run' ? { cycles: Number(cycles) } : {}) })) {
      setAction(undefined)
    }
  }
  return <>
    <PageHeading title="Goals and execution" description="Review persistent work, checkpoints, and recorded tool actions." />
    <div className="split-view">
      <Panel title={<><Flag size={17} /> Persistent goals</>} action={list.data && <span className="count">{list.data.total} goals</span>}>
        <Feedback {...list} />
        {list.data?.items.map(item => <a className={'record-row' + (selected === item.id ? ' selected' : '')} href={href('goals', { id: item.id })} key={item.id}><div><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge></div><strong>{item.objective}</strong><small>{date(item.updated_at || item.created_at)}</small></a>)}
        {list.data && !list.data.items.length && <State kind={list.data.available ? 'empty' : 'unavailable'} title="No persistent goals recorded">Recorded goals and their execution history will appear here.</State>}
      </Panel>
      <Panel title={<><Gauge size={17} /> Goal inspector</>} action={goal && <Badge tone={badgeTone(goal.status)}>{label(goal.status)}</Badge>}>
        <Feedback {...detail} />
        {!selected && <State title="Select a goal">Inspect checkpoints, action outcomes, and execution availability.</State>}
        {goal && detail.data && <div className="detail-body">
          <div className="record-content">{goal.objective}</div>
          <Facts facts={[[ 'Goal ID', <Id value={goal.id} /> ], [ 'Created', date(goal.created_at) ], [ 'Last update', date(goal.updated_at) ]]} />
          <Definition title="Checkpoint"><p>{goal.progress || 'No progress checkpoint recorded.'}</p>{goal.next_action && <p className="muted">Next action · {goal.next_action}</p>}</Definition>
          <Definition title="Recorded actions">
            {detail.data.actions.map(item => <article className="goal-action" key={item.id}><div><strong>{label(item.tool_name)}</strong><Badge tone={badgeTone(item.status)}>{label(item.status)}</Badge></div><small>{date(item.created_at)}</small>{item.result != null && <details><summary>Action result</summary><pre>{typeof item.result === 'string' ? item.result : JSON.stringify(item.result, null, 2)}</pre></details>}</article>)}
            {!detail.data.actions.length && <p className="muted">No tool actions have been recorded.</p>}
            {detail.data.actions.some(item => ['pending', 'error'].includes(item.status)) && <p className="muted">Review uncertain actions using the CLI before attempting execution.</p>}
          </Definition>
          {run && <Definition title="Latest execution"><Badge tone={badgeTone(run.phase)}>{label(run.phase)}</Badge>{run.answer && <p className="preserve-lines">{run.answer}</p>}{run.error && <p className="form-error" role="alert">{run.error}</p>}{run.episode && <a className="subtle-link" href={href('episodes', { id: run.episode })}>Open execution episode <ArrowRight size={14} /></a>}</Definition>}
          {(goal.status === 'active' || goal.status === 'paused') && <div className="review-actions">
            {goal.status === 'active' && <Button disabled={runner.isBusy} onClick={() => setAction('run')}><Play size={15} /> Run cycles</Button>}
            <Button variant="primary" disabled={runner.isBusy} onClick={() => setAction('resume')}><Play size={15} /> Resume goal</Button>
          </div>}
        </div>}
      </Panel>
    </div>
    {action && <Dialog title={action === 'run' ? 'Run goal cycles?' : 'Resume this goal?'} description="Confirm to start the existing goal executor. Tool permissions apply throughout execution." onClose={() => { if (!runner.starting) setAction(undefined) }}>
      {action === 'run' ? <label className="dialog-field">Execution cycles <Select title="Execution cycles" value={cycles} onChange={setCycles} options={[[ '1', '1 cycle' ], [ '2', '2 cycles' ], [ '3', '3 cycles' ]]} /></label> : <label className="dialog-field">Optional instruction<textarea value={instruction} rows={3} maxLength={16000} onChange={event => setInstruction(event.target.value)} /></label>}
      {runner.error && <p className="form-error" role="alert">{runner.error}</p>}
      <div className="dialog-actions"><Button disabled={runner.starting} onClick={() => setAction(undefined)}>Cancel</Button><Button disabled={runner.starting} variant="primary" onClick={() => void execute()}>{runner.starting ? 'Starting…' : 'Start execution'}</Button></div>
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
