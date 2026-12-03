import { lazy, StrictMode, Suspense, useCallback, useState, type ReactNode } from 'react'
import { createRoot } from 'react-dom/client'
import { Activity, AppWindow, AudioWaveform, ChevronRight, Database, Flag, History, Inbox, LayoutDashboard, Menu, MessageSquare, Network, RefreshCw, Settings2, ShieldAlert, X } from 'lucide-react'
import { MotionConfig, motion } from 'motion/react'
import '@fontsource-variable/inter'
import '@fontsource-variable/jetbrains-mono'
import { useApi, type OverviewData, type SettingsData } from './api'
import { Badge, badgeTone, Button, Dialog, label, State } from './components'
import { Approvals } from './approvals'
import { Conversations } from './conversations'
import { Episodes, MemoryExplorer } from './records'
import { Evaluations, Goals, Settings } from './secondary'
import { href, useRoute } from './routing'
import { useRunner } from './runtime'
import './style.css'

const KnowledgeGraph = lazy(() => import('./graph').then(module => ({ default: module.KnowledgeGraph })))
const Overview = lazy(() => import('./overview').then(module => ({ default: module.Overview })))
const workspaces = [
  { id: 'overview', label: 'Overview', icon: LayoutDashboard },
  { id: 'conversations', label: 'Conversations', icon: MessageSquare },
  { id: 'memories', label: 'Memory Explorer', icon: Database },
  { id: 'episodes', label: 'Episodes', icon: History },
  { id: 'approvals', label: 'Approval Queue', icon: Inbox },
  { id: 'graph', label: 'Knowledge Graph', icon: Network },
  { id: 'goals', label: 'Goals', icon: Flag },
  { id: 'evaluations', label: 'Evaluations', icon: Activity },
  { id: 'settings', label: 'Settings', icon: Settings2 },
]

function App() {
  const route = useRoute()
  const active = workspaces.find(item => item.id === route.page) ?? workspaces[0]
  const [revision, setRevision] = useState(0)
  const [sidebar, setSidebar] = useState(false)
  const [deciding, setDeciding] = useState(false)
  const [permissionError, setPermissionError] = useState('')
  const [requestingStop, setRequestingStop] = useState(false)
  const [stopFailure, setStopFailure] = useState<{ runId: string; message: string }>()
  const refresh = useCallback(() => setRevision(current => current + 1), [])
  const settings = useApi<SettingsData>('/settings', revision)
  const overview = useApi<OverviewData>('/overview', revision)
  const pending = overview.data?.health.proposals?.pending
  const runner = useRunner(refresh)
  const permission = runner.run?.permission
  const stopError = stopFailure?.runId === runner.run?.run_id ? stopFailure?.message : undefined
  const canStop = runner.run?.phase === 'processing' && !runner.run.readOnly
  const inference = settings.data?.inference.status
  async function stop() {
    if (!runner.run || requestingStop || deciding) return
    const runId = runner.run.run_id
    setRequestingStop(true)
    setPermissionError('')
    setStopFailure(undefined)
    try { await runner.stop() }
    catch (error) { setStopFailure({ runId, message: error instanceof Error ? error.message : 'The run could not be stopped.' }) }
    finally { setRequestingStop(false) }
  }
  async function decide(allow: boolean) {
    if (deciding) return
    setDeciding(true)
    setPermissionError('')
    try { await runner.decide(allow) }
    catch (error) { setPermissionError(error instanceof Error ? error.message : 'The decision could not be recorded.') }
    finally { setDeciding(false) }
  }
  const screens: Record<string, ReactNode> = {
    overview: <Overview overview={overview} settings={settings.data} />,
    conversations: <Conversations route={route} revision={revision} runner={runner} />,
    memories: <MemoryExplorer route={route} revision={revision} overview={overview.data} />,
    episodes: <Episodes route={route} revision={revision} />,
    approvals: <Approvals route={route} revision={revision} refresh={refresh} />,
    graph: <KnowledgeGraph route={route} revision={revision} />,
    goals: <Goals route={route} revision={revision} runner={runner} refresh={refresh} />,
    evaluations: <Evaluations route={route} revision={revision} refresh={refresh} />,
    settings: <Settings {...settings} />,
  }
  return <MotionConfig reducedMotion="user"><div className="app-shell">
    <a className="skip-link" href="#workspace" onClick={event => { event.preventDefault(); document.getElementById('workspace')?.focus() }}>Skip to workspace</a>
    {sidebar && <button className="sidebar-overlay" aria-label="Close navigation" onClick={() => setSidebar(false)} />}
    <aside className={'sidebar' + (sidebar ? ' sidebar-open' : '')}>
      <a href={href('overview')} className="brand" onClick={() => setSidebar(false)}><div className="brand-mark"><AudioWaveform size={25} strokeWidth={1.65} /></div><div><strong>APERTURE</strong><small>Cognitive Workspace</small></div></a>
      <nav aria-label="Workspace">
        <span className="navigation-label">Workspace</span>
        {workspaces.map(({ id, label, icon: Icon }) => <a href={href(id)} key={id} onClick={() => setSidebar(false)} className={active.id === id ? 'nav-active' : ''} aria-current={active.id === id ? 'page' : undefined}>
          <Icon size={17} strokeWidth={1.8} /><span>{label}</span>{id === 'approvals' && !!pending && <span className="nav-count">{pending}</span>}
        </a>)}
      </nav>
      <div className="sidebar-footer"><div className="local-icon"><AppWindow size={17} /></div><div><strong>Local workspace</strong><small>On this device</small></div></div>
    </aside>
    <div className="shell-body">
      <header className="topbar">
        <div className="breadcrumbs"><Button size="icon" variant="quiet" className="mobile-menu" onClick={() => setSidebar(current => !current)} aria-label={sidebar ? 'Close navigation' : 'Open navigation'} aria-expanded={sidebar}>{sidebar ? <X size={19}/> : <Menu size={19}/>}</Button><span>Workspace</span><ChevronRight size={14} /><strong>{active.label}</strong></div>
        <div className="topbar-actions">
          {runner.isBusy && <a className="running-link" href={runner.run?.request.goal_id ? href('goals', { id: runner.run.request.goal_id }) : href('conversations', { session: runner.run?.episode })}><span className="activity-dot" /> {runner.run?.phase === 'stopping' ? 'Stopping run' : 'Run active'}</a>}
          {canStop && <Button onClick={() => void stop()} disabled={requestingStop || deciding}>Stop run</Button>}
          {!permission && stopError && <p className="form-error" role="alert">{stopError}</p>}
          <div className="inference"><span className={'status-dot status-' + badgeTone(inference)} /><span>{settings.loading ? 'Checking inference' : inference ? 'Inference ' + label(inference).toLowerCase() : 'Inference unavailable'}</span>{settings.data?.inference.model && <code>{settings.data.inference.model}</code>}</div>
          <Button size="icon" variant="quiet" onClick={refresh} aria-label="Refresh workspace" title="Refresh workspace"><RefreshCw size={17} /></Button>
        </div>
      </header>
      <main id="workspace" tabIndex={-1}><Suspense fallback={<State kind="loading" />}><motion.div key={active.id} className="page-content" initial={{ opacity: 0.75 }} animate={{ opacity: 1 }} transition={{ duration: 0.14 }}>{screens[active.id]}</motion.div></Suspense></main>
    </div>
    {permission && <Dialog title="Tool permission required" description="Review the pending action before allowing this run to proceed.">
      <div className="permission-target"><ShieldAlert size={19}/><div><Badge tone="warning">{label(permission.tool)}</Badge><pre>{permission.target}</pre></div></div>
      {'preview' in permission && typeof permission.preview === 'string' && <pre aria-label="Workspace write preview" tabIndex={0} style={{ maxHeight: '40vh' }}>{permission.preview}</pre>}
      {(permissionError || stopError) && <p className="form-error" role="alert">{permissionError || stopError}</p>}
      <div className="dialog-actions">
        {canStop && <Button onClick={() => void stop()} disabled={requestingStop || deciding}>Stop run</Button>}
        <Button onClick={() => void decide(false)} disabled={requestingStop || deciding}>Deny</Button>
        <Button variant="primary" onClick={() => void decide(true)} disabled={requestingStop || deciding}>Allow this action</Button>
      </div>
    </Dialog>}
  </div></MotionConfig>
}
createRoot(document.getElementById('root')!).render(<StrictMode><App /></StrictMode>)
