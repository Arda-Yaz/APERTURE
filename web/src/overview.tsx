import { Activity, ArrowDownRight, ArrowRight, AudioWaveform, Database, Fingerprint, History, Inbox, Layers, Network } from 'lucide-react'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import type { OverviewData, SettingsData } from './api'
import { Badge, badgeTone, date, dateTime, Feedback, label, LinkLine, PageHeading, Panel, State } from './components'
import { href } from './routing'

export function Overview({ overview, settings }: { overview: { data?: OverviewData; error?: string; loading: boolean }; settings?: SettingsData }) {
  const { data, ...query } = overview
  const provenance = data?.health.provenance
  const stats = [
    { name: 'Active memories', value: data?.health.total == null ? null : data.health.status.active ?? 0, icon: Database, to: href('memories', { status: 'active' }), caption: 'Current records' },
    { name: 'Pending proposals', value: data?.health.proposals ? data.health.proposals.pending ?? 0 : null, icon: Inbox, to: href('approvals', { status: 'pending' }), caption: 'Awaiting review' },
    { name: 'Recorded episodes', value: data?.episode_count, icon: History, to: href('episodes'), caption: 'Experience history' },
    { name: 'Superseded records', value: data?.health.total == null ? null : data.health.status.superseded ?? 0, icon: Layers, to: href('memories', { status: 'superseded' }), caption: 'Historical versions' },
  ]
  const categories = Object.entries(data?.categories ?? {}).map(([name, count]) => ({ name: label(name), count })).sort((first, second) => second.count - first.count)
  const inference = settings?.inference.status
  return <>
    <PageHeading title="Cognitive overview" description="Inspect APERTURE’s memory, provenance, and recorded activity." />
    <Feedback {...query} />
    {data && <>
      <section aria-label="Workspace metrics" className="metric-grid">
        {stats.map(({ name, value, icon: Icon, to, caption }) => <a className="metric" href={to} key={name}>
          <div className="metric-top"><span className="metric-icon"><Icon size={18} /></span><ArrowRight size={17} /></div>
          <span className="metric-label">{name}</span><strong>{value == null ? '—' : value.toLocaleString('en')}</strong><span className="metric-caption">{value == null ? 'Data unavailable' : caption}</span>
        </a>)}
      </section>
      <div className="overview-grid">
        <Panel title={<><Database size={17} /> Memory categories</>} action={<a href={href('memories')} className="subtle-link">Explore memory <ArrowRight size={14} /></a>}>
          <div className="panel-caption">Persistent records by category</div>
          {categories.length ? <div className="chart" role="img" aria-label={categories.map(item => item.name + ' ' + item.count).join(', ')}>
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={categories} layout="vertical" margin={{ top: 5, right: 20, bottom: 0, left: 0 }}>
                <CartesianGrid horizontal={false} stroke="#223d59" strokeDasharray="4 5" />
                <XAxis type="number" allowDecimals={false} axisLine={false} tickLine={false} tick={{ fill: '#92a9c3', fontSize: 11 }} />
                <YAxis dataKey="name" type="category" width={106} axisLine={false} tickLine={false} tick={{ fill: '#b9cbe0', fontSize: 12 }} />
                <Tooltip cursor={{ fill: '#18314d' }} contentStyle={{ background: '#102238', border: '1px solid #305172', borderRadius: 8 }} labelStyle={{ color: '#e6f1ff' }} itemStyle={{ color: '#83c0ff' }} />
                <Bar dataKey="count" name="Records" fill="#5ca8ff" radius={[0, 4, 4, 0]} maxBarSize={22} />
              </BarChart>
            </ResponsiveContainer></div> : <State title="No categories recorded">Categories appear when persistent memories are available.</State>}
        </Panel>
        <Panel title={<><Fingerprint size={17} /> Provenance coverage</>}>
          <div className="provenance">
            {provenance ? <>
              <div className="coverage-value"><strong>{provenance.total_records ? Math.round(100 * provenance.fully_resolved_records / provenance.total_records) + '%' : '—'}</strong><span>{provenance.fully_resolved_records} of {provenance.total_records} records</span></div>
              <progress value={provenance.fully_resolved_records} max={provenance.total_records || 1} aria-label="Records with all sources resolved" />
              <p>Records with every recorded source event resolved.</p>
              <div className="provenance-detail"><span>Records with source IDs</span><strong>{provenance.records_with_sources}</strong></div>
              <div className="provenance-detail"><span>Resolved source links</span><strong>{provenance.resolved_links} / {provenance.total_links}</strong></div>
            </> : <State kind="unavailable" title="Coverage unavailable">Provenance coverage requires a readable memory and experience store.</State>}
            <a className="subtle-link" href={href('graph')}><Network size={14} /> Explore provenance links <ArrowDownRight size={14} /></a>
          </div>
        </Panel>
        <Panel title={<><Activity size={17} /> Recent activity</>} action={<a href={href('episodes')} className="subtle-link">View timeline <ArrowRight size={14} /></a>}>
          {data.recent_events.length ? <div className="activity-list">{data.recent_events.slice(0, 5).map(event =>
            <a className="activity-row" href={href('episodes', { id: event.episode_id, event: event.id })} key={event.id}>
              <span className="activity-dot" /><span><strong>{label(event.event_type)}</strong><small>{event.content || label(event.actor)}</small></span><Badge tone={badgeTone(event.event_class)}>{label(event.event_class)}</Badge><time>{dateTime(event.created_at)}</time>
            </a>)}</div> : <State title="No recent events">Recorded cognitive events appear here.</State>}
        </Panel>
        <Panel title={<><AudioWaveform size={17} /> Workspace status</>}>
          <div className="status-stack">
            <div className="provenance-detail"><span>Local inference</span><Badge tone={badgeTone(inference)}>{label(inference)}</Badge></div>
            <div className="provenance-detail"><span>Actor model</span><strong>{settings?.inference.model || 'Unavailable'}</strong></div>
            <LinkLine to={href('evaluations')} title="Evaluation reports" description={data.evaluation_count + ' available'} icon={Activity} />
            {data.recent_memories.slice(0, 2).map(record => <LinkLine key={record.id} to={href('memories', { id: record.id })} title={record.content} description={'Memory updated · ' + date(record.updated_at, false)} icon={Database} />)}
          </div>
        </Panel>
      </div>
    </>}
  </>
}
