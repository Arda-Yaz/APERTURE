import * as DialogPrimitive from '@radix-ui/react-dialog'
import { cva, type VariantProps } from 'class-variance-authority'
import { clsx } from 'clsx'
import { Activity, AlertCircle, ArrowUpRight, ChevronLeft, ChevronRight, CircleHelp, Database, Fingerprint, Layers, LoaderCircle, Search, X } from 'lucide-react'
import type { ButtonHTMLAttributes, ComponentType, ReactNode } from 'react'
import { twMerge } from 'tailwind-merge'
import type { EventRecord } from './api'
import { href } from './routing'

const buttonVariants = cva('button', { variants: { variant: { primary: 'button-primary', quiet: 'button-quiet', danger: 'button-danger', outline: '' }, size: { default: '', icon: 'button-icon' } }, defaultVariants: { variant: 'outline', size: 'default' } })

export function Button({ className, variant, size, type = 'button', ...props }: ButtonHTMLAttributes<HTMLButtonElement> & VariantProps<typeof buttonVariants>) {
  return <button type={type} className={twMerge(clsx(buttonVariants({ variant, size }), className))} {...props} />
}
export function Badge({ children, tone = 'neutral' }: { children: ReactNode; tone?: string }) {
  return <span className={'badge badge-' + tone}>{children}</span>
}
export function badgeTone(status: string | null = '') {
  status ||= ''
  if (['approved', 'active', 'available', 'online', 'completed', 'succeeded', 'observed', 'connected'].includes(status)) return 'success'
  if (['pending', 'paused', 'superseded', 'processing'].includes(status)) return 'warning'
  if (['unavailable', 'offline', 'rejected', 'error', 'failed', 'cancelled'].includes(status)) return 'danger'
  return status === 'derived' ? 'accent' : 'neutral'
}
export function label(value?: string | null) {
  if (!value) return 'Unavailable'
  const text = value.replaceAll('_', ' ').replaceAll('-', ' ')
  return text.charAt(0).toUpperCase() + text.slice(1)
}
export function date(value?: string | null, withTime = true) {
  const parsed = value ? new Date(value) : null
  if (!parsed || Number.isNaN(parsed.getTime())) return 'Unavailable'
  return new Intl.DateTimeFormat('en', { dateStyle: 'medium', ...(withTime ? { timeStyle: 'short' } : {}) }).format(parsed)
}
export function dateTime(value?: string | null) {
  const parsed = value ? new Date(value) : null
  return parsed && !Number.isNaN(parsed.getTime()) ? new Intl.DateTimeFormat('en', { hour: '2-digit', minute: '2-digit', hour12: false }).format(parsed) : '—'
}
export function Id({ value }: { value?: string | null }) {
  return value ? <code className="identifier" title={value}>{value}</code> : <span className="muted">Unavailable</span>
}
export function PageHeading({ title, description, children }: { title: string; description: string; children?: ReactNode }) {
  return <header className="page-heading"><div><h1>{title}</h1><p>{description}</p></div>{children && <div className="heading-actions">{children}</div>}</header>
}
export function Panel({ title, action, children, className = '' }: { title?: ReactNode; action?: ReactNode; children: ReactNode; className?: string }) {
  return <section className={'panel ' + className}>{title && <header className="panel-header"><h2>{title}</h2>{action}</header>}{children}</section>
}
export function State({ kind = 'empty', title, children }: { kind?: 'empty' | 'error' | 'loading' | 'unavailable'; title?: string; children?: ReactNode }) {
  const Icon = { empty: Layers, error: AlertCircle, loading: LoaderCircle, unavailable: CircleHelp }[kind]
  return <div className={'state state-' + kind} role={kind === 'error' ? 'alert' : 'status'}>
    <div className="state-icon"><Icon size={20} className={kind === 'loading' ? 'spin' : ''} /></div>
    <strong>{title || { empty: 'Nothing here yet', error: 'Something went wrong', loading: 'Loading workspace data', unavailable: 'Data unavailable' }[kind]}</strong>
    {children && <div>{children}</div>}
  </div>
}
export function Feedback({ error, loading }: { error?: string; loading?: boolean }) {
  return error ? <State kind="error">{error}</State> : loading ? <State kind="loading" /> : null
}
export function SearchBox({ value, onChange, placeholder }: { value: string; onChange: (value: string) => void; placeholder: string }) {
  return <label className="search"><Search size={16} /><input type="search" aria-label={placeholder} placeholder={placeholder} maxLength={200} value={value} onChange={event => onChange(event.target.value)} /></label>
}
export function Select({ title, value, options, onChange }: { title: string; value: string; options: [string, string][]; onChange: (value: string) => void }) {
  return <select className="select" aria-label={title} value={value} onChange={event => onChange(event.target.value)}>
    {options.map(([value, text]) => <option value={value} key={value}>{text}</option>)}
  </select>
}
export function Pagination({ offset, limit, total, onChange }: { offset: number; limit: number; total: number; onChange: (offset: number) => void }) {
  if (total <= limit) return null
  return <div className="pagination"><span>{offset + 1}–{Math.min(offset + limit, total)} of {total}</span>
    <Button size="icon" aria-label="Previous page" disabled={!offset} onClick={() => onChange(Math.max(offset - limit, 0))}><ChevronLeft size={16} /></Button>
    <Button size="icon" aria-label="Next page" disabled={offset + limit >= total} onClick={() => onChange(offset + limit)}><ChevronRight size={16} /></Button>
  </div>
}
export function Links({ children }: { children: ReactNode }) {
  return <div className="source-links">{children}</div>
}
export function LinkLine({ to, title, description, icon: Icon = ArrowUpRight, onClick }: { to: string; title: ReactNode; description?: ReactNode; icon?: ComponentType<{ size?: number }>; onClick?: () => void }) {
  return <a className="link-line" href={to} onClick={onClick}><Icon size={16} /><span><strong>{title}</strong>{description && <small>{description}</small>}</span><ChevronRight size={15} /></a>
}
export function sourceHref(event: Pick<EventRecord, 'id' | 'episode_id' | 'turn_id' | 'event_type'>) {
  const conversation = event.turn_id && ['user_message', 'assistant_message'].includes(event.event_type)
  return conversation ? href('conversations', { session: event.episode_id, turn: event.turn_id, event: event.id }) : href('episodes', { id: event.episode_id, event: event.id })
}
export function SourceEvent({ event }: { event: EventRecord }) {
  return <LinkLine icon={Fingerprint} to={sourceHref(event)} title={event.content || label(event.event_type)} description={label(event.event_class) + ' · ' + date(event.created_at)} />
}
export function Facts({ facts }: { facts: [string, ReactNode][] }) {
  return <dl className="facts">{facts.map(([term, detail]) => <div key={term}><dt>{term}</dt><dd>{detail ?? 'Unavailable'}</dd></div>)}</dl>
}
export function EventCard({ event, selected }: { event: EventRecord; selected?: boolean }) {
  const Icon = event.event_class === 'derived' ? Fingerprint : Activity
  const status = typeof event.metadata?.status === 'string' ? event.metadata.status : undefined
  const tool = typeof event.metadata?.tool_name === 'string' ? event.metadata.tool_name : undefined
  const technical = ['tool_call', 'tool_result'].includes(event.event_type)
  return <article className={'event-card' + (selected ? ' event-selected' : '')} id={'event-' + event.id}>
    <div className="event-icon"><Icon size={16} /></div><div className="event-main">
      <header><strong>{label(event.event_type)}{tool && ' · ' + label(tool)}</strong><Badge tone={badgeTone(event.event_class)}>{label(event.event_class)}</Badge>{status && <Badge tone={badgeTone(status)}>{label(status)}</Badge>}<time>{dateTime(event.created_at)}</time></header>
      {event.content && !technical && <p>{event.content}</p>}
      {(technical && event.content || event.metadata && Object.keys(event.metadata).length > 0) && <details><summary>Technical details</summary>{technical && event.content && <pre>{event.content}</pre>}{event.metadata && Object.keys(event.metadata).length > 0 && <pre>{JSON.stringify(event.metadata, null, 2)}</pre>}</details>}
    </div>
  </article>
}
export function Definition({ title, children }: { title: string; children: ReactNode }) {
  return <section className="definition"><h3>{title}</h3>{children}</section>
}
export function DataUnavailable({ children }: { children: ReactNode }) {
  return <div className="inline-notice"><Database size={16} /><span>{children}</span></div>
}
export function Dialog({ title, description, children, onClose }: { title: string; description: string; children: ReactNode; onClose?: () => void }) {
  return <DialogPrimitive.Root open onOpenChange={open => { if (!open) onClose?.() }}><DialogPrimitive.Portal>
    <DialogPrimitive.Overlay className="dialog-overlay" />
    <DialogPrimitive.Content className="dialog-content">
      <div className="dialog-title"><DialogPrimitive.Title>{title}</DialogPrimitive.Title>{onClose && <DialogPrimitive.Close asChild><Button size="icon" variant="quiet" aria-label="Close dialog"><X size={18}/></Button></DialogPrimitive.Close>}</div>
      <DialogPrimitive.Description>{description}</DialogPrimitive.Description>
      {children}
    </DialogPrimitive.Content>
  </DialogPrimitive.Portal></DialogPrimitive.Root>
}
