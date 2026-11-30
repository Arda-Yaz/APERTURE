import { useEffect, useRef, useState } from 'react'
import cytoscape from 'cytoscape'
import { Crosshair, Database, GitBranch, Minus, Network, Plus } from 'lucide-react'
import { endpoint, key, useApi, type EventRecord, type Graph, type Memory } from './api'
import { Badge, Button, date, Feedback, Id, label, LinkLine, PageHeading, Panel, SearchBox, Select, SourceEvent, State } from './components'
import { href, navigate, type Route } from './routing'

export function KnowledgeGraph({ route, revision }: { route: Route; revision: number }) {
  const [search, setSearch] = useState('')
  const query = useApi<Graph>(endpoint('/graph', { q: search }), revision)
  const [relation, setRelation] = useState('')
  const container = useRef<HTMLDivElement>(null)
  const graph = useRef<cytoscape.Core>(null)
  const selected = route.query.get('id')
  const node = query.data?.nodes.find(item => item.id === selected)
  const memory = useApi<{ memory: Memory; sources: EventRecord[] }>(node?.type === 'memory' ? '/memories/' + key(node.id) : null, revision)
  const event = useApi<EventRecord>(node && node.type !== 'memory' ? '/events/' + key(node.id) : null, revision)
  const relationshipTypes = [...new Set(query.data?.edges.map(edge => edge.type))].sort()

  useEffect(() => {
    if (!container.current || !query.data?.nodes.length) return
    const edges = query.data.edges.filter(edge => !relation || relation === edge.type)
    const allowed = new Set(edges.flatMap(edge => [edge.source, edge.target]))
    const nodes = query.data.nodes.filter(item => !relation || allowed.has(item.id))
    const instance = cytoscape({
      container: container.current,
      elements: [
        ...nodes.map(item => ({ data: { ...item, text: item.label.length > 22 ? item.label.slice(0, 20) + '…' : item.label } })),
        ...edges.map((edge, index) => ({ data: { ...edge, id: 'edge-' + index } })),
      ],
      layout: { name: 'cose', animate: false, padding: 50, nodeOverlap: 26, idealEdgeLength: () => 105, randomize: false, nodeDimensionsIncludeLabels: true },
      minZoom: 0.2, maxZoom: 2.5,
      style: [
        { selector: 'node', style: { 'background-color': '#5ca8ff', 'border-width': 2, 'border-color': '#b0d6ff', width: 23, height: 23, label: 'data(text)', color: '#c9ddf5', 'font-size': 9, 'text-valign': 'bottom', 'text-margin-y': 8, 'text-outline-color': '#0c192a', 'text-outline-width': 2 } },
        { selector: 'node[type != "memory"]', style: { 'background-color': '#47d7ab', 'border-color': '#92f2d6', shape: 'diamond', width: 17, height: 17 } },
        { selector: 'edge', style: { width: 1.5, 'curve-style': 'bezier', 'line-color': '#438776', 'target-arrow-color': '#438776', 'target-arrow-shape': 'triangle', 'arrow-scale': 0.85 } },
        { selector: 'edge[type *= "supers"]', style: { 'line-color': '#70a1e5', 'target-arrow-color': '#70a1e5', 'line-style': 'dashed' } },
        { selector: 'node.emphasis', style: { 'border-width': 4, 'border-color': '#fff', width: 30, height: 30 } },
        { selector: '.dimmed', style: { opacity: 0.24 } },
      ],
    })
    instance.on('tap', 'node', ({ target }) => navigate('graph', { id: target.id() }))
    const observer = new ResizeObserver(() => instance.resize())
    observer.observe(container.current)
    graph.current = instance
    return () => { observer.disconnect(); instance.destroy(); graph.current = null }
  }, [query.data, relation])
  useEffect(() => {
    const instance = graph.current
    if (!instance) return
    instance.elements().removeClass('emphasis dimmed')
    const term = search.trim().toLowerCase()
    if (term) {
      instance.nodes().filter(item => !item.data('label').toLowerCase().includes(term) && !item.id().toLowerCase().includes(term)).addClass('dimmed')
      instance.nodes().not('.dimmed').addClass('emphasis')
    }
    if (selected) instance.getElementById(selected).addClass('emphasis').removeClass('dimmed')
  }, [search, selected, relation, query.data])

  const matches = search.trim() ? query.data?.nodes.filter(item => (item.label + ' ' + item.id).toLowerCase().includes(search.trim().toLowerCase())).slice(0, 12) : []
  return <>
    <PageHeading title="Knowledge graph" description="Explore the recorded provenance and supersession links between memories and source events." />
    <Feedback {...query} />
    {((query.data?.available && query.data.nodes.length > 0) || search.trim()) ? <div className="split-view graph-view">
      <Panel title={<><Network size={17} /> Recorded links</>} action={<span className="count">{query.data?.nodes.length ?? 0} nodes · {query.data?.edges.length ?? 0} links</span>}>
        <div className="graph-tools"><Select title="Relationship type" value={relation} onChange={setRelation} options={[[ '', 'All relationships' ], ...relationshipTypes.map(type => [type, label(type)] as [string, string])]} /><div className="graph-zoom"><Button size="icon" onClick={() => graph.current?.zoom((graph.current?.zoom() ?? 1) * 1.2)} aria-label="Zoom in"><Plus size={16}/></Button><Button size="icon" onClick={() => graph.current?.zoom((graph.current?.zoom() ?? 1) / 1.2)} aria-label="Zoom out"><Minus size={16}/></Button><Button size="icon" onClick={() => graph.current?.fit(undefined, 55)} aria-label="Fit graph"><Crosshair size={16}/></Button></div></div>
        <div className="graph-canvas" aria-label="Recorded memory graph" ref={container} />
        <div className="graph-legend"><span><i />Memory</span><span><i />Source event</span><span><i />Provenance</span><span><i />Supersession</span></div>
      </Panel>
      <Panel title={<><GitBranch size={17} /> Node inspector</>}>
        <div className="toolbar"><SearchBox value={search} onChange={setSearch} placeholder="Search memory records" /></div>
        {search.trim() && !matches?.length && <p className="graph-no-match muted">No matching nodes.</p>}
        {matches?.map(item => <LinkLine key={item.id} to={href('graph', { id: item.id })} icon={Database} title={item.label} description={label(item.type)} />)}
        <Feedback error={memory.error || event.error} loading={memory.loading || event.loading} />
        {!node && !search && <State title="Select a graph node">Use the canvas or search to inspect a record.</State>}
        {node && <div className="detail-body">
          <Badge tone="accent">{label(node.type)}</Badge><p>{node.label}</p><Id value={node.id} />
          {memory.data && <><LinkLine to={href('memories', { id: node.id })} title="Inspect memory" description={label(memory.data.memory.category)} />{memory.data.sources.map(record => <SourceEvent key={record.id} event={record}/>)}</>}
          {event.data && <SourceEvent event={event.data} />}
          <h3>Connected records</h3>
          {query.data?.edges.filter(edge => edge.source === node.id || edge.target === node.id).map((edge, index) => {
            const other = query.data!.nodes.find(item => item.id === (edge.source === node.id ? edge.target : edge.source))
            return other ? <LinkLine key={index} to={href('graph', { id: other.id })} icon={GitBranch} title={other.label} description={label(edge.type)} /> : null
          })}
          {event.data?.created_at && <small className="muted">{date(event.data.created_at)}</small>}
        </div>}
      </Panel>
    </div> : query.data && <Panel><State kind={query.data.available ? 'empty' : 'unavailable'} title="No recorded links available">The graph needs recorded source or supersession links.</State></Panel>}
  </>
}
