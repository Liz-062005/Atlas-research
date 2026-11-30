import { useEffect, useMemo, useState } from 'react'
import './App.css'
import { citationHref } from './citations.js'
import { documentEvidencePresentation } from './evidenceStatus.js'

const API = import.meta.env.VITE_API_URL || 'http://127.0.0.1:8000'
const DEFAULT_API_TIMEOUT_MS = 30_000
const RESEARCH_API_TIMEOUT_MS = 660_000

async function api(path, options = {}) {
  const { timeoutMs = DEFAULT_API_TIMEOUT_MS, ...fetchOptions } = options
  const controller = new AbortController()
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const response = await fetch(`${API}${path}`, { ...fetchOptions, signal: controller.signal })
    if (!response.ok) {
      const body = await response.json().catch(() => ({}))
      throw new Error(body.detail || `Request failed (${response.status})`)
    }
    return response
  } catch (error) {
    if (controller.signal.aborted) {
      throw new Error(`The request exceeded the ${Math.round(timeoutMs / 60_000)}-minute wait limit. The backend may still be processing it; check recent results before submitting again.`)
    }
    if (error instanceof TypeError) {
      throw new Error(`Could not reach the research backend at ${API}. Check that the backend is running and try again.`)
    }
    throw error
  } finally {
    clearTimeout(timeoutId)
  }
}

function InlineReport({ text, sources = [] }) {
  return text.split(/(\[(?:S|D)\d+\])/g).map((part, index) =>
    /^\[(?:S|D)\d+\]$/.test(part) ? (() => {
      const id = part.slice(1, -1)
      const source = sources.find((item) => item.id === id)
      return source?.url
        ? <a className="citation" href={citationHref(id, sources)} target="_blank" rel="noreferrer" title={`Open ${source.title}`} key={index}>{part}</a>
        : <a className="citation" href={citationHref(id, sources)} key={index}>{part}</a>
    })()
      : <span key={index}>{part}</span>,
  )
}

function RetrievalAudit({ audit }) {
  if (!audit || !Number.isFinite(audit.total_results_retrieved)) return null
  return <details className="retrieval-audit">
    <summary>Screened {audit.total_results_retrieved} results · {audit.directly_relevant_count} direct · {audit.adjacent_count} adjacent · {audit.rejected_count} rejected</summary>
    <div className="retrieval-audit-body">
      {(audit.queries || []).map((item, index) => <p key={`${item.query}-${index}`}><b>Query {index + 1} ({item.result_count} results):</b> {item.query}</p>)}
      {(audit.query_errors || []).map((item, index) => <p key={`error-${index}`}><b>Search issue:</b> {item.reason}</p>)}
      {audit.rejected_count > 0 && <div><b>Rejected results</b>{(audit.rejected_results || []).map((item, index) => <p className="rejected-result" key={`${item.url}-${index}`}><b>{item.title}</b>{item.url && <code>{item.url}</code>}<span>{item.reason}</span></p>)}</div>}
    </div>
  </details>
}

function GapCard({ gap, index, evidence, onLoadEvidence }) {
  const supporting = (evidence?.evidence || []).filter((item) => item.polarity === 'supports')
  const contradicting = (evidence?.evidence || []).filter((item) => item.polarity === 'contradicts')
  return <article className="gap-card">
    <div className={`gap-status ${gap.status === 'supported' || gap.status === 'verified' ? 'supported' : gap.status}`}>{(gap.status || 'unverified').replaceAll('_', ' ')}</div>
    <small className="assessment-basis">{(gap.candidate_type || 'potential gap').replaceAll('_', ' ')}</small>
    <h3>{gap.description}</h3>
    <p><b>Why it may matter (interpretation):</b> {gap.significance}</p>
    <small className="assessment-basis">{gap.assessment_basis}</small>
    <small className="assessment-basis">Evidence assessment: {gap.reason}</small>
    <div className="gap-evidence"><span>Supporting: {gap.supporting_source_count ?? gap.supporting_source_ids.length}</span><span>Contradicting: {gap.contradicting_source_count ?? gap.contradicting_source_ids.length}</span></div>
    <p><b>Further investigation:</b> {gap.recommendation}</p>
    <button className="evidence-toggle" onClick={() => onLoadEvidence(index)}>{evidence ? 'Refresh cited evidence' : 'View cited evidence'}</button>
    {evidence && <div className="gap-sources">
      {[["Supporting evidence", supporting], ["Contradicting evidence", contradicting]].map(([label, rows]) => <details className="gap-evidence-group" key={label} open={rows.length > 0}>
        <summary>{label} ({rows.length})</summary>
        {rows.length ? rows.map((item, itemIndex) => {
          const source = evidence.sources.find((record) => record.source_id === item.source_id)
          return <div className="gap-source" key={`${item.source_id}-${itemIndex}`}><b>{item.source_id} · {item.evidence_type?.replaceAll('_', ' ') || item.polarity}</b>{source && <div>{source.url ? <a href={source.url} target="_blank" rel="noreferrer">{source.title}</a> : source.title}</div>}<p>{item.quote}</p></div>
        }) : <p>No verified excerpts in this category.</p>}
      </details>)}
      {(gap.adjacent_evidence || []).length > 0 && <details className="gap-evidence-group"><summary>Adjacent sources (excluded from counts) ({gap.adjacent_evidence.length})</summary>{gap.adjacent_evidence.map((item, itemIndex) => <div className="gap-source" key={`${item.source_id}-${itemIndex}`}><b>{item.source_id} · adjacent · {item.evidence_type?.replaceAll('_', ' ')}</b>{item.url && <div><a href={item.url} target="_blank" rel="noreferrer">{item.title}</a></div>}<p>{item.quote}</p></div>)}</details>}
      {!evidence.evidence.length && <p>No direct source excerpt could be verified for this proposed gap.</p>}
    </div>}
  </article>
}

function ExplicitEvidence({ title, entries = [] }) {
  const direct = entries.filter((entry) => entry.relevance_class === 'direct')
  const adjacent = entries.filter((entry) => entry.relevance_class === 'adjacent')
  const render = (entry) => <div className="gap-source" key={`${entry.source_id}-${entry.field}-${entry.quote}`}>
    <b>{entry.source_id} · {entry.evidence_type.replaceAll('_', ' ')}</b>
    <div>{entry.url ? <a href={entry.url} target="_blank" rel="noreferrer">{entry.title}</a> : entry.title}</div>
    <p>{entry.quote}</p>{entry.topic_alignment && <small>{entry.topic_alignment}</small>}
  </div>
  return <article className="gap-card explicit-evidence-card"><h3>{title}</h3>
    <p>Direct papers: {new Set(direct.map((entry) => entry.source_id)).size} · Adjacent papers: {new Set(adjacent.map((entry) => entry.source_id)).size}. These are paper-stated excerpts, not inferred gaps.</p>
    {direct.length ? <div>{direct.map(render)}</div> : <p>No verified direct-paper excerpts.</p>}
    {adjacent.length > 0 && <details><summary>Adjacent-paper excerpts (evaluated separately)</summary>{adjacent.map(render)}</details>}
  </article>
}

function ComparisonView({ comparison, sourceRecords }) {
  if (!comparison) return null
  const sourceName = (id) => sourceRecords.find((source) => source.source_id === id)?.title || id
  return <section className="comparison"><h2 className="view-heading">Paper comparison</h2>
    <p className="comparison-note">Similarities and differences below use extracted, quote-checked fields. Opportunities remain qualitative interpretations.</p>
    <div className="comparison-grid">
      <article className="gap-card"><h3>Similarities</h3>{comparison.similarities.length ? comparison.similarities.map((item) => <div key={item.field}><b>{item.field.replaceAll('_', ' ')}</b>{item.items.map((entry, index) => <p key={`${entry.source_id}-${index}`}>{entry.source_id}: {entry.evidence}</p>)}</div>) : <p>No identical extracted evidence was found across the selected papers.</p>}</article>
      <article className="gap-card"><h3>Differences</h3>{comparison.differences.length ? comparison.differences.map((item) => <div key={item.field}><b>{item.field.replaceAll('_', ' ')}</b>{item.papers.map((paper) => <p key={paper.source_id}>{paper.source_id} · {paper.title}: {Array.isArray(paper.evidence) ? paper.evidence.join(' ') : paper.evidence || 'Not reported'}</p>)}</div>) : <p>No differing verified values were found.</p>}{comparison.insufficient_data.length > 0 && <div className="comparison-coverage"><b>Insufficient verified data</b><p>{comparison.insufficient_data.map((item) => item.field.replaceAll('_', ' ')).join(', ')}</p></div>}</article>
      <article className="gap-card"><h3>Conflicting findings</h3>{comparison.conflicting_findings.length ? comparison.conflicting_findings.map((row, index) => <p key={index}>{row.papers.map((paper) => `${paper.source_id}: ${paper.evidence}`).join(' · ')}</p>) : <p>No directly opposing quote-verified finding was established. Differing reported findings remain listed under differences.</p>}</article>
      <article className="gap-card"><h3>Limitations in selected papers</h3>{comparison.limitations.map((paper) => <p key={paper.source_id}><b>{paper.source_id} · {paper.title}</b><br/>{paper.evidence.join(' ') || 'Not reported'}</p>)}</article>
      <article className="gap-card"><h3>Research opportunities</h3>{comparison.research_opportunities.length ? comparison.research_opportunities.map((gap, index) => <p key={`${gap.description}-${index}`}><b>{gap.status.replaceAll('_', ' ')}</b> · {gap.description}<br/><small>{[...gap.supporting_source_ids, ...gap.contradicting_source_ids].map(sourceName).join('; ')}</small></p>) : <p>No retrieved gap evidence was linked to the selected papers.</p>}</article>
    </div>
  </section>
}

function EvidenceMatrix({ analysis, papers, matrixQuery, setMatrixQuery, selectedPapers, setSelectedPapers, compareSelected }) {
  const groups = [
    ['direct', 'Directly relevant papers'],
    ['adjacent', 'Adjacent papers'],
  ]
  const value = (paper, field) => {
    const raw = paper[field]
    const shown = Array.isArray(raw) ? raw.join('; ') : raw
    const basis = paper.field_evidence_basis?.[field]
    const evidence = paper.field_evidence?.[field] || []
    return <>{shown || 'Not reported'}{shown && <small>{basis || (field === 'abstract' ? 'Source abstract' : 'Bibliographic metadata')}</small>}{evidence.length > 0 && <details><summary>Field evidence</summary><p>{evidence.join(' ')}</p></details>}</>
  }
  return <><div className="matrix-toolbar"><input value={matrixQuery} onChange={(e) => setMatrixQuery(e.target.value)} placeholder="Search papers and fields..."/><button className="export-button" onClick={compareSelected} disabled={selectedPapers.length < 2}>Compare selected ({selectedPapers.length})</button><a className="export-button" href={`${API}/api/gap-analysis/${analysis.id}/export?format=csv`}>Export CSV</a></div>
    {groups.map(([relevance, heading]) => {
      const rows = papers.filter((paper) => (paper.relevance_class || 'direct') === relevance)
      if (!rows.length) return null
      return <section className="matrix-group" key={relevance}><h2 className="view-heading">{heading} ({rows.length})</h2><div className="matrix-scroll"><table className="evidence-table"><thead><tr>{['Compare','Paper title / source','Authors / year','Abstract','Research problem','Methodology','Dataset','ML/DL algorithms','Explainability','Main findings','Limitations','Future directions','Source / evidence scope'].map((label) => <th key={label}>{label}</th>)}</tr></thead><tbody>{rows.map((paper) => <tr key={paper.source_id}><td><input type="checkbox" checked={selectedPapers.includes(paper.source_id)} onChange={() => setSelectedPapers((ids) => ids.includes(paper.source_id) ? ids.filter((id) => id !== paper.source_id) : [...ids, paper.source_id])}/></td><td><b>{paper.title || paper.source_title}</b><small>{paper.source_id} | {paper.retention_reason || 'Academic source'}</small></td><td>{(paper.authors || []).join(', ') || 'Not reported'}<small>{paper.year || 'Not reported'}</small></td><td>{value(paper, 'abstract')}</td><td>{value(paper, 'research_problem')}</td><td>{value(paper, 'methodology')}</td><td>{value(paper, 'dataset_or_sample')}</td><td>{value(paper, paper.algorithms?.length ? 'algorithms' : 'technologies')}</td><td>{value(paper, 'explainability_techniques')}</td><td>{value(paper, 'key_findings')}</td><td>{value(paper, 'limitations')}</td><td>{value(paper, 'future_directions')}</td><td>{paper.url ? <a href={paper.url} target="_blank" rel="noreferrer">{paper.url}</a> : 'Not reported'}<small>{paper.evidence_scope || 'Abstract/page evidence only'}</small><details><summary>Retrieved excerpt</summary><p>{paper.excerpt || 'Not reported'}</p></details></td></tr>)}</tbody></table></div></section>
    })}{!papers.length && <p className="empty-side">No extracted paper records matched the search.</p>}<ComparisonView comparison={analysis.comparison} sourceRecords={analysis.sources}/></>
}

function App() {
  const [topic, setTopic] = useState('')
  const [documentOnly, setDocumentOnly] = useState(false)
  const [report, setReport] = useState(null)
  const [history, setHistory] = useState([])
  const [gapHistory, setGapHistory] = useState([])
  const [documents, setDocuments] = useState([])
  const [config, setConfig] = useState({})
  const [busy, setBusy] = useState(false)
  const [step, setStep] = useState(0)
  const [error, setError] = useState('')
  const [notice, setNotice] = useState('')
  const [section, setSection] = useState('desk')
  const [analysisTopic, setAnalysisTopic] = useState('')
  const [analysis, setAnalysis] = useState(null)
  const [analysisBusy, setAnalysisBusy] = useState(false)
  const [matrixQuery, setMatrixQuery] = useState('')
  const [selectedPapers, setSelectedPapers] = useState([])
  const [comparison, setComparison] = useState(null)
  const [gapEvidence, setGapEvidence] = useState({})

  const fetchSidebar = async () => {
    const [h, d, c, g] = await Promise.all([api('/api/research'), api('/api/documents'), api('/api/config'), api('/api/gap-analysis')])
    return Promise.all([h.json(), d.json(), c.json(), g.json()])
  }
  const loadSidebar = async () => {
    const [h, d, c, g] = await fetchSidebar()
    setHistory(h.items); setDocuments(d.items); setConfig(c); setGapHistory(g.items)
  }
  useEffect(() => {
    let active = true
    fetchSidebar().then(([h, d, c, g]) => {
      if (active) { setHistory(h.items); setDocuments(d.items); setConfig(c); setGapHistory(g.items) }
    }).catch((e) => { if (active) setError(e.message) })
    return () => { active = false }
  }, [])

  const run = async (value = topic) => {
    if (value.trim().length < 5) { setError('Enter a research topic with at least five characters.'); return }
    setBusy(true); setError(''); setNotice(''); setReport(null); setStep(1)
    const timer = setInterval(() => setStep((current) => Math.min(current + 1, 3)), 2500)
    try {
      const response = await api('/api/research', { method: 'POST', timeoutMs: RESEARCH_API_TIMEOUT_MS, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ topic: value, document_only: documentOnly }) })
      setReport(await response.json()); setTopic(value); await loadSidebar(); setStep(4)
    } catch (e) { setError(e.message) }
    finally { clearInterval(timer); setBusy(false) }
  }

  const openHistory = async (id) => {
    try { const response = await api(`/api/research/${id}`); setReport(await response.json()); setSection('desk'); setError('') }
    catch (e) { setError(e.message) }
  }

  const upload = async (event) => {
    const file = event.target.files?.[0]
    if (!file) return
    setError(''); setNotice('')
    const body = new FormData(); body.append('file', file)
    try {
      const response = await api('/api/documents', { method: 'POST', timeoutMs: 240_000, body })
      const uploaded = await response.json()
      await loadSidebar()
      if (uploaded.ocr_used) setNotice(`Scanned pages processed with OCR: ${uploaded.ocr_pages.join(', ')}.`)
    } catch (e) { setError(e.message) }
    event.target.value = ''
  }

  const reportParts = useMemo(() => report?.report.split('\n') || [], [report])
  const visiblePapers = useMemo(() => (analysis?.papers || []).filter((paper) => JSON.stringify(paper).toLowerCase().includes(matrixQuery.toLowerCase())).sort((a, b) => (Number(b.year) || 0) - (Number(a.year) || 0)), [analysis, matrixQuery])

  const runGapAnalysis = async () => {
    if (analysisTopic.trim().length < 5) { setError('Enter a research topic with at least five characters.'); return }
    setAnalysisBusy(true); setError(''); setAnalysis(null)
    try {
      const response = await api('/api/gap-analysis', { method: 'POST', timeoutMs: RESEARCH_API_TIMEOUT_MS, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ topic: analysisTopic }) })
      const created = await response.json()
      const matrixResponse = await api(`/api/gap-analysis/${created.id}/matrix`)
      const matrix = await matrixResponse.json()
      setAnalysis({ ...created, papers: matrix.papers }); setSelectedPapers([]); setComparison(null); setGapEvidence({})
      await loadSidebar()
    } catch (e) { setError(e.message) }
    finally { setAnalysisBusy(false) }
  }

  const compareSelected = async () => {
    if (!analysis || selectedPapers.length < 2) return
    try {
      const response = await api(`/api/gap-analysis/${analysis.id}/compare`, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(selectedPapers) })
      setComparison(await response.json())
    } catch (e) { setError(e.message) }
  }

  const openGapAnalysis = async (id) => {
    try {
      const response = await api(`/api/gap-analysis/${id}`)
      const saved = await response.json()
      const matrixResponse = await api(`/api/gap-analysis/${id}/matrix`)
      const matrix = await matrixResponse.json()
      setAnalysis({ ...saved, papers: matrix.papers }); setAnalysisTopic(saved.topic); setSection('gaps'); setReport(null); setError(''); setComparison(null); setGapEvidence({})
    } catch (e) { setError(e.message) }
  }

  const loadGapEvidence = async (index) => {
    if (!analysis) return
    try {
      const response = await api(`/api/gap-analysis/${analysis.id}/evidence?gap_index=${index}`)
      const evidence = await response.json()
      setGapEvidence((current) => ({ ...current, [index]: evidence }))
    } catch (e) { setError(e.message) }
  }

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand" href="#home"><span className="brand-mark">◈</span><span>atlas<span className="brand-light">.research</span></span></a>
        <div className="side-label">WORKSPACE</div>
        <button className={`nav-item ${section === 'desk' ? 'active' : ''}`} onClick={() => { setSection('desk'); setReport(null) }}><span>⌂</span> Research desk</button>
        <button className={`nav-item ${section === 'gaps' ? 'active' : ''}`} onClick={() => { setSection('gaps'); setReport(null) }}><span>⌕</span> Research Gap Analysis</button>
        <button className={`nav-item ${section === 'matrix' ? 'active' : ''}`} onClick={() => { setSection('matrix'); setReport(null) }}><span>▦</span> Evidence Matrix</button>
        <div className="side-heading"><span>RECENT RESEARCH</span><span>{history.length}</span></div>
        <div className="history-list">{history.length ? history.map((item) => <button key={item.id} className={`history-item ${report?.id === item.id ? 'selected' : ''}`} onClick={() => openHistory(item.id)} title={item.topic}><span className="history-dot" />{item.topic}</button>) : <p className="empty-side">Your research reports will appear here.</p>}</div>
        <div className="side-heading"><span>GAP ANALYSES</span><span>{gapHistory.length}</span></div>
        <div className="history-list">{gapHistory.slice(0, 6).map((item) => <button key={item.id} className={`history-item ${analysis?.id === item.id ? 'selected' : ''}`} onClick={() => openGapAnalysis(item.id)} title={item.topic}><span className="history-dot" />{item.topic}</button>)}</div>
        <div className="side-bottom"><div className="side-heading"><span>YOUR LIBRARY</span><span>{documents.length}</span></div>
          <label className="upload-button"><span>＋</span> Add a PDF<input type="file" accept="application/pdf,.pdf" onChange={upload} /></label>
          {documents.map((doc) => <div className="doc-item" key={doc.id}><span>▤</span><span title={doc.name}>{doc.name}</span></div>)}
          <div className="privacy-note"><span>◉</span><span>Evidence first<br /><small>Sources are linked to every report.</small></span></div>
        </div>
      </aside>

      <main className="main-area" id="home">
        <header className="topbar"><div className="breadcrumb">Workspace <span>/</span> Research desk</div><div className="top-status"><span className={`status-dot ${config.llm && config.web_search ? 'ready' : ''}`} />{config.llm && config.web_search ? 'Research services configured' : 'Setup required'}</div></header>
        <div className="content-wrap">
          {section === 'desk' && !report && <section className="welcome"><div className="eyebrow"><span className="sparkle">✳</span> YOUR AI RESEARCH WORKSPACE</div><h1>Good research starts<br />with a <span>better question.</span></h1><p className="intro">Explore a topic, synthesize credible sources, and turn evidence into a clear research brief.</p>
            <div className="research-box"><div className="input-top"><span className="input-label">RESEARCH QUESTION</span><span className="input-hint">Be specific for better results</span></div><textarea value={topic} onChange={(e) => setTopic(e.target.value)} onKeyDown={(e) => { if (e.key === 'Enter' && (e.ctrlKey || e.metaKey)) run() }} placeholder="e.g. How is AI changing early cancer detection?" rows={2} /><div className="document-only-option"><label><input type="checkbox" checked={documentOnly} disabled={!documents.length} onChange={(event) => setDocumentOnly(event.target.checked)}/> Answer from uploaded PDFs only</label><small>Uses only relevant document excerpts and abstains when they do not support an answer.</small></div><div className="input-footer"><span className="secure-note">↗ {documentOnly ? 'Web search is disabled for this question' : 'Searches the web and your PDF library'}</span><button className="research-button" onClick={() => run()} disabled={busy}>{busy ? 'Researching…' : <>Start research <span>→</span></>}</button></div></div>
            <div className="workflow">{['Plan question', 'Find sources', 'Analyze evidence', 'Write report'].map((label, i) => <div className={`workflow-step ${step > i ? 'complete' : step === i + 1 ? 'current' : ''}`} key={label}><span className="step-number">{step > i ? '✓' : `0${i + 1}`}</span><span>{label}</span>{i < 3 && <span className="step-line" />}</div>)}</div>
            <div className="feature-row"><div className="feature-card"><span className="feature-icon purple">⌕</span><div><b>Grounded in sources</b><p>Web results with preserved URLs and citations.</p></div></div><div className="feature-card"><span className="feature-icon green">▤</span><div><b>Your documents, included</b><p>Upload PDFs for semantic retrieval and analysis.</p></div></div><div className="feature-card"><span className="feature-icon amber">✳</span><div><b>Evidence-led reports</b><p>Findings and interpretation kept distinct.</p></div></div></div>
            {(!config.llm || !config.web_search || !config.pdf_ingestion) && <div className="setup-note"><b>Connect research services to get started</b><span>
              {!config.web_search && <>Set TAVILY_API_KEY in the backend <code>.env</code> file for web research. </>}
              {config.ollama_configured && !config.ollama_available && 'Start Ollama at the configured local endpoint. '}
              {config.ollama_available && !config.chat_model_available && 'The configured local chat model is unavailable; check OPENAI_MODEL and install that model. '}
              {config.ollama_available && config.chat_model_available && !config.embedding_model_available && 'The configured local embedding model is unavailable; check OPENAI_EMBEDDING_MODEL and install that model. '}
              {!config.ollama_configured && !config.llm && 'Start local Ollama and configure the backend environment. '}
              See README for setup.
            </span></div>}
          </section>}
          {section !== 'desk' && <section className="analysis-view"><div className="eyebrow">EVIDENCE SYNTHESIS</div><h1 className="analysis-title">{section === 'gaps' ? 'Research Gap Analysis' : 'Research Evidence Matrix'}</h1><p className="intro">Compare source-reported research details and assess potential gaps against retrieved web and PDF evidence.</p>
            <div className="research-box analysis-form"><div className="input-top"><span className="input-label">RESEARCH TOPIC OR QUESTION</span><span className="input-hint">Uses Tavily and indexed PDFs</span></div><textarea value={analysisTopic} onChange={(e) => setAnalysisTopic(e.target.value)} placeholder="e.g. Explainable AI for early cancer detection" rows={2}/><div className="input-footer"><span className="secure-note">Summaries are interpretations; verify source records.</span><button className="research-button" onClick={runGapAnalysis} disabled={analysisBusy}>{analysisBusy ? 'Analyzing…' : 'Analyze evidence →'}</button></div></div>
            {analysisBusy && <div className="loading-card"><span className="loader"/><div><b>Collecting and comparing evidence</b><p>Searching and extracting source details…</p></div></div>}
            {analysis && <><div className="analysis-summary"><div><span className="input-label">RETRIEVED RECORDS</span><b>{analysis.sources.length}</b></div><div><span className="input-label">POTENTIAL GAP SIGNALS</span><b>{analysis.gaps.length}</b></div><div><span className="input-label">EVIDENCE ASSESSMENT</span><b>{analysis.evidence_strength}</b></div><p>{analysis.confidence_note}</p></div>
            {section === 'gaps' && analysis.comparative_evidence && <div className="comparison-grid"><article className="gap-card"><h3>Common source-reported findings</h3>{analysis.comparative_evidence.common_findings.length ? analysis.comparative_evidence.common_findings.map((row) => <p key={row.field}>{row.items.map((entry) => `${entry.source_id}: ${entry.evidence}`).join(' · ')}</p>) : <p>No identical quote-verified findings were shared across papers.</p>}</article><article className="gap-card"><h3>Conflicting findings</h3><p>No conflict is asserted unless opposing findings can be verified from source excerpts. Different reported findings appear as differences in the comparison view.</p></article><article className="gap-card"><h3>Recurring limitations</h3>{analysis.comparative_evidence.recurring_limitations.length ? analysis.comparative_evidence.recurring_limitations.map((row) => <p key={row.field}>{row.items.map((entry) => `${entry.source_id}: ${entry.evidence}`).join(' · ')}</p>) : <p>No identical quote-verified limitation was shared across papers.</p>}</article></div>}
              {section === 'gaps' && <><p><b>Research question:</b> {analysis.topic}</p><h2 className="view-heading">Potential gap candidates (evidence classified)</h2>{analysis.gaps.length ? <div className="gap-grid">{analysis.gaps.map((gap, index) => <GapCard key={`${gap.description}-${index}`} gap={gap} index={index} evidence={gapEvidence[index]} onLoadEvidence={loadGapEvidence}/>)}</div> : <div className="empty-side">No evidence-backed research gap candidates were returned for the retrieved records.</div>}{analysis.unverified_candidates?.length > 0 && <><h2 className="view-heading">Unverified candidates · insufficient evidence</h2><div className="gap-grid">{analysis.unverified_candidates.map((candidate, index) => <article className="gap-card" key={`${candidate.description}-${index}`}><div className="gap-status unverified">unverified</div><h3>{candidate.description}</h3><p>{candidate.reason}</p></article>)}</div></>}</>}
              {section === 'gaps' && <><div className="matrix-toolbar"><a className="export-button" href={`${API}/api/gap-analysis/${analysis.id}/export?format=report`}>Export gap report</a></div><h2 className="view-heading">Paper-stated evidence</h2><div className="gap-grid"><ExplicitEvidence title="Explicit limitations" entries={analysis.research_gap_validation?.explicit_limitations}/><ExplicitEvidence title="Explicit future research directions" entries={analysis.research_gap_validation?.future_directions}/></div><p className="comparison-note">{analysis.research_gap_validation?.note || 'Only source-verified matrix evidence is evaluated. Missing abstract fields do not establish a gap.'}</p></>}
              {section === 'matrix' && <EvidenceMatrix analysis={analysis} papers={visiblePapers} matrixQuery={matrixQuery} setMatrixQuery={setMatrixQuery} selectedPapers={selectedPapers} setSelectedPapers={setSelectedPapers} compareSelected={compareSelected}/>}
            </>}
          </section>}
          {busy && <div className="loading-card"><span className="loader" /><div><b>Following the evidence</b><p>{['Planning your research question', 'Searching trusted sources', 'Analyzing evidence and your documents', 'Writing your report'][Math.max(0, step - 1)]}…</p></div></div>}
          {error && <div className="error-banner" role="alert"><span>!</span><div><b>We couldn’t complete that request</b><p>{error}</p></div><button onClick={() => setError('')} aria-label="Dismiss">×</button></div>}
          {notice && <p className="source-footnote" role="status">{notice}</p>}
          {report && <section className="report-layout"><div className="report-main"><button className="back-link" onClick={() => setReport(null)}>← Research desk</button><div className="report-kicker">RESEARCH BRIEF <span>·</span> {new Date(report.created_at).toLocaleDateString()}</div><h1 className="report-title">{report.topic}</h1><div className="report-meta"><span className="report-pill">Evidence synthesis</span>{documentEvidencePresentation(report.evidence_status) && <span className={`evidence-status ${report.evidence_status}`} role="status">{documentEvidencePresentation(report.evidence_status).label}</span>}<span>{report.sources.filter((source) => source.kind !== 'document').length} web sources</span>{report.sources.some((source) => source.kind === 'document') && <span>{report.sources.filter((source) => source.kind === 'document').length} PDF passages</span>}</div>{documentEvidencePresentation(report.evidence_status)?.abstentionMessage && <p className="abstention-message" role="status">{documentEvidencePresentation(report.evidence_status).abstentionMessage}</p>}<article className="report-body">{reportParts.map((line, i) => line.startsWith('#') ? <h2 key={i}>{line.replace(/^#+\s*/, '')}</h2> : line.trim() ? <p key={i}><InlineReport text={line.replace(/^[-*]\s+/, '• ')} sources={report.sources} /></p> : null)}</article><div className="report-actions"><a className="export-button" href={`${API}/api/research/${report.id}/export`}>↓ Export report</a><span>Generated from retrieved evidence</span></div></div>
              <aside className="sources-panel">
                <div className="sources-heading"><span className="source-icon">?</span><div><b>Sources & evidence</b><small>{report.sources.filter((source) => source.kind !== 'document').length} web sources · {report.sources.filter((source) => source.kind === 'document').length} documents</small></div></div>
                <RetrievalAudit audit={report.retrieval_audit}/>
                {report.sources.length ? report.sources.map((source, i) => <div className="source-card" id={`source-${source.id || `S${i + 1}`}`} key={`${source.url || source.id}-${i}`}>
                  <div className="source-number">{source.id || `S${i + 1}`}{source.kind === 'document' ? ' · PDF' : ''}</div>
                  {source.url ? <a href={source.url} target="_blank" rel="noreferrer">{source.title}<span className="external">↗</span></a> : <div className="source-title">{source.title}</div>}
                  {source.kind === 'web' && source.relevance_class && <span className={`paper-relevance ${source.relevance_class}`}>{source.relevance_class === 'direct' ? 'Directly relevant' : 'Adjacent research'}</span>}
                  {source.kind === 'document' && source.page_start && <small>{source.page_end && source.page_end !== source.page_start ? `Pages ${source.page_start}–${source.page_end}` : `Page ${source.page_start}`}</small>}
                  <p>{source.excerpt || 'Retrieved source; preview unavailable.'}</p>
                  {source.kind === 'web' && source.retention_reason && <small>Retained because: {source.retention_reason}</small>}
                  {source.url && <div className="source-domain">{new URL(source.url).hostname}</div>}
                  {source.relevance_score != null && <small>Relevance {source.relevance_score.toFixed(2)} ? Quality {(source.quality_score || 0).toFixed(2)}</small>}
                  {source.kind === 'web' && <small>Authors: {source.authors?.length ? source.authors.join(', ') : 'Not reported'} ? Year: {source.year || 'Not reported'}</small>}
                  {source.kind === 'web' && <details><summary>Abstract</summary><p>{source.abstract || 'Not available from the retrieved page.'}</p></details>}
                </div>) : <p className="empty-sources">No web sources were returned for this report.</p>}
                <div className="source-footnote">AI summaries may contain errors. Follow links to review original sources.</div>
              </aside></section>}
          {!report && !busy && !error && history.length === 0 && <div className="welcome-foot">Built for careful inquiry <span>·</span> Sources preserved, claims cited</div>}
        </div>
      </main>
    </div>
  )
}

export default App
