import { FileQuestion, LoaderCircle, Send, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { Citations } from '../components/citations'
import { Button, Card, Failure, PageHeading } from '../components/ui'
import { api, errorText } from '../lib/api'
import type { ChatAnswer, SourceKind } from '../lib/types'
import { useQuery } from '../lib/use-query'

const loadOptions = (signal: AbortSignal) =>
  Promise.all([api.inspections(100, 0, signal), api.documents(100, 0, signal)])

interface Turn {
  question: string
  response: ChatAnswer | null
  error?: string
}

export function CopilotPage() {
  const [params, setParams] = useSearchParams()
  const [question, setQuestion] = useState('')
  const [turns, setTurns] = useState<Turn[]>([])
  const [busy, setBusy] = useState(false)
  const options = useQuery(loadOptions)
  const latest = useRef<HTMLDivElement>(null)
  const kind: SourceKind = params.get('source') === 'synthetic' ? 'synthetic' : 'technical'
  const inspection = params.get('inspection') ?? ''
  const document = params.get('document') ?? ''
  const inspections = options.data?.[0] ?? []
  const documents = (options.data?.[1] ?? []).filter((item) => item.source_kind === kind)

  useEffect(() => {
    if (turns.length) latest.current?.scrollIntoView({ block: 'nearest', behavior: 'smooth' })
  }, [turns.length])

  function setScope(field: string, value: string) {
    const next = new URLSearchParams(params)
    if (value) next.set(field, value)
    else next.delete(field)
    if (field === 'source') next.delete('document')
    setParams(next, { replace: true })
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    const clean = question.trim()
    if (!clean || busy) return
    setQuestion('')
    setTurns((items) => [...items, { question: clean, response: null }])
    setBusy(true)
    try {
      const response = await api.chat({
        question: clean, source_kind: kind,
        ...(inspection ? { inspection_id: inspection } : {}),
        ...(document ? { document_ids: [document] } : {}),
      })
      setTurns((items) => [...items.slice(0, -1), { question: clean, response }])
    } catch (failure) {
      setTurns((items) => [...items.slice(0, -1), { question: clean, response: null, error: errorText(failure) }])
      setQuestion(clean)
    } finally {
      setBusy(false)
    }
  }

  return <>
    <PageHeading title="AI copilot" subtitle="Ask about your documents and bring a saved inspection into the conversation." />
    {options.error && <Failure message={options.error} retry={options.retry} />}
    <div className="copilot-grid">
      <Card className="chat-card">
        <div className="panel-heading chat-heading">
          <div className="flex items-center gap-3"><span className="metric-icon mint"><Sparkles size={19} /></span>
            <div><h2>Document assistant</h2><p>Answers with source excerpts</p></div></div>
        </div>
        <div className="transcript" aria-label="Conversation">
          {turns.length === 0 && <div className="chat-empty">
            <span className="state-icon"><FileQuestion size={25} /></span><h3>Ask a question</h3>
            <p>Ask about a procedure, specification, or other detail in your indexed PDFs.</p>
            {options.data && documents.length === 0 && !document &&
              <Link className="text-link" to="/knowledge">Add a document in Knowledge Base</Link>}
          </div>}
          {turns.map((turn, index) => <article className="chat-turn" key={index}>
            <p className="chat-question">{turn.question}</p>
            {turn.error ? <Failure message={turn.error} /> : turn.response ? <div className="chat-answer">
              {turn.response.abstained && <span className="badge badge-neutral">Insufficient evidence</span>}
              <p>{turn.response.answer}</p>
              {turn.response.observations.length > 0 && <div className="chat-observations">
                <strong>Inspection observations</strong>
                <ul>{turn.response.observations.map((item) => <li key={item}>{item}</li>)}</ul>
              </div>}
              <Citations items={turn.response.citations} />
            </div> : <p className="chat-wait" role="status"><LoaderCircle size={17} className="animate-spin" /> Searching documents…</p>}
          </article>)}
          <div ref={latest} />
        </div>
        <form className="composer" onSubmit={submit}>
          <label className="sr-only" htmlFor="chat-question">Your question</label>
          <textarea id="chat-question" value={question} onChange={(event) => setQuestion(event.target.value)}
            maxLength={800} rows={2} placeholder="Ask a question about your documents…" disabled={busy} />
          <Button type="submit" disabled={!question.trim() || busy}><Send size={17} /> Send</Button>
        </form>
      </Card>
      <Card className="p-5 stack context-card">
        <div className="section-heading"><h2>Answer scope</h2><p>Choose the sources and inspection context for the next question.</p></div>
        <label className="field">Inspection
          <select value={inspection} onChange={(event) => setScope('inspection', event.target.value)} disabled={busy}>
            <option value="">No inspection</option>
            {inspection && !inspections.some((item) => item.id === inspection) && <option value={inspection}>Attached inspection</option>}
            {inspections.map((item) => <option key={item.id} value={item.id}>{item.image_name}</option>)}
          </select>
        </label>
        <label className="field">Source type
          <select value={kind} onChange={(event) => setScope('source', event.target.value)} disabled={busy}>
            <option value="technical">Technical documents</option><option value="synthetic">Demonstration documents</option>
          </select>
        </label>
        <label className="field">Document
          <select value={document} onChange={(event) => setScope('document', event.target.value)} disabled={busy}>
            <option value="">All in this collection</option>
            {document && !documents.some((item) => item.id === document) && <option value={document}>Selected document</option>}
            {documents.map((item) => <option key={item.id} value={item.id}>{item.name}</option>)}
          </select>
        </label>
      </Card>
    </div>
  </>
}
