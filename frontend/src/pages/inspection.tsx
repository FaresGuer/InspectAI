import { ArrowLeft, ChevronRight, FileText, LoaderCircle, ScanLine, Sparkles } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Citations } from '../components/citations'
import { FilePicker } from '../components/file-picker'
import { button, Button, Card, Empty, Failure, Outcome, PageHeading, Pending } from '../components/ui'
import { api, errorText, fileUrl } from '../lib/api'
import { boardName, dateTime, number } from '../lib/format'
import type { Inspection, InspectionDetail, Report, SourceKind, View } from '../lib/types'
import { useQuery } from '../lib/use-query'

export function NewInspectionPage() {
  const navigate = useNavigate()
  const models = useQuery(api.models)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function choose(next: File | null) {
    setError('')
    if (next && (!/\.(png|jpe?g)$/i.test(next.name) || next.size === 0)) {
      setError('Select a nonempty JPEG or PNG image.')
      return
    }
    setPreview('')
    setFile(next)
  }

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || busy) return
    setBusy(true)
    setError('')
    try {
      const result = await api.inspect(file)
      navigate(`/inspections/${result.id}`)
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setBusy(false)
    }
  }

  return <>
    <PageHeading title="New inspection" subtitle="Upload a PCB image to score anomalies and visualize affected regions." />
    <div className="inspection-split">
      <Card className="p-6">
        <div className="section-heading"><h2>Board image</h2><p>Photograph one board straight on. Include all edges and connectors on a contrasting surface.</p></div>
        {models.loading && <Pending label="Loading supported board views…" />}
        {models.error && <Failure message={models.error} retry={models.retry} />}
        {models.data?.some((model) => model.board_category) && <div className="mb-4 text-sm">
          <strong>{models.data.length > 1 ? 'Automatic board identification' : 'Supported board'}</strong>
          <ul className="muted grid gap-1 mt-2 sm:grid-cols-2">
            {models.data.map((model) => model.board_category && <li key={model.id}>{boardName(model.board_category)}</li>)}
          </ul>
        </div>}
        <form onSubmit={submit} className="stack">
          <FilePicker label="Choose a PCB image" description="Drag and drop a JPEG or PNG here."
            accept="image/jpeg,image/png,.jpg,.jpeg,.png" file={file} choose={choose} disabled={busy} />
          {error && <Failure message={error} />}
          <Button type="submit" disabled={!file || busy || !models.data?.length}>
            {busy ? <LoaderCircle size={17} className="animate-spin" /> : <ScanLine size={18} />}
            {busy ? 'Running inspection…' : 'Run inspection'}
          </Button>
        </form>
      </Card>
      <Card className="p-6">
        <div className="section-heading"><h2>Image preview</h2><p>Verify the selected image before running inspection.</p></div>
        {preview ? <div className="preview-frame"><img src={preview} alt="Selected PCB" /></div> :
          <Empty title="Select an image to preview" />}
      </Card>
    </div>
  </>
}

const views: { key: View; label: string }[] = [
  { key: 'image', label: 'Original' }, { key: 'overlay', label: 'Overlay' },
  { key: 'heatmap', label: 'Heatmap' }, { key: 'mask', label: 'Mask' },
]

export function InspectionViewer({ record }: { record: Inspection }) {
  const [view, setView] = useState<View>('overlay')
  const [opacity, setOpacity] = useState(45)
  const [unavailable, setUnavailable] = useState<string[]>([])
  const primary = fileUrl(record.files[view === 'overlay' ? 'image' : view])
  const heatmap = fileUrl(record.files.heatmap)
  const missing = unavailable.includes(primary) || (view === 'overlay' && unavailable.includes(heatmap))
  const markUnavailable = (url: string) => setUnavailable((previous) => [...previous, url])

  return <Card className="viewer">
    <div className="panel-heading"><div><h2>Anomaly visualization</h2><p>{record.width} × {record.height} pixels</p></div></div>
    <div className="viewer-toolbar">
      <div className="segmented" role="group" aria-label="Image view">
        {views.map(({ key, label }) => <button key={key} aria-pressed={view === key}
          onClick={() => setView(key)} type="button">{label}</button>)}
      </div>
    </div>
    <div className="viewer-stage" style={{ aspectRatio: record.width / record.height }}>
      {missing ? <div className="state"><Failure message="This inspection image is unavailable." /></div> :
        <>
          <img alt={view === 'overlay' || view === 'image' ? 'Original PCB' : `Anomaly ${view}`}
            src={primary} key={primary} onError={() => markUnavailable(primary)} />
          {view === 'overlay' && <img className="overlay-layer" alt="Anomaly heatmap overlay"
            src={heatmap} style={{ opacity: opacity / 100 }} onError={() => markUnavailable(heatmap)} />}
        </>}
    </div>
    {view === 'overlay' && <div className="opacity-control">
      <label htmlFor="opacity">Heatmap opacity</label>
      <input id="opacity" type="range" min="0" max="100" value={opacity}
        onChange={(event) => setOpacity(event.currentTarget.valueAsNumber)} />
      <output htmlFor="opacity">{opacity}%</output>
    </div>}
  </Card>
}

function ReportPanel({ record }: { record: InspectionDetail }) {
  const [report, setReport] = useState<Report | null>(record.latest_report)
  const [question, setQuestion] = useState('')
  const [kind, setKind] = useState<SourceKind>('technical')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [saved, setSaved] = useState(false)
  const statuses: Record<Report['evidence_status'], string> = {
    inspection_only: 'Inspection only', grounded: 'Cited evidence', abstained: 'Insufficient evidence',
    unavailable: 'Document retrieval unavailable',
  }
  async function generate(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (busy) return
    setError('')
    setSaved(false)
    setBusy(true)
    try {
      setReport(await api.report(record.id, question.trim(), kind))
      setSaved(true)
    } catch (failure) {
      setError(errorText(failure))
    } finally {
      setBusy(false)
    }
  }
  return <Card className="p-6 stack">
    <div className="section-heading"><h2>Inspection report</h2><p>Save the inspection findings and optionally add evidence from documents.</p></div>
    <form className="stack" onSubmit={generate}>
      <label className="field">Document question <span className="muted font-normal">(optional)</span>
        <textarea name="question" rows={2} maxLength={800} value={question} onChange={(event) => setQuestion(event.target.value)}
          placeholder="Ask about a relevant procedure or specification" /></label>
      {question.trim() && <label className="field">Document collection
        <select value={kind} onChange={(event) => setKind(event.target.value as SourceKind)}>
          <option value="technical">Technical documents</option><option value="synthetic">Demonstration documents</option>
        </select></label>}
      <div><Button type="submit" disabled={busy}>
        {busy ? <LoaderCircle className="animate-spin" size={17} /> : <FileText size={17} />}
        {busy ? 'Generating report…' : 'Generate report'}
      </Button></div>
    </form>
    {error && <Failure message={error} />}
    {saved && <p className="success" role="status">Report saved.</p>}
    {report && <div className="report-content stack">
      <div className="flex flex-wrap items-center justify-between gap-2"><strong>Latest report</strong>
        <span className={`badge ${report.evidence_status === 'grounded' ? 'badge-normal' : 'badge-neutral'}`}>{statuses[report.evidence_status]}</span></div>
      <p>{report.observation}</p>
      {report.question && <p><strong>Question</strong> {report.question}</p>}
      {report.answer && <p>{report.answer}</p>}
      <Citations items={report.citations} />
      <small>{dateTime(report.created_at)}</small>
    </div>}
  </Card>
}

export function InspectionPage() {
  const { id = '' } = useParams()
  const load = useCallback((signal: AbortSignal) => api.inspection(id, signal), [id])
  const result = useQuery(load)
  const record = result.data
  return <>
    <div className="detail-breadcrumb"><Link to="/inspections"><ArrowLeft size={15} /> Inspection history</Link><ChevronRight size={13} /> Details</div>
    <PageHeading title={record?.image_name ?? 'Inspection details'}
      subtitle={record ? `Inspected ${dateTime(record.created_at)}` : 'Inspect the saved results and anomaly evidence.'}
      actions={record && <Link className={button({ variant: 'secondary' })} to={`/copilot?inspection=${record.id}`}><Sparkles size={17} /> Ask copilot</Link>} />
    {result.loading && <Card><Pending label="Loading inspection…" /></Card>}
    {result.error && <Failure message={result.error} retry={result.retry} />}
    {record && <>
      <div className="inspection-detail-grid">
        <InspectionViewer key={record.id} record={record} />
        <Card className="p-6">
          <div className="section-heading"><h2>Result</h2><p>Calibrated image classification</p></div>
          <Outcome result={record.classification} />
          <div className="score"><span>Anomaly score</span><strong>{number(record.anomaly_score, 4)}</strong></div>
          <p className="muted text-sm mb-4">{record.score_semantics}</p>
          {record.classification === 'anomalous' && <p className="text-sm mb-4">
            The photo differs from the reference boards. Camera settings, reflections and board revisions can also trigger this result. Check the highlighted areas before concluding there is a defect.
          </p>}
          <dl className="detail-list">
            {record.board_category && <div><dt>Board view</dt><dd>{boardName(record.board_category)}</dd></div>}
            <div><dt>Image threshold</dt><dd>{number(record.image_threshold, 4)}</dd></div>
            <div><dt>Pixel threshold</dt><dd>{number(record.pixel_threshold, 4)}</dd></div>
            <div><dt>Flagged pixels</dt><dd>{number(record.above_threshold_pixels)}</dd></div>
            <div><dt>Inference latency</dt><dd>{number(record.latency_ms, 1)} ms</dd></div>
            <div><dt>Model</dt><dd><Link className="monospace text-link" to="/models">{record.model_id}</Link></dd></div>
          </dl>
        </Card>
      </div>
      <ReportPanel record={record} key={record.id} />
    </>}
  </>
}
