import { ArrowLeft, ChevronRight, FileText, LoaderCircle, ScanLine, Sparkles } from 'lucide-react'
import { useCallback, useEffect, useState } from 'react'
import type { FormEvent } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { Citations } from '../components/citations'
import { FilePicker } from '../components/file-picker'
import { button, Button, Card, Empty, Failure, Outcome, PageHeading, Pending } from '../components/ui'
import { api, errorText, fileUrl } from '../lib/api'
import { boardName, dateTime, number } from '../lib/format'
import type { Inspection, InspectionDetail, Report, SourceKind, View, VisualReview } from '../lib/types'
import { useQuery } from '../lib/use-query'

export function NewInspectionPage() {
  const navigate = useNavigate()
  const models = useQuery(api.models)
  const [file, setFile] = useState<File | null>(null)
  const [preview, setPreview] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState('')
  const [mode, setMode] = useState<'auto' | 'supported' | VisualReview['mode']>('auto')
  const experimental = mode !== 'supported' && mode !== 'auto'
  const [review, setReview] = useState<VisualReview | null>(null)

  function changeMode(next: typeof mode) {
    setMode(next)
    setError('')
    setReview(null)
  }

  useEffect(() => {
    if (!file) return
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])

  function choose(next: File | null) {
    setError('')
    setReview(null)
    if (next && (!/\.(png|jpe?g)$/i.test(next.name) || next.size === 0)) {
      setFile(null)
      setPreview('')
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
    setReview(null)
    try {
      if (experimental) {
        setReview(await api.review(file, mode))
        return
      }
      const result = await api.inspect(file, mode === 'auto')
      if ('review_only' in result) setReview(result)
      else navigate(`/inspections/${result.id}`)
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
        <div className="section-heading"><h2>Board image</h2><p>{mode === 'solder'
          ? 'Show the solder joints and surrounding components in focus under even lighting.'
          : 'Photograph one board straight on. Include all edges and connectors on a contrasting surface.'}</p></div>
        {mode === 'auto' && <p className="muted mb-4 text-sm">Recognized boards get a saved inspection. If there’s no unique match, two models provide a temporary visual review without a verdict.</p>}
        <details className="mb-4">
          <summary className="cursor-pointer text-sm font-semibold">Advanced options{mode !== 'auto' && ' · Manual selection'}</summary>
          <div className="segmented mt-2" role="group" aria-label="Inspection mode">
            <button type="button" disabled={busy} aria-pressed={mode === 'auto'} onClick={() => changeMode('auto')}>Automatic</button>
            <button type="button" disabled={busy} aria-pressed={mode === 'supported'} onClick={() => changeMode('supported')}>Supported boards</button>
            <button type="button" disabled={busy} aria-pressed={mode === 'ensemble'} onClick={() => changeMode('ensemble')}>Combined review</button>
            <button type="button" disabled={busy} aria-pressed={mode === 'board'} onClick={() => changeMode('board')}>Other boards · V2</button>
            <button type="button" disabled={busy} aria-pressed={mode === 'solder'} onClick={() => changeMode('solder')}>Solder review</button>
          </div>
        </details>
        {experimental ? <div className="section-heading">
          <strong>Experimental visual review</strong>
          <p>Review the entire photo yourself. No verdict or history entry is saved.</p>
          {mode === 'ensemble'
            ? <p>Compare the board and solder heatmaps, including areas both models highlight.</p>
            : mode === 'solder'
            ? <p>Use the heatmap to locate areas for a closer look. A clear mask cannot confirm that a joint is healthy.</p>
            : <p>In tests on unseen designs, v2 flagged 209 of 402 normal photos and missed 133 of 400 anomalies.
              Check areas without highlights too.</p>}
        </div> : <>
          {models.loading && <Pending label="Loading supported board views…" />}
          {models.error && <Failure message={models.error} retry={models.retry} />}
          {models.data?.some((model) => model.board_category) && <div className="mb-4 text-sm">
            <strong>{models.data.length > 1 ? 'Automatic board identification' : 'Supported board'}</strong>
            <ul className="muted grid gap-1 mt-2 sm:grid-cols-2">
              {models.data.map((model) => model.board_category && <li key={model.id}>{boardName(model.board_category)}</li>)}
            </ul>
          </div>}
        </>}
        <form onSubmit={submit} className="stack">
          <FilePicker label="Choose a PCB image" description="Drag and drop a JPEG or PNG here."
            accept="image/jpeg,image/png,.jpg,.jpeg,.png" file={file} choose={choose} disabled={busy} />
          {error && <Failure message={error} />}
          <Button type="submit" disabled={!file || busy || (!experimental && !models.data?.length)}>
            {busy ? <LoaderCircle size={17} className="animate-spin" /> : <ScanLine size={18} />}
            {busy ? 'Analyzing photo…' : experimental ? 'Run visual review' : 'Run inspection'}
          </Button>
        </form>
      </Card>
      {review ? <ReviewViewer review={review} automatic={mode === 'auto'} /> : <Card className="p-6">
        <div className="section-heading"><h2>Image preview</h2><p>Verify the selected image before running inspection.</p></div>
        {preview ? <div className="preview-frame"><img src={preview} alt="Selected PCB" /></div> :
          <Empty title="Select an image to preview" />}
      </Card>}
    </div>
  </>
}

function ReviewViewer({ review, automatic }: { review: VisualReview; automatic: boolean }) {
  const [layer, setLayer] = useState<VisualReview['mode']>('ensemble')
  const pair = review.ensemble
  if (!pair) return <InspectionViewer record={review} />
  const active = layer === 'ensemble' ? review : { ...review, ...pair[layer] }
  const weight = Math.round(100 * pair.board_weight)
  return <div className="stack min-w-0">
    <Card className="p-5 text-sm">
      <strong>{automatic ? 'No unique board match · Visual review only' : 'Combined visual review'}</strong>
      <p className="muted mt-1">No verdict or history entry was saved. Check the entire photo. If you expected a supported board, retake it with all edges visible.</p>
      <details className="mt-3">
        <summary className="cursor-pointer font-semibold">Compare model results</summary>
        <div className="segmented mt-2" role="group" aria-label="Review layer">
          <button type="button" aria-pressed={layer === 'ensemble'} onClick={() => setLayer('ensemble')}>Combined</button>
          <button type="button" aria-pressed={layer === 'board'} onClick={() => setLayer('board')}>Board · V2</button>
          <button type="button" aria-pressed={layer === 'solder'} onClick={() => setLayer('solder')}>Solder · V4</button>
        </div>
        <p className="muted mt-2">The combined heatmap blends {weight}% board and {100 - weight}% solder responses after adjusting for each model’s threshold.</p>
      </details>
    </Card>
    <InspectionViewer key={layer} record={active} />
  </div>
}

const views: { key: View; label: string }[] = [
  { key: 'image', label: 'Original' }, { key: 'overlay', label: 'Overlay' },
  { key: 'heatmap', label: 'Heatmap' }, { key: 'mask', label: 'Mask' },
]

export function InspectionViewer({ record }: { record: Inspection | VisualReview }) {
  const [view, setView] = useState<View | 'agreement'>('overlay')
  const [opacity, setOpacity] = useState(45)
  const [unavailable, setUnavailable] = useState<string[]>([])
  const review = 'review_only' in record
  const pair = review && record.mode === 'ensemble' ? record.ensemble : null
  const files = review ? {
    image: `data:image/jpeg;base64,${record.original_jpeg}`,
    heatmap: `data:image/png;base64,${record.heatmap_png}`,
    mask: `data:image/png;base64,${record.mask_png}`,
  } : {
    image: fileUrl(record.files.image),
    heatmap: fileUrl(record.files.heatmap),
    mask: fileUrl(record.files.mask),
  }
  const primary = files[view === 'overlay' || view === 'agreement' ? 'image' : view]
  const heatmap = files.heatmap
  const missing = unavailable.includes(primary) || (view === 'overlay' && unavailable.includes(heatmap))
  const markUnavailable = (url: string) => setUnavailable((previous) => [...previous, url])

  return <Card className="viewer">
    <div className="panel-heading"><div><h2>{review ? 'Visual review' : 'Anomaly visualization'}</h2>
      <p>{review && record.ensemble && ({ ensemble: 'Combined', board: 'Board · V2', solder: 'Solder · V4' }[record.mode] + ' · ')}{record.width} × {record.height} pixels</p></div></div>
    <div className="viewer-toolbar">
      <div className="segmented" role="group" aria-label="Image view">
        {views.map(({ key, label }) => <button key={key} aria-pressed={view === key}
          onClick={() => setView(key)} type="button">{label}</button>)}
        {pair && <button type="button" aria-pressed={view === 'agreement'} onClick={() => setView('agreement')}>Agreement</button>}
      </div>
    </div>
    <div className="viewer-stage" style={{ aspectRatio: record.width / record.height }}>
      {missing ? <div className="state"><Failure message="This inspection image is unavailable." /></div> :
        <>
          <img alt={primary === files.image ? 'Original PCB' : `Anomaly ${view}`}
            src={primary} key={primary} onError={() => markUnavailable(primary)} />
          {view === 'overlay' && <img className="overlay-layer" alt="Anomaly heatmap overlay"
            src={heatmap} style={{ opacity: opacity / 100 }} onError={() => markUnavailable(heatmap)} />}
          {pair && view === 'agreement' && <img className="overlay-layer" alt="Shared highlights"
            src={`data:image/png;base64,${pair.agreement_png}`} style={{ mixBlendMode: 'screen' }} onError={() => markUnavailable(primary)} />}
        </>}
    </div>
    {view === 'overlay' && <div className="opacity-control">
      <label htmlFor="opacity">Heatmap opacity</label>
      <input id="opacity" type="range" min="0" max="100" value={opacity}
        onChange={(event) => setOpacity(event.currentTarget.valueAsNumber)} />
      <output htmlFor="opacity">{opacity}%</output>
    </div>}
    {review && <div className="px-5 pb-5 text-sm" role="status">
      {pair && <p className="mb-2">Agreement shows in white where both models exceeded their own thresholds ({pair.agreement_pixels.toLocaleString()} source pixels). Agreement cannot confirm a defect.</p>}
      <strong>{record.highlighted_pixels ? 'Check the highlighted areas' : 'No pixels exceeded the reference threshold'}</strong>
      <p className="muted mt-1">Warmer colors show a stronger response. The mask marks pixels above {number(record.pixel_threshold, 4)}.
        Glare, background details and unfamiliar components can trigger highlights. Defects can be missed.</p>
      <p className="mt-3">Response {number(record.score, 4)} · Reference threshold {number(record.reference_threshold, 4)}</p>
      <p className="muted mt-1">Thresholds come from known designs. Scores are not probabilities.</p>
      {record.profile === 'assembly-dinov2-v4' && <>
        <p className="mt-3">DINOv2 · {record.variant?.startsWith('tiles') ? 'Full image and 20 overlapping tiles' : 'Full image'}</p>
        {record.variant?.endsWith('-masked') && <p className="muted mt-1">Background masking may hide parts of the board. Check the original image too.</p>}
        {record.variant === 'tiles' && <p className="muted mt-1">In testing, V4 scored 401 of 686 solder photos. Its strongest highlight landed in a labeled area on 189 of 255 scored photos with defects. The reference threshold missed 109 of those 255.</p>}
      </>}
      {record.profile === 'assembly-frame-v3' && <p className="muted mt-1">In testing, V3 scored 401 of 686 solder photos. Its strongest highlight landed in a labeled area on 174 of 255 scored photos with defects.</p>}
      <p className="muted mt-2 text-xs">Model {record.model_id} · {number(record.latency_ms, 1)} ms</p>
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
