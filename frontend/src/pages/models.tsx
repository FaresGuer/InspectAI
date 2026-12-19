import { Cpu, Gauge, ShieldCheck } from 'lucide-react'
import { Card, Empty, Failure, PageHeading, Pending } from '../components/ui'
import { api } from '../lib/api'
import { boardName, modelName, number } from '../lib/format'
import { useQuery } from '../lib/use-query'

// Recorded CUDA evaluations on VisA pcb1 in docs/evaluation.md.
const benchmarks = [
  { name: 'PatchCore (aligned)', accuracy: 94.0, imageAuroc: 0.9760, f1: 0.9394, pixelAuroc: 0.9937, aupro: 0.9029, p95: 30.15 },
  { name: 'PatchCore (lighting normalized)', accuracy: 92.5, imageAuroc: 0.9757, f1: 0.9254, pixelAuroc: 0.9938, aupro: 0.9079, p95: 42.45 },
  { name: 'PatchCore (full image)', accuracy: 82.5, imageAuroc: 0.9056, f1: 0.8000, pixelAuroc: 0.9862, aupro: 0.7272, p95: 33.60 },
  { name: 'EfficientAD-S', accuracy: 79.0, imageAuroc: 0.9173, f1: 0.7640, pixelAuroc: 0.9879, aupro: 0.8900, p95: 38.17 },
  { name: 'Feature distance', accuracy: 68.5, imageAuroc: 0.8391, f1: 0.6228, pixelAuroc: 0.9494, aupro: 0.6205, p95: 34.09 },
]

// Fixed per-model test results, measured before automatic board selection.
const boardBenchmarks = [
  { view: 'pcb1', detected: 93, alarms: 8, normals: 100, f1: 0.9254, p95: 42.45 },
  { view: 'pcb2', detected: 85, alarms: 5, normals: 100, f1: 0.8947, p95: 37.94 },
  { view: 'pcb3', detected: 84, alarms: 9, normals: 101, f1: 0.8705, p95: 33.46 },
  { view: 'pcb4', detected: 98, alarms: 6, normals: 101, f1: 0.9608, p95: 40.51 },
] as const

export function ModelsPage() {
  const models = useQuery(api.models)
  return <>
    <PageHeading title="Model performance" subtitle="Review calibrated models and measured benchmark results." />
    <Card className="model-runtime p-6">
      <div className="flex items-center gap-3 section-heading">
        <span className="metric-icon mint"><Cpu size={21} /></span><div><h2>Active models</h2><p>Each model uses its own calibrated thresholds.</p></div>
      </div>
      {models.loading ? <Pending label="Loading model details…" /> : models.error ?
        <Failure message={models.error} retry={models.retry} /> : models.data?.length ?
          models.data.map((model) => <div key={model.id} className="model-info">
            <div><small>{modelName(model.algorithm)}</small><strong>{model.board_category ? boardName(model.board_category) : 'Single model'}</strong></div>
            <div><small>Model ID</small><strong className="monospace">{model.id}</strong></div>
            <div><small>Image threshold</small><strong>{number(model.image_threshold, 5)}</strong></div>
            <div><small>Pixel threshold</small><strong>{number(model.pixel_threshold, 5)}</strong></div>
            <details className="model-checksum"><summary>Artifact checksum and score semantics</summary>
              <p className="monospace break-all">{model.checkpoint_sha256}</p><p>{model.score_semantics}</p>
            </details>
          </div>) : <Empty title="No active inference artifact" />}
    </Card>
    <Card>
      <div className="panel-heading table-heading"><div><h2>PatchCore by board view</h2>
        <p>Automatic selection matched all 802 supported VisA photos. PatchCore classified 734 correctly (91.5%).</p>
        <p>PCB1 v2 and PCB2–4 v1 · CUDA latency below excludes board selection</p>
      </div></div>
      <div className="table-scroll"><table aria-label="VisA board benchmarks">
        <thead><tr><th>Board view</th><th>Accuracy</th><th>Anomalies detected</th><th>False alarms</th><th>Image F1</th><th>P95 latency</th></tr></thead>
        <tbody>{boardBenchmarks.map(({ view, detected, alarms, normals, f1, p95 }) => <tr key={view}>
          <th scope="row">{boardName(view)}</th><td>{(100 * (detected + normals - alarms) / (100 + normals)).toFixed(1)}%</td>
          <td>{detected} / 100</td><td>{alarms} / {normals}</td><td>{f1.toFixed(4)}</td><td>{p95.toFixed(2)} ms</td>
        </tr>)}</tbody>
      </table></div>
    </Card>
    <div className="models-background">
      <Card className="p-6">
        <div className="section-heading"><h2>Image-level F1</h2><p>Measured on 200 held-out VisA pcb1 images.</p></div>
        <div className="model-chart">{benchmarks.map((record) => <div key={record.name}>
          <div><span>{record.name}</span><strong>{record.f1.toFixed(4)}</strong></div>
          <meter min={0} max={1} value={record.f1} aria-label={`${record.name} image F1`} />
        </div>)}</div>
      </Card>
      <Card className="p-6">
        <div className="section-heading"><h2>Benchmark conditions</h2><p>Original VisA photos under controlled lighting</p></div>
        <div className="benchmark-fact"><ShieldCheck size={19} /><span><strong>VisA pcb1 test set</strong><small>200 images · 304 annotated defect regions</small></span></div>
        <div className="benchmark-fact"><Gauge size={19} /><span><strong>NVIDIA GeForce RTX 3050</strong><small>CUDA 12.6 · PyTorch 2.10.0</small></span></div>
      </Card>
    </div>
    <Card>
      <div className="panel-heading table-heading"><div><h2>Recorded benchmark results</h2><p>VisA pcb1 · latency measured on CUDA</p></div></div>
      <div className="table-scroll"><table aria-label="Recorded model benchmarks">
        <thead><tr><th>Model</th><th>Accuracy</th><th>Image AUROC</th><th>Image F1</th><th>Pixel AUROC</th><th>AUPRO</th><th>P95 latency</th></tr></thead>
        <tbody>{benchmarks.map((record) => <tr key={record.name}>
          <th scope="row">{record.name}</th><td>{record.accuracy.toFixed(1)}%</td>
          <td>{record.imageAuroc.toFixed(4)}</td><td>{record.f1.toFixed(4)}</td>
          <td>{record.pixelAuroc.toFixed(4)}</td><td>{record.aupro.toFixed(4)}</td><td>{record.p95.toFixed(2)} ms</td>
        </tr>)}</tbody>
      </table></div>
    </Card>
  </>
}
