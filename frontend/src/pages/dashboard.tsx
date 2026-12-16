import { Activity, ArrowRight, BookOpen, Plus, Radar, ScanLine, Timer } from 'lucide-react'
import type { LucideIcon } from 'lucide-react'
import { Link } from 'react-router-dom'
import { InspectionTable } from '../components/inspection-table'
import { button, Card, Empty, Failure, PageHeading, Pending } from '../components/ui'
import { api } from '../lib/api'
import { number, percent, shortDate } from '../lib/format'
import type { ActivityDay, Summary } from '../lib/types'
import { useQuery } from '../lib/use-query'

async function loadDashboard(signal: AbortSignal) {
  const [summary, activity, recent] = await Promise.all([
    api.summary(signal), api.activity(signal), api.inspections(5, 0, signal),
  ])
  return { summary, activity, recent }
}

function Metric({ label, value, detail, icon: Icon, tint }: {
  label: string; value: string; detail: string; icon: LucideIcon; tint: string
}) {
  return <Card className="metric">
    <div className="metric-label"><span className={`metric-icon ${tint}`}><Icon size={19} /></span>{label}</div>
    <div className="metric-value">{value}</div>
    <p>{detail}</p>
  </Card>
}

function ActivityChart({ days }: { days: ActivityDay[] }) {
  const peak = Math.max(0, ...days.map((day) => day.normal + day.anomalous))
  const step = Math.max(1, Math.ceil(peak / 4))
  const max = step * 4
  return <Card className="activity-card">
    <div className="panel-heading">
      <div><h2>Inspection activity</h2><p>Last 7 days · UTC</p></div>
      <span className="panel-icon"><Activity size={18} /></span>
    </div>
    <div className="chart" aria-label="Daily inspection outcomes">
      <div className="chart-grid" aria-hidden="true">
        {[4, 3, 2, 1, 0].map((tick) => <div key={tick}><span>{number(tick * step)}</span><i /></div>)}
      </div>
      <div className="chart-columns">
        {days.map((day) => <div key={day.date} className="chart-column"
          aria-label={`${shortDate(day.date)}: ${day.normal} normal, ${day.anomalous} anomalous`}
          title={`${shortDate(day.date)} · ${day.normal} normal · ${day.anomalous} anomalous`}>
          <div className="chart-stack" style={{ height: `${((day.normal + day.anomalous) / max) * 100}%` }}>
            {day.anomalous > 0 && <span className="chart-anomalous" style={{ flex: day.anomalous }} />}
            {day.normal > 0 && <span className="chart-normal" style={{ flex: day.normal }} />}
          </div>
          <span className="chart-day">{shortDate(day.date)}</span>
        </div>)}
      </div>
      {peak === 0 && <p className="chart-empty">No inspections recorded this week</p>}
    </div>
    <div className="chart-legend"><span><i className="chart-normal" />Normal</span><span><i className="chart-anomalous" />Anomalous</span></div>
  </Card>
}

function Outcomes({ summary }: { summary: Summary }) {
  const rate = summary.anomaly_rate
  const style = rate === null ? undefined : {
    background: `conic-gradient(var(--chart-normal) 0 ${(1 - rate) * 360}deg, var(--chart-anomalous) 0)`,
  }
  return <Card className="outcomes-card">
    <div className="panel-heading"><div><h2>Inspection outcomes</h2><p>All recorded inspections</p></div></div>
    <div className="donut" style={style} role="img"
      aria-label={`${summary.normal_inspections} normal and ${summary.anomalous_inspections} anomalous inspections`}>
      <div><strong>{number(summary.total_inspections)}</strong><span>Total</span></div>
    </div>
    <div className="outcome-legend">
      <span><i className="chart-normal" />Normal <strong>{number(summary.normal_inspections)}</strong></span>
      <span><i className="chart-anomalous" />Anomalous <strong>{number(summary.anomalous_inspections)}</strong></span>
    </div>
  </Card>
}

export function DashboardPage() {
  const dashboard = useQuery(loadDashboard)
  const data = dashboard.data
  const summary = data?.summary
  const pending = dashboard.loading ? <Pending /> : <Empty title="Inspection data unavailable" />
  return <>
    <PageHeading title="Inspection dashboard" subtitle="Monitor PCB inspection results and review detected anomalies."
      actions={<Link className={button()} to="/new-inspection"><Plus size={19} /> New inspection</Link>} />
    {dashboard.error && <div className="mb-4"><Failure message={dashboard.error} retry={dashboard.retry} /></div>}
    <div className="metric-grid" aria-busy={dashboard.loading}>
      <Metric label="Total inspections" value={summary ? number(summary.total_inspections) : '—'}
        detail="All recorded scans" icon={ScanLine} tint="mint" />
      <Metric label="Anomaly rate"
        value={summary?.anomaly_rate == null ? '—' : percent(summary.anomaly_rate)}
        detail={summary ? `${number(summary.anomalous_inspections)} flagged inspections` : 'Flagged share of recorded scans'}
        icon={Radar} tint="amber" />
      <Metric label="Avg. inference"
        value={summary?.average_latency_ms == null ? '—' : `${number(summary.average_latency_ms, 1)} ms`}
        detail="Across saved inspections" icon={Timer} tint="blue" />
      <Metric label="Indexed documents" value={summary ? number(summary.total_documents) : '—'}
        detail="Available in Knowledge Base" icon={BookOpen} tint="violet" />
    </div>
    <div className="dashboard-charts">
      {data ? <ActivityChart days={data.activity} /> :
        <Card><div className="panel-heading"><div><h2>Inspection activity</h2><p>Last 7 days · UTC</p></div></div>{pending}</Card>}
      {summary ? <Outcomes summary={summary} /> :
        <Card><div className="panel-heading"><div><h2>Inspection outcomes</h2><p>All recorded inspections</p></div></div>{pending}</Card>}
    </div>
    <Card>
      <div className="panel-heading table-heading">
        <div><h2>Recent inspections</h2><p>Latest images processed by the API</p></div>
        <Link className={button({ variant: 'secondary' })} to="/inspections">View history <ArrowRight size={15} /></Link>
      </div>
      {data ? (data.recent.length ? <InspectionTable items={data.recent} /> :
        <Empty title="No inspections yet" text="Upload a PCB image to start an inspection." />) : pending}
    </Card>
  </>
}
