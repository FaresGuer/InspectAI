import { Plus } from 'lucide-react'
import { useCallback } from 'react'
import { Link, useSearchParams } from 'react-router-dom'
import { InspectionTable, Pagination } from '../components/inspection-table'
import { button, Card, Empty, Failure, PageHeading, Pending } from '../components/ui'
import { api } from '../lib/api'
import { useQuery } from '../lib/use-query'

const pageSize = 20

export function HistoryPage() {
  const [params, setParams] = useSearchParams()
  const requested = Number(params.get('page') ?? '1')
  const page = Number.isSafeInteger(requested) && requested > 0 ? Math.min(requested - 1, 50_000) : 0
  const load = useCallback((signal: AbortSignal) => api.inspections(pageSize + 1, page * pageSize, signal), [page])
  const records = useQuery(load)
  return <>
    <PageHeading title="Inspection history" subtitle="Review previous PCB scans, their evidence, and saved reports."
      actions={<Link className={button()} to="/new-inspection"><Plus size={18} /> New inspection</Link>} />
    <Card>
      <div className="panel-heading table-heading"><div><h2>Saved inspections</h2><p>Newest first</p></div></div>
      {records.loading ? <Pending /> : records.error ? <Failure message={records.error} retry={records.retry} /> : records.data &&
        <>
          {records.data.length ? <InspectionTable items={records.data.slice(0, pageSize)} /> :
            <Empty title={page ? 'No inspections on this page' : 'No inspections yet'} />}
          {(page > 0 || records.data.length > pageSize) &&
            <Pagination page={page} hasNext={records.data.length > pageSize}
              change={(next) => setParams(next ? { page: String(next + 1) } : {})} />}
        </>}
    </Card>
  </>
}
