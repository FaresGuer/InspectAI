import { ArrowUpRight, ChevronLeft, ChevronRight, Image as ImageIcon } from 'lucide-react'
import { Link } from 'react-router-dom'
import { fileUrl } from '../lib/api'
import { dateTime, number } from '../lib/format'
import type { Inspection } from '../lib/types'
import { Button, Outcome } from './ui'

export function InspectionTable({ items }: { items: Inspection[] }) {
  return <div className="table-scroll">
    <table aria-label="Inspections">
      <thead><tr><th>Image</th><th>Result</th><th>Score</th><th>Latency</th><th>Created</th><th><span className="sr-only">Open</span></th></tr></thead>
      <tbody>{items.map((item) => <tr key={item.id}>
        <td>
          <Link className="file-link" to={`/inspections/${item.id}`}>
            <span className="thumbnail"><ImageIcon size={16} />
              <img alt="" src={fileUrl(item.files.image)} loading="lazy"
                onError={(event) => { event.currentTarget.hidden = true }} />
            </span>
            <span><strong>{item.image_name}</strong><small>{item.board_category && `${item.board_category.toUpperCase()} · `}{item.width} × {item.height} px</small></span>
          </Link>
        </td>
        <td><Outcome result={item.classification} /></td>
        <td className="numeric">{number(item.anomaly_score, 4)}</td>
        <td className="numeric">{number(item.latency_ms, 1)} ms</td>
        <td>{dateTime(item.created_at)}</td>
        <td><Link className="icon-link" to={`/inspections/${item.id}`} aria-label={`Open inspection ${item.image_name}`}>
          <ArrowUpRight size={16} />
        </Link></td>
      </tr>)}</tbody>
    </table>
  </div>
}

export function Pagination({ page, hasNext, change }: {
  page: number; hasNext: boolean; change: (page: number) => void
}) {
  return <nav className="pagination" aria-label="Pagination">
    <span>Page {page + 1}</span>
    <div className="flex gap-2">
      <Button variant="secondary" disabled={page === 0} onClick={() => change(page - 1)}>
        <ChevronLeft size={16} /> Previous
      </Button>
      <Button variant="secondary" disabled={!hasNext} onClick={() => change(page + 1)}>
        Next <ChevronRight size={16} />
      </Button>
    </div>
  </nav>
}
