import { ChevronDown, FileText } from 'lucide-react'
import type { Citation } from '../lib/types'

export function Citations({ items }: { items: Citation[] }) {
  if (!items.length) return null
  return <div className="citations">
    <h3>Sources</h3>
    {items.map((citation) => <details className="citation" key={`${citation.chunk_id}-${citation.page}`}>
      <summary>
        <FileText size={17} />
        <span>{citation.document_name}<small>Page {citation.page}{citation.source_kind === 'synthetic' && ' · Demonstration'}</small></span>
        <ChevronDown size={15} className="citation-chevron" />
      </summary>
      <div className="citation-body"><blockquote>{citation.excerpt}</blockquote><p>{citation.provenance}</p></div>
    </details>)}
  </div>
}
