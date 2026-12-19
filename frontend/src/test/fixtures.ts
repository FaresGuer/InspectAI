import type { Citation, DocumentRecord, InspectionDetail } from '../lib/types'

const id = '74ed7144-b3f5-4671-ab26-2955e0aaf02b'
const files = `/api/v1/inspections/${id}/files`

export const inspectionFixture: InspectionDetail = {
  board_category: 'pcb1',
  id, model_id: '442f0a8bf132a51a', image_name: 'board.png',
  classification: 'anomalous', anomaly_score: 2.09, image_threshold: 1.99, pixel_threshold: 2.03,
  score_semantics: 'Feature distance', latency_ms: 33.6, width: 100, height: 70,
  above_threshold_pixels: 103, created_at: '2026-12-16T10:30:00Z',
  files: { image: `${files}/image`, overlay: `${files}/overlay`, heatmap: `${files}/heatmap`, mask: `${files}/mask` },
  latest_report: null,
}

export const docFixture: DocumentRecord = {
  id: 'a'.repeat(64), name: 'Bench manual.pdf', provenance: 'Generated fixture',
  source_kind: 'technical', chunk_count: 10, created_at: '2026-12-16T10:30:00Z',
}

export const citationFixture: Citation = {
  document_id: docFixture.id, document_name: docFixture.name, provenance: docFixture.provenance,
  source_kind: docFixture.source_kind, page: 4, chunk_id: 'test-chunk',
  excerpt: 'The test connector is J17.',
}
