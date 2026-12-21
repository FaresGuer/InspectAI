export type SourceKind = 'technical' | 'synthetic'
export type View = 'image' | 'overlay' | 'heatmap' | 'mask'
export type BoardCategory = 'pcb1' | 'pcb2' | 'pcb3' | 'pcb4'

export interface ReviewLayer {
  model_id: string
  profile: string
  variant: string | null
  mode: 'board' | 'solder' | 'ensemble'
  score: number
  reference_threshold: number
  pixel_threshold: number
  highlighted_pixels: number
  latency_ms: number
  heatmap_png: string
  mask_png: string
}

export interface VisualReview extends ReviewLayer {
  review_only: true
  width: number
  height: number
  original_jpeg: string
  ensemble: {
    board: ReviewLayer
    solder: ReviewLayer
    board_weight: number
    agreement_pixels: number
    agreement_png: string
  } | null
}

export interface Inspection {
  id: string
  board_category?: BoardCategory | null
  model_id: string
  image_name: string
  classification: 'normal' | 'anomalous'
  anomaly_score: number
  image_threshold: number
  pixel_threshold: number
  score_semantics: string
  latency_ms: number
  width: number
  height: number
  above_threshold_pixels: number
  created_at: string
  files: Record<View, string>
}

export interface InspectionDetail extends Inspection {
  latest_report: Report | null
}

export interface Citation {
  chunk_id: string
  document_id: string
  document_name: string
  page: number
  excerpt: string
  provenance: string
  source_kind: SourceKind
}

export interface Report {
  id: string
  inspection_id: string
  evidence_status: 'inspection_only' | 'grounded' | 'abstained' | 'unavailable'
  observation: string
  question: string | null
  answer: string | null
  citations: Citation[]
  created_at: string
}

export interface DocumentRecord {
  id: string
  name: string
  provenance: string
  source_kind: SourceKind
  chunk_count: number
  created_at: string
}

export interface ChatRequest {
  question: string
  inspection_id?: string
  document_ids?: string[]
  source_kind: SourceKind
}

export interface ChatAnswer {
  answer: string
  abstained: boolean
  reason: string | null
  observations: string[]
  citations: Citation[]
}

export interface Summary {
  total_inspections: number
  normal_inspections: number
  anomalous_inspections: number
  anomaly_rate: number | null
  average_latency_ms: number | null
  total_reports: number
  total_documents: number
}

export interface ActivityDay {
  date: string
  normal: number
  anomalous: number
}

export interface Model {
  id: string
  board_category?: BoardCategory | null
  algorithm: string
  checkpoint_sha256: string
  image_threshold: number
  pixel_threshold: number
  score_semantics: string
}
