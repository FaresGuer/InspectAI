import type {
  ActivityDay, ChatAnswer, ChatRequest, DocumentRecord, Inspection, InspectionDetail,
  Model, Report, SourceKind, Summary, VisualReview,
} from './types'

const base = (import.meta.env.VITE_API_BASE_URL || '/api/v1').replace(/\/$/, '')

export class ApiError extends Error {
  readonly status: number

  constructor(message: string, status: number) {
    super(message)
    this.status = status
  }
}

function messageFrom(data: unknown): string | undefined {
  if (!data || typeof data !== 'object' || !('detail' in data)) return undefined
  const detail = data.detail
  if (typeof detail === 'string') return detail
  if (detail && typeof detail === 'object' && 'message' in detail && typeof detail.message === 'string') {
    return detail.message
  }
  return undefined
}

async function request<T>(path: string, options?: RequestInit): Promise<{ data: T; status: number }> {
  let response: Response
  try {
    response = await fetch(`${base}${path}`, options)
  } catch (error) {
    if (options?.signal?.aborted) throw error
    throw new ApiError('Could not reach the InspectAI API. Check that the backend is running.', 0)
  }
  if (!response.ok) {
    const payload: unknown = await response.json().catch(() => null)
    throw new ApiError(messageFrom(payload) ?? (response.status >= 500
      ? 'The service is temporarily unavailable. Try again shortly.'
      : `The request failed (HTTP ${response.status}).`), response.status)
  }
  return { data: (response.status === 204 ? undefined : await response.json()) as T, status: response.status }
}

const value = <T>(path: string, options?: RequestInit) => request<T>(path, options).then(({ data }) => data)
const json = (body: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
})
const idPath = (id: string) => encodeURIComponent(id)
const pagination = (limit: number, offset: number) => `limit=${limit}&offset=${offset}`

export function fileUrl(path: string): string {
  const apiPrefix = '/api/v1/'
  if (!path.startsWith(apiPrefix)) throw new Error('Unexpected inspection file URL.')
  return `${base}/${path.slice(apiPrefix.length)}`
}

export const api = {
  health: (signal?: AbortSignal) => value<{ status: 'ok' }>('/health', { signal }),
  summary: (signal?: AbortSignal) => value<Summary>('/analytics/summary', { signal }),
  activity: (signal?: AbortSignal) => value<ActivityDay[]>('/analytics/activity?days=7', { signal }),
  models: async (signal?: AbortSignal) => {
    // Let React cancel a discarded mount before starting an exclusive model load.
    await Promise.resolve()
    signal?.throwIfAborted()
    return value<Model[]>('/models', { signal })
  },
  inspections: (limit = 20, offset = 0, signal?: AbortSignal) =>
    value<Inspection[]>(`/inspections?${pagination(limit, offset)}`, { signal }),
  inspection: (id: string, signal?: AbortSignal) =>
    value<InspectionDetail>(`/inspections/${idPath(id)}`, { signal }),
  review: (file: File, mode: VisualReview['mode']) => {
    const body = new FormData()
    body.set('file', file)
    return value<VisualReview>(mode === 'board' ? '/visual-review' : `/visual-review?mode=${mode}`, { method: 'POST', body })
  },
  inspect: (file: File, automatic = false) => {
    const body = new FormData()
    body.set('file', file)
    return value<Inspection | VisualReview>(automatic ? '/inspections/auto' : '/inspections', { method: 'POST', body })
  },
  report: (id: string, question: string, sourceKind: SourceKind) =>
    value<Report>(`/inspections/${idPath(id)}/report`, json({
      question: question || null, source_kind: sourceKind,
    })),
  chat: (body: ChatRequest) => value<ChatAnswer>('/copilot/chat', json(body)),
  documents: (limit = 20, offset = 0, signal?: AbortSignal) =>
    value<DocumentRecord[]>(`/documents?${pagination(limit, offset)}`, { signal }),
  uploadDocument: (file: File, provenance: string, sourceKind: SourceKind) => {
    const body = new FormData()
    body.set('file', file)
    body.set('provenance', provenance)
    body.set('source_kind', sourceKind)
    return request<DocumentRecord>('/documents', { method: 'POST', body })
  },
  deleteDocument: (id: string) => value<void>(`/documents/${idPath(id)}`, { method: 'DELETE' }),
}

export function errorText(error: unknown): string {
  return error instanceof Error ? error.message : 'Something went wrong. Try again.'
}
