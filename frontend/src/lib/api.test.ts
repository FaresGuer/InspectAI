import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, fileUrl } from './api'
import { docFixture } from '../test/fixtures'

afterEach(() => vi.unstubAllGlobals())

describe('API client', () => {
  it('submits multipart PDF metadata and preserves the duplicate status', async () => {
    const fetchStub = vi.fn().mockResolvedValue(
      new Response(JSON.stringify(docFixture), { status: 200 }),
    )
    vi.stubGlobal('fetch', fetchStub)
    const file = new File(['fixture'], 'manual.pdf', { type: 'application/pdf' })
    const result = await api.uploadDocument(file, 'fixture publisher', 'synthetic')
    const [url, options] = fetchStub.mock.calls[0]
    expect(url).toBe('/api/v1/documents')
    expect(options.body.get('file')).toBe(file)
    expect(options.body.get('provenance')).toBe('fixture publisher')
    expect(options.body.get('source_kind')).toBe('synthetic')
    expect(options.headers).toBeUndefined()
    expect(result).toEqual({ data: docFixture, status: 200 })
  })

  it('surfaces structured validation errors', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({
      detail: { message: 'The image exceeds the size limit.' },
    }), { status: 413 })))
    await expect(api.inspect(new File(['image'], 'board.png'))).rejects.toMatchObject({
      message: 'The image exceeds the size limit.', status: 413,
    })
  })

  it('resolves artifact URLs within the API base', () => {
    expect(fileUrl('/api/v1/inspections/abc/files/mask')).toBe('/api/v1/inspections/abc/files/mask')
    expect(() => fileUrl('https://example.org/remote.png')).toThrow()
  })
})
