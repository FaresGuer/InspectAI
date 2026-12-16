import { FileText, LoaderCircle, Sparkles, Trash2, Upload } from 'lucide-react'
import { useCallback, useRef, useState } from 'react'
import type { FormEvent } from 'react'
import { Link } from 'react-router-dom'
import { FilePicker } from '../components/file-picker'
import { Pagination } from '../components/inspection-table'
import { Button, Card, Empty, Failure, PageHeading, Pending } from '../components/ui'
import { api, errorText } from '../lib/api'
import { dateTime } from '../lib/format'
import type { DocumentRecord, SourceKind } from '../lib/types'
import { useQuery } from '../lib/use-query'

const pageSize = 20

export function KnowledgePage() {
  const [page, setPage] = useState(0)
  const [file, setFile] = useState<File | null>(null)
  const [provenance, setProvenance] = useState('')
  const [source, setSource] = useState<SourceKind>('technical')
  const [uploading, setUploading] = useState(false)
  const [uploadError, setUploadError] = useState('')
  const [success, setSuccess] = useState('')
  const [deleting, setDeleting] = useState(false)
  const [deleteError, setDeleteError] = useState('')
  const [selected, setSelected] = useState<DocumentRecord | null>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  const load = useCallback((signal: AbortSignal) => api.documents(pageSize + 1, page * pageSize, signal), [page])
  const catalog = useQuery(load)

  function choose(next: File | null) {
    setSuccess('')
    setUploadError('')
    if (next && (!/\.pdf$/i.test(next.name) || next.size === 0)) {
      setUploadError('Choose a nonempty PDF.')
      return
    }
    setFile(next)
  }

  async function upload(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file || !provenance.trim() || uploading) return
    setUploading(true)
    setUploadError('')
    setSuccess('')
    try {
      const created = await api.uploadDocument(file, provenance.trim(), source)
      setSuccess(`${created.data.name} ${created.status === 200 ? 'is already indexed.' : 'was indexed successfully.'}`)
      setFile(null)
      setProvenance('')
      if (page) setPage(0)
      else catalog.retry()
    } catch (failure) {
      setUploadError(errorText(failure))
    } finally {
      setUploading(false)
    }
  }

  function confirm(item: DocumentRecord) {
    setSelected(item)
    setDeleteError('')
    dialog.current?.showModal()
  }

  async function remove() {
    if (!selected || deleting) return
    setDeleting(true)
    setDeleteError('')
    try {
      await api.deleteDocument(selected.id)
      dialog.current?.close()
      setSuccess(`${selected.name} was removed.`)
      if (page > 0 && catalog.data?.length === 1) setPage(page - 1)
      else catalog.retry()
    } catch (failure) {
      setDeleteError(errorText(failure))
    } finally {
      setDeleting(false)
    }
  }

  return <>
    <PageHeading title="Knowledge base" subtitle="Index technical PDFs and manage the documents available to the copilot." />
    {success && <p className="success banner" role="status">{success}</p>}
    <div className="knowledge-grid">
      <Card>
        <div className="panel-heading table-heading"><div><h2>Document library</h2><p>Indexed PDFs and their sources</p></div></div>
        {catalog.loading ? <Pending label="Loading documents…" /> : catalog.error ? <Failure message={catalog.error} retry={catalog.retry} /> : catalog.data &&
          <>
            {catalog.data.length ? <div className="table-scroll"><table aria-label="Document library">
              <thead><tr><th>Document</th><th>Status</th><th>Chunks</th><th><span className="sr-only">Actions</span></th></tr></thead>
              <tbody>{catalog.data.slice(0, pageSize).map((item) => <tr key={item.id}>
                <td><div className="document-name"><span className="metric-icon mint"><FileText size={18} /></span>
                  <span><strong>{item.name}</strong><small>{item.provenance}</small>
                    <small>{item.source_kind === 'synthetic' ? 'Demonstration' : 'Technical'} · {dateTime(item.created_at)}</small></span>
                </div></td>
                <td><span className="badge badge-normal"><span className="status-dot" />Indexed</span></td>
                <td className="numeric">{item.chunk_count}</td>
                <td><div className="row-actions">
                  <Link className="icon-link" aria-label={`Ask about ${item.name}`}
                    to={`/copilot?document=${item.id}&source=${item.source_kind}`}><Sparkles size={17} /></Link>
                  <Button variant="ghost" className="icon-button" aria-label={`Remove ${item.name}`} onClick={() => confirm(item)}><Trash2 size={17} /></Button>
                </div></td>
              </tr>)}</tbody>
            </table></div> : <Empty title="No indexed documents" text="Add a searchable PDF to give the copilot a source to cite." />}
            {(page > 0 || catalog.data.length > pageSize) &&
              <Pagination page={page} hasNext={catalog.data.length > pageSize} change={setPage} />}
          </>}
      </Card>
      <Card className="p-5">
        <div className="section-heading"><h2>Add a document</h2><p>Choose an unencrypted PDF with selectable text.</p></div>
        <form className="stack" onSubmit={upload}>
          <FilePicker label="Choose a PDF" description="Drag and drop a PDF here." accept=".pdf,application/pdf"
            file={file} disabled={uploading} choose={choose} />
          <label className="field">Provenance
            <input value={provenance} onChange={(event) => setProvenance(event.target.value)}
              maxLength={500} placeholder="Publisher, edition, or document origin" required disabled={uploading} />
          </label>
          <label className="field">Source type
            <select value={source} onChange={(event) => setSource(event.target.value as SourceKind)} disabled={uploading}>
              <option value="technical">Technical</option><option value="synthetic">Demonstration</option>
            </select>
          </label>
          {uploadError && <Failure message={uploadError} />}
          <Button type="submit" disabled={!file || !provenance.trim() || uploading}>
            {uploading ? <LoaderCircle size={17} className="animate-spin" /> : <Upload size={17} />}
            {uploading ? 'Indexing document…' : 'Upload and index'}
          </Button>
        </form>
      </Card>
    </div>
    <dialog ref={dialog} className="modal" aria-labelledby="remove-document"
      onCancel={(event) => { if (deleting) event.preventDefault() }}>
      <h2 id="remove-document">Remove this document?</h2>
      <p><strong>{selected?.name}</strong> will be removed from future copilot searches.</p>
      {deleteError && <Failure message={deleteError} />}
      <div className="dialog-actions">
        <Button variant="secondary" disabled={deleting} onClick={() => dialog.current?.close()}>Cancel</Button>
        <Button variant="danger" disabled={deleting} onClick={remove}>{deleting ? 'Removing…' : 'Remove document'}</Button>
      </div>
    </dialog>
  </>
}
