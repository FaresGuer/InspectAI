import { FileUp, UploadCloud, X } from 'lucide-react'
import { useId, useState } from 'react'
import { Button, cn } from './ui'

export function FilePicker({ accept, label, description, file, choose, disabled }: {
  accept: string
  label: string
  description: string
  file: File | null
  choose: (file: File | null) => void
  disabled?: boolean
}) {
  const id = useId()
  const [dragging, setDragging] = useState(false)
  return <div className={cn('drop-zone', dragging && 'drop-zone-active')}
    onDragOver={(event) => { event.preventDefault(); if (!disabled) setDragging(true) }}
    onDragLeave={() => setDragging(false)}
    onDrop={(event) => {
      event.preventDefault()
      setDragging(false)
      if (!disabled && event.dataTransfer.files[0]) choose(event.dataTransfer.files[0])
    }}>
    <input type="file" id={id} className="sr-only" accept={accept} disabled={disabled}
      aria-label={label} onChange={(event) => {
        const selected = event.currentTarget.files?.[0]
        if (selected) choose(selected)
        event.currentTarget.value = ''
      }} />
    {file ? <>
      <span className="drop-icon"><FileUp size={23} /></span>
      <strong className="break-all">{file.name}</strong>
      <small>{file.size.toLocaleString()} bytes</small>
      <div className="flex flex-wrap justify-center gap-2">
        <label htmlFor={id} className="button button-secondary file-label">Change file</label>
        <Button variant="ghost" disabled={disabled} onClick={() => choose(null)}><X size={15} /> Remove</Button>
      </div>
    </> : <>
      <span className="drop-icon"><UploadCloud size={24} /></span>
      <strong>{label}</strong>
      <p>{description}</p>
      <label htmlFor={id} className="button button-secondary file-label">Browse files</label>
    </>}
  </div>
}
