import { cva } from 'class-variance-authority'
import { clsx } from 'clsx'
import type { ClassValue } from 'clsx'
import { AlertCircle, Inbox, LoaderCircle } from 'lucide-react'
import type { ComponentProps, ReactNode } from 'react'
import { twMerge } from 'tailwind-merge'

export const cn = (...inputs: ClassValue[]) => twMerge(clsx(inputs))

export const button = cva('button', {
  variants: { variant: { primary: 'button-primary', secondary: 'button-secondary', ghost: 'button-ghost', danger: 'button-danger' } },
  defaultVariants: { variant: 'primary' },
})

export function Button({ variant, className, type = 'button', ...props }:
  ComponentProps<'button'> & { variant?: 'primary' | 'secondary' | 'ghost' | 'danger' }) {
  return <button data-slot="button" type={type} className={cn(button({ variant }), className)} {...props} />
}

export function Card({ className, ...props }: ComponentProps<'section'>) {
  return <section data-slot="card" className={cn('card', className)} {...props} />
}

export function PageHeading({ title, subtitle, actions }: {
  title: string; subtitle: string; actions?: ReactNode
}) {
  return <header className="page-heading">
    <div><h1>{title}</h1><p>{subtitle}</p></div>
    {actions && <div className="page-actions">{actions}</div>}
  </header>
}

export function Pending({ label = 'Loading…' }: { label?: string }) {
  return <div className="state" role="status"><LoaderCircle className="animate-spin" size={20} />{label}</div>
}

export function Empty({ title, text, action }: { title: string; text?: string; action?: ReactNode }) {
  return <div className="state empty-state">
    <span className="state-icon"><Inbox size={22} /></span>
    <strong>{title}</strong>{text && <p>{text}</p>}{action}
  </div>
}

export function Failure({ message, retry }: { message: string; retry?: () => void }) {
  return <div role="alert" className="failure">
    <AlertCircle size={18} /><span>{message}</span>
    {retry && <Button variant="secondary" onClick={retry}>Retry</Button>}
  </div>
}

export function Outcome({ result }: { result: 'normal' | 'anomalous' }) {
  return <span className={`badge badge-${result}`}><span className="status-dot" />
    {result === 'normal' ? 'Normal' : 'Anomalous'}
  </span>
}
