import type { BoardCategory } from './types'

export const boardName = (category: BoardCategory) => ({
  pcb1: 'PCB1 · Ultrasonic front',
  pcb2: 'PCB2 · Ultrasonic back',
  pcb3: 'PCB3 · Optical sensor',
  pcb4: 'PCB4 · USB module',
})[category]

export const number = (value: number, digits = 0) =>
  new Intl.NumberFormat('en', { maximumFractionDigits: digits }).format(value)
export const percent = (value: number) => `${number(value * 100, 1)}%`
export const dateTime = (value: string) =>
  new Intl.DateTimeFormat('en', { dateStyle: 'medium', timeStyle: 'short' }).format(new Date(value))
export const shortDate = (value: string) =>
  new Intl.DateTimeFormat('en', { month: 'short', day: 'numeric', timeZone: 'UTC' }).format(new Date(value))
export const modelName = (value: string) =>
  ({ patchcore: 'PatchCore', efficient_ad: 'EfficientAD-S', baseline: 'Feature distance' })[value] ?? value
export const sourceLabel = (kind: 'technical' | 'synthetic') =>
  kind === 'technical' ? 'Technical documents' : 'Demonstration documents'
