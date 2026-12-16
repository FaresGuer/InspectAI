import { useEffect, useState } from 'react'
import { errorText } from './api'

type Result<T> =
  | { data: T; error: null; loading: false }
  | { data: null; error: string; loading: false }
  | { data: null; error: null; loading: true }

export function useQuery<T>(load: (signal: AbortSignal) => Promise<T>) {
  const [settled, setSettled] = useState<{
    request: typeof load
    version: number
    result: Result<T>
  } | null>(null)
  const [version, setVersion] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    const store = (result: Result<T>) => {
      if (!controller.signal.aborted) setSettled({ request: load, version, result })
    }
    load(controller.signal).then(
      (data) => store({ data, error: null, loading: false }),
      (error: unknown) => store({ data: null, error: errorText(error), loading: false }),
    )
    return () => controller.abort()
  }, [load, version])
  const result: Result<T> = settled?.request === load && settled.version === version
    ? settled.result
    : { data: null, error: null, loading: true }
  return { ...result, retry: () => setVersion((previous) => previous + 1) }
}
