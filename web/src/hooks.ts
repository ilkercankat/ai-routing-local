import { useCallback, useEffect, useRef, useState } from "react"
import type { DashboardData } from "@/types"

export const REFRESH_MS = 30_000

export interface DashboardState {
  data: DashboardData | null
  error: string | null
  loading: boolean
  lastSuccess: Date | null
  refresh: () => void
}

export function useDashboard(): DashboardState {
  const [data, setData] = useState<DashboardData | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)
  const [lastSuccess, setLastSuccess] = useState<Date | null>(null)
  const inFlight = useRef<AbortController | null>(null)

  const refresh = useCallback(() => {
    inFlight.current?.abort()
    const ctrl = new AbortController()
    inFlight.current = ctrl
    setLoading(true)
    const timeout = window.setTimeout(() => ctrl.abort(), 10_000)
    fetch("/pano/data", { cache: "no-store", signal: ctrl.signal })
      .then(async (res) => {
        if (!res.ok) {
          const body = (await res.json().catch(() => null)) as { message?: string } | null
          throw new Error(`Servis hata döndürdü (HTTP ${res.status})${body?.message ? `: ${body.message}` : "."}`)
        }
        return (await res.json()) as DashboardData
      })
      .then((json) => {
        if (inFlight.current !== ctrl) return
        setData(json)
        setError(null)
        setLastSuccess(new Date())
      })
      .catch((err: unknown) => {
        if (inFlight.current !== ctrl) return
        if (err instanceof DOMException && err.name === "AbortError") {
          setError("Servis 10 saniye içinde yanıt vermedi.")
        } else if (err instanceof TypeError) {
          setError("Servise ulaşılamıyor. ai-routing çalışıyor mu?")
        } else {
          setError(err instanceof Error ? err.message : String(err))
        }
      })
      .finally(() => {
        window.clearTimeout(timeout)
        if (inFlight.current === ctrl) setLoading(false)
      })
  }, [])

  useEffect(() => {
    refresh()
    const id = window.setInterval(() => {
      if (document.visibilityState === "visible") refresh()
    }, REFRESH_MS)
    const onVisible = () => {
      if (document.visibilityState === "visible") refresh()
    }
    document.addEventListener("visibilitychange", onVisible)
    return () => {
      window.clearInterval(id)
      document.removeEventListener("visibilitychange", onVisible)
      inFlight.current?.abort()
    }
  }, [refresh])

  return { data, error, loading, lastSuccess, refresh }
}

export function useNow(intervalMs = 15_000): number {
  const [now, setNow] = useState(() => Date.now())
  useEffect(() => {
    const id = window.setInterval(() => setNow(Date.now()), intervalMs)
    return () => window.clearInterval(id)
  }, [intervalMs])
  return now
}
