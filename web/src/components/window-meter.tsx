import { Lock, RotateCcw } from "lucide-react"
import { InfoTip } from "@/components/info-tip"
import { StatusDot, TONE_FILL } from "@/components/status"
import { formatAbsolute, formatAmount, formatRelative } from "@/lib/format"
import { freshness, severityTone, windowName } from "@/lib/labels"
import { cn } from "@/lib/utils"
import type { CapacityWindow } from "@/types"

function share(value: number | null, limit: number | null): number {
  if (value === null) return 0
  const pct = limit && limit > 0 ? (value / limit) * 100 : value
  return Math.min(100, Math.max(0, pct))
}

export function WindowMeter({ w, binding, now }: { w: CapacityWindow; binding: boolean; now: number }) {
  const tone = severityTone(w.effective_remaining, w.limit)
  const fresh = freshness(w.freshness)
  const eff = share(w.effective_remaining, w.limit)
  const rep = share(w.reported_remaining, w.limit)
  const reserved = w.active_holds_reserved + w.protected_reserved + w.offline_reserved
  const fmt = (v: number | null, d = 1) => formatAmount(v, w.unit, d)
  const label = windowName(w.window_id)

  return (
    <div className="space-y-2">
      <div className="flex items-end justify-between gap-3">
        <div className="flex min-w-0 items-center gap-1.5">
          <span className="text-sm font-medium">{label}</span>
          {binding && (
            <InfoTip
              label="Sınırlayan pencere"
              trigger={
                <span className="inline-flex items-center gap-1 rounded-md bg-secondary px-1.5 py-0.5 text-[11px] font-medium text-secondary-foreground">
                  <Lock className="size-3" aria-hidden />
                  Sınırlayan
                </span>
              }
            >
              Havuzun kullanılabilir kapasitesini şu an bu pencere sınırlıyor.
            </InfoTip>
          )}
        </div>
        <div className="flex items-baseline gap-1.5 text-right">
          <span className="text-xl leading-none font-semibold tracking-tight">{fmt(w.effective_remaining, 0)}</span>
          <InfoTip label="Kullanılabilir kapasite nasıl hesaplanır?" className="self-center">
            <p className="mb-1.5 font-medium">Kullanılabilir = bildirilen − güvenlik payı − rezervasyonlar</p>
            <dl className="grid grid-cols-[1fr_auto] gap-x-4 gap-y-0.5 tabular-nums opacity-90">
              <dt>Bildirilen kalan</dt>
              <dd className="text-right">{fmt(w.reported_remaining)}</dd>
              <dt>Güvenlik payı</dt>
              <dd className="text-right">−{fmt(w.safety_margin)}</dd>
              <dt>Rezervasyonlar</dt>
              <dd className="text-right">−{fmt(reserved)}</dd>
              {w.settled_since_reading > 0 && (
                <>
                  <dt>Okumadan beri harcanan</dt>
                  <dd className="text-right">−{fmt(w.settled_since_reading)}</dd>
                </>
              )}
              <dt className="border-t border-background/20 pt-0.5 font-medium">Kullanılabilir</dt>
              <dd className="border-t border-background/20 pt-0.5 text-right font-medium">{fmt(w.effective_remaining)}</dd>
            </dl>
          </InfoTip>
        </div>
      </div>

      <div
        role="meter"
        aria-label={`${label} pencere, kullanılabilir`}
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(eff)}
        aria-valuetext={`Kullanılabilir ${fmt(w.effective_remaining, 0)}, bildirilen ${fmt(w.reported_remaining, 0)}`}
        className="relative h-2.5 w-full overflow-hidden rounded-full bg-track"
      >
        <div
          className={cn("absolute inset-y-0 left-0 rounded-full opacity-30 transition-[width] duration-500", TONE_FILL[tone])}
          style={{ width: `${rep}%` }}
        />
        <div
          className={cn("absolute inset-y-0 left-0 rounded-full transition-[width] duration-500", TONE_FILL[tone])}
          style={{ width: `${eff}%` }}
        />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-x-3 gap-y-1 text-xs text-muted-foreground">
        <span>
          Bildirilen kalan <span className="font-medium text-foreground/80">{fmt(w.reported_remaining, 0)}</span>
        </span>
        <span className="inline-flex items-center gap-1">
          <RotateCcw className="size-3" aria-hidden />
          {w.resets_at ? (
            <>
              <span className="font-medium text-foreground/80">{formatRelative(w.resets_at, now)}</span>
              <span className="hidden sm:inline">· {formatAbsolute(w.resets_at)}</span>
            </>
          ) : (
            <span>Sıfırlanma zamanı bildirilmedi</span>
          )}
        </span>
      </div>
      {w.resets_at && <div className="-mt-1 text-right text-xs text-muted-foreground sm:hidden">{formatAbsolute(w.resets_at)}</div>}
      {w.freshness !== "fresh" && (
        <div className="flex items-center gap-1.5 text-xs text-muted-foreground">
          <StatusDot tone={fresh.tone} />
          {fresh.label} · {formatRelative(w.observed_at, now)} okundu
        </div>
      )}
    </div>
  )
}
