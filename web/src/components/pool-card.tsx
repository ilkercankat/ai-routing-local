import { Clock, Database, Gauge, Layers, PlugZap } from "lucide-react"
import { Card, CardContent, CardFooter, CardHeader, CardTitle } from "@/components/ui/card"
import { Separator } from "@/components/ui/separator"
import { InfoTip } from "@/components/info-tip"
import { StatusPill, TONE_FILL } from "@/components/status"
import { WindowMeter } from "@/components/window-meter"
import { formatAbsolute, formatAmount, formatRelative, parseTime } from "@/lib/format"
import { action, freshness, poolName, reason, sourceName, windowName } from "@/lib/labels"
import { cn } from "@/lib/utils"
import type { Pool } from "@/types"

function recommendationText(pool: Pool, now: number): string {
  const c = pool.capacity
  const a = action(c.recommended_action)
  if (c.recommended_action === "wait") {
    const at = parseTime(c.retry_after)
    if (!at) return a.hint
    return at.getTime() > now + 45_000
      ? `Yeni iş gönderilmiyor; ${formatRelative(c.retry_after, now)} yeniden değerlendirilecek.`
      : "Yeni iş gönderilmiyor; birazdan yeniden değerlendirilecek."
  }
  if (c.recommended_action === "proceed") {
    const binding = c.windows.find((w) => w.window_id === c.binding_window_id)
    return binding
      ? `Yeni iş gönderilebilir; sınırlayan pencere: ${windowName(binding.window_id).toLocaleLowerCase("tr-TR")} (${formatAmount(binding.effective_remaining, binding.unit)}).`
      : "Yeni iş gönderilebilir."
  }
  return a.hint
}

export function PoolCard({ pool, now }: { pool: Pool; now: number }) {
  const c = pool.capacity
  const { name, detail } = poolName(pool.pool_id)
  const act = action(c.recommended_action)
  const fresh = freshness(c.freshness)
  const sources = [...new Set(c.windows.map((w) => w.source).filter(Boolean))]
  const observed = c.windows.map((w) => w.observed_at).filter((v): v is string => !!v).sort()[0] ?? null

  return (
    <Card className="relative gap-0 overflow-hidden py-0">
      <div aria-hidden className={cn("absolute inset-x-0 top-0 h-1", TONE_FILL[act.tone])} />
      <CardHeader className="gap-1 px-5 pt-5 pb-4">
        <CardTitle className="truncate text-base" title={name}>
          {name}
        </CardTitle>
        <div className="flex min-w-0 items-center justify-between gap-2">
          <p className="truncate text-sm text-muted-foreground">{detail ?? pool.provider}</p>
          <StatusPill tone={act.tone} className="shrink-0">
            {act.label}
          </StatusPill>
        </div>
      </CardHeader>

      <CardContent className="flex-1 px-5 pb-5">
        {c.windows.length === 0 ? (
          <div className="flex h-full min-h-40 flex-col items-center justify-center gap-2 rounded-lg border border-dashed px-4 py-6 text-center">
            <PlugZap className="size-6 text-muted-foreground" aria-hidden />
            <p className="text-sm font-medium">Henüz kapasite okuması yok</p>
            <p className="max-w-64 text-xs text-muted-foreground">
              Bu havuzun kullanım verisi geldiğinde 5 saatlik ve haftalık pencereler burada görünecek.
            </p>
          </div>
        ) : (
          <div className="space-y-5">
            {c.windows.map((w) => (
              <WindowMeter key={w.window_id} w={w} binding={w.window_id === c.binding_window_id} now={now} />
            ))}
          </div>
        )}
      </CardContent>

      <Separator />
      <CardFooter className="flex-col items-stretch gap-3 bg-muted/40 px-5 py-4 text-sm">
        <p className="leading-snug">
          <span className="font-medium">Yönlendirici önerisi: </span>
          <span className="text-muted-foreground">{recommendationText(pool, now)}</span>
        </p>
        {c.uncertainty_reasons.length > 0 && (
          <ul className="space-y-0.5 text-xs text-muted-foreground">
            {c.uncertainty_reasons.map((r) => (
              <li key={r} className="flex gap-1.5">
                <span aria-hidden>•</span>
                {reason(r)}
              </li>
            ))}
          </ul>
        )}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs text-muted-foreground">
          <InfoTip
            label="Veri tazeliği"
            trigger={<StatusPill tone={fresh.tone}>{fresh.label}</StatusPill>}
          >
            {fresh.hint}
            {observed && (
              <>
                <br />
                Son okuma: {formatAbsolute(observed)}
              </>
            )}
          </InfoTip>
          {observed && (
            <span className="inline-flex items-center gap-1">
              <Clock className="size-3.5" aria-hidden />
              {formatRelative(observed, now)}
            </span>
          )}
          <span className="inline-flex min-w-0 items-center gap-1">
            <Database className="size-3.5 shrink-0" aria-hidden />
            <span className="truncate">{sources.length ? sources.map(sourceName).join(", ") : "Kaynak yok"}</span>
          </span>
          <span className="inline-flex items-center gap-1" title="Çalışan iş sayısı / eşzamanlı iş sınırı">
            <Gauge className="size-3.5" aria-hidden />
            {pool.active_concurrency}/{pool.concurrency_limit} eşzamanlı
          </span>
          <InfoTip
            label="Bu havuzdaki modeller"
            trigger={
              <span className="inline-flex items-center gap-1">
                <Layers className="size-3.5" aria-hidden />
                {pool.candidates.length} model
              </span>
            }
          >
            <ul className="space-y-0.5 font-mono text-[11px]">
              {pool.candidates.map((m) => (
                <li key={m}>{m}</li>
              ))}
            </ul>
          </InfoTip>
        </div>
      </CardFooter>
    </Card>
  )
}
