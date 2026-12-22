import { RefreshCw, Route, ServerCrash, WifiOff } from "lucide-react"
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert"
import { Button } from "@/components/ui/button"
import { Card } from "@/components/ui/card"
import { Skeleton } from "@/components/ui/skeleton"
import { PoolCard } from "@/components/pool-card"
import { ProjectsSection } from "@/components/projects-section"
import { StatusDot, StatusPill, TONE_TEXT } from "@/components/status"
import { UsageSummary } from "@/components/usage-summary"
import { useDashboard, useNow } from "@/hooks"
import { formatAmount, formatClock, formatRelative } from "@/lib/format"
import { action, poolName, severityTone, windowName, type Tone } from "@/lib/labels"
import { cn } from "@/lib/utils"
import type { DashboardData } from "@/types"

function overall(data: DashboardData): { tone: Tone; label: string; detail: string } {
  const total = data.pools.length
  const ready = data.pools.filter((p) => p.capacity.safe_to_dispatch)
  const blocked = data.pools.filter((p) => !p.capacity.safe_to_dispatch).map((p) => poolName(p.pool_id).name)
  if (total === 0) return { tone: "neutral", label: "Havuz yok", detail: "Katalogda tanımlı havuz bulunmuyor." }
  if (ready.length === total) {
    return { tone: "good", label: "Tüm havuzlar hazır", detail: `${total} havuzun hepsi yeni iş alabilir.` }
  }
  if (ready.length === 0) {
    return { tone: "critical", label: "Hiçbir havuz hazır değil", detail: "Yönlendirici şu an yeni iş gönderemiyor." }
  }
  return {
    tone: "warning",
    label: `${ready.length}/${total} havuz hazır`,
    detail: `Beklemede: ${blocked.join(", ")}`,
  }
}

function tightest(data: DashboardData) {
  const minima = new Map<string, { pool: string; window: string; value: number; unit: string }>()
  for (const p of data.pools) {
    const c = p.capacity
    if (!c.safe_to_dispatch || c.effective_remaining === null || !c.unit) continue
    const best = minima.get(c.unit)
    if (!best || c.effective_remaining < best.value) {
      minima.set(c.unit, {
        pool: poolName(p.pool_id).name,
        window: c.binding_window_id ? windowName(c.binding_window_id) : "",
        value: c.effective_remaining,
        unit: c.unit,
      })
    }
  }
  return Array.from(minima.values())
}

function SectionTitle({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="flex items-baseline justify-between gap-3">
      <h2 className="text-sm font-semibold tracking-wide text-muted-foreground uppercase">{title}</h2>
      {hint && <span className="hidden text-xs text-muted-foreground sm:inline">{hint}</span>}
    </div>
  )
}

function LoadingView() {
  return (
    <div className="space-y-8" aria-busy="true" aria-label="Yükleniyor">
      <Skeleton className="h-24 w-full rounded-xl" />
      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        {Array.from({ length: 4 }, (_, i) => (
          <Card key={i} className="gap-4 p-5">
            <Skeleton className="h-5 w-32" />
            <Skeleton className="h-3 w-24" />
            <Skeleton className="mt-4 h-2.5 w-full" />
            <Skeleton className="h-2.5 w-full" />
            <Skeleton className="mt-4 h-12 w-full" />
          </Card>
        ))}
      </div>
      <div className="grid gap-4 md:grid-cols-2">
        <Skeleton className="h-64 rounded-xl" />
        <Skeleton className="h-64 rounded-xl" />
      </div>
    </div>
  )
}

export default function App() {
  const { data, error, loading, lastSuccess, refresh } = useDashboard()
  const now = useNow()
  const status = data ? overall(data) : null
  const minima = data ? tightest(data) : []
  const connected = data?.projects.filter((p) => p.connection !== "never").length ?? 0

  return (
    <div className="min-h-dvh">
      <header className="sticky top-0 z-20 border-b bg-background/85 backdrop-blur supports-[backdrop-filter]:bg-background/70">
        <div className="mx-auto flex max-w-7xl items-center justify-between gap-3 px-4 py-3 sm:px-6">
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="grid size-8 shrink-0 place-items-center rounded-lg bg-primary text-primary-foreground">
              <Route className="size-4" aria-hidden />
            </div>
            <div className="min-w-0">
              <h1 className="truncate text-[15px] leading-tight font-semibold">Kapasite Panosu</h1>
              <p className="truncate text-xs text-muted-foreground">ai-routing · yerel servis</p>
            </div>
          </div>
          <div className="flex items-center gap-2 sm:gap-3">
            <div className="text-right text-xs leading-tight">
              <div className="text-muted-foreground">Son güncelleme</div>
              <div className="font-medium tabular-nums" aria-live="polite">
                {lastSuccess ? formatClock(lastSuccess) : "—"}
              </div>
            </div>
            <Button variant="outline" size="sm" onClick={refresh} disabled={loading} aria-label="Şimdi yenile">
              <RefreshCw className={cn("size-4", loading && "animate-spin")} aria-hidden />
              <span className="hidden sm:inline">Yenile</span>
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto max-w-7xl space-y-8 px-4 py-6 sm:px-6 sm:py-8">
        {error && (
          <Alert variant="destructive">
            {data ? <WifiOff aria-hidden /> : <ServerCrash aria-hidden />}
            <AlertTitle>{data ? "Veriler yenilenemedi" : "Servise bağlanılamadı"}</AlertTitle>
            <AlertDescription>
              <p>{error}</p>
              {data && lastSuccess && (
                <p>Aşağıdaki bilgiler {formatClock(lastSuccess)} itibarıyla; 30 saniyede bir yeniden denenecek.</p>
              )}
              {!data && <p>Servis açıldığında sayfa kendiliğinden yenilenecek.</p>}
            </AlertDescription>
          </Alert>
        )}

        {!data && !error && <LoadingView />}

        {data && status && (
          <>
            <section className="grid grid-cols-2 gap-3 lg:grid-cols-4">
              <Card className="col-span-2 gap-2 px-5 py-4">
                <div className="flex flex-wrap items-center gap-2">
                  <StatusPill tone={status.tone} className="px-2.5 py-1 text-sm">
                    {status.label}
                  </StatusPill>
                </div>
                <p className="text-sm text-muted-foreground">{status.detail}</p>
                <ul className="mt-1 flex flex-wrap gap-x-4 gap-y-1.5 text-xs">
                  {data.pools.map((p) => {
                    const a = action(p.capacity.recommended_action)
                    return (
                      <li key={p.pool_id} className="inline-flex items-center gap-1.5">
                        <StatusDot tone={a.tone} />
                        <span className="font-medium">{poolName(p.pool_id).name}</span>
                        <span className="text-muted-foreground">{a.label.toLocaleLowerCase("tr-TR")}</span>
                      </li>
                    )
                  })}
                </ul>
              </Card>
              <Card className="min-w-0 gap-1 px-4 py-4 sm:px-5">
                <span className="text-xs text-muted-foreground">En düşük kalan kapasite</span>
                {minima.length ? minima.map((tight) => (
                  <div key={tight.unit} className="flex flex-col gap-1">
                    <span className={cn("text-2xl leading-tight font-semibold tracking-tight", TONE_TEXT[severityTone(tight.value, tight.unit === "percent" ? 100 : null)])}>
                      {formatAmount(tight.value, tight.unit)}
                    </span>
                    <span className="line-clamp-2 text-xs text-muted-foreground">
                      {tight.pool}
                      {tight.window && ` · ${tight.window.toLocaleLowerCase("tr-TR")}`}
                    </span>
                  </div>
                )) : (
                  <span className="text-2xl font-semibold">—</span>
                )}
              </Card>
              <Card className="min-w-0 gap-1 px-4 py-4 sm:px-5">
                <span className="text-xs text-muted-foreground">Bağlanan proje</span>
                <span className="text-2xl leading-tight font-semibold tracking-tight">
                  {connected}
                  <span className="text-base font-normal text-muted-foreground">/{data.projects.length}</span>
                </span>
                <span className="truncate text-xs text-muted-foreground">
                  {data.usage.receipt_count > 0 ? `${data.usage.receipt_count} çağrı` : "Henüz çağrı yok"}
                </span>
              </Card>
            </section>

            <section className="space-y-3">
              <SectionTitle title="Havuzlar" hint="Kalan kapasite · koyu: kullanılabilir, açık: bildirilen kalan" />
              <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
                {data.pools.map((p) => (
                  <PoolCard key={p.pool_id} pool={p} now={now} />
                ))}
              </div>
            </section>

            <section className="space-y-3">
              <SectionTitle title="Projeler" />
              <ProjectsSection projects={data.projects} pools={data.pools} now={now} />
            </section>

            <section>
              <UsageSummary usage={data.usage} />
            </section>

            <footer className="flex flex-wrap justify-between gap-2 border-t pt-4 text-xs text-muted-foreground">
              <span>
                Veri {formatRelative(data.generated_at, now)} üretildi · saatler İstanbul saatiyle (UTC+3)
              </span>
              <span className="font-mono">
                revizyon {data.snapshot_revision} · {data.policy_revision}
              </span>
            </footer>
          </>
        )}
      </main>
    </div>
  )
}
