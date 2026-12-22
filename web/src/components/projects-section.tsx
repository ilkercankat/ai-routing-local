import { Activity, Banknote, FolderGit2 } from "lucide-react"
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { InfoTip } from "@/components/info-tip"
import { StatusPill } from "@/components/status"
import { formatAbsolute, formatInt, formatMoney, formatPercent, formatRelative } from "@/lib/format"
import { connection, poolName } from "@/lib/labels"
import type { Pool, Project } from "@/types"

function cashCap(p: Project): { text: string; muted: boolean } {
  if (p.max_cash_micros === null) return { text: "Tanımlı değil", muted: true }
  if (p.max_cash_micros === 0) return { text: "Nakit harcamaya izin yok", muted: true }
  return { text: formatMoney(p.max_cash_micros, p.currency), muted: false }
}

function ProjectCard({ project, pools, now }: { project: Project; pools: Pool[]; now: number }) {
  const conn = connection(project.connection)
  const cash = cashCap(project)
  const poolIds = [...new Set([...pools.map((p) => p.pool_id), ...Object.keys(project.pool_caps)])]

  return (
    <Card className="gap-4 py-5">
      <CardHeader className="gap-1 px-5">
        <div className="flex items-start justify-between gap-3">
          <CardTitle className="flex min-w-0 items-center gap-2 text-base">
            <FolderGit2 className="size-4 shrink-0 text-muted-foreground" aria-hidden />
            <span className="truncate font-mono text-[15px]">{project.project_id}</span>
          </CardTitle>
          <InfoTip label="Bağlantı durumu" trigger={<StatusPill tone={conn.tone}>{conn.label}</StatusPill>}>
            {conn.hint}
          </InfoTip>
        </div>
        <p className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-muted-foreground">
          <span className="inline-flex items-center gap-1">
            <Activity className="size-3.5" aria-hidden />
            {project.last_activity_at ? (
              <span title={formatAbsolute(project.last_activity_at)}>
                Son etkinlik {formatRelative(project.last_activity_at, now)}
              </span>
            ) : (
              "Henüz etkinlik yok"
            )}
          </span>
          <span>{formatInt(project.active_holds)} açık rezervasyon</span>
          <span>{formatInt(project.receipts)} çağrı</span>
          <span>{formatInt(project.route_decisions ?? 0)} yönlendirme kararı</span>
        </p>
      </CardHeader>
      <CardContent className="space-y-3 px-5">
        <Table>
          <TableHeader>
            <TableRow className="hover:bg-transparent">
              <TableHead className="h-8 pl-0 text-xs">Havuz</TableHead>
              <TableHead className="h-8 pr-0 text-right text-xs">
                <span className="inline-flex items-center gap-1">
                  Pay sınırı
                  <InfoTip label="Pay sınırı nedir?">
                    Projenin her pencerede bu havuzdan kullanabileceği en yüksek pay. Proje için sınır tanımlı değilse yalnızca
                    havuzun kalan kapasitesiyle sınırlıdır.
                  </InfoTip>
                </span>
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {poolIds.map((id) => {
              const cap = project.pool_caps[id]
              const { name } = poolName(id)
              return (
                <TableRow key={id} className="hover:bg-transparent">
                  <TableCell className="py-1.5 pl-0 text-sm">{name}</TableCell>
                  <TableCell className="py-1.5 pr-0 text-right text-sm font-medium tabular-nums">
                    {cap === undefined ? <span className="font-normal text-muted-foreground">Kendi sınırı yok</span> : formatPercent(cap)}
                  </TableCell>
                </TableRow>
              )
            })}
          </TableBody>
        </Table>
        <div className="flex items-center justify-between gap-3 rounded-lg bg-muted/60 px-3 py-2 text-sm">
          <span className="inline-flex items-center gap-1.5 text-muted-foreground">
            <Banknote className="size-4" aria-hidden />
            Nakit harcama sınırı
          </span>
          <span className={cash.muted ? "text-muted-foreground" : "font-semibold tabular-nums"}>{cash.text}</span>
        </div>
        <p className="text-xs text-muted-foreground">
          {project.allow_paid_fallback ? "Ücretli API'ye geçişe izin verilir" : "Ücretli API'ye geçişe izin verilmez"}
        </p>
      </CardContent>
    </Card>
  )
}

export function ProjectsSection({ projects, pools, now }: { projects: Project[]; pools: Pool[]; now: number }) {
  return (
    <div className="grid gap-4 md:grid-cols-2">
      {projects.map((p) => (
        <ProjectCard key={p.project_id} project={p} pools={pools} now={now} />
      ))}
    </div>
  )
}
