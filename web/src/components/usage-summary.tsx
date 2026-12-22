import { Inbox } from "lucide-react"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from "@/components/ui/table"
import { InfoTip } from "@/components/info-tip"
import { formatCompact, formatInt, formatMoneyMap, formatPercent } from "@/lib/format"
import type { DashboardData } from "@/types"

function Stat({ label, value, hint, sub }: { label: string; value: string; hint?: string; sub?: string }) {
  return (
    <div className="min-w-0 space-y-1 rounded-lg border bg-card px-3.5 py-3">
      <div className="flex items-center gap-1 text-xs text-muted-foreground">
        <span className="truncate">{label}</span>
        {hint && <InfoTip label={label}>{hint}</InfoTip>}
      </div>
      <div className="truncate text-lg leading-tight font-semibold tabular-nums">{value}</div>
      {sub && <div className="truncate text-xs text-muted-foreground">{sub}</div>}
    </div>
  )
}

export function UsageSummary({ usage }: { usage: DashboardData["usage"] }) {
  const t = usage.tokens
  const cost = usage.cost
  const byProject = usage.by_project ?? []
  const empty = usage.receipt_count === 0

  return (
    <Card className="gap-4 py-5">
      <CardHeader className="px-5">
        <CardTitle className="text-base">Kullanım özeti</CardTitle>
        <CardDescription>Yönlendiriciden geçen ve kaydı tutulan çağrılar</CardDescription>
      </CardHeader>
      <CardContent className="space-y-4 px-5">
        {empty ? (
          <div className="flex items-center gap-3 rounded-lg border border-dashed px-4 py-5 text-sm">
            <Inbox className="size-5 shrink-0 text-muted-foreground" aria-hidden />
            <div>
              <p className="font-medium">Henüz kullanım kaydı yok</p>
              <p className="text-xs text-muted-foreground">
                Projeler yönlendiriciyi kullanmaya başladığında token ve maliyet toplamları burada görünecek.
              </p>
            </div>
          </div>
        ) : (
          <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
            <Stat label="Çağrı" value={formatInt(usage.receipt_count)} />
            <Stat
              label="Toplam token"
              value={formatCompact(t?.total_tokens)}
              sub={
                t
                  ? `Giriş ${formatCompact(t.input_tokens)} · Çıkış ${formatCompact(t.output_tokens)}`
                  : undefined
              }
              hint={
                t && t.coverage_ratio < 1
                  ? `Token sayısı bildirilen çağrı oranı: ${formatPercent(t.coverage_ratio * 100)}; toplam eksik olabilir.`
                  : undefined
              }
            />
            <Stat
              label="Nakit harcama"
              value={formatMoneyMap(cost?.real_cash_fees_micros) ?? "Yok"}
              hint="Gerçekten ödenen ücretler. Abonelik kullanımı bu tutara dahil değildir."
            />
            <Stat
              label="API eşdeğeri"
              value={formatMoneyMap(cost?.hypothetical_api_estimates_micros) ?? "—"}
              hint="Aynı işler ücretli API ile yapılsaydı ödenecek tahmini tutar. Fatura değildir."
            />
          </div>
        )}
        {byProject.length > 0 && (
          <Table>
            <TableHeader>
              <TableRow className="hover:bg-transparent">
                <TableHead className="h-8 pl-0 text-xs">Proje</TableHead>
                <TableHead className="h-8 text-right text-xs">Çağrı</TableHead>
                <TableHead className="h-8 text-right text-xs">Token</TableHead>
                <TableHead className="h-8 pr-0 text-right text-xs">Nakit</TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              {byProject.map((g) => (
                <TableRow key={g.group_key}>
                  <TableCell className="py-1.5 pl-0 font-mono text-xs">{g.group_key}</TableCell>
                  <TableCell className="py-1.5 text-right tabular-nums">{formatInt(g.receipt_count)}</TableCell>
                  <TableCell className="py-1.5 text-right tabular-nums">{formatCompact(g.total_tokens)}</TableCell>
                  <TableCell className="py-1.5 pr-0 text-right tabular-nums">
                    {formatMoneyMap(g.cost?.real_cash_fees_micros) ?? "—"}
                  </TableCell>
                </TableRow>
              ))}
            </TableBody>
          </Table>
        )}
      </CardContent>
    </Card>
  )
}
