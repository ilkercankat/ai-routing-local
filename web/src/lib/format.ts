const TZ = "Europe/Istanbul"

const absoluteFmt = new Intl.DateTimeFormat("tr-TR", {
  timeZone: TZ,
  day: "numeric",
  month: "short",
  weekday: "short",
  hour: "2-digit",
  minute: "2-digit",
})

const clockFmt = new Intl.DateTimeFormat("tr-TR", {
  timeZone: TZ,
  hour: "2-digit",
  minute: "2-digit",
  second: "2-digit",
})

const intFmt = new Intl.NumberFormat("tr-TR")
const compactFmt = new Intl.NumberFormat("tr-TR", { notation: "compact", maximumFractionDigits: 1 })

export function parseTime(iso: string | null | undefined): Date | null {
  if (!iso) return null
  const d = new Date(iso)
  return Number.isNaN(d.getTime()) ? null : d
}

export function formatAbsolute(iso: string | null | undefined): string {
  const d = parseTime(iso)
  return d ? absoluteFmt.format(d) : "—"
}

export function formatClock(d: Date): string {
  return clockFmt.format(d)
}

export function formatDuration(ms: number): string {
  const totalMin = Math.max(0, Math.round(Math.abs(ms) / 60000))
  if (totalMin < 1) return "1 dakikadan az"
  const days = Math.floor(totalMin / 1440)
  const hours = Math.floor((totalMin % 1440) / 60)
  const mins = totalMin % 60
  if (days > 0) return hours > 0 ? `${days} gün ${hours} sa` : `${days} gün`
  if (hours > 0) return mins > 0 ? `${hours} sa ${mins} dk` : `${hours} sa`
  return `${mins} dk`
}

export function formatRelative(iso: string | null | undefined, now: number): string {
  const d = parseTime(iso)
  if (!d) return "bilinmiyor"
  const diff = d.getTime() - now
  if (Math.abs(diff) < 45_000) return "şimdi"
  const span = formatDuration(diff)
  return diff > 0 ? `${span} sonra` : `${span} önce`
}

export function formatPercent(value: number | null | undefined, digits = 0): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—"
  return new Intl.NumberFormat("tr-TR", {
    style: "percent",
    maximumFractionDigits: digits,
    minimumFractionDigits: 0,
  }).format(value / 100)
}

export function formatAmount(value: number | null | undefined, unit: string | null | undefined, digits = 0): string {
  if (value === null || value === undefined) return "—"
  if (unit === "percent") return formatPercent(value, digits)
  return `${intFmt.format(Math.round(value * 10 ** digits) / 10 ** digits)}${unit ? ` ${unit}` : ""}`
}

export function formatInt(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : intFmt.format(value)
}

export function formatCompact(value: number | null | undefined): string {
  return value === null || value === undefined ? "—" : compactFmt.format(value)
}

export function formatMoney(micros: number, currency: string | null | undefined): string {
  const amount = micros / 1_000_000
  if (!currency) return intFmt.format(amount)
  try {
    return new Intl.NumberFormat("tr-TR", { style: "currency", currency }).format(amount)
  } catch {
    return `${intFmt.format(amount)} ${currency}`
  }
}

export function formatMoneyMap(map: Record<string, number> | null | undefined): string | null {
  const entries = Object.entries(map ?? {}).filter(([, v]) => v !== 0)
  if (entries.length === 0) return null
  return entries.map(([cur, v]) => formatMoney(v, cur)).join(" + ")
}
