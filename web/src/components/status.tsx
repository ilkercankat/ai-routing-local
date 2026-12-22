import { CircleAlert, CircleCheck, CircleDashed, TriangleAlert } from "lucide-react"
import type { ReactNode } from "react"
import { cn } from "@/lib/utils"
import type { Tone } from "@/lib/labels"

const PILL: Record<Tone, string> = {
  good: "bg-good-soft text-good-ink ring-good/25",
  warning: "bg-warning-soft text-warning-ink ring-warning/30",
  critical: "bg-critical-soft text-critical-ink ring-critical/25",
  neutral: "bg-neutral-soft text-neutral-ink ring-neutral/20",
}

const ICON = { good: CircleCheck, warning: TriangleAlert, critical: CircleAlert, neutral: CircleDashed }

export const TONE_FILL: Record<Tone, string> = {
  good: "bg-good",
  warning: "bg-warning",
  critical: "bg-critical",
  neutral: "bg-neutral",
}

export const TONE_TEXT: Record<Tone, string> = {
  good: "text-good-ink",
  warning: "text-warning-ink",
  critical: "text-critical-ink",
  neutral: "text-neutral-ink",
}

export function StatusPill({
  tone,
  children,
  icon = true,
  className,
}: {
  tone: Tone
  children: ReactNode
  icon?: boolean
  className?: string
}) {
  const Icon = ICON[tone]
  return (
    <span
      className={cn(
        "inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-xs font-medium whitespace-nowrap ring-1 ring-inset",
        PILL[tone],
        className,
      )}
    >
      {icon && <Icon className="size-3.5 shrink-0" aria-hidden />}
      {children}
    </span>
  )
}

export function StatusDot({ tone, className }: { tone: Tone; className?: string }) {
  return <span aria-hidden className={cn("inline-block size-2 shrink-0 rounded-full", TONE_FILL[tone], className)} />
}
