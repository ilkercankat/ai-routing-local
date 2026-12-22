import { Info } from "lucide-react"
import { useState, type ReactNode } from "react"
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip"
import { cn } from "@/lib/utils"

export function InfoTip({
  label,
  children,
  className,
  trigger,
}: {
  label: string
  children: ReactNode
  className?: string
  trigger?: ReactNode
}) {
  const [open, setOpen] = useState(false)
  return (
    <Tooltip open={open} onOpenChange={setOpen}>
      <TooltipTrigger asChild>
        <button
          type="button"
          aria-label={label}
          onClick={(e) => {
            e.preventDefault()
            setOpen(true)
          }}
          className={cn(
            "inline-flex items-center rounded-sm text-muted-foreground transition-colors hover:text-foreground focus-visible:ring-2 focus-visible:ring-ring focus-visible:outline-none",
            className,
          )}
        >
          {trigger ?? <Info className="size-3.5" aria-hidden />}
        </button>
      </TooltipTrigger>
      <TooltipContent side="top" sideOffset={6} className="max-w-72 text-left leading-relaxed">
        {children}
      </TooltipContent>
    </Tooltip>
  )
}
