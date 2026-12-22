export type Freshness = "fresh" | "stale" | "expired" | "missing" | (string & {})
export type Action = "proceed" | "wait" | "refresh" | "bounded_allowance" | (string & {})
export type Connection = "active" | "seen" | "observing" | "never" | (string & {})

export interface CapacityWindow {
  window_id: string
  unit: string
  reported_remaining: number | null
  limit: number | null
  used: number | null
  active_holds_reserved: number
  settled_since_reading: number
  protected_reserved: number
  offline_reserved: number
  safety_margin: number
  effective_remaining: number | null
  resets_at: string | null
  observed_at: string | null
  source: string | null
  freshness: Freshness
  confidence: string
  validity_seconds: number | null
  rolled_over: boolean
}

export interface Capacity {
  windows: CapacityWindow[]
  effective_remaining: number | null
  unit: string | null
  binding_window_id: string | null
  freshness: Freshness
  confidence: string
  uncertain: boolean
  uncertainty_reasons: string[]
  recommended_action: Action
  safe_to_dispatch: boolean
  retry_after: string | null
  evaluated_at: string
}

export interface Pool {
  pool_id: string
  provider: string
  kind: string
  concurrency_limit: number
  active_concurrency: number
  safety_margin: number
  candidates: string[]
  capacity: Capacity
}

export interface Project {
  project_id: string
  connection: Connection
  last_activity_at: string | null
  active_holds: number
  receipts: number
  route_decisions: number
  pool_caps: Record<string, number>
  max_cash_micros: number | null
  currency: string | null
  allow_paid_fallback: boolean
}

export interface TokenTotals {
  input_tokens: number | null
  output_tokens: number | null
  cache_read_tokens: number | null
  reasoning_tokens: number | null
  total_tokens: number | null
  coverage_ratio: number
  is_estimate: boolean
  partial_coverage: boolean
}

export type MoneyMap = Record<string, number>

export interface CostSummary {
  real_cash_fees_micros: MoneyMap
  subscription_usage_micros: MoneyMap
  hypothetical_api_estimates_micros: MoneyMap
}

export interface ProjectUsage {
  group_key: string
  receipt_count: number
  total_tokens: number | null
  cost: CostSummary
}

export interface DashboardData {
  schema_version: string
  generated_at: string
  snapshot_revision: number
  policy_revision: string
  pools: Pool[]
  projects: Project[]
  usage: {
    receipt_count: number
    tokens: TokenTotals | null
    cost: CostSummary | null
    by_project: ProjectUsage[] | null
  }
}
