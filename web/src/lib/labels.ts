export type Tone = "good" | "warning" | "critical" | "neutral"

const POOL_NAMES: Record<string, { name: string; detail: string }> = {
  claude: { name: "Claude", detail: "Anthropic aboneliği" },
  codex: { name: "Codex", detail: "ChatGPT Plus" },
  "agy-gemini": { name: "Antigravity · Gemini", detail: "Google aboneliği" },
  "agy-claude-gpt": { name: "Antigravity · Claude/GPT", detail: "Google aboneliği" },
}

export function poolName(id: string): { name: string; detail: string | null } {
  return POOL_NAMES[id] ?? { name: id, detail: null }
}

const WINDOW_NAMES: Record<string, string> = {
  "5h": "5 saatlik",
  weekly: "Haftalık",
  daily: "Günlük",
  monthly: "Aylık",
}

export function windowName(id: string): string {
  return WINDOW_NAMES[id] ?? id
}

const FRESHNESS: Record<string, { label: string; tone: Tone; hint: string }> = {
  fresh: { label: "Güncel", tone: "good", hint: "Okuma geçerlilik süresi içinde." },
  stale: { label: "Eskidi", tone: "warning", hint: "Okuma geçerlilik süresini aştı; yenisi bekleniyor." },
  expired: { label: "Süresi geçti", tone: "critical", hint: "Okuma artık karar için kullanılmıyor." },
  missing: { label: "Okuma yok", tone: "neutral", hint: "Bu havuz için henüz kapasite okuması gelmedi." },
}

export function freshness(value: string) {
  return FRESHNESS[value] ?? { label: value, tone: "neutral" as Tone, hint: "" }
}

const ACTIONS: Record<string, { label: string; tone: Tone; hint: string }> = {
  proceed: { label: "Gönderilebilir", tone: "good", hint: "Yönlendirici bu havuza yeni iş gönderiyor." },
  wait: { label: "Beklemede", tone: "critical", hint: "Yönlendirici bu havuza şimdilik iş göndermiyor." },
  refresh: { label: "Yeni okuma gerekli", tone: "warning", hint: "Karar vermeden önce kapasite yeniden okunmalı." },
  bounded_allowance: {
    label: "Sınırlı pay",
    tone: "warning",
    hint: "Veri belirsiz; yalnızca küçük, sınırlı bir pay gönderiliyor.",
  },
}

export function action(value: string) {
  return ACTIONS[value] ?? { label: value, tone: "neutral" as Tone, hint: "" }
}

const CONNECTIONS: Record<string, { label: string; tone: Tone; hint: string }> = {
  active: { label: "Aktif", tone: "good", hint: "Şu anda açık rezervasyonu var." },
  seen: { label: "Bağlandı", tone: "neutral", hint: "Daha önce çağrı gönderdi; şu an açık rezervasyonu yok." },
  observing: {
    label: "Gözlemde",
    tone: "neutral",
    hint: "Yönlendirme kararı istiyor ama henüz rezervasyon ya da çağrı kaydı göndermiyor (gözlem modu).",
  },
  never: { label: "Bağlanmadı", tone: "neutral", hint: "Bu projeden henüz hiç çağrı gelmedi." },
}

export function connection(value: string) {
  return CONNECTIONS[value] ?? { label: value, tone: "neutral" as Tone, hint: "" }
}

const SOURCES: Record<string, string> = {
  "codex-app-server": "Codex uygulama sunucusu",
  "agy-usage": "Antigravity kullanım verisi",
  "claude-statusline": "Claude Code durum satırı",
}

export function sourceName(value: string | null | undefined): string {
  if (!value) return "bilinmiyor"
  return SOURCES[value] ?? value
}

export function reason(value: string): string {
  if (value === "missing_reading") return "Henüz kapasite okuması yok"
  const [kind, windowId] = value.split(":", 2)
  const w = windowId ? `${windowName(windowId)} pencere` : "Pencere"
  switch (kind) {
    case "window_missing":
      return `${w} için okuma yok`
    case "window_stale":
      return `${w} okuması eskidi`
    case "window_expired":
      return `${w} okumasının süresi geçti`
    default:
      return value
  }
}

export function severityTone(effective: number | null, limit: number | null): Tone {
  if (effective === null) return "neutral"
  const share = limit && limit > 0 ? (effective / limit) * 100 : effective
  if (share <= 0) return "critical"
  if (share < 15) return "critical"
  if (share < 35) return "warning"
  return "good"
}
