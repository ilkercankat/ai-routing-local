from __future__ import annotations

import datetime
import json
import math
import re
import sqlite3
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_CONFIDENCE,
    CONTRACT_VERSION,
    ContractError,
    HoldRecord,
    PoolState,
    ProtectedShare,
    WindowReading,
    assert_no_sensitive_payload,
)
from ai_routing.ledger.store import LedgerStore

_EPSILON = 1e-12
_ACTIVE_HOLD_STATES = ("reserved", "started", "uncertain")
_IN_FLIGHT_HOLD_STATES = ("started", "uncertain")

_REMAINING_KEYS = ("remaining_percent", "remainingPercent", "remaining", "percent_remaining")
_FRACTION_KEYS = ("remainingFraction", "remaining_fraction")
_RESET_KEYS = ("resetsAt", "resets_at", "reset_at", "resetAt", "reset_time", "resetTime")

_FRESHNESS_SEVERITY = {
    "fresh": 0,
    "stale": 1,
    "expired": 2,
    "missing": 3,
}
_CONFIDENCE_SEVERITY = {
    "high": 0,
    "medium": 1,
    "low": 2,
    "unknown": 3,
}
_ALLOWED_UTILIZATION_SCALES = frozenset({"fraction", "percent"})
_WINDOW_ORDER = {
    "5h": 0,
    "daily": 1,
    "weekly": 2,
}


def _validate_utilization_scale(value: Any) -> str:
    if not isinstance(value, str):
        raise ContractError(f"Unsupported utilization_scale {value!r}; expected 'fraction' or 'percent'")
    normalized = value.strip().lower()
    if normalized not in _ALLOWED_UTILIZATION_SCALES:
        raise ContractError(f"Unsupported utilization_scale {value!r}; expected 'fraction' or 'percent'")
    return normalized


def _resolve_utilization_scale(
    raw: Mapping[str, Any],
    *,
    default_scale: str | None = None,
) -> str | None:
    for key in ("utilization_scale", "utilizationScale"):
        if key in raw and raw[key] is not None:
            return _validate_utilization_scale(raw[key])
    raw_unit = raw.get("unit")
    if isinstance(raw_unit, str) and raw_unit.strip():
        norm_unit = raw_unit.strip().lower()
        if norm_unit in _ALLOWED_UTILIZATION_SCALES:
            return norm_unit
    if default_scale is not None:
        return _validate_utilization_scale(default_scale)
    return None


def _extract_payload_utilization_scale(
    payload: Any,
    explicit_scale: str | None,
) -> str | None:
    if explicit_scale is not None:
        return _validate_utilization_scale(explicit_scale)
    if isinstance(payload, Mapping):
        for key in ("utilization_scale", "utilizationScale"):
            if key in payload and payload[key] is not None:
                return _validate_utilization_scale(payload[key])
    return None


def _infer_payload_utilization_scale(
    entries: Sequence[Mapping[str, Any]],
    *,
    default_scale: str | None = None,
) -> str | None:
    if default_scale is not None:
        return _validate_utilization_scale(default_scale)
    saw_fraction = False
    saw_percent = False
    for entry in entries:
        utilization = _finite_number(entry.get("utilization"))
        if utilization is None:
            continue
        if _resolve_utilization_scale(entry) is not None:
            continue
        if 0.0 < utilization < 1.0:
            saw_fraction = True
        elif utilization > 2.0:
            saw_percent = True
    if saw_fraction and saw_percent:
        raise ContractError(
            "Conflicting utilization scales in payload; specify utilization_scale ('fraction' or 'percent')"
        )
    if saw_fraction:
        return "fraction"
    if saw_percent:
        return "percent"
    return None


def _finite_number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return float(value)


def _clamp_percent(value: float) -> float:
    clamped = max(0.0, min(100.0, value))
    return round(clamped, 6)


def _parse_reset_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ContractError(f"Invalid resets_at timestamp: {value!r}")
    if isinstance(value, (int, float)):
        try:
            numeric = float(value)
            if not math.isfinite(numeric):
                raise ContractError(f"Invalid non-finite resets_at epoch timestamp: {value!r}")
            epoch = numeric / 1000.0 if abs(numeric) > 1e12 else numeric
            return format_utc(datetime.datetime.fromtimestamp(epoch, tz=datetime.UTC))
        except (OverflowError, OSError, ValueError) as exc:
            raise ContractError(f"Invalid resets_at epoch timestamp {value!r}: {exc}") from exc
    if isinstance(value, str):
        if not value.strip():
            return None
        try:
            return format_utc(parse_utc(value))
        except ValueError as exc:
            raise ContractError(f"Invalid resets_at timestamp {value!r}: {exc}") from exc
    raise ContractError(f"Invalid resets_at timestamp: {value!r}")


_DURATION_TOKEN_RE = re.compile(
    r"(?:^|[^a-z0-9])(\d+)(m|min|mins|h|hr|hrs|d|day|days|w)(?:$|[^a-z0-9])"
)


def _format_duration_minutes(minutes: float) -> str:
    rounded = round(minutes)
    if abs(minutes - rounded) <= _EPSILON:
        if rounded == 300:
            return "5h"
        if rounded == 1440:
            return "daily"
        if rounded == 10080:
            return "weekly"
        if rounded % 1440 == 0:
            return f"{rounded // 1440}d"
        if rounded % 60 == 0:
            return f"{rounded // 60}h"
        return f"{rounded}m"
    return f"{minutes:g}m"


def _infer_window_id(raw_key: str, raw_entry: Mapping[str, Any] | None = None) -> str | None:
    if raw_entry is not None:
        raw_duration = raw_entry.get("window_minutes", raw_entry.get("windowDurationMins"))
        window_minutes = _finite_number(raw_duration)
        if window_minutes is not None and window_minutes > 0:
            return _format_duration_minutes(window_minutes)

    candidates: list[str] = []
    if raw_entry is not None:
        for field_name in ("window_id", "window", "period", "interval", "id", "name"):
            val = raw_entry.get(field_name)
            if isinstance(val, str) and val.strip():
                candidates.append(val)
    candidates.append(raw_key)
    combined = " ".join(candidates).lower().replace("-", "_")
    tokens = set(re.split(r"[^a-z0-9]+", combined))

    if any(phrase in combined for phrase in ("seven_day", "sevenday", "weekly")) or "week" in tokens:
        return "weekly"
    if any(phrase in combined for phrase in ("five_hour", "fivehour", "5_hour")):
        return "5h"
    if any(phrase in combined for phrase in ("one_day", "oneday")) or "daily" in tokens:
        return "daily"
    if any(phrase in combined for phrase in ("one_month", "onemonth")) or "monthly" in tokens:
        return "monthly"

    match = _DURATION_TOKEN_RE.search(combined)
    if match is not None:
        amount = int(match.group(1))
        unit = match.group(2)
        if amount > 0:
            multiplier = 1
            if unit in ("h", "hr", "hrs"):
                multiplier = 60
            elif unit in ("d", "day", "days"):
                multiplier = 1440
            elif unit == "w":
                multiplier = 10080
            return _format_duration_minutes(float(amount * multiplier))

    if "secondary" in tokens:
        return "weekly"
    if "primary" in tokens or "short" in tokens:
        return "5h"
    return None


def _normalize_window_id(raw_key: str, raw_entry: Mapping[str, Any] | None = None) -> str:
    inferred = _infer_window_id(raw_key, raw_entry)
    if inferred is not None:
        return inferred
    cleaned = raw_key.strip().lower()
    return cleaned if cleaned else "5h"


def _extract_percent_window(
    raw: Mapping[str, Any],
    *,
    window_id: str,
    observed_at: str,
    source: str,
    validity_seconds: int,
    confidence: str,
    utilization_scale: str | None = None,
) -> WindowReading | None:
    resets_at = next(
        (parsed for key in _RESET_KEYS if (parsed := _parse_reset_utc(raw.get(key))) is not None),
        None,
    )
    utilization = _finite_number(raw.get("utilization"))
    used_percent = _finite_number(raw.get("used_percent"))
    if used_percent is None:
        used_percent = _finite_number(raw.get("usedPercent"))

    if utilization is not None:
        scale = _resolve_utilization_scale(raw, default_scale=utilization_scale)
        if scale == "fraction":
            remaining = _clamp_percent(100.0 * (1.0 - utilization))
        elif scale == "percent":
            remaining = _clamp_percent(100.0 - utilization)
        elif utilization <= 0.0:
            remaining = 100.0
        elif utilization < 1.0:
            remaining = _clamp_percent(100.0 * (1.0 - utilization))
        elif utilization > 2.0:
            remaining = _clamp_percent(100.0 - utilization)
        else:
            raise ContractError(
                f"Ambiguous utilization value {utilization!r} for window {window_id!r}; "
                "specify utilization_scale ('fraction' or 'percent')"
            )
    elif used_percent is not None:
        remaining = _clamp_percent(100.0 - used_percent)
    else:
        fraction = next(
            (num for key in _FRACTION_KEYS if (num := _finite_number(raw.get(key))) is not None),
            None,
        )
        found = next(
            (num for key in _REMAINING_KEYS if (num := _finite_number(raw.get(key))) is not None),
            None,
        )
        if fraction is not None:
            remaining = _clamp_percent(fraction * 100.0)
        elif found is not None:
            remaining = _clamp_percent(found)
        else:
            return None

    used = _clamp_percent(100.0 - remaining)
    return WindowReading(
        window_id=window_id,
        remaining=remaining,
        limit=100.0,
        used=used,
        unit="percent",
        resets_at=resets_at,
        observed_at=observed_at,
        source=source,
        freshness="fresh",
        confidence=confidence,
        validity_seconds=validity_seconds,
    )


def _agy_pool_for_label(label: str) -> str | None:
    lowered = label.lower()
    if "gemini" in lowered:
        return "agy-gemini"
    if "claude" in lowered or "gpt" in lowered:
        return "agy-claude-gpt"
    return None


def _pick_tighter_reading(current: WindowReading, incoming: WindowReading) -> WindowReading:
    if current.remaining is None:
        return incoming
    if incoming.remaining is None:
        return current
    if incoming.remaining < current.remaining - _EPSILON:
        return incoming
    if abs(incoming.remaining - current.remaining) <= _EPSILON:
        if incoming.resets_at is not None and current.resets_at is not None:
            if parse_utc(incoming.resets_at) < parse_utc(current.resets_at):
                return incoming
    return current


def _sort_windows(windows: Sequence[WindowReading]) -> tuple[WindowReading, ...]:
    return tuple(sorted(windows, key=lambda w: (_WINDOW_ORDER.get(w.window_id, 99), w.window_id)))


def parse_claude_reading(
    payload: Mapping[str, Any],
    *,
    observed_at: str,
    source: str = "claude-cli",
    validity_seconds: int = 900,
    confidence: str = "high",
    utilization_scale: str | None = None,
) -> tuple[WindowReading, ...]:
    assert_no_sensitive_payload(payload)
    if confidence not in ALLOWED_CONFIDENCE:
        raise ContractError(f"Unsupported confidence {confidence!r}")
    if validity_seconds <= 0:
        raise ContractError("validity_seconds must be positive")
    obs_iso = format_utc(parse_utc(observed_at))

    raw_windows: Any = payload.get("unifiedWindows")
    if raw_windows is None:
        raw_windows = payload.get("unified_windows")
    if raw_windows is None:
        raw_windows = payload
    if not isinstance(raw_windows, Mapping):
        raise ContractError("Claude reading payload must contain a unifiedWindows mapping")

    entries = [value for value in raw_windows.values() if isinstance(value, Mapping)]
    default_scale = _infer_payload_utilization_scale(
        entries,
        default_scale=_extract_payload_utilization_scale(payload, utilization_scale),
    )

    by_id: dict[str, WindowReading] = {}
    for key, value in raw_windows.items():
        if not isinstance(value, Mapping):
            continue
        win_id = _normalize_window_id(str(key), value)
        reading = _extract_percent_window(
            value,
            window_id=win_id,
            observed_at=obs_iso,
            source=source,
            validity_seconds=validity_seconds,
            confidence=confidence,
            utilization_scale=default_scale,
        )
        if reading is not None:
            existing = by_id.get(win_id)
            by_id[win_id] = reading if existing is None else _pick_tighter_reading(existing, reading)

    if not by_id:
        raise ContractError("No valid Claude unifiedWindows entries found in payload")
    return _sort_windows(tuple(by_id.values()))


def parse_codex_reading(
    payload: Mapping[str, Any],
    *,
    observed_at: str,
    source: str = "codex-cli",
    validity_seconds: int = 900,
    confidence: str = "high",
    utilization_scale: str | None = None,
) -> tuple[WindowReading, ...]:
    assert_no_sensitive_payload(payload)
    if confidence not in ALLOWED_CONFIDENCE:
        raise ContractError(f"Unsupported confidence {confidence!r}")
    if validity_seconds <= 0:
        raise ContractError("validity_seconds must be positive")
    obs_iso = format_utc(parse_utc(observed_at))

    raw_limits: Any = payload.get("rate_limits")
    if raw_limits is None:
        raw_limits = payload.get("rateLimits")
    if raw_limits is None:
        raw_limits = payload
    if not isinstance(raw_limits, Mapping):
        raise ContractError("Codex reading payload must contain a rate_limits mapping")

    entries = [value for value in raw_limits.values() if isinstance(value, Mapping)]
    default_scale = _infer_payload_utilization_scale(
        entries,
        default_scale=_extract_payload_utilization_scale(payload, utilization_scale),
    )

    by_id: dict[str, WindowReading] = {}
    for key, value in raw_limits.items():
        if not isinstance(value, Mapping):
            continue
        win_id = _normalize_window_id(str(key), value)
        reading = _extract_percent_window(
            value,
            window_id=win_id,
            observed_at=obs_iso,
            source=source,
            validity_seconds=validity_seconds,
            confidence=confidence,
            utilization_scale=default_scale,
        )
        if reading is not None:
            existing = by_id.get(win_id)
            by_id[win_id] = reading if existing is None else _pick_tighter_reading(existing, reading)

    if not by_id:
        raise ContractError("No valid Codex rate_limits entries found in payload")
    return _sort_windows(tuple(by_id.values()))


def parse_agy_reading(
    payload: Any,
    *,
    observed_at: str,
    source: str = "agy-cli",
    validity_seconds: int = 900,
    confidence: str = "high",
    utilization_scale: str | None = None,
) -> dict[str, tuple[WindowReading, ...]]:
    assert_no_sensitive_payload(payload)
    if confidence not in ALLOWED_CONFIDENCE:
        raise ContractError(f"Unsupported confidence {confidence!r}")
    if validity_seconds <= 0:
        raise ContractError("validity_seconds must be positive")
    obs_iso = format_utc(parse_utc(observed_at))

    collected: list[tuple[str, str, Mapping[str, Any]]] = []

    def _visit(node: Any, label: str) -> None:
        if isinstance(node, list):
            for item in node:
                _visit(item, label)
            return
        if not isinstance(node, Mapping):
            return
        here_parts = [label]
        for key in ("id", "bucket", "bucket_id", "name", "pool", "model", "label"):
            val = node.get(key)
            if isinstance(val, str) and val.strip():
                here_parts.append(val)
        here = " ".join(part for part in here_parts if part)
        pool_name = _agy_pool_for_label(here)
        if pool_name is not None:
            collected.append((pool_name, here, node))
        for key, value in node.items():
            if isinstance(value, (Mapping, list)):
                _visit(value, f"{here} {key}".strip())

    _visit(payload, "")
    default_scale = _infer_payload_utilization_scale(
        [node for _, _, node in collected],
        default_scale=_extract_payload_utilization_scale(payload, utilization_scale),
    )

    grouped: dict[str, dict[str, WindowReading]] = {}
    for pool_name, here, node in collected:
        win_id = _infer_window_id(here, node) or "5h"
        reading = _extract_percent_window(
            node,
            window_id=win_id,
            observed_at=obs_iso,
            source=source,
            validity_seconds=validity_seconds,
            confidence=confidence,
            utilization_scale=default_scale,
        )
        if reading is not None:
            pool_map = grouped.setdefault(pool_name, {})
            existing = pool_map.get(win_id)
            pool_map[win_id] = reading if existing is None else _pick_tighter_reading(existing, reading)

    if not grouped:
        raise ContractError("No valid agy usage buckets found in payload")
    return {pool_name: _sort_windows(tuple(windows.values())) for pool_name, windows in sorted(grouped.items())}


def parse_native_reading(
    source_kind: str,
    payload: Any,
    *,
    pool_id: str | None = None,
    observed_at: str,
    source: str | None = None,
    validity_seconds: int = 900,
    confidence: str = "high",
    utilization_scale: str | None = None,
) -> dict[str, tuple[WindowReading, ...]]:
    kind = source_kind.strip().lower()
    if kind == "claude":
        if not isinstance(payload, Mapping):
            raise ContractError("Claude reading payload must be a JSON object")
        target_pool = pool_id or "claude"
        return {
            target_pool: parse_claude_reading(
                payload,
                observed_at=observed_at,
                source=source or "claude-cli",
                validity_seconds=validity_seconds,
                confidence=confidence,
                utilization_scale=utilization_scale,
            )
        }
    if kind == "codex":
        if not isinstance(payload, Mapping):
            raise ContractError("Codex reading payload must be a JSON object")
        target_pool = pool_id or "codex"
        return {
            target_pool: parse_codex_reading(
                payload,
                observed_at=observed_at,
                source=source or "codex-cli",
                validity_seconds=validity_seconds,
                confidence=confidence,
                utilization_scale=utilization_scale,
            )
        }
    if kind == "agy":
        parsed = parse_agy_reading(
            payload,
            observed_at=observed_at,
            source=source or "agy-cli",
            validity_seconds=validity_seconds,
            confidence=confidence,
            utilization_scale=utilization_scale,
        )
        if pool_id is not None:
            if pool_id not in parsed:
                raise ContractError(f"Requested agy pool {pool_id!r} not present in payload")
            return {pool_id: parsed[pool_id]}
        return parsed
    if kind == "windows":
        if pool_id is None:
            raise ContractError("pool_id is required when source_kind='windows'")
        assert_no_sensitive_payload(payload)
        raw_list = payload.get("windows") if isinstance(payload, Mapping) else payload
        if not isinstance(raw_list, Sequence) or isinstance(raw_list, (str, bytes)):
            raise ContractError("Expected list of WindowReading mappings for source_kind='windows'")
        readings = tuple(
            item if isinstance(item, WindowReading) else WindowReading.from_dict(item)
            for item in raw_list
        )
        if not readings:
            raise ContractError("Expected at least one WindowReading")
        return {pool_id: _sort_windows(readings)}
    raise ContractError(f"Unsupported reading source_kind {source_kind!r}")


def evaluate_window_reading(window: WindowReading, now: datetime.datetime) -> WindowReading:
    if window.freshness == "missing" or window.remaining is None:
        return replace(
            window,
            remaining=None,
            used=None,
            freshness="missing",
            confidence="unknown",
        )
    if window.resets_at is not None and now >= parse_utc(window.resets_at):
        return replace(
            window,
            remaining=None,
            used=None,
            freshness="expired",
            confidence="unknown",
        )
    observed_dt = parse_utc(window.observed_at)
    if now > observed_dt + datetime.timedelta(seconds=window.validity_seconds):
        degraded_confidence = "low" if window.confidence in {"high", "medium"} else window.confidence
        return replace(
            window,
            freshness="stale",
            confidence=degraded_confidence,
        )
    return window


@dataclass(frozen=True)
class OutsideDeltaRecord:
    delta_id: str
    pool_id: str
    entitlement_id: str
    observed_at: str
    delta: float
    window_deltas: dict[str, float]
    observed_drops: dict[str, float]
    accounted_usage: dict[str, float]
    overlapping_hold_ids: tuple[str, ...]
    overlapping_project_ids: tuple[str, ...]
    attributed_to_project: str | None = None
    source: str = ""
    recorded_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "delta_id": self.delta_id,
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "observed_at": self.observed_at,
            "delta": self.delta,
            "window_deltas": dict(sorted(self.window_deltas.items())),
            "observed_drops": dict(sorted(self.observed_drops.items())),
            "accounted_usage": dict(sorted(self.accounted_usage.items())),
            "overlapping_hold_ids": list(self.overlapping_hold_ids),
            "overlapping_project_ids": list(self.overlapping_project_ids),
            "attributed_to_project": self.attributed_to_project,
            "source": self.source,
            "recorded_at": self.recorded_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OutsideDeltaRecord:
        raw_wd = data.get("window_deltas", {})
        raw_od = data.get("observed_drops", {})
        raw_au = data.get("accounted_usage", {})
        if not isinstance(raw_wd, Mapping) or not isinstance(raw_od, Mapping) or not isinstance(raw_au, Mapping):
            raise ContractError("OutsideDeltaRecord window mappings must be objects")
        return cls(
            delta_id=str(data["delta_id"]),
            pool_id=str(data["pool_id"]),
            entitlement_id=str(data["entitlement_id"]),
            observed_at=str(data["observed_at"]),
            delta=float(data["delta"]),
            window_deltas={str(k): float(v) for k, v in raw_wd.items()},
            observed_drops={str(k): float(v) for k, v in raw_od.items()},
            accounted_usage={str(k): float(v) for k, v in raw_au.items()},
            overlapping_hold_ids=tuple(str(x) for x in data.get("overlapping_hold_ids", ())),
            overlapping_project_ids=tuple(str(x) for x in data.get("overlapping_project_ids", ())),
            attributed_to_project=(
                str(data["attributed_to_project"]) if data.get("attributed_to_project") is not None else None
            ),
            source=str(data.get("source", "")),
            recorded_at=str(data.get("recorded_at", "")),
        )


@dataclass(frozen=True)
class WindowCapacityState:
    window_id: str
    unit: str
    reported_remaining: float | None
    limit: float | None
    used: float | None
    active_holds_reserved: float
    settled_since_reading: float
    protected_reserved: float
    offline_reserved: float
    safety_margin: float
    effective_remaining: float | None
    resets_at: str | None
    observed_at: str
    source: str
    freshness: str
    confidence: str
    validity_seconds: int
    rolled_over: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "unit": self.unit,
            "reported_remaining": self.reported_remaining,
            "limit": self.limit,
            "used": self.used,
            "active_holds_reserved": self.active_holds_reserved,
            "settled_since_reading": self.settled_since_reading,
            "protected_reserved": self.protected_reserved,
            "offline_reserved": self.offline_reserved,
            "safety_margin": self.safety_margin,
            "effective_remaining": self.effective_remaining,
            "resets_at": self.resets_at,
            "observed_at": self.observed_at,
            "source": self.source,
            "freshness": self.freshness,
            "confidence": self.confidence,
            "validity_seconds": self.validity_seconds,
            "rolled_over": self.rolled_over,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WindowCapacityState:
        return cls(
            window_id=str(data["window_id"]),
            unit=str(data["unit"]),
            reported_remaining=(
                float(data["reported_remaining"]) if data.get("reported_remaining") is not None else None
            ),
            limit=float(data["limit"]) if data.get("limit") is not None else None,
            used=float(data["used"]) if data.get("used") is not None else None,
            active_holds_reserved=float(data["active_holds_reserved"]),
            settled_since_reading=float(data["settled_since_reading"]),
            protected_reserved=float(data["protected_reserved"]),
            offline_reserved=float(data["offline_reserved"]),
            safety_margin=float(data["safety_margin"]),
            effective_remaining=(
                float(data["effective_remaining"]) if data.get("effective_remaining") is not None else None
            ),
            resets_at=str(data["resets_at"]) if data.get("resets_at") is not None else None,
            observed_at=str(data["observed_at"]),
            source=str(data["source"]),
            freshness=str(data["freshness"]),
            confidence=str(data["confidence"]),
            validity_seconds=int(data["validity_seconds"]),
            rolled_over=bool(data["rolled_over"]),
        )


@dataclass(frozen=True)
class PoolCapacityEvaluation:
    pool_id: str
    entitlement_id: str
    evaluated_at: str
    windows: tuple[WindowCapacityState, ...]
    effective_remaining: float | None
    unit: str | None
    binding_window_id: str | None
    freshness: str
    confidence: str
    uncertain: bool
    uncertainty_reasons: tuple[str, ...]
    rolled_over_windows: tuple[str, ...]
    recommended_action: str
    safe_to_dispatch: bool
    retry_after: str | None
    bounded_allowance_applied: float | None
    unexplained_delta: float
    schema_version: str = CONTRACT_VERSION

    def window(self, window_id: str) -> WindowCapacityState | None:
        for item in self.windows:
            if item.window_id == window_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "evaluated_at": self.evaluated_at,
            "windows": [w.to_dict() for w in self.windows],
            "effective_remaining": self.effective_remaining,
            "unit": self.unit,
            "binding_window_id": self.binding_window_id,
            "freshness": self.freshness,
            "confidence": self.confidence,
            "uncertain": self.uncertain,
            "uncertainty_reasons": list(self.uncertainty_reasons),
            "rolled_over_windows": list(self.rolled_over_windows),
            "recommended_action": self.recommended_action,
            "safe_to_dispatch": self.safe_to_dispatch,
            "retry_after": self.retry_after,
            "bounded_allowance_applied": self.bounded_allowance_applied,
            "unexplained_delta": self.unexplained_delta,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoolCapacityEvaluation:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            pool_id=str(data["pool_id"]),
            entitlement_id=str(data["entitlement_id"]),
            evaluated_at=str(data["evaluated_at"]),
            windows=tuple(WindowCapacityState.from_dict(w) for w in data.get("windows", ())),
            effective_remaining=(
                float(data["effective_remaining"]) if data.get("effective_remaining") is not None else None
            ),
            unit=str(data["unit"]) if data.get("unit") is not None else None,
            binding_window_id=(
                str(data["binding_window_id"]) if data.get("binding_window_id") is not None else None
            ),
            freshness=str(data["freshness"]),
            confidence=str(data["confidence"]),
            uncertain=bool(data["uncertain"]),
            uncertainty_reasons=tuple(str(r) for r in data.get("uncertainty_reasons", ())),
            rolled_over_windows=tuple(str(w) for w in data.get("rolled_over_windows", ())),
            recommended_action=str(data["recommended_action"]),
            safe_to_dispatch=bool(data["safe_to_dispatch"]),
            retry_after=str(data["retry_after"]) if data.get("retry_after") is not None else None,
            bounded_allowance_applied=(
                float(data["bounded_allowance_applied"])
                if data.get("bounded_allowance_applied") is not None
                else None
            ),
            unexplained_delta=float(data["unexplained_delta"]),
        )


@dataclass(frozen=True)
class PoolReadingUpdate:
    pool_id: str
    pool: PoolState
    updated_windows: tuple[str, ...]
    rolled_over_windows: tuple[str, ...]
    unexplained_delta: float
    cumulative_unexplained_delta: float
    outside_delta_record: OutsideDeltaRecord | None
    idempotent: bool
    status: str = "applied"
    ignored_out_of_order_windows: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "pool": self.pool.to_dict(),
            "updated_windows": list(self.updated_windows),
            "rolled_over_windows": list(self.rolled_over_windows),
            "unexplained_delta": self.unexplained_delta,
            "cumulative_unexplained_delta": self.cumulative_unexplained_delta,
            "outside_delta_record": (
                self.outside_delta_record.to_dict() if self.outside_delta_record is not None else None
            ),
            "idempotent": self.idempotent,
            "status": self.status,
            "ignored_out_of_order_windows": list(self.ignored_out_of_order_windows),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoolReadingUpdate:
        raw_pool = data.get("pool")
        if not isinstance(raw_pool, Mapping):
            raise ContractError("PoolReadingUpdate requires pool mapping")
        raw_delta = data.get("outside_delta_record")
        idempotent = bool(data["idempotent"])
        default_status = "idempotent" if idempotent else "applied"
        return cls(
            pool_id=str(data["pool_id"]),
            pool=PoolState.from_dict(raw_pool),
            updated_windows=tuple(str(w) for w in data.get("updated_windows", ())),
            rolled_over_windows=tuple(str(w) for w in data.get("rolled_over_windows", ())),
            unexplained_delta=float(data["unexplained_delta"]),
            cumulative_unexplained_delta=float(data["cumulative_unexplained_delta"]),
            outside_delta_record=(
                OutsideDeltaRecord.from_dict(raw_delta) if isinstance(raw_delta, Mapping) else None
            ),
            idempotent=idempotent,
            status=str(data.get("status", default_status)),
            ignored_out_of_order_windows=tuple(str(w) for w in data.get("ignored_out_of_order_windows", ())),
        )


@dataclass(frozen=True)
class ReadingIngestionResult:
    source_kind: str
    observed_at: str
    snapshot_revision: int
    updates: tuple[PoolReadingUpdate, ...]
    schema_version: str = CONTRACT_VERSION

    def for_pool(self, pool_id: str) -> PoolReadingUpdate | None:
        for item in self.updates:
            if item.pool_id == pool_id:
                return item
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source_kind": self.source_kind,
            "observed_at": self.observed_at,
            "snapshot_revision": self.snapshot_revision,
            "updates": [item.to_dict() for item in self.updates],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReadingIngestionResult:
        return cls(
            schema_version=str(data.get("schema_version", CONTRACT_VERSION)),
            source_kind=str(data["source_kind"]),
            observed_at=str(data["observed_at"]),
            snapshot_revision=int(data["snapshot_revision"]),
            updates=tuple(PoolReadingUpdate.from_dict(item) for item in data.get("updates", ())),
        )


class SubscriptionReadingsEngine:
    def __init__(
        self,
        store: LedgerStore,
        *,
        clock: Clock | None = None,
        default_validity_seconds: int = 900,
        default_retry_wait_seconds: int = 60,
    ) -> None:
        if default_validity_seconds <= 0:
            raise ValueError("default_validity_seconds must be positive")
        if default_retry_wait_seconds <= 0:
            raise ValueError("default_retry_wait_seconds must be positive")
        self._store = store
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._default_validity_seconds = default_validity_seconds
        self._default_retry_wait_seconds = default_retry_wait_seconds

    def ingest_reading(
        self,
        *,
        source_kind: str,
        payload: Any,
        pool_id: str | None = None,
        observed_at: datetime.datetime | str | None = None,
        source: str | None = None,
        validity_seconds: int | None = None,
        confidence: str = "high",
        actor: str = "cli-adapter",
    ) -> ReadingIngestionResult:
        now = self._clock.now()
        now_iso = format_utc(now)
        obs_dt = (
            now
            if observed_at is None
            else (parse_utc(observed_at) if isinstance(observed_at, str) else observed_at.astimezone(datetime.UTC))
        )
        obs_iso = format_utc(obs_dt)
        eff_validity = self._default_validity_seconds if validity_seconds is None else validity_seconds

        parsed_by_pool = parse_native_reading(
            source_kind,
            payload,
            pool_id=pool_id,
            observed_at=obs_iso,
            source=source,
            validity_seconds=eff_validity,
            confidence=confidence,
        )

        limits = payload.get("rate_limits") if isinstance(payload, Mapping) else None
        primary = limits.get("primary") if isinstance(limits, Mapping) else None
        primary_duration = (
            primary.get("window_minutes", primary.get("windowDurationMins"))
            if isinstance(primary, Mapping)
            else None
        )
        weekly_only = (
            source_kind.strip().lower() == "codex"
            and source == "codex-app-server"
            and isinstance(limits, Mapping)
            and "secondary" in limits
            and limits["secondary"] is None
            and isinstance(primary, Mapping)
            and primary_duration == 10080
        )
        with self._store.transaction(write=True) as conn:
            meta = self._store.read_meta(conn)
            current_rev = int(meta.get("snapshot_revision", "0"))
            target_rows: list[tuple[str, sqlite3.Row, tuple[WindowReading, ...]]] = []
            for target_pool_id, incoming_windows in parsed_by_pool.items():
                row = conn.execute(
                    "SELECT * FROM pools WHERE pool_id = ?",
                    (target_pool_id,),
                ).fetchone()
                if row is None:
                    if pool_id is not None or source_kind.strip().lower() != "agy":
                        raise ContractError(f"Unknown pool {target_pool_id!r}")
                    continue
                target_rows.append((target_pool_id, row, incoming_windows))

            if not target_rows:
                raise ContractError(
                    f"No matching pools found in ledger for {source_kind!r} reading"
                )

            updates: list[PoolReadingUpdate] = []
            any_mutated = False
            next_rev = current_rev

            for target_pool_id, row, incoming_windows in target_rows:
                existing_pool = self._store.row_to_pool(conn, row)
                sort_order = int(row["sort_order"])
                update = self._apply_pool_reading_in_conn(
                    conn,
                    existing_pool=existing_pool,
                    sort_order=sort_order,
                    incoming_windows=incoming_windows,
                    weekly_only=weekly_only,
                    obs_dt=obs_dt,
                    obs_iso=obs_iso,
                    now_iso=now_iso,
                    actor=actor,
                )
                updates.append(update)
                if update.status == "applied":
                    any_mutated = True

            if any_mutated:
                next_rev = current_rev + 1
                self._store.write_meta(conn, "snapshot_revision", str(next_rev))
                for update in updates:
                    if update.status != "applied":
                        continue
                    self._store.write_audit_event(
                        conn,
                        event_type="subscription_reading_ingested",
                        actor=actor,
                        entity_type="pool",
                        entity_id=update.pool_id,
                        revision=next_rev,
                        detail={
                            "source_kind": source_kind,
                            "observed_at": obs_iso,
                            "updated_windows": list(update.updated_windows),
                            "rolled_over_windows": list(update.rolled_over_windows),
                            "ignored_out_of_order_windows": list(update.ignored_out_of_order_windows),
                            "unexplained_delta": update.unexplained_delta,
                            "cumulative_unexplained_delta": update.cumulative_unexplained_delta,
                        },
                        created_at=now_iso,
                    )
                    if update.outside_delta_record is not None:
                        self._store.write_audit_event(
                            conn,
                            event_type="pool_outside_delta_recorded",
                            actor=actor,
                            entity_type="pool",
                            entity_id=update.pool_id,
                            revision=next_rev,
                            detail=update.outside_delta_record.to_dict(),
                            created_at=now_iso,
                        )

            return ReadingIngestionResult(
                source_kind=source_kind,
                observed_at=obs_iso,
                snapshot_revision=next_rev,
                updates=tuple(updates),
            )

    def evaluate_pool_capacity(
        self,
        pool_id: str,
        *,
        refresh_permitted: bool = False,
        bounded_allowance: float | None = None,
        role: str = "background",
        now: datetime.datetime | str | None = None,
    ) -> PoolCapacityEvaluation:
        if bounded_allowance is not None and bounded_allowance < 0:
            raise ContractError("bounded_allowance must be non-negative")
        eval_dt = (
            self._clock.now()
            if now is None
            else (parse_utc(now) if isinstance(now, str) else now.astimezone(datetime.UTC))
        )
        eval_iso = format_utc(eval_dt)

        with self._store.transaction(write=False) as conn:
            pool_row = conn.execute(
                "SELECT * FROM pools WHERE pool_id = ?",
                (pool_id,),
            ).fetchone()
            if pool_row is None:
                raise ContractError(f"Unknown pool {pool_id!r}")
            pool = self._store.row_to_pool(conn, pool_row)
            entitlement_pools = self._load_entitlement_pools(conn, pool.entitlement_id)
            entitlement_pool_ids = tuple(p.pool_id for p in entitlement_pools)
            active_holds = self._load_active_holds(conn, entitlement_pool_ids)
            protected_shares = self._load_protected_shares(conn, entitlement_pools)

            if not pool.windows:
                return self._missing_pool_evaluation(
                    pool=pool,
                    eval_dt=eval_dt,
                    eval_iso=eval_iso,
                    refresh_permitted=refresh_permitted,
                    bounded_allowance=bounded_allowance,
                )

            window_states: list[WindowCapacityState] = []
            rolled_over_ids: list[str] = []
            uncertainty_reasons: list[str] = []

            for raw_window in _sort_windows(pool.windows):
                evaluated = evaluate_window_reading(raw_window, eval_dt)
                rolled_over = (
                    raw_window.freshness != "missing"
                    and raw_window.resets_at is not None
                    and eval_dt >= parse_utc(raw_window.resets_at)
                )
                if rolled_over:
                    rolled_over_ids.append(raw_window.window_id)

                active_sum = self._effective_window_sum(active_holds, raw_window.window_id)
                settled_sum = (
                    0.0
                    if rolled_over
                    else self._settled_since_window_reading(conn, entitlement_pool_ids, raw_window.window_id)
                )
                protected_sum = sum(
                    share.amount
                    for share in protected_shares.values()
                    if share.unit == raw_window.unit
                    and share.converted_hold_id is None
                    and (share.expires_at is None or eval_dt < parse_utc(share.expires_at))
                    and not (share.purpose == "interactive" and role == "interactive")
                )
                offline_sum = sum(
                    max(0.0, alloc.amount - alloc.consumed)
                    for ent_pool in entitlement_pools
                    for alloc in ent_pool.offline_allocations
                    if alloc.exclusive and alloc.unit == raw_window.unit and eval_dt < parse_utc(alloc.expires_at)
                )

                if evaluated.freshness == "missing":
                    uncertainty_reasons.append(f"window_missing:{evaluated.window_id}")
                elif evaluated.freshness == "expired":
                    uncertainty_reasons.append(f"window_expired:{evaluated.window_id}")
                elif evaluated.freshness == "stale":
                    uncertainty_reasons.append(f"window_stale:{evaluated.window_id}")

                if evaluated.remaining is None:
                    effective: float | None = None
                else:
                    raw_effective = (
                        evaluated.remaining
                        - pool.safety_margin
                        - active_sum
                        - settled_sum
                        - protected_sum
                        - offline_sum
                    )
                    effective = round(max(0.0, raw_effective), 6)

                window_states.append(
                    WindowCapacityState(
                        window_id=evaluated.window_id,
                        unit=evaluated.unit,
                        reported_remaining=evaluated.remaining,
                        limit=evaluated.limit,
                        used=evaluated.used,
                        active_holds_reserved=round(active_sum, 6),
                        settled_since_reading=round(settled_sum, 6),
                        protected_reserved=round(protected_sum, 6),
                        offline_reserved=round(offline_sum, 6),
                        safety_margin=pool.safety_margin,
                        effective_remaining=effective,
                        resets_at=evaluated.resets_at,
                        observed_at=evaluated.observed_at,
                        source=evaluated.source,
                        freshness=evaluated.freshness,
                        confidence=evaluated.confidence,
                        validity_seconds=evaluated.validity_seconds,
                        rolled_over=rolled_over,
                    )
                )

            worst_freshness = max(
                (w.freshness for w in window_states),
                key=lambda item: _FRESHNESS_SEVERITY[item],
            )
            worst_confidence = max(
                (w.confidence for w in window_states),
                key=lambda item: _CONFIDENCE_SEVERITY[item],
            )
            units = {w.unit for w in window_states}
            pool_unit = next(iter(units)) if len(units) == 1 else "mixed"
            uncertain = bool(uncertainty_reasons)

            binding_window = self._select_binding_window(window_states, same_unit=(len(units) == 1))
            binding_window_id = binding_window.window_id if binding_window is not None else None

            if uncertain:
                if refresh_permitted:
                    recommended_action = "refresh"
                    effective_remaining: float | None = None
                    safe_to_dispatch = False
                    allowance_applied: float | None = None
                    retry_after: str | None = None
                elif bounded_allowance is not None and bounded_allowance > 0:
                    recommended_action = "bounded_allowance"
                    known_usable = [
                        w.effective_remaining for w in window_states if w.effective_remaining is not None
                    ]
                    cap = min([bounded_allowance, *known_usable]) if known_usable else bounded_allowance
                    effective_remaining = round(max(0.0, cap), 6)
                    allowance_applied = effective_remaining
                    safe_to_dispatch = effective_remaining > _EPSILON
                    retry_after = (
                        None
                        if safe_to_dispatch
                        else self._compute_retry_after(window_states, active_holds, eval_dt)
                    )
                else:
                    recommended_action = "wait"
                    effective_remaining = None
                    allowance_applied = None
                    safe_to_dispatch = False
                    retry_after = self._compute_retry_after(window_states, active_holds, eval_dt)
            else:
                allowance_applied = None
                if len(units) == 1 and binding_window is not None:
                    effective_remaining = binding_window.effective_remaining
                else:
                    effective_remaining = None
                any_exhausted = any(
                    w.effective_remaining is not None and w.effective_remaining <= _EPSILON
                    for w in window_states
                )
                if any_exhausted or (effective_remaining is not None and effective_remaining <= _EPSILON):
                    recommended_action = "wait"
                    safe_to_dispatch = False
                    exhausted = [
                        w
                        for w in window_states
                        if w.effective_remaining is not None and w.effective_remaining <= _EPSILON
                    ]
                    retry_after = self._compute_retry_after(exhausted, active_holds, eval_dt)
                else:
                    recommended_action = "proceed"
                    safe_to_dispatch = True
                    retry_after = None

            return PoolCapacityEvaluation(
                pool_id=pool.pool_id,
                entitlement_id=pool.entitlement_id,
                evaluated_at=eval_iso,
                windows=tuple(window_states),
                effective_remaining=effective_remaining,
                unit=pool_unit,
                binding_window_id=binding_window_id,
                freshness=worst_freshness,
                confidence=worst_confidence,
                uncertain=uncertain,
                uncertainty_reasons=tuple(uncertainty_reasons),
                rolled_over_windows=tuple(rolled_over_ids),
                recommended_action=recommended_action,
                safe_to_dispatch=safe_to_dispatch,
                retry_after=retry_after,
                bounded_allowance_applied=allowance_applied,
                unexplained_delta=pool.unexplained_delta,
            )

    def list_outside_deltas(self, *, pool_id: str | None = None) -> tuple[OutsideDeltaRecord, ...]:
        clauses: list[str] = []
        params: list[str] = []
        if pool_id is not None:
            clauses.append("pool_id = ?")
            params.append(pool_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._store.transaction(write=False) as conn:
            rows = conn.execute(
                f"SELECT * FROM pool_outside_deltas {where_sql} ORDER BY observed_at, delta_id",
                params,
            ).fetchall()
            return tuple(self._row_to_outside_delta(row) for row in rows)

    def _missing_pool_evaluation(
        self,
        *,
        pool: PoolState,
        eval_dt: datetime.datetime,
        eval_iso: str,
        refresh_permitted: bool,
        bounded_allowance: float | None,
    ) -> PoolCapacityEvaluation:
        if refresh_permitted:
            action = "refresh"
            effective: float | None = None
            applied: float | None = None
            safe = False
            retry_after: str | None = None
        elif bounded_allowance is not None and bounded_allowance > 0:
            action = "bounded_allowance"
            effective = round(bounded_allowance, 6)
            applied = effective
            safe = True
            retry_after = None
        else:
            action = "wait"
            effective = None
            applied = None
            safe = False
            retry_after = format_utc(eval_dt + datetime.timedelta(seconds=self._default_retry_wait_seconds))
        return PoolCapacityEvaluation(
            pool_id=pool.pool_id,
            entitlement_id=pool.entitlement_id,
            evaluated_at=eval_iso,
            windows=(),
            effective_remaining=effective,
            unit=None,
            binding_window_id=None,
            freshness="missing",
            confidence="unknown",
            uncertain=True,
            uncertainty_reasons=("missing_reading",),
            rolled_over_windows=(),
            recommended_action=action,
            safe_to_dispatch=safe,
            retry_after=retry_after,
            bounded_allowance_applied=applied,
            unexplained_delta=pool.unexplained_delta,
        )

    def _apply_pool_reading_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        existing_pool: PoolState,
        sort_order: int,
        incoming_windows: tuple[WindowReading, ...],
        weekly_only: bool,
        obs_dt: datetime.datetime,
        obs_iso: str,
        now_iso: str,
        actor: str,
    ) -> PoolReadingUpdate:
        prev_by_id = {w.window_id: w for w in existing_pool.windows}
        entitlement_pools = self._load_entitlement_pools(conn, existing_pool.entitlement_id)
        entitlement_pool_ids = tuple(p.pool_id for p in entitlement_pools)
        in_flight_holds = self._load_in_flight_holds(conn, entitlement_pool_ids)

        merged: dict[str, WindowReading] = dict(prev_by_id)
        updated_window_ids: list[str] = []
        rolled_over_window_ids: list[str] = []
        retired_window_ids: list[str] = []
        ignored_ooo_window_ids: list[str] = []
        window_deltas: dict[str, float] = {}
        observed_drops: dict[str, float] = {}
        accounted_by_window: dict[str, float] = {}
        all_identical = True

        if weekly_only and "5h" in merged and all(obs_dt >= parse_utc(w.observed_at) for w in merged.values()):
            del merged["5h"]
            rolled_over_window_ids.append("5h")
            retired_window_ids.append("5h")
            all_identical = False

        for existing_id, prev_window in list(merged.items()):
            if prev_window.resets_at is not None and obs_dt >= parse_utc(prev_window.resets_at):
                if existing_id not in {w.window_id for w in incoming_windows}:
                    evaluated_prev = evaluate_window_reading(prev_window, obs_dt)
                    if evaluated_prev != prev_window:
                        merged[existing_id] = evaluated_prev
                        rolled_over_window_ids.append(existing_id)
                        all_identical = False

        for incoming in incoming_windows:
            prev = prev_by_id.get(incoming.window_id)
            if prev is None:
                merged[incoming.window_id] = incoming
                updated_window_ids.append(incoming.window_id)
                all_identical = False
                continue

            if prev == incoming:
                continue

            prev_obs_dt = parse_utc(prev.observed_at)
            if obs_dt < prev_obs_dt:
                ignored_ooo_window_ids.append(incoming.window_id)
                continue

            all_identical = False
            rolled_over = self._is_window_rollover(prev, incoming, obs_dt)
            if rolled_over:
                rolled_over_window_ids.append(incoming.window_id)
            elif (
                prev.remaining is not None
                and incoming.remaining is not None
                and prev.unit == incoming.unit
            ):
                observed_drop = round(prev.remaining - incoming.remaining, 6)
                if observed_drop > _EPSILON:
                    settled_sum = self._settled_since_window_reading(
                        conn,
                        entitlement_pool_ids,
                        incoming.window_id,
                    )
                    in_flight_sum = self._effective_window_sum(in_flight_holds, incoming.window_id)
                    accounted = round(settled_sum + in_flight_sum, 6)
                    unexplained = round(max(0.0, observed_drop - accounted), 6)
                    observed_drops[incoming.window_id] = observed_drop
                    accounted_by_window[incoming.window_id] = accounted
                    if unexplained > _EPSILON:
                        window_deltas[incoming.window_id] = unexplained

            merged[incoming.window_id] = incoming
            updated_window_ids.append(incoming.window_id)

        if all_identical:
            if ignored_ooo_window_ids:
                return PoolReadingUpdate(
                    pool_id=existing_pool.pool_id,
                    pool=existing_pool,
                    updated_windows=(),
                    rolled_over_windows=(),
                    unexplained_delta=0.0,
                    cumulative_unexplained_delta=existing_pool.unexplained_delta,
                    outside_delta_record=None,
                    idempotent=False,
                    status="stale_out_of_order",
                    ignored_out_of_order_windows=tuple(ignored_ooo_window_ids),
                )
            return PoolReadingUpdate(
                pool_id=existing_pool.pool_id,
                pool=existing_pool,
                updated_windows=(),
                rolled_over_windows=(),
                unexplained_delta=0.0,
                cumulative_unexplained_delta=existing_pool.unexplained_delta,
                outside_delta_record=None,
                idempotent=True,
                status="idempotent",
                ignored_out_of_order_windows=(),
            )

        pool_delta = round(max(window_deltas.values(), default=0.0), 6)
        per_window_unexplained = self._load_per_window_unexplained(conn, existing_pool)
        if per_window_unexplained is not None:
            for wid in rolled_over_window_ids:
                per_window_unexplained.pop(wid, None)
            for wid, delta in window_deltas.items():
                if delta > _EPSILON:
                    per_window_unexplained[wid] = round(per_window_unexplained.get(wid, 0.0) + delta, 6)
            self._save_per_window_unexplained(conn, existing_pool.pool_id, per_window_unexplained)
            cumulative_delta = round(max(per_window_unexplained.values(), default=0.0), 6)
        else:
            all_existing_rolled_over = bool(prev_by_id) and all(
                wid in rolled_over_window_ids for wid in prev_by_id
            )
            base_cumulative = 0.0 if all_existing_rolled_over else existing_pool.unexplained_delta
            cumulative_delta = round(base_cumulative + pool_delta, 6)
            if all_existing_rolled_over:
                self._save_per_window_unexplained(
                    conn,
                    existing_pool.pool_id,
                    {wid: delta for wid, delta in window_deltas.items() if delta > _EPSILON},
                )

        outside_record: OutsideDeltaRecord | None = None
        if pool_delta > _EPSILON:
            settled_holds_info = self._load_settled_holds_in_seq(
                conn,
                entitlement_pool_ids,
                tuple(window_deltas.keys()),
            )
            hold_ids = tuple(
                sorted({*(h.hold_id for h in in_flight_holds), *(hid for hid, _ in settled_holds_info)})
            )
            project_ids = tuple(
                sorted({*(h.project_id for h in in_flight_holds), *(pid for _, pid in settled_holds_info)})
            )
            outside_record = OutsideDeltaRecord(
                delta_id=f"delta-{uuid.uuid4().hex[:16]}",
                pool_id=existing_pool.pool_id,
                entitlement_id=existing_pool.entitlement_id,
                observed_at=obs_iso,
                delta=pool_delta,
                window_deltas=window_deltas,
                observed_drops=observed_drops,
                accounted_usage=accounted_by_window,
                overlapping_hold_ids=hold_ids,
                overlapping_project_ids=project_ids,
                attributed_to_project=None,
                source=incoming_windows[0].source if incoming_windows else actor,
                recorded_at=now_iso,
            )
            self._insert_outside_delta(conn, outside_record)

        prev_seq = self._store.get_pool_reading_seq(conn, existing_pool.pool_id)
        untouched_ids = [
            wid for wid in merged if wid not in updated_window_ids
        ]
        for wid in untouched_ids:
            existing_wseq = self._store.get_window_reading_seq(conn, existing_pool.pool_id, wid)
            self._store.set_window_reading_seq(conn, existing_pool.pool_id, wid, min(existing_wseq, prev_seq))

        for wid in retired_window_ids:
            conn.execute(
                "DELETE FROM pool_window_reading_seqs WHERE pool_id = ? AND window_id = ?",
                (existing_pool.pool_id, wid),
            )
        updated_pool = replace(
            existing_pool,
            windows=_sort_windows(tuple(merged.values())),
            unexplained_delta=cumulative_delta,
        )
        self._store.upsert_pool(conn, updated_pool, sort_order)
        new_seq = self._store.bump_pool_reading_seq(conn, existing_pool.pool_id, default_if_missing=2)
        for wid in updated_window_ids:
            self._store.set_window_reading_seq(conn, existing_pool.pool_id, wid, new_seq)
        self._reconcile_overrun_suspensions_in_conn(
            conn,
            updated_pool=updated_pool,
            entitlement_pools=entitlement_pools,
            entitlement_pool_ids=entitlement_pool_ids,
            updated_window_ids=updated_window_ids,
            new_seq=new_seq,
            now_iso=now_iso,
        )
        return PoolReadingUpdate(
            pool_id=updated_pool.pool_id,
            pool=updated_pool,
            updated_windows=tuple(updated_window_ids),
            rolled_over_windows=tuple(sorted(set(rolled_over_window_ids))),
            unexplained_delta=pool_delta,
            cumulative_unexplained_delta=cumulative_delta,
            outside_delta_record=outside_record,
            idempotent=False,
            status="applied",
            ignored_out_of_order_windows=tuple(ignored_ooo_window_ids),
        )

    def prune_outside_deltas(self, conn: sqlite3.Connection, cutoff: datetime.datetime) -> int:
        expired: list[str] = []
        affected: set[str] = set()
        for row in conn.execute("SELECT delta_id, pool_id, observed_at FROM pool_outside_deltas"):
            if parse_utc(row["observed_at"]) < cutoff:
                expired.append(row["delta_id"])
                affected.add(row["pool_id"])
        for start in range(0, len(expired), 500):
            batch = expired[start:start + 500]
            placeholders = ",".join("?" for _ in batch)
            conn.execute(f"DELETE FROM pool_outside_deltas WHERE delta_id IN ({placeholders})", batch)
        for pool_id in affected:
            row = conn.execute("SELECT * FROM pools WHERE pool_id = ?", (pool_id,)).fetchone()
            pool = self._store.row_to_pool(conn, row)
            current = self._load_per_window_unexplained(conn, pool)
            retained: dict[str, float] = {}
            for row in conn.execute("SELECT window_deltas_json FROM pool_outside_deltas WHERE pool_id = ?", (pool_id,)):
                for wid, amount in json.loads(row[0]).items():
                    retained[wid] = round(retained.get(wid, 0.0) + amount, 6)
            # Window resets can already have cleared some of the retained history.
            if current is not None:
                retained = {wid: min(value, current.get(wid, 0.0)) for wid, value in retained.items()}
            self._save_per_window_unexplained(conn, pool_id, retained)
            conn.execute("UPDATE pools SET unexplained_delta = ? WHERE pool_id = ?", (max(retained.values(), default=0.0), pool_id))
        return len(expired)

    def _per_window_unexplained_meta_key(self, pool_id: str) -> str:
        return f"pool_window_unexplained:{pool_id}"

    def _load_per_window_unexplained(
        self,
        conn: sqlite3.Connection,
        pool: PoolState,
    ) -> dict[str, float] | None:
        if pool.unexplained_delta <= _EPSILON:
            return {}
        meta = self._store.read_meta(conn)
        raw_json = meta.get(self._per_window_unexplained_meta_key(pool.pool_id))
        if raw_json is not None:
            parsed = json.loads(raw_json)
            if isinstance(parsed, Mapping):
                return {
                    str(k): round(float(v), 6)
                    for k, v in parsed.items()
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > _EPSILON
                }
        rows = conn.execute(
            "SELECT window_deltas_json FROM pool_outside_deltas WHERE pool_id = ?",
            (pool.pool_id,),
        ).fetchall()
        boot: dict[str, float] = {}
        for row in rows:
            wd = json.loads(str(row["window_deltas_json"]))
            if isinstance(wd, Mapping):
                for k, v in wd.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and float(v) > _EPSILON:
                        wid = str(k)
                        boot[wid] = round(boot.get(wid, 0.0) + float(v), 6)
        if boot and abs(max(boot.values()) - pool.unexplained_delta) <= _EPSILON:
            return boot
        return None

    def _save_per_window_unexplained(
        self,
        conn: sqlite3.Connection,
        pool_id: str,
        per_window: Mapping[str, float],
    ) -> None:
        cleaned = {
            str(wid): round(val, 6)
            for wid, val in sorted(per_window.items())
            if val > _EPSILON
        }
        self._store.write_meta(
            conn,
            self._per_window_unexplained_meta_key(pool_id),
            json.dumps(cleaned, sort_keys=True, separators=(",", ":")),
        )

    def _reconcile_overrun_suspensions_in_conn(
        self,
        conn: sqlite3.Connection,
        *,
        updated_pool: PoolState,
        entitlement_pools: tuple[PoolState, ...],
        entitlement_pool_ids: tuple[str, ...],
        updated_window_ids: Sequence[str],
        new_seq: int,
        now_iso: str,
    ) -> None:
        susp_rows = conn.execute(
            """
            SELECT suspension_id, scope, project_id, window_id
            FROM overrun_suspensions
            WHERE active = 1 AND pool_id = ? AND scope IN ('pool', 'project_pool')
            """,
            (updated_pool.pool_id,),
        ).fetchall()
        if not susp_rows:
            return

        now_dt = parse_utc(now_iso)
        active_holds = self._load_active_holds(conn, entitlement_pool_ids)
        updated_set = set(updated_window_ids)
        window_units = {w.window_id: w.unit for w in updated_pool.windows}
        safe_by_window: dict[str, float | None] = {}
        for window in updated_pool.windows:
            evaluated = evaluate_window_reading(window, now_dt)
            if evaluated.freshness in {"missing", "expired"} or evaluated.remaining is None:
                safe_by_window[window.window_id] = None
                continue
            active_sum = self._effective_window_sum(active_holds, window.window_id)
            settled_sum = self._settled_since_window_reading(conn, entitlement_pool_ids, window.window_id)
            offline_sum = self._store.active_offline_unit_sum(entitlement_pools, unit=window.unit, now=now_dt)
            safe_by_window[window.window_id] = (
                evaluated.remaining - updated_pool.safety_margin - active_sum - settled_sum - offline_sum
            )

        for susp in susp_rows:
            susp_id = str(susp["suspension_id"])
            scope = str(susp["scope"])
            raw_wid = susp["window_id"]
            w_id = str(raw_wid) if raw_wid is not None else None
            raw_pid = susp["project_id"]
            proj_id = str(raw_pid) if raw_pid is not None else None

            if w_id is not None:
                safe_val = safe_by_window.get(w_id)
                window_safe = w_id in updated_set and safe_val is not None and safe_val > _EPSILON
            else:
                window_safe = bool(safe_by_window) and all(
                    val is not None and val > _EPSILON for val in safe_by_window.values()
                )

            should_clear = window_safe
            if should_clear and scope == "project_pool" and proj_id is not None:
                limit_row = conn.execute(
                    "SELECT * FROM project_limits WHERE project_id = ?",
                    (proj_id,),
                ).fetchone()
                if limit_row is not None:
                    limit = self._store.row_to_project_limit(limit_row)
                    if updated_pool.pool_id in limit.pool_caps and w_id is not None:
                        cap = limit.pool_caps[updated_pool.pool_id]
                        proj_holds = [h for h in active_holds if h.project_id == proj_id]
                        proj_active = self._effective_window_sum(proj_holds, w_id)
                        proj_settled = self._settled_since_window_reading_for_project(
                            conn,
                            entitlement_pool_ids,
                            w_id,
                            proj_id,
                        )
                        win_unit = window_units.get(w_id)
                        proj_offline = (
                            self._store.active_offline_unit_sum(
                                entitlement_pools,
                                unit=win_unit,
                                now=now_dt,
                                project_id=proj_id,
                            )
                            if win_unit is not None
                            else 0.0
                        )
                        if proj_active + proj_settled + proj_offline > cap + _EPSILON:
                            should_clear = False

            if should_clear:
                conn.execute(
                    "UPDATE overrun_suspensions SET active = 0, cleared_at = ? WHERE suspension_id = ?",
                    (now_iso, susp_id),
                )
            else:
                conn.execute(
                    "UPDATE overrun_suspensions SET pool_reading_seq = ? WHERE suspension_id = ?",
                    (new_seq, susp_id),
                )

    def _settled_since_window_reading_for_project(
        self,
        conn: sqlite3.Connection,
        pool_ids: Sequence[str],
        window_id: str,
        project_id: str,
    ) -> float:
        if not pool_ids:
            return 0.0
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT pool_id, windows_json, pool_reading_seq FROM hold_settlements WHERE pool_id IN ({placeholders}) AND project_id = ?",
            (*pool_ids, project_id),
        ).fetchall()
        baseline_seqs = {
            pid: self._store.get_window_reading_seq(conn, pid, window_id) for pid in pool_ids
        }
        total = 0.0
        for row in rows:
            pid = str(row["pool_id"])
            if int(row["pool_reading_seq"]) < baseline_seqs.get(pid, 1):
                continue
            windows = json.loads(str(row["windows_json"]))
            total += float(windows.get(window_id, 0.0))
        return total

    def _is_window_rollover(
        self,
        prev: WindowReading,
        incoming: WindowReading,
        obs_dt: datetime.datetime,
    ) -> bool:
        if prev.resets_at is not None and obs_dt >= parse_utc(prev.resets_at):
            return True
        if prev.resets_at is not None and incoming.resets_at is not None:
            if parse_utc(incoming.resets_at) > parse_utc(prev.resets_at):
                return True
        return False

    def _select_binding_window(
        self,
        windows: Sequence[WindowCapacityState],
        *,
        same_unit: bool,
    ) -> WindowCapacityState | None:
        if not windows:
            return None
        if not same_unit:
            exhausted = [
                w for w in windows if w.effective_remaining is not None and w.effective_remaining <= _EPSILON
            ]
            if exhausted:
                return min(exhausted, key=lambda w: (_WINDOW_ORDER.get(w.window_id, 99), w.window_id))
            return None
        numeric = [w for w in windows if w.effective_remaining is not None]
        if not numeric:
            return None
        return min(
            numeric,
            key=lambda w: (
                w.effective_remaining if w.effective_remaining is not None else float("inf"),
                _WINDOW_ORDER.get(w.window_id, 99),
                w.window_id,
            ),
        )

    def _compute_retry_after(
        self,
        windows: Sequence[WindowCapacityState],
        active_holds: Sequence[HoldRecord],
        now: datetime.datetime,
    ) -> str:
        candidates: list[datetime.datetime] = []
        for w in windows:
            if w.resets_at is not None:
                reset_dt = parse_utc(w.resets_at)
                if reset_dt > now:
                    candidates.append(reset_dt)
        for hold in active_holds:
            if hold.state == "reserved":
                exp_dt = parse_utc(hold.lease_expires_at)
                if exp_dt > now:
                    candidates.append(exp_dt)
        if candidates:
            return format_utc(min(candidates))
        return format_utc(now + datetime.timedelta(seconds=self._default_retry_wait_seconds))

    def _load_entitlement_pools(self, conn: sqlite3.Connection, entitlement_id: str) -> tuple[PoolState, ...]:
        rows = conn.execute(
            "SELECT * FROM pools WHERE entitlement_id = ? ORDER BY sort_order, pool_id",
            (entitlement_id,),
        ).fetchall()
        return tuple(self._store.row_to_pool(conn, row) for row in rows)

    def _load_active_holds(self, conn: sqlite3.Connection, pool_ids: tuple[str, ...]) -> tuple[HoldRecord, ...]:
        if not pool_ids:
            return ()
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT * FROM holds WHERE pool_id IN ({placeholders}) AND state IN (?, ?, ?) ORDER BY created_at, hold_id",
            (*pool_ids, *_ACTIVE_HOLD_STATES),
        ).fetchall()
        return tuple(self._store.row_to_hold(row) for row in rows)

    def _load_in_flight_holds(
        self,
        conn: sqlite3.Connection,
        pool_ids: tuple[str, ...],
    ) -> tuple[HoldRecord, ...]:
        if not pool_ids:
            return ()
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT * FROM holds WHERE pool_id IN ({placeholders}) AND state IN (?, ?) ORDER BY created_at, hold_id",
            (*pool_ids, *_IN_FLIGHT_HOLD_STATES),
        ).fetchall()
        return tuple(self._store.row_to_hold(row) for row in rows)

    def _settled_since_window_reading(
        self,
        conn: sqlite3.Connection,
        pool_ids: Sequence[str],
        window_id: str,
    ) -> float:
        if not pool_ids:
            return 0.0
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT pool_id, windows_json, pool_reading_seq FROM hold_settlements WHERE pool_id IN ({placeholders})",
            tuple(pool_ids),
        ).fetchall()
        baseline_seqs = {
            pid: self._store.get_window_reading_seq(conn, pid, window_id) for pid in pool_ids
        }
        total = 0.0
        for row in rows:
            pid = str(row["pool_id"])
            if int(row["pool_reading_seq"]) < baseline_seqs.get(pid, 1):
                continue
            windows = json.loads(str(row["windows_json"]))
            total += float(windows.get(window_id, 0.0))
        return total

    def _load_settled_holds_in_seq(
        self,
        conn: sqlite3.Connection,
        pool_ids: tuple[str, ...],
        window_ids: tuple[str, ...],
    ) -> tuple[tuple[str, str], ...]:
        if not pool_ids:
            return ()
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT hold_id, pool_id, project_id, pool_reading_seq FROM hold_settlements WHERE pool_id IN ({placeholders})",
            pool_ids,
        ).fetchall()
        min_seqs: dict[str, int] = {}
        for pid in pool_ids:
            if window_ids:
                min_seqs[pid] = min(
                    self._store.get_window_reading_seq(conn, pid, wid) for wid in window_ids
                )
            else:
                min_seqs[pid] = self._store.get_pool_reading_seq(conn, pid)
        result: list[tuple[str, str]] = []
        for row in rows:
            pid = str(row["pool_id"])
            if int(row["pool_reading_seq"]) >= min_seqs.get(pid, 1):
                result.append((str(row["hold_id"]), str(row["project_id"])))
        return tuple(result)

    def _load_protected_shares(
        self,
        conn: sqlite3.Connection,
        entitlement_pools: tuple[PoolState, ...],
    ) -> dict[str, ProtectedShare]:
        pool_ids = tuple(p.pool_id for p in entitlement_pools)
        shares: dict[str, ProtectedShare] = {}
        placeholders = ",".join("?" for _ in pool_ids)
        rows = conn.execute(
            f"SELECT * FROM protected_shares WHERE pool_id IN ({placeholders}) ORDER BY sort_order, share_id",
            pool_ids,
        ).fetchall()
        for row in rows:
            share = self._store.row_to_protected_share(row)
            shares[share.share_id] = share
        return shares

    def _effective_window_sum(self, holds: Sequence[HoldRecord], window_id: str) -> float:
        by_id = {h.hold_id: h for h in holds}
        total = 0.0
        for hold in holds:
            amt = hold.estimated_windows.get(window_id, 0.0)
            if hold.parent_hold_id is not None and hold.parent_hold_id in by_id:
                parent_amt = by_id[hold.parent_hold_id].estimated_windows.get(window_id, 0.0)
                total += max(0.0, amt - parent_amt)
            else:
                total += amt
        return total

    def _insert_outside_delta(self, conn: sqlite3.Connection, record: OutsideDeltaRecord) -> None:
        conn.execute(
            """
            INSERT INTO pool_outside_deltas(
                delta_id, pool_id, entitlement_id, observed_at, delta,
                window_deltas_json, observed_drops_json, accounted_usage_json,
                overlapping_hold_ids_json, overlapping_project_ids_json,
                source, recorded_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record.delta_id,
                record.pool_id,
                record.entitlement_id,
                record.observed_at,
                record.delta,
                json.dumps(dict(sorted(record.window_deltas.items())), sort_keys=True, separators=(",", ":")),
                json.dumps(dict(sorted(record.observed_drops.items())), sort_keys=True, separators=(",", ":")),
                json.dumps(dict(sorted(record.accounted_usage.items())), sort_keys=True, separators=(",", ":")),
                json.dumps(list(record.overlapping_hold_ids), separators=(",", ":")),
                json.dumps(list(record.overlapping_project_ids), separators=(",", ":")),
                record.source,
                record.recorded_at,
            ),
        )

    def _row_to_outside_delta(self, row: sqlite3.Row) -> OutsideDeltaRecord:
        return OutsideDeltaRecord(
            delta_id=str(row["delta_id"]),
            pool_id=str(row["pool_id"]),
            entitlement_id=str(row["entitlement_id"]),
            observed_at=str(row["observed_at"]),
            delta=float(row["delta"]),
            window_deltas={str(k): float(v) for k, v in json.loads(str(row["window_deltas_json"])).items()},
            observed_drops={str(k): float(v) for k, v in json.loads(str(row["observed_drops_json"])).items()},
            accounted_usage={str(k): float(v) for k, v in json.loads(str(row["accounted_usage_json"])).items()},
            overlapping_hold_ids=tuple(str(x) for x in json.loads(str(row["overlapping_hold_ids_json"]))),
            overlapping_project_ids=tuple(str(x) for x in json.loads(str(row["overlapping_project_ids_json"]))),
            attributed_to_project=None,
            source=str(row["source"]),
            recorded_at=str(row["recorded_at"]),
        )
