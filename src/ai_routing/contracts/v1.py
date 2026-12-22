from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

CONTRACT_VERSION = "v1"

FORBIDDEN_SENSITIVE_KEYS = frozenset({
    "prompt",
    "prompts",
    "raw_prompt",
    "source_code",
    "source_files",
    "transcript",
    "transcripts",
    "media_bytes",
    "raw_media",
    "api_key",
    "apikey",
    "secret",
    "password",
    "access_token",
    "refresh_token",
    "credentials",
    "egilim_profili",
    "eğilim_profili",
    "egilim_profile",
    "eğilim_profile",
    "tendency_profile",
})

_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"(?i)bearer\s+[A-Za-z0-9._-]{16,}"),
)

ALLOWED_UNITS = frozenset({"percent", "requests", "tokens", "credits", "usd_micros"})
ALLOWED_FRESHNESS = frozenset({"fresh", "stale", "missing", "expired"})
ALLOWED_CONFIDENCE = frozenset({"high", "medium", "low", "unknown"})
ALLOWED_POOL_KINDS = frozenset({"subscription", "api_budget", "free_allowance", "included_credits"})
ALLOWED_AUTHORITIES = frozenset({"shared", "local", "mirror"})
ALLOWED_SHARE_PURPOSES = frozenset({"interactive", "vekil", "mandatory_review", "reserved"})
ALLOWED_CAPABILITIES = frozenset({
    "image",
    "native_audio",
    "temporal_video",
    "transcript",
    "youtube_access",
    "browser",
    "computer_use",
    "structured_output",
    "offline_isolation",
    "repo_writes",
    "skill_expansion",
    "planning_e2e",
    "text_coding",
})
ALLOWED_CAPABILITY_MODES = frozenset({"direct", "tool_assisted"})
ALLOWED_CAPABILITY_OUTCOMES = frozenset({"pass", "fail", "unknown"})
ALLOWED_LIFECYCLES = frozenset({
    "discovered",
    "probing",
    "shadow",
    "canary",
    "active",
    "degraded",
    "deprecated",
    "retired",
})
ALLOWED_COST_TIERS = frozenset({"free", "subscription", "included_credits", "paid_api"})
ALLOWED_FUNDING_CLASSES = frozenset({"free_allowance", "subscription", "included_credits", "cash_spend"})
ALLOWED_HOLD_STATES = frozenset({"reserved", "started", "settled", "released", "uncertain"})
ALLOWED_DECISION_OUTCOMES = frozenset({"selected", "wait", "clarify", "decline"})
ALLOWED_RISK_LEVELS = frozenset({"low", "medium", "high", "critical", "unknown"})
ALLOWED_COMPLEXITY_LEVELS = frozenset({"low", "medium", "high", "unknown"})
ALLOWED_RECEIPT_OUTCOMES = frozenset({
    "abandoned",
    "accepted",
    "completed",
    "failed",
    "model_failure",
    "pass",
    "provider_infra",
    "rejected",
    "success",
})
ALLOWED_ATTRIBUTION_KINDS = frozenset({
    "child",
    "classification",
    "correction",
    "direct",
    "probe",
    "retry",
    "review",
    "rework",
    "run_overhead",
    "shadow",
    "teaching",
})


class ContractError(ValueError):
    pass


class IncompatibleSchemaError(ContractError):
    pass


class SensitiveDataError(ContractError):
    pass


def assert_write_schema_version(payload: Mapping[str, Any]) -> None:
    version = payload.get("schema_version")
    if version != CONTRACT_VERSION:
        raise IncompatibleSchemaError(
            f"Incompatible write schema_version {version!r}; expected {CONTRACT_VERSION!r}"
        )


def assert_no_sensitive_payload(
    payload: Any,
    path: str = "$",
    *,
    extra_keys: frozenset[str] = frozenset(),
    extra_patterns: tuple[re.Pattern[str], ...] = (),
) -> None:
    keys = FORBIDDEN_SENSITIVE_KEYS | extra_keys
    patterns = _SECRET_VALUE_PATTERNS + extra_patterns
    parts: list[str] = []
    ancestors: set[int] = set()
    parents: list[int] = []
    stack: list[tuple[int, str, Any]] = [(0, path, payload)]
    while stack:
        depth, part, node = stack.pop()
        while len(parents) > depth:
            ancestors.remove(parents.pop())
        if isinstance(node, (Mapping, list, tuple)):
            if id(node) in ancestors:
                raise ContractError("Cyclic payload")
            ancestors.add(id(node))
            parents.append(id(node))
        del parts[depth:]
        parts.append(part)
        if isinstance(node, Mapping):
            for key, value in node.items():
                key_str = str(key)
                if any(pattern.search(key_str) for pattern in patterns):
                    raise SensitiveDataError("Credential-like mapping key detected")
                if key_str.strip().lower() in keys:
                    raise SensitiveDataError(f"Sensitive field {key_str!r} is forbidden at {''.join(parts)}.{key_str}")
                stack.append((depth + 1, f".{key_str}", value))
        elif isinstance(node, (list, tuple)):
            stack.extend((depth + 1, f"[{idx}]", value) for idx, value in enumerate(node))
        elif isinstance(node, str) and any(pattern.search(node) for pattern in patterns):
            raise SensitiveDataError(f"Credential-like value detected at {''.join(parts)}")


def canonical_payload_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _as_str(data: Mapping[str, Any], key: str) -> str:
    val = data.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ContractError(f"Expected non-empty string for {key!r}")
    return val


def _as_opt_str(data: Mapping[str, Any], key: str) -> str | None:
    val = data.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ContractError(f"Expected string or null for {key!r}")
    return val


def _as_int(data: Mapping[str, Any], key: str) -> int:
    val = data.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractError(f"Expected int for {key!r}")
    return val


def _as_opt_int(data: Mapping[str, Any], key: str) -> int | None:
    val = data.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, int):
        raise ContractError(f"Expected int or null for {key!r}")
    return int(val)


def _to_finite_float(val: Any, key: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ContractError(f"Expected number for {key!r}")
    try:
        result = float(val)
    except OverflowError as exc:
        raise ContractError(f"Expected finite number for {key!r}") from exc
    if not math.isfinite(result):
        raise ContractError(f"Expected finite number for {key!r}")
    return result


def _as_float(data: Mapping[str, Any], key: str) -> float:
    return _to_finite_float(data.get(key), key)


def _as_opt_float(data: Mapping[str, Any], key: str) -> float | None:
    val = data.get(key)
    if val is None:
        return None
    return _to_finite_float(val, key)


def _as_bool(data: Mapping[str, Any], key: str, default: bool = False) -> bool:
    val = data.get(key, default)
    if not isinstance(val, bool):
        raise ContractError(f"Expected bool for {key!r}")
    return val


def _as_str_tuple(data: Mapping[str, Any], key: str) -> tuple[str, ...]:
    raw = data.get(key, ())
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ContractError(f"Expected string list for {key!r}")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ContractError(f"Expected string items in {key!r}")
        out.append(item)
    return tuple(out)


def _as_str_dict(data: Mapping[str, Any], key: str) -> dict[str, str]:
    raw = data.get(key, {})
    if not isinstance(raw, Mapping):
        raise ContractError(f"Expected string mapping for {key!r}")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ContractError(f"Expected str->str mapping for {key!r}")
        out[k] = v
    return out


def _as_float_dict(data: Mapping[str, Any], key: str) -> dict[str, float]:
    raw = data.get(key, {})
    if not isinstance(raw, Mapping):
        raise ContractError(f"Expected float mapping for {key!r}")
    out: dict[str, float] = {}
    for k, v in raw.items():
        if not isinstance(k, str):
            raise ContractError(f"Expected str->number mapping for {key!r}")
        out[k] = _to_finite_float(v, f"{key}.{k}")
    return out


def _as_str_tuple_dict(data: Mapping[str, Any], key: str) -> dict[str, tuple[str, ...]]:
    raw = data.get(key, {})
    if not isinstance(raw, Mapping):
        raise ContractError(f"Expected str->list[str] mapping for {key!r}")
    out: dict[str, tuple[str, ...]] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, Sequence) or isinstance(v, (str, bytes)):
            raise ContractError(f"Expected str->list[str] mapping for {key!r}")
        items: list[str] = []
        for item in v:
            if not isinstance(item, str):
                raise ContractError(f"Expected string items in {key!r}[{k!r}]")
            items.append(item)
        out[k] = tuple(items)
    return out


@dataclass(frozen=True)
class ExecutionIdentity:
    provider: str
    model_family: str
    requested_alias: str
    resolved_release: str | None
    harness: str
    cli_version: str | None
    effort: str
    role: str
    tools: tuple[str, ...] = ()
    permission_profile: str = "default"
    skill_revisions: dict[str, str] = field(default_factory=dict)
    prompt_revision: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_family": self.model_family,
            "requested_alias": self.requested_alias,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "effort": self.effort,
            "role": self.role,
            "tools": list(self.tools),
            "permission_profile": self.permission_profile,
            "skill_revisions": dict(sorted(self.skill_revisions.items())),
            "prompt_revision": self.prompt_revision,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ExecutionIdentity:
        return cls(
            provider=_as_str(data, "provider"),
            model_family=_as_str(data, "model_family"),
            requested_alias=_as_str(data, "requested_alias"),
            resolved_release=_as_opt_str(data, "resolved_release"),
            harness=_as_str(data, "harness"),
            cli_version=_as_opt_str(data, "cli_version"),
            effort=_as_str(data, "effort"),
            role=_as_str(data, "role"),
            tools=_as_str_tuple(data, "tools"),
            permission_profile=_as_str(data, "permission_profile"),
            skill_revisions=_as_str_dict(data, "skill_revisions"),
            prompt_revision=_as_opt_str(data, "prompt_revision"),
        )


@dataclass(frozen=True)
class WindowReading:
    window_id: str
    remaining: float | None
    limit: float | None
    used: float | None
    unit: str
    resets_at: str | None
    observed_at: str
    source: str
    freshness: str
    confidence: str
    validity_seconds: int

    def __post_init__(self) -> None:
        if self.unit not in ALLOWED_UNITS:
            raise ContractError(f"Unsupported unit {self.unit!r}")
        if self.freshness not in ALLOWED_FRESHNESS:
            raise ContractError(f"Unsupported freshness {self.freshness!r}")
        if self.confidence not in ALLOWED_CONFIDENCE:
            raise ContractError(f"Unsupported confidence {self.confidence!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "window_id": self.window_id,
            "remaining": self.remaining,
            "limit": self.limit,
            "used": self.used,
            "unit": self.unit,
            "resets_at": self.resets_at,
            "observed_at": self.observed_at,
            "source": self.source,
            "freshness": self.freshness,
            "confidence": self.confidence,
            "validity_seconds": self.validity_seconds,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WindowReading:
        return cls(
            window_id=_as_str(data, "window_id"),
            remaining=_as_opt_float(data, "remaining"),
            limit=_as_opt_float(data, "limit"),
            used=_as_opt_float(data, "used"),
            unit=_as_str(data, "unit"),
            resets_at=_as_opt_str(data, "resets_at"),
            observed_at=_as_str(data, "observed_at"),
            source=_as_str(data, "source"),
            freshness=_as_str(data, "freshness"),
            confidence=_as_str(data, "confidence"),
            validity_seconds=_as_int(data, "validity_seconds"),
        )


@dataclass(frozen=True)
class ProtectedShare:
    share_id: str
    pool_id: str
    purpose: str
    project_id: str | None
    run_id: str | None
    amount: float
    unit: str
    convertible_once: bool = True
    converted_hold_id: str | None = None
    expires_at: str | None = None

    def __post_init__(self) -> None:
        if self.purpose not in ALLOWED_SHARE_PURPOSES:
            raise ContractError(f"Unsupported protected share purpose {self.purpose!r}")
        if self.unit not in ALLOWED_UNITS:
            raise ContractError(f"Unsupported unit {self.unit!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "share_id": self.share_id,
            "pool_id": self.pool_id,
            "purpose": self.purpose,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "amount": self.amount,
            "unit": self.unit,
            "convertible_once": self.convertible_once,
            "converted_hold_id": self.converted_hold_id,
            "expires_at": self.expires_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProtectedShare:
        return cls(
            share_id=_as_str(data, "share_id"),
            pool_id=_as_str(data, "pool_id"),
            purpose=_as_str(data, "purpose"),
            project_id=_as_opt_str(data, "project_id"),
            run_id=_as_opt_str(data, "run_id"),
            amount=_as_float(data, "amount"),
            unit=_as_str(data, "unit"),
            convertible_once=_as_bool(data, "convertible_once", True),
            converted_hold_id=_as_opt_str(data, "converted_hold_id"),
            expires_at=_as_opt_str(data, "expires_at"),
        )


@dataclass(frozen=True)
class OfflineAllocation:
    allocation_id: str
    pool_id: str
    worker_id: str
    project_id: str
    amount: float
    unit: str
    consumed: float
    expires_at: str
    exclusive: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "allocation_id": self.allocation_id,
            "pool_id": self.pool_id,
            "worker_id": self.worker_id,
            "project_id": self.project_id,
            "amount": self.amount,
            "unit": self.unit,
            "consumed": self.consumed,
            "expires_at": self.expires_at,
            "exclusive": self.exclusive,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> OfflineAllocation:
        return cls(
            allocation_id=_as_str(data, "allocation_id"),
            pool_id=_as_str(data, "pool_id"),
            worker_id=_as_str(data, "worker_id"),
            project_id=_as_str(data, "project_id"),
            amount=_as_float(data, "amount"),
            unit=_as_str(data, "unit"),
            consumed=_as_float(data, "consumed"),
            expires_at=_as_str(data, "expires_at"),
            exclusive=_as_bool(data, "exclusive", True),
        )


@dataclass(frozen=True)
class PoolState:
    pool_id: str
    entitlement_id: str
    provider: str
    account_id: str
    kind: str
    windows: tuple[WindowReading, ...]
    concurrency_limit: int
    active_concurrency: int = 0
    safety_margin: float = 0.0
    unexplained_delta: float = 0.0
    authority: str = "shared"
    protected_shares: tuple[ProtectedShare, ...] = ()
    offline_allocations: tuple[OfflineAllocation, ...] = ()

    def __post_init__(self) -> None:
        if self.kind not in ALLOWED_POOL_KINDS:
            raise ContractError(f"Unsupported pool kind {self.kind!r}")
        if self.authority not in ALLOWED_AUTHORITIES:
            raise ContractError(f"Unsupported pool authority {self.authority!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "provider": self.provider,
            "account_id": self.account_id,
            "kind": self.kind,
            "windows": [w.to_dict() for w in self.windows],
            "concurrency_limit": self.concurrency_limit,
            "active_concurrency": self.active_concurrency,
            "safety_margin": self.safety_margin,
            "unexplained_delta": self.unexplained_delta,
            "authority": self.authority,
            "protected_shares": [s.to_dict() for s in self.protected_shares],
            "offline_allocations": [a.to_dict() for a in self.offline_allocations],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> PoolState:
        return cls(
            pool_id=_as_str(data, "pool_id"),
            entitlement_id=_as_str(data, "entitlement_id"),
            provider=_as_str(data, "provider"),
            account_id=_as_str(data, "account_id"),
            kind=_as_str(data, "kind"),
            windows=tuple(WindowReading.from_dict(w) for w in data.get("windows", ())),
            concurrency_limit=_as_int(data, "concurrency_limit"),
            active_concurrency=_as_int(data, "active_concurrency") if "active_concurrency" in data else 0,
            safety_margin=_as_float(data, "safety_margin") if "safety_margin" in data else 0.0,
            unexplained_delta=_as_float(data, "unexplained_delta") if "unexplained_delta" in data else 0.0,
            authority=_as_str(data, "authority") if "authority" in data else "shared",
            protected_shares=tuple(ProtectedShare.from_dict(s) for s in data.get("protected_shares", ())),
            offline_allocations=tuple(OfflineAllocation.from_dict(a) for a in data.get("offline_allocations", ())),
        )


@dataclass(frozen=True)
class CapabilityProof:
    proof_id: str
    candidate_id: str
    capability: str
    mode: str
    outcome: str
    fixture_id: str
    scope: str
    verified_at: str
    expires_at: str | None
    harness: str
    cli_version: str | None
    model_family: str
    resolved_release: str | None
    effort: str
    permission_profile: str
    skill_revisions: dict[str, str] = field(default_factory=dict)
    prompt_revision: str | None = None
    invalidated: bool = False
    invalidation_reason: str | None = None

    def __post_init__(self) -> None:
        if self.capability not in ALLOWED_CAPABILITIES:
            raise ContractError(f"Unsupported capability {self.capability!r}")
        if self.mode not in ALLOWED_CAPABILITY_MODES:
            raise ContractError(f"Unsupported capability mode {self.mode!r}")
        if self.outcome not in ALLOWED_CAPABILITY_OUTCOMES:
            raise ContractError(f"Unsupported capability outcome {self.outcome!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "proof_id": self.proof_id,
            "candidate_id": self.candidate_id,
            "capability": self.capability,
            "mode": self.mode,
            "outcome": self.outcome,
            "fixture_id": self.fixture_id,
            "scope": self.scope,
            "verified_at": self.verified_at,
            "expires_at": self.expires_at,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "effort": self.effort,
            "permission_profile": self.permission_profile,
            "skill_revisions": dict(sorted(self.skill_revisions.items())),
            "prompt_revision": self.prompt_revision,
            "invalidated": self.invalidated,
            "invalidation_reason": self.invalidation_reason,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityProof:
        return cls(
            proof_id=_as_str(data, "proof_id"),
            candidate_id=_as_str(data, "candidate_id"),
            capability=_as_str(data, "capability"),
            mode=_as_str(data, "mode"),
            outcome=_as_str(data, "outcome"),
            fixture_id=_as_str(data, "fixture_id"),
            scope=_as_str(data, "scope"),
            verified_at=_as_str(data, "verified_at"),
            expires_at=_as_opt_str(data, "expires_at"),
            harness=_as_str(data, "harness"),
            cli_version=_as_opt_str(data, "cli_version"),
            model_family=_as_str(data, "model_family"),
            resolved_release=_as_opt_str(data, "resolved_release"),
            effort=_as_str(data, "effort"),
            permission_profile=_as_str(data, "permission_profile"),
            skill_revisions=_as_str_dict(data, "skill_revisions"),
            prompt_revision=_as_opt_str(data, "prompt_revision"),
            invalidated=_as_bool(data, "invalidated", False),
            invalidation_reason=_as_opt_str(data, "invalidation_reason"),
        )


@dataclass(frozen=True)
class CatalogCandidate:
    candidate_id: str
    pool_id: str
    entitlement_id: str
    identity: ExecutionIdentity
    lifecycle: str = "active"
    segment_prior: str | None = None
    enabled: bool = True
    cost_tier: str = "subscription"
    tariff_revision: str | None = None
    currency: str | None = None
    dedicated_role: bool = False
    min_risk: str | None = None
    mandatory_capabilities: tuple[str, ...] = ()
    preference_rank: int | None = None

    def __post_init__(self) -> None:
        if self.lifecycle not in ALLOWED_LIFECYCLES:
            raise ContractError(f"Unsupported lifecycle {self.lifecycle!r}")
        if self.cost_tier not in ALLOWED_COST_TIERS:
            raise ContractError(f"Unsupported cost_tier {self.cost_tier!r}")
        if self.min_risk is not None and self.min_risk not in ALLOWED_RISK_LEVELS:
            raise ContractError(f"Unsupported min_risk {self.min_risk!r}")
        for cap in self.mandatory_capabilities:
            if cap not in ALLOWED_CAPABILITIES:
                raise ContractError(f"Unsupported mandatory capability {cap!r}")
        if self.preference_rank is not None and (
            isinstance(self.preference_rank, bool)
            or not isinstance(self.preference_rank, int)
            or self.preference_rank < 0
        ):
            raise ContractError(f"preference_rank must be a non-negative int, got {self.preference_rank!r}")

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "candidate_id": self.candidate_id,
            "pool_id": self.pool_id,
            "entitlement_id": self.entitlement_id,
            "identity": self.identity.to_dict(),
            "lifecycle": self.lifecycle,
            "segment_prior": self.segment_prior,
            "enabled": self.enabled,
            "cost_tier": self.cost_tier,
            "tariff_revision": self.tariff_revision,
            "currency": self.currency,
        }
        if self.dedicated_role:
            payload["dedicated_role"] = self.dedicated_role
        if self.min_risk is not None:
            payload["min_risk"] = self.min_risk
        if self.mandatory_capabilities:
            payload["mandatory_capabilities"] = list(self.mandatory_capabilities)
        if self.preference_rank is not None:
            payload["preference_rank"] = self.preference_rank
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CatalogCandidate:
        raw_identity = data.get("identity")
        if not isinstance(raw_identity, Mapping):
            raise ContractError("CatalogCandidate.identity must be a mapping")
        return cls(
            candidate_id=_as_str(data, "candidate_id"),
            pool_id=_as_str(data, "pool_id"),
            entitlement_id=_as_str(data, "entitlement_id"),
            identity=ExecutionIdentity.from_dict(raw_identity),
            lifecycle=_as_str(data, "lifecycle") if "lifecycle" in data else "active",
            segment_prior=_as_opt_str(data, "segment_prior"),
            enabled=_as_bool(data, "enabled", True),
            cost_tier=_as_str(data, "cost_tier") if "cost_tier" in data else "subscription",
            tariff_revision=_as_opt_str(data, "tariff_revision"),
            currency=_as_opt_str(data, "currency"),
            dedicated_role=_as_bool(data, "dedicated_role", False),
            min_risk=_as_opt_str(data, "min_risk"),
            mandatory_capabilities=_as_str_tuple(data, "mandatory_capabilities"),
            preference_rank=_as_opt_int(data, "preference_rank"),
        )


@dataclass(frozen=True)
class ProjectLimit:
    project_id: str
    max_cash_micros: int | None
    currency: str = "USD"
    pool_caps: dict[str, float] = field(default_factory=dict)
    allowed_providers: tuple[str, ...] = ()
    allowed_models: tuple[str, ...] = ()
    allow_paid_fallback: bool = False
    allow_auto_topup: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "max_cash_micros": self.max_cash_micros,
            "currency": self.currency,
            "pool_caps": dict(sorted(self.pool_caps.items())),
            "allowed_providers": list(self.allowed_providers),
            "allowed_models": list(self.allowed_models),
            "allow_paid_fallback": self.allow_paid_fallback,
            "allow_auto_topup": self.allow_auto_topup,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectLimit:
        return cls(
            project_id=_as_str(data, "project_id"),
            max_cash_micros=_as_opt_int(data, "max_cash_micros"),
            currency=_as_str(data, "currency") if "currency" in data else "USD",
            pool_caps=_as_float_dict(data, "pool_caps"),
            allowed_providers=_as_str_tuple(data, "allowed_providers"),
            allowed_models=_as_str_tuple(data, "allowed_models"),
            allow_paid_fallback=_as_bool(data, "allow_paid_fallback", False),
            allow_auto_topup=_as_bool(data, "allow_auto_topup", False),
        )


@dataclass(frozen=True)
class HoldRecord:
    hold_id: str
    idempotency_key: str
    payload_hash: str
    project_id: str
    run_id: str
    work_unit_id: str
    role: str
    attempt: int
    pool_id: str
    candidate_id: str
    priority: int
    queued_at: str
    policy_revision: str
    snapshot_revision: int
    estimated_windows: dict[str, float]
    max_incremental_fee_micros: int | None
    currency: str | None
    parent_hold_id: str | None
    parent_share_id: str | None
    state: str
    created_at: str
    lease_expires_at: str
    started_at: str | None = None
    settled_at: str | None = None
    receipt_id: str | None = None

    def __post_init__(self) -> None:
        if self.state not in ALLOWED_HOLD_STATES:
            raise ContractError(f"Unsupported hold state {self.state!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "hold_id": self.hold_id,
            "idempotency_key": self.idempotency_key,
            "payload_hash": self.payload_hash,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "role": self.role,
            "attempt": self.attempt,
            "pool_id": self.pool_id,
            "candidate_id": self.candidate_id,
            "priority": self.priority,
            "queued_at": self.queued_at,
            "policy_revision": self.policy_revision,
            "snapshot_revision": self.snapshot_revision,
            "estimated_windows": dict(sorted(self.estimated_windows.items())),
            "max_incremental_fee_micros": self.max_incremental_fee_micros,
            "currency": self.currency,
            "parent_hold_id": self.parent_hold_id,
            "parent_share_id": self.parent_share_id,
            "state": self.state,
            "created_at": self.created_at,
            "lease_expires_at": self.lease_expires_at,
            "started_at": self.started_at,
            "settled_at": self.settled_at,
            "receipt_id": self.receipt_id,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> HoldRecord:
        return cls(
            hold_id=_as_str(data, "hold_id"),
            idempotency_key=_as_str(data, "idempotency_key"),
            payload_hash=_as_str(data, "payload_hash"),
            project_id=_as_str(data, "project_id"),
            run_id=_as_str(data, "run_id"),
            work_unit_id=_as_str(data, "work_unit_id"),
            role=_as_str(data, "role"),
            attempt=_as_int(data, "attempt"),
            pool_id=_as_str(data, "pool_id"),
            candidate_id=_as_str(data, "candidate_id"),
            priority=_as_int(data, "priority"),
            queued_at=_as_str(data, "queued_at"),
            policy_revision=_as_str(data, "policy_revision"),
            snapshot_revision=_as_int(data, "snapshot_revision"),
            estimated_windows=_as_float_dict(data, "estimated_windows"),
            max_incremental_fee_micros=_as_opt_int(data, "max_incremental_fee_micros"),
            currency=_as_opt_str(data, "currency"),
            parent_hold_id=_as_opt_str(data, "parent_hold_id"),
            parent_share_id=_as_opt_str(data, "parent_share_id"),
            state=_as_str(data, "state"),
            created_at=_as_str(data, "created_at"),
            lease_expires_at=_as_str(data, "lease_expires_at"),
            started_at=_as_opt_str(data, "started_at"),
            settled_at=_as_opt_str(data, "settled_at"),
            receipt_id=_as_opt_str(data, "receipt_id"),
        )


@dataclass(frozen=True)
class ReserveRequest:
    idempotency_key: str
    project_id: str
    run_id: str
    work_unit_id: str
    role: str
    attempt: int
    execution_identity: ExecutionIdentity
    pool_id: str
    candidate_id: str
    priority: int
    policy_revision: str
    snapshot_revision: int
    estimated_windows: dict[str, float]
    max_incremental_fee_micros: int | None = 0
    currency: str | None = "USD"
    parent_hold_id: str | None = None
    parent_share_id: str | None = None
    lease_seconds: int = 300
    queued_at: str | None = None
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "idempotency_key": self.idempotency_key,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "role": self.role,
            "attempt": self.attempt,
            "execution_identity": self.execution_identity.to_dict(),
            "pool_id": self.pool_id,
            "candidate_id": self.candidate_id,
            "priority": self.priority,
            "policy_revision": self.policy_revision,
            "snapshot_revision": self.snapshot_revision,
            "estimated_windows": dict(sorted(self.estimated_windows.items())),
            "max_incremental_fee_micros": self.max_incremental_fee_micros,
            "currency": self.currency,
            "parent_hold_id": self.parent_hold_id,
            "parent_share_id": self.parent_share_id,
            "lease_seconds": self.lease_seconds,
            "queued_at": self.queued_at,
        }

    def payload_hash(self) -> str:
        raw = self.to_dict()
        raw.pop("queued_at", None)
        return canonical_payload_hash(raw)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReserveRequest:
        assert_write_schema_version(data)
        assert_no_sensitive_payload(data)
        raw_identity = data.get("execution_identity")
        if not isinstance(raw_identity, Mapping):
            raise ContractError("ReserveRequest.execution_identity must be a mapping")
        return cls(
            schema_version=_as_str(data, "schema_version"),
            idempotency_key=_as_str(data, "idempotency_key"),
            project_id=_as_str(data, "project_id"),
            run_id=_as_str(data, "run_id"),
            work_unit_id=_as_str(data, "work_unit_id"),
            role=_as_str(data, "role"),
            attempt=_as_int(data, "attempt"),
            execution_identity=ExecutionIdentity.from_dict(raw_identity),
            pool_id=_as_str(data, "pool_id"),
            candidate_id=_as_str(data, "candidate_id"),
            priority=_as_int(data, "priority"),
            policy_revision=_as_str(data, "policy_revision"),
            snapshot_revision=_as_int(data, "snapshot_revision"),
            estimated_windows=_as_float_dict(data, "estimated_windows"),
            max_incremental_fee_micros=_as_opt_int(data, "max_incremental_fee_micros"),
            currency=_as_opt_str(data, "currency"),
            parent_hold_id=_as_opt_str(data, "parent_hold_id"),
            parent_share_id=_as_opt_str(data, "parent_share_id"),
            lease_seconds=_as_int(data, "lease_seconds") if "lease_seconds" in data else 300,
            queued_at=_as_opt_str(data, "queued_at"),
        )


@dataclass(frozen=True)
class ReserveResponse:
    granted: bool
    current_revision: int
    hold: HoldRecord | None = None
    reason: str | None = None
    earliest_retry_at: str | None = None
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "granted": self.granted,
            "current_revision": self.current_revision,
            "hold": self.hold.to_dict() if self.hold is not None else None,
            "reason": self.reason,
            "earliest_retry_at": self.earliest_retry_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReserveResponse:
        raw_hold = data.get("hold")
        return cls(
            schema_version=_as_str(data, "schema_version") if "schema_version" in data else CONTRACT_VERSION,
            granted=_as_bool(data, "granted"),
            current_revision=_as_int(data, "current_revision"),
            hold=HoldRecord.from_dict(raw_hold) if isinstance(raw_hold, Mapping) else None,
            reason=_as_opt_str(data, "reason"),
            earliest_retry_at=_as_opt_str(data, "earliest_retry_at"),
        )


@dataclass(frozen=True)
class SnapshotV1:
    revision: int
    policy_revision: str
    generated_at: str
    valid_until: str
    candidates: tuple[CatalogCandidate, ...]
    capabilities: tuple[CapabilityProof, ...]
    pools: tuple[PoolState, ...]
    project_limits: dict[str, ProjectLimit]
    active_holds: tuple[HoldRecord, ...] = ()
    protected_shares: tuple[ProtectedShare, ...] = ()
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "revision": self.revision,
            "policy_revision": self.policy_revision,
            "generated_at": self.generated_at,
            "valid_until": self.valid_until,
            "candidates": [c.to_dict() for c in self.candidates],
            "capabilities": [p.to_dict() for p in self.capabilities],
            "pools": [p.to_dict() for p in self.pools],
            "project_limits": {k: v.to_dict() for k, v in sorted(self.project_limits.items())},
            "active_holds": [h.to_dict() for h in self.active_holds],
            "protected_shares": [s.to_dict() for s in self.protected_shares],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SnapshotV1:
        raw_limits = data.get("project_limits", {})
        if not isinstance(raw_limits, Mapping):
            raise ContractError("SnapshotV1.project_limits must be a mapping")
        return cls(
            schema_version=_as_str(data, "schema_version") if "schema_version" in data else CONTRACT_VERSION,
            revision=_as_int(data, "revision"),
            policy_revision=_as_str(data, "policy_revision"),
            generated_at=_as_str(data, "generated_at"),
            valid_until=_as_str(data, "valid_until"),
            candidates=tuple(CatalogCandidate.from_dict(c) for c in data.get("candidates", ())),
            capabilities=tuple(CapabilityProof.from_dict(p) for p in data.get("capabilities", ())),
            pools=tuple(PoolState.from_dict(p) for p in data.get("pools", ())),
            project_limits={k: ProjectLimit.from_dict(v) for k, v in raw_limits.items()},
            active_holds=tuple(HoldRecord.from_dict(h) for h in data.get("active_holds", ())),
            protected_shares=tuple(ProtectedShare.from_dict(s) for s in data.get("protected_shares", ())),
        )


@dataclass(frozen=True)
class TokenBreakdown:
    input_tokens: int | None = None
    output_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    reasoning_tokens: int | None = None
    reported_total: int | None = None
    reasoning_included_in_output: bool = False
    cache_read_included_in_input: bool = False
    is_estimate: bool = False
    partial_coverage: bool = False

    def computed_total(self) -> int | None:
        if self.reported_total is not None:
            return self.reported_total
        if self.input_tokens is None or self.output_tokens is None:
            return None
        total = self.input_tokens + self.output_tokens
        if not self.cache_read_included_in_input and self.cache_read_tokens is not None:
            total += self.cache_read_tokens
        if self.cache_write_tokens is not None:
            total += self.cache_write_tokens
        if not self.reasoning_included_in_output and self.reasoning_tokens is not None:
            total += self.reasoning_tokens
        return total

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "reported_total": self.reported_total,
            "reasoning_included_in_output": self.reasoning_included_in_output,
            "cache_read_included_in_input": self.cache_read_included_in_input,
            "is_estimate": self.is_estimate,
            "partial_coverage": self.partial_coverage,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenBreakdown:
        return cls(
            input_tokens=_as_opt_int(data, "input_tokens"),
            output_tokens=_as_opt_int(data, "output_tokens"),
            cache_read_tokens=_as_opt_int(data, "cache_read_tokens"),
            cache_write_tokens=_as_opt_int(data, "cache_write_tokens"),
            reasoning_tokens=_as_opt_int(data, "reasoning_tokens"),
            reported_total=_as_opt_int(data, "reported_total"),
            reasoning_included_in_output=_as_bool(data, "reasoning_included_in_output", False),
            cache_read_included_in_input=_as_bool(data, "cache_read_included_in_input", False),
            is_estimate=_as_bool(data, "is_estimate", False),
            partial_coverage=_as_bool(data, "partial_coverage", False),
        )


@dataclass(frozen=True)
class CostBreakdown:
    funding_class: str
    amount_micros: int | None
    currency: str | None = "USD"
    tariff_revision: str | None = None
    hypothetical_api_equivalent_micros: int | None = None

    def __post_init__(self) -> None:
        if self.funding_class not in ALLOWED_FUNDING_CLASSES:
            raise ContractError(f"Unsupported funding_class {self.funding_class!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "funding_class": self.funding_class,
            "amount_micros": self.amount_micros,
            "currency": self.currency,
            "tariff_revision": self.tariff_revision,
            "hypothetical_api_equivalent_micros": self.hypothetical_api_equivalent_micros,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CostBreakdown:
        return cls(
            funding_class=_as_str(data, "funding_class"),
            amount_micros=_as_opt_int(data, "amount_micros"),
            currency=_as_opt_str(data, "currency"),
            tariff_revision=_as_opt_str(data, "tariff_revision"),
            hypothetical_api_equivalent_micros=_as_opt_int(data, "hypothetical_api_equivalent_micros"),
        )


@dataclass(frozen=True)
class LatencyBreakdown:
    first_response_ms: int | None = None
    execution_ms: int | None = None
    queue_ms: int | None = None
    end_to_end_ms: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "first_response_ms": self.first_response_ms,
            "execution_ms": self.execution_ms,
            "queue_ms": self.queue_ms,
            "end_to_end_ms": self.end_to_end_ms,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> LatencyBreakdown:
        return cls(
            first_response_ms=_as_opt_int(data, "first_response_ms"),
            execution_ms=_as_opt_int(data, "execution_ms"),
            queue_ms=_as_opt_int(data, "queue_ms"),
            end_to_end_ms=_as_opt_int(data, "end_to_end_ms"),
        )


@dataclass(frozen=True)
class UsageReceipt:
    receipt_id: str
    idempotency_key: str
    attempt_id: str
    provider_receipt_id: str | None
    project_id: str
    run_id: str
    work_unit_id: str
    parent_work_unit_id: str | None
    role: str
    task_class: str
    attribution_kind: str
    outcome: str
    identity: ExecutionIdentity
    pool_id: str
    hold_id: str | None
    tokens: TokenBreakdown
    cost: CostBreakdown
    latency: LatencyBreakdown
    observed_at: str
    source: str
    schema_version: str = CONTRACT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "receipt_id": self.receipt_id,
            "idempotency_key": self.idempotency_key,
            "attempt_id": self.attempt_id,
            "provider_receipt_id": self.provider_receipt_id,
            "project_id": self.project_id,
            "run_id": self.run_id,
            "work_unit_id": self.work_unit_id,
            "parent_work_unit_id": self.parent_work_unit_id,
            "role": self.role,
            "task_class": self.task_class,
            "attribution_kind": self.attribution_kind,
            "outcome": self.outcome,
            "identity": self.identity.to_dict(),
            "pool_id": self.pool_id,
            "hold_id": self.hold_id,
            "tokens": self.tokens.to_dict(),
            "cost": self.cost.to_dict(),
            "latency": self.latency.to_dict(),
            "observed_at": self.observed_at,
            "source": self.source,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, strict_write: bool = False) -> UsageReceipt:
        if strict_write:
            assert_write_schema_version(data)
        assert_no_sensitive_payload(data)
        raw_identity = data.get("identity")
        raw_tokens = data.get("tokens", {})
        raw_cost = data.get("cost")
        raw_latency = data.get("latency", {})
        if not isinstance(raw_identity, Mapping) or not isinstance(raw_cost, Mapping):
            raise ContractError("UsageReceipt requires identity and cost mappings")
        if not isinstance(raw_tokens, Mapping) or not isinstance(raw_latency, Mapping):
            raise ContractError("UsageReceipt tokens and latency must be mappings")
        attribution_kind = _as_str(data, "attribution_kind")
        outcome = _as_str(data, "outcome")
        if strict_write:
            if attribution_kind not in ALLOWED_ATTRIBUTION_KINDS:
                raise ContractError(f"Unsupported attribution_kind {attribution_kind!r}")
            if outcome not in ALLOWED_RECEIPT_OUTCOMES:
                raise ContractError(f"Unsupported receipt outcome {outcome!r}")
        return cls(
            schema_version=_as_str(data, "schema_version") if "schema_version" in data else "v0",
            receipt_id=_as_str(data, "receipt_id"),
            idempotency_key=_as_str(data, "idempotency_key"),
            attempt_id=_as_str(data, "attempt_id"),
            provider_receipt_id=_as_opt_str(data, "provider_receipt_id"),
            project_id=_as_str(data, "project_id"),
            run_id=_as_str(data, "run_id"),
            work_unit_id=_as_str(data, "work_unit_id"),
            parent_work_unit_id=_as_opt_str(data, "parent_work_unit_id"),
            role=_as_str(data, "role"),
            task_class=_as_str(data, "task_class"),
            attribution_kind=attribution_kind,
            outcome=outcome,
            identity=ExecutionIdentity.from_dict(raw_identity),
            pool_id=_as_str(data, "pool_id"),
            hold_id=_as_opt_str(data, "hold_id"),
            tokens=TokenBreakdown.from_dict(raw_tokens),
            cost=CostBreakdown.from_dict(raw_cost),
            latency=LatencyBreakdown.from_dict(raw_latency),
            observed_at=_as_str(data, "observed_at"),
            source=_as_str(data, "source"),
        )


@dataclass(frozen=True)
class TaskDescriptionV1:
    project_id: str
    job_id: str
    work_unit_id: str
    role: str
    domain: str
    task_class: str
    risk: str = "unknown"
    complexity: str = "unknown"
    uncertainty: str = "unknown"
    required_modalities: tuple[str, ...] = ()
    required_capabilities: tuple[str, ...] = ()
    required_skills: tuple[str, ...] = ()
    required_tools: tuple[str, ...] = ()
    offline_required: bool = False
    privacy_level: str = "local_only"
    language: str = "en"
    testability: str = "medium"
    blast_radius: str = "local"
    architecture_impact: str = "low"
    owner_module: str | None = None
    prior_owner_harness: str | None = None
    prior_owner_candidate_id: str | None = None
    prior_attempts: int = 0
    excluded_writers: tuple[str, ...] = ()
    excluded_families: tuple[str, ...] = ()
    independent_review_required: bool = False
    dependencies: tuple[str, ...] = ()
    remaining_work_units: tuple[dict[str, Any], ...] = ()
    metadata_contradictions: tuple[str, ...] = ()
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.risk not in ALLOWED_RISK_LEVELS:
            raise ContractError(f"Unsupported risk {self.risk!r}")
        if self.complexity not in ALLOWED_COMPLEXITY_LEVELS:
            raise ContractError(f"Unsupported complexity {self.complexity!r}")
        if self.uncertainty not in ALLOWED_COMPLEXITY_LEVELS:
            raise ContractError(f"Unsupported uncertainty {self.uncertainty!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "project_id": self.project_id,
            "job_id": self.job_id,
            "work_unit_id": self.work_unit_id,
            "role": self.role,
            "domain": self.domain,
            "task_class": self.task_class,
            "risk": self.risk,
            "complexity": self.complexity,
            "uncertainty": self.uncertainty,
            "required_modalities": list(self.required_modalities),
            "required_capabilities": list(self.required_capabilities),
            "required_skills": list(self.required_skills),
            "required_tools": list(self.required_tools),
            "offline_required": self.offline_required,
            "privacy_level": self.privacy_level,
            "language": self.language,
            "testability": self.testability,
            "blast_radius": self.blast_radius,
            "architecture_impact": self.architecture_impact,
            "owner_module": self.owner_module,
            "prior_owner_harness": self.prior_owner_harness,
            "prior_owner_candidate_id": self.prior_owner_candidate_id,
            "prior_attempts": self.prior_attempts,
            "excluded_writers": list(self.excluded_writers),
            "excluded_families": list(self.excluded_families),
            "independent_review_required": self.independent_review_required,
            "dependencies": list(self.dependencies),
            "remaining_work_units": [dict(u) for u in self.remaining_work_units],
            "metadata_contradictions": list(self.metadata_contradictions),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TaskDescriptionV1:
        assert_write_schema_version(data)
        assert_no_sensitive_payload(data)
        raw_rem = data.get("remaining_work_units", ())
        rem_items = tuple(dict(u) for u in raw_rem if isinstance(u, Mapping))
        return cls(
            schema_version=_as_str(data, "schema_version"),
            project_id=_as_str(data, "project_id"),
            job_id=_as_str(data, "job_id"),
            work_unit_id=_as_str(data, "work_unit_id"),
            role=_as_str(data, "role"),
            domain=_as_str(data, "domain"),
            task_class=_as_str(data, "task_class"),
            risk=_as_str(data, "risk") if "risk" in data else "unknown",
            complexity=_as_str(data, "complexity") if "complexity" in data else "unknown",
            uncertainty=_as_str(data, "uncertainty") if "uncertainty" in data else "unknown",
            required_modalities=_as_str_tuple(data, "required_modalities"),
            required_capabilities=_as_str_tuple(data, "required_capabilities"),
            required_skills=_as_str_tuple(data, "required_skills"),
            required_tools=_as_str_tuple(data, "required_tools"),
            offline_required=_as_bool(data, "offline_required", False),
            privacy_level=_as_str(data, "privacy_level") if "privacy_level" in data else "local_only",
            language=_as_str(data, "language") if "language" in data else "en",
            testability=_as_str(data, "testability") if "testability" in data else "medium",
            blast_radius=_as_str(data, "blast_radius") if "blast_radius" in data else "local",
            architecture_impact=_as_str(data, "architecture_impact") if "architecture_impact" in data else "low",
            owner_module=_as_opt_str(data, "owner_module"),
            prior_owner_harness=_as_opt_str(data, "prior_owner_harness"),
            prior_owner_candidate_id=_as_opt_str(data, "prior_owner_candidate_id"),
            prior_attempts=_as_int(data, "prior_attempts") if "prior_attempts" in data else 0,
            excluded_writers=_as_str_tuple(data, "excluded_writers"),
            excluded_families=_as_str_tuple(data, "excluded_families"),
            independent_review_required=_as_bool(data, "independent_review_required", False),
            dependencies=_as_str_tuple(data, "dependencies"),
            remaining_work_units=rem_items,
            metadata_contradictions=_as_str_tuple(data, "metadata_contradictions"),
        )


@dataclass(frozen=True)
class ProjectPolicyV1:
    policy_revision: str
    project_id: str
    permitted_candidates: tuple[str, ...] = ()
    permitted_providers: tuple[str, ...] = ()
    banned_candidates: tuple[str, ...] = ()
    banned_families: tuple[str, ...] = ()
    strict_pin: str | None = None
    ordered_preferences: tuple[str, ...] = ()
    quality_floor_by_risk: dict[str, str] = field(
        default_factory=lambda: {"low": "C", "medium": "B", "high": "A", "critical": "S", "unknown": "A"}
    )
    escalation_max_steps: int = 2
    wait_max_minutes: int = 30
    protected_share_ids: tuple[str, ...] = ()
    eval_budget_calls: int | None = 0
    eval_budget_tokens: int | None = 0
    min_evidence_samples: int = 5
    allow_experimental: bool = False
    switch_cost_weight: float = 0.15
    dedicated_roles: tuple[str, ...] = ()
    role_preferences: dict[str, tuple[str, ...]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.eval_budget_calls is not None and (
            isinstance(self.eval_budget_calls, bool) or self.eval_budget_calls < 0
        ):
            raise ContractError(f"eval_budget_calls must be a non-negative int or None, got {self.eval_budget_calls!r}")
        if self.eval_budget_tokens is not None and (
            isinstance(self.eval_budget_tokens, bool) or self.eval_budget_tokens < 0
        ):
            raise ContractError(
                f"eval_budget_tokens must be a non-negative int or None, got {self.eval_budget_tokens!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "policy_revision": self.policy_revision,
            "project_id": self.project_id,
            "permitted_candidates": list(self.permitted_candidates),
            "permitted_providers": list(self.permitted_providers),
            "banned_candidates": list(self.banned_candidates),
            "banned_families": list(self.banned_families),
            "strict_pin": self.strict_pin,
            "ordered_preferences": list(self.ordered_preferences),
            "quality_floor_by_risk": dict(sorted(self.quality_floor_by_risk.items())),
            "escalation_max_steps": self.escalation_max_steps,
            "wait_max_minutes": self.wait_max_minutes,
            "protected_share_ids": list(self.protected_share_ids),
            "eval_budget_calls": self.eval_budget_calls,
            "eval_budget_tokens": self.eval_budget_tokens,
            "min_evidence_samples": self.min_evidence_samples,
            "allow_experimental": self.allow_experimental,
            "switch_cost_weight": self.switch_cost_weight,
        }
        if self.dedicated_roles:
            payload["dedicated_roles"] = list(self.dedicated_roles)
        if self.role_preferences:
            payload["role_preferences"] = {
                role: list(prefs) for role, prefs in sorted(self.role_preferences.items())
            }
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ProjectPolicyV1:
        floors = _as_str_dict(data, "quality_floor_by_risk") if "quality_floor_by_risk" in data else {
            "low": "C",
            "medium": "B",
            "high": "A",
            "critical": "S",
            "unknown": "A",
        }
        return cls(
            policy_revision=_as_str(data, "policy_revision"),
            project_id=_as_str(data, "project_id"),
            permitted_candidates=_as_str_tuple(data, "permitted_candidates"),
            permitted_providers=_as_str_tuple(data, "permitted_providers"),
            banned_candidates=_as_str_tuple(data, "banned_candidates"),
            banned_families=_as_str_tuple(data, "banned_families"),
            strict_pin=_as_opt_str(data, "strict_pin"),
            ordered_preferences=_as_str_tuple(data, "ordered_preferences"),
            quality_floor_by_risk=floors,
            escalation_max_steps=_as_int(data, "escalation_max_steps") if "escalation_max_steps" in data else 2,
            wait_max_minutes=_as_int(data, "wait_max_minutes") if "wait_max_minutes" in data else 30,
            protected_share_ids=_as_str_tuple(data, "protected_share_ids"),
            eval_budget_calls=_as_opt_int(data, "eval_budget_calls") if "eval_budget_calls" in data else 0,
            eval_budget_tokens=_as_opt_int(data, "eval_budget_tokens") if "eval_budget_tokens" in data else 0,
            min_evidence_samples=_as_int(data, "min_evidence_samples") if "min_evidence_samples" in data else 5,
            allow_experimental=_as_bool(data, "allow_experimental", False),
            switch_cost_weight=_as_float(data, "switch_cost_weight") if "switch_cost_weight" in data else 0.15,
            dedicated_roles=_as_str_tuple(data, "dedicated_roles"),
            role_preferences=_as_str_tuple_dict(data, "role_preferences"),
        )


@dataclass(frozen=True)
class AlternativeOutcomeV1:
    candidate_id: str
    identity: ExecutionIdentity
    eligible: bool
    score: float | None = None
    rejection_reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "identity": self.identity.to_dict(),
            "eligible": self.eligible,
            "score": self.score,
            "rejection_reasons": list(self.rejection_reasons),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> AlternativeOutcomeV1:
        raw_identity = data.get("identity")
        if not isinstance(raw_identity, Mapping):
            raise ContractError("AlternativeOutcomeV1.identity must be a mapping")
        return cls(
            candidate_id=_as_str(data, "candidate_id"),
            identity=ExecutionIdentity.from_dict(raw_identity),
            eligible=_as_bool(data, "eligible"),
            score=_as_opt_float(data, "score"),
            rejection_reasons=_as_str_tuple(data, "rejection_reasons"),
        )


@dataclass(frozen=True)
class RouteDecisionV1:
    decision_id: str
    outcome: str
    policy_revision: str
    evidence_revision: str
    snapshot_revision: int
    selected_candidate_id: str | None
    selected_identity: ExecutionIdentity | None
    selected_pool_id: str | None
    predicted_quality_range: tuple[float, float] | None
    predicted_elapsed_ms: int | None
    predicted_tokens: int | None
    predicted_pool_draw: float | None
    alternatives: tuple[AlternativeOutcomeV1, ...]
    escalation_conditions: tuple[str, ...]
    tie_break: str
    reason: str
    earliest_retry_at: str | None
    expires_at: str
    experiment_assignment: dict[str, Any] | None = None
    shadow_decision: dict[str, Any] | None = None
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.outcome not in ALLOWED_DECISION_OUTCOMES:
            raise ContractError(f"Unsupported decision outcome {self.outcome!r}")
        if self.predicted_quality_range is not None:
            if len(self.predicted_quality_range) != 2:
                raise ContractError("predicted_quality_range must be a 2-element sequence")
            lo = _to_finite_float(self.predicted_quality_range[0], "predicted_quality_range[0]")
            hi = _to_finite_float(self.predicted_quality_range[1], "predicted_quality_range[1]")
            object.__setattr__(self, "predicted_quality_range", (lo, hi))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "decision_id": self.decision_id,
            "outcome": self.outcome,
            "policy_revision": self.policy_revision,
            "evidence_revision": self.evidence_revision,
            "snapshot_revision": self.snapshot_revision,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_identity": self.selected_identity.to_dict() if self.selected_identity else None,
            "selected_pool_id": self.selected_pool_id,
            "predicted_quality_range": list(self.predicted_quality_range) if self.predicted_quality_range else None,
            "predicted_elapsed_ms": self.predicted_elapsed_ms,
            "predicted_tokens": self.predicted_tokens,
            "predicted_pool_draw": self.predicted_pool_draw,
            "alternatives": [a.to_dict() for a in self.alternatives],
            "escalation_conditions": list(self.escalation_conditions),
            "tie_break": self.tie_break,
            "reason": self.reason,
            "earliest_retry_at": self.earliest_retry_at,
            "expires_at": self.expires_at,
            "experiment_assignment": dict(self.experiment_assignment) if self.experiment_assignment else None,
            "shadow_decision": dict(self.shadow_decision) if self.shadow_decision else None,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RouteDecisionV1:
        raw_identity = data.get("selected_identity")
        raw_range = data.get("predicted_quality_range")
        q_range: tuple[float, float] | None = None
        if raw_range is not None:
            if not isinstance(raw_range, Sequence) or isinstance(raw_range, (str, bytes)) or len(raw_range) != 2:
                raise ContractError("predicted_quality_range must be a 2-element sequence or null")
            q_range = (
                _to_finite_float(raw_range[0], "predicted_quality_range[0]"),
                _to_finite_float(raw_range[1], "predicted_quality_range[1]"),
            )
        raw_exp = data.get("experiment_assignment")
        raw_shadow = data.get("shadow_decision")
        return cls(
            schema_version=_as_str(data, "schema_version") if "schema_version" in data else CONTRACT_VERSION,
            decision_id=_as_str(data, "decision_id"),
            outcome=_as_str(data, "outcome"),
            policy_revision=_as_str(data, "policy_revision"),
            evidence_revision=_as_str(data, "evidence_revision"),
            snapshot_revision=_as_int(data, "snapshot_revision"),
            selected_candidate_id=_as_opt_str(data, "selected_candidate_id"),
            selected_identity=ExecutionIdentity.from_dict(raw_identity) if isinstance(raw_identity, Mapping) else None,
            selected_pool_id=_as_opt_str(data, "selected_pool_id"),
            predicted_quality_range=q_range,
            predicted_elapsed_ms=_as_opt_int(data, "predicted_elapsed_ms"),
            predicted_tokens=_as_opt_int(data, "predicted_tokens"),
            predicted_pool_draw=_as_opt_float(data, "predicted_pool_draw"),
            alternatives=tuple(AlternativeOutcomeV1.from_dict(a) for a in data.get("alternatives", ())),
            escalation_conditions=_as_str_tuple(data, "escalation_conditions"),
            tie_break=_as_str(data, "tie_break"),
            reason=_as_str(data, "reason"),
            earliest_retry_at=_as_opt_str(data, "earliest_retry_at"),
            expires_at=_as_str(data, "expires_at"),
            experiment_assignment=dict(raw_exp) if isinstance(raw_exp, Mapping) else None,
            shadow_decision=dict(raw_shadow) if isinstance(raw_shadow, Mapping) else None,
        )
