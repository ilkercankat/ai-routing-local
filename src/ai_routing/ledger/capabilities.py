from __future__ import annotations

import datetime
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_CAPABILITIES,
    ALLOWED_CAPABILITY_MODES,
    ALLOWED_LIFECYCLES,
    CapabilityProof,
    CatalogCandidate,
    ContractError,
    ExecutionIdentity,
    SnapshotV1,
    UsageReceipt,
    assert_no_sensitive_payload,
    assert_write_schema_version,
    canonical_payload_hash,
)
from ai_routing.ledger.store import LedgerStore, StoredCandidateVersion

DIMENSION_REQUESTED_ALIAS = "requested_alias"
DIMENSION_RESOLVED_RELEASE = "resolved_release"
DIMENSION_CLI_VERSION = "cli_version"
DIMENSION_SKILL_REVISIONS = "skill_revisions"
DIMENSION_EFFORT = "effort"
DIMENSION_PROMPT_REVISION = "prompt_revision"
DIMENSION_PERMISSION_PROFILE = "permission_profile"
DIMENSION_TOOLS = "tools"

CAPABILITY_DEPENDENCIES: dict[str, frozenset[str]] = {
    "image": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION}),
    "native_audio": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION}),
    "temporal_video": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION}),
    "transcript": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION}),
    "youtube_access": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION, DIMENSION_PERMISSION_PROFILE}),
    "browser": frozenset({DIMENSION_RESOLVED_RELEASE, DIMENSION_CLI_VERSION, DIMENSION_PERMISSION_PROFILE}),
    "computer_use": frozenset({
        DIMENSION_RESOLVED_RELEASE,
        DIMENSION_CLI_VERSION,
        DIMENSION_EFFORT,
        DIMENSION_PROMPT_REVISION,
        DIMENSION_PERMISSION_PROFILE,
    }),
    "structured_output": frozenset({
        DIMENSION_RESOLVED_RELEASE,
        DIMENSION_CLI_VERSION,
        DIMENSION_EFFORT,
        DIMENSION_PROMPT_REVISION,
    }),
    "offline_isolation": frozenset({DIMENSION_CLI_VERSION, DIMENSION_PERMISSION_PROFILE}),
    "repo_writes": frozenset({DIMENSION_CLI_VERSION, DIMENSION_PERMISSION_PROFILE}),
    "skill_expansion": frozenset({
        DIMENSION_RESOLVED_RELEASE,
        DIMENSION_CLI_VERSION,
        DIMENSION_SKILL_REVISIONS,
        DIMENSION_PROMPT_REVISION,
        DIMENSION_PERMISSION_PROFILE,
    }),
    "planning_e2e": frozenset({
        DIMENSION_RESOLVED_RELEASE,
        DIMENSION_CLI_VERSION,
        DIMENSION_SKILL_REVISIONS,
        DIMENSION_EFFORT,
        DIMENSION_PROMPT_REVISION,
    }),
    "text_coding": frozenset({
        DIMENSION_RESOLVED_RELEASE,
        DIMENSION_CLI_VERSION,
        DIMENSION_SKILL_REVISIONS,
        DIMENSION_EFFORT,
        DIMENSION_PROMPT_REVISION,
    }),
}


DIAGNOSTIC_CAPABILITIES: tuple[str, ...] = ("repo_writes", "planning_e2e", "offline_isolation")
_NO_TOOL_PERMISSION_PROFILES: frozenset[str] = frozenset({"denied", "none", "forbidden", "no-tools", "no_tools"})


@dataclass(frozen=True)
class MissingProofDiagnostic:
    candidate_id: str
    role: str
    missing_capabilities: tuple[str, ...]


def _has_valid_capability_proof(
    candidate: CatalogCandidate,
    capability: str,
    proofs: Sequence[CapabilityProof],
    now_dt: datetime.datetime,
) -> bool:
    for proof in proofs:
        if proof.candidate_id != candidate.candidate_id or proof.capability != capability:
            continue
        if proof.invalidated or proof.outcome != "pass":
            continue
        if _mismatched_dependent_dimensions(proof, candidate.identity):
            continue
        if proof.expires_at is not None and parse_utc(proof.expires_at) <= now_dt:
            continue
        if proof.mode == "tool_assisted":
            perm = candidate.identity.permission_profile.strip().lower()
            if not candidate.identity.tools or perm in _NO_TOOL_PERMISSION_PROFILES:
                continue
        return True
    return False


def diagnose_missing_capability_proofs(
    snapshot: SnapshotV1,
    *,
    capabilities: Sequence[str] = DIAGNOSTIC_CAPABILITIES,
    now: datetime.datetime | str | None = None,
) -> tuple[MissingProofDiagnostic, ...]:
    if now is None:
        now_dt = parse_utc(snapshot.generated_at)
    elif isinstance(now, str):
        now_dt = parse_utc(now)
    else:
        now_dt = now.astimezone(datetime.UTC) if now.tzinfo is not None else now.replace(tzinfo=datetime.UTC)

    diagnostics: list[MissingProofDiagnostic] = []
    for candidate in sorted(snapshot.candidates, key=lambda c: c.candidate_id):
        if not candidate.enabled:
            continue
        required = list(capabilities)
        for cap in candidate.mandatory_capabilities:
            if cap not in required:
                required.append(cap)
        missing = tuple(
            cap
            for cap in required
            if not _has_valid_capability_proof(candidate, cap, snapshot.capabilities, now_dt)
        )
        if missing:
            diagnostics.append(
                MissingProofDiagnostic(
                    candidate_id=candidate.candidate_id,
                    role=candidate.identity.role,
                    missing_capabilities=missing,
                )
            )
    return tuple(diagnostics)


class _UnsetType:
    pass


_UNSET = _UnsetType()


def dependent_dimensions(capability: str, mode: str) -> frozenset[str]:
    if capability not in ALLOWED_CAPABILITIES:
        raise ContractError(f"Unsupported capability {capability!r}")
    if mode not in ALLOWED_CAPABILITY_MODES:
        raise ContractError(f"Unsupported capability mode {mode!r}")
    deps = CAPABILITY_DEPENDENCIES[capability]
    if mode == "tool_assisted":
        return deps | frozenset({DIMENSION_CLI_VERSION, DIMENSION_PERMISSION_PROFILE})
    return deps


def compute_cohort_id(candidate_id: str, identity: ExecutionIdentity) -> str:
    seed = {
        "candidate_id": candidate_id,
        "provider": identity.provider,
        "model_family": identity.model_family,
        "requested_alias": identity.requested_alias,
        "resolved_release": identity.resolved_release,
        "harness": identity.harness,
        "cli_version": identity.cli_version,
        "effort": identity.effort,
    }
    return f"cohort-{canonical_payload_hash(seed)[:12]}"


@dataclass(frozen=True)
class CandidateVersion:
    version_id: str
    candidate_id: str
    cohort_id: str
    version_seq: int
    identity: ExecutionIdentity
    lifecycle: str
    enabled: bool
    eligible_for_revert: bool
    source: str
    observed_at: str
    is_current: bool
    superseded_at: str | None = None
    changed_dimensions: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "candidate_id": self.candidate_id,
            "cohort_id": self.cohort_id,
            "version_seq": self.version_seq,
            "identity": self.identity.to_dict(),
            "lifecycle": self.lifecycle,
            "enabled": self.enabled,
            "eligible_for_revert": self.eligible_for_revert,
            "source": self.source,
            "observed_at": self.observed_at,
            "is_current": self.is_current,
            "superseded_at": self.superseded_at,
            "changed_dimensions": list(self.changed_dimensions),
        }

    @classmethod
    def from_stored(cls, stored: StoredCandidateVersion) -> CandidateVersion:
        return cls(
            version_id=stored.version_id,
            candidate_id=stored.candidate_id,
            cohort_id=stored.cohort_id,
            version_seq=stored.version_seq,
            identity=stored.identity,
            lifecycle=stored.lifecycle,
            enabled=stored.enabled,
            eligible_for_revert=stored.eligible_for_revert,
            source=stored.source,
            observed_at=stored.observed_at,
            is_current=stored.is_current,
            superseded_at=stored.superseded_at,
            changed_dimensions=stored.changed_dimensions,
        )


@dataclass(frozen=True)
class CapabilityEvaluation:
    candidate_id: str
    capability: str
    status: str
    mode: str | None
    required_mode: str | None
    proof: CapabilityProof | None
    reason: str
    evaluated_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "capability": self.capability,
            "status": self.status,
            "mode": self.mode,
            "required_mode": self.required_mode,
            "proof": self.proof.to_dict() if self.proof is not None else None,
            "reason": self.reason,
            "evaluated_at": self.evaluated_at,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CapabilityEvaluation:
        raw_proof = data.get("proof")
        return cls(
            candidate_id=str(data["candidate_id"]),
            capability=str(data["capability"]),
            status=str(data["status"]),
            mode=str(data["mode"]) if data.get("mode") is not None else None,
            required_mode=str(data["required_mode"]) if data.get("required_mode") is not None else None,
            proof=CapabilityProof.from_dict(raw_proof) if isinstance(raw_proof, Mapping) else None,
            reason=str(data["reason"]),
            evaluated_at=str(data["evaluated_at"]),
        )


@dataclass(frozen=True)
class ReleaseChangeResult:
    candidate_id: str
    changed: bool
    changed_dimensions: tuple[str, ...]
    alias_shifted: bool
    previous_version_id: str | None
    current_version_id: str
    previous_cohort_id: str | None
    current_cohort_id: str
    invalidated_proof_ids: tuple[str, ...]
    preserved_valid_proof_ids: tuple[str, ...]
    probes_launched: int
    snapshot_revision: int
    candidate: CatalogCandidate

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "changed": self.changed,
            "changed_dimensions": list(self.changed_dimensions),
            "alias_shifted": self.alias_shifted,
            "previous_version_id": self.previous_version_id,
            "current_version_id": self.current_version_id,
            "previous_cohort_id": self.previous_cohort_id,
            "current_cohort_id": self.current_cohort_id,
            "invalidated_proof_ids": list(self.invalidated_proof_ids),
            "preserved_valid_proof_ids": list(self.preserved_valid_proof_ids),
            "probes_launched": self.probes_launched,
            "snapshot_revision": self.snapshot_revision,
            "candidate": self.candidate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ReleaseChangeResult:
        raw_cand = data.get("candidate")
        if not isinstance(raw_cand, Mapping):
            raise ContractError("ReleaseChangeResult.candidate must be a mapping")
        return cls(
            candidate_id=str(data["candidate_id"]),
            changed=bool(data["changed"]),
            changed_dimensions=tuple(str(x) for x in data.get("changed_dimensions", ())),
            alias_shifted=bool(data["alias_shifted"]),
            previous_version_id=(
                str(data["previous_version_id"]) if data.get("previous_version_id") is not None else None
            ),
            current_version_id=str(data["current_version_id"]),
            previous_cohort_id=(
                str(data["previous_cohort_id"]) if data.get("previous_cohort_id") is not None else None
            ),
            current_cohort_id=str(data["current_cohort_id"]),
            invalidated_proof_ids=tuple(str(x) for x in data.get("invalidated_proof_ids", ())),
            preserved_valid_proof_ids=tuple(str(x) for x in data.get("preserved_valid_proof_ids", ())),
            probes_launched=int(data["probes_launched"]),
            snapshot_revision=int(data["snapshot_revision"]),
            candidate=CatalogCandidate.from_dict(raw_cand),
        )


@dataclass(frozen=True)
class RevertVersionResult:
    candidate_id: str
    reverted_from_version_id: str
    reverted_to_version_id: str
    restored_cohort_id: str
    restored_proof_ids: tuple[str, ...]
    invalidated_proof_ids: tuple[str, ...]
    snapshot_revision: int
    candidate: CatalogCandidate

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "reverted_from_version_id": self.reverted_from_version_id,
            "reverted_to_version_id": self.reverted_to_version_id,
            "restored_cohort_id": self.restored_cohort_id,
            "restored_proof_ids": list(self.restored_proof_ids),
            "invalidated_proof_ids": list(self.invalidated_proof_ids),
            "snapshot_revision": self.snapshot_revision,
            "candidate": self.candidate.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RevertVersionResult:
        raw_cand = data.get("candidate")
        if not isinstance(raw_cand, Mapping):
            raise ContractError("RevertVersionResult.candidate must be a mapping")
        return cls(
            candidate_id=str(data["candidate_id"]),
            reverted_from_version_id=str(data["reverted_from_version_id"]),
            reverted_to_version_id=str(data["reverted_to_version_id"]),
            restored_cohort_id=str(data["restored_cohort_id"]),
            restored_proof_ids=tuple(str(x) for x in data.get("restored_proof_ids", ())),
            invalidated_proof_ids=tuple(str(x) for x in data.get("invalidated_proof_ids", ())),
            snapshot_revision=int(data["snapshot_revision"]),
            candidate=CatalogCandidate.from_dict(raw_cand),
        )


@dataclass(frozen=True)
class VersionStatistics:
    version_id: str
    candidate_id: str
    cohort_id: str
    resolved_release: str | None
    cli_version: str | None
    effort: str
    permission_profile: str
    prompt_revision: str | None
    skill_revisions: dict[str, str]
    is_current: bool
    eligible_for_revert: bool
    total_proofs: int
    pass_proofs: int
    fail_proofs: int
    unknown_proofs: int
    invalidated_proofs: int
    capabilities_verified: tuple[str, ...]
    receipt_count: int
    accepted_receipt_count: int
    total_tokens: int | None
    mean_end_to_end_ms: float | None
    unknown_token_receipt_count: int = 0
    partial_tokens_sum: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "version_id": self.version_id,
            "candidate_id": self.candidate_id,
            "cohort_id": self.cohort_id,
            "resolved_release": self.resolved_release,
            "cli_version": self.cli_version,
            "effort": self.effort,
            "permission_profile": self.permission_profile,
            "prompt_revision": self.prompt_revision,
            "skill_revisions": dict(sorted(self.skill_revisions.items())),
            "is_current": self.is_current,
            "eligible_for_revert": self.eligible_for_revert,
            "total_proofs": self.total_proofs,
            "pass_proofs": self.pass_proofs,
            "fail_proofs": self.fail_proofs,
            "unknown_proofs": self.unknown_proofs,
            "invalidated_proofs": self.invalidated_proofs,
            "capabilities_verified": list(self.capabilities_verified),
            "receipt_count": self.receipt_count,
            "accepted_receipt_count": self.accepted_receipt_count,
            "total_tokens": self.total_tokens,
            "mean_end_to_end_ms": self.mean_end_to_end_ms,
            "unknown_token_receipt_count": self.unknown_token_receipt_count,
            "partial_tokens_sum": self.partial_tokens_sum,
        }


def _opt_str_field(data: Mapping[str, Any], key: str) -> str | None:
    if key not in data or data[key] is None:
        return None
    val = data[key]
    if not isinstance(val, str) or not val.strip():
        raise ContractError(f"Expected non-empty string for {key!r}")
    return val


def _unset_or_opt_str_field(data: Mapping[str, Any], key: str) -> str | None | _UnsetType:
    if key not in data:
        return _UNSET
    val = data[key]
    if val is None:
        return None
    if not isinstance(val, str):
        raise ContractError(f"Expected string or null for {key!r}")
    return val


def _opt_str_dict_field(data: Mapping[str, Any], key: str) -> dict[str, str] | None:
    if key not in data or data[key] is None:
        return None
    raw = data[key]
    if not isinstance(raw, Mapping):
        raise ContractError(f"Expected str->str mapping for {key!r}")
    out: dict[str, str] = {}
    for k, v in raw.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ContractError(f"Expected str->str mapping for {key!r}")
        out[k] = v
    return out


def _opt_str_tuple_field(data: Mapping[str, Any], key: str) -> tuple[str, ...] | None:
    if key not in data or data[key] is None:
        return None
    raw = data[key]
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ContractError(f"Expected string list for {key!r}")
    out: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ContractError(f"Expected string items in {key!r}")
        out.append(item)
    return tuple(out)


def _skills_mismatch(proof: CapabilityProof, identity: ExecutionIdentity) -> bool:
    if proof.capability == "skill_expansion":
        return dict(proof.skill_revisions) != dict(identity.skill_revisions)
    if not proof.skill_revisions:
        return False
    return any(identity.skill_revisions.get(skill) != rev for skill, rev in proof.skill_revisions.items())


def mismatched_dependent_dimensions(
    proof: CapabilityProof,
    identity: ExecutionIdentity,
) -> tuple[str, ...]:
    mismatched: list[str] = []
    if proof.harness != identity.harness:
        mismatched.append("harness")
    if proof.model_family != identity.model_family:
        mismatched.append("model_family")
    deps = dependent_dimensions(proof.capability, proof.mode)
    if DIMENSION_RESOLVED_RELEASE in deps and proof.resolved_release != identity.resolved_release:
        mismatched.append(DIMENSION_RESOLVED_RELEASE)
    if DIMENSION_CLI_VERSION in deps and proof.cli_version != identity.cli_version:
        mismatched.append(DIMENSION_CLI_VERSION)
    if DIMENSION_EFFORT in deps and proof.effort != identity.effort:
        mismatched.append(DIMENSION_EFFORT)
    if DIMENSION_PERMISSION_PROFILE in deps and proof.permission_profile != identity.permission_profile:
        mismatched.append(DIMENSION_PERMISSION_PROFILE)
    if DIMENSION_PROMPT_REVISION in deps and proof.prompt_revision != identity.prompt_revision:
        mismatched.append(DIMENSION_PROMPT_REVISION)
    if DIMENSION_SKILL_REVISIONS in deps and _skills_mismatch(proof, identity):
        mismatched.append(DIMENSION_SKILL_REVISIONS)
    return tuple(mismatched)


_mismatched_dependent_dimensions = mismatched_dependent_dimensions


def _proof_affected_by_change(
    proof: CapabilityProof,
    new_identity: ExecutionIdentity,
    changed_dimensions: Sequence[str],
) -> tuple[str, ...]:
    mismatches = mismatched_dependent_dimensions(proof, new_identity)
    return tuple(dim for dim in changed_dimensions if dim in mismatches)


def _diff_identities(old: ExecutionIdentity, new: ExecutionIdentity) -> tuple[str, ...]:
    changed = [key for key in ("provider", "model_family", "harness", "role") if getattr(old, key) != getattr(new, key)]
    if old.requested_alias != new.requested_alias:
        changed.append(DIMENSION_REQUESTED_ALIAS)
    if old.resolved_release != new.resolved_release:
        changed.append(DIMENSION_RESOLVED_RELEASE)
    if old.cli_version != new.cli_version:
        changed.append(DIMENSION_CLI_VERSION)
    if old.effort != new.effort:
        changed.append(DIMENSION_EFFORT)
    if old.permission_profile != new.permission_profile:
        changed.append(DIMENSION_PERMISSION_PROFILE)
    if dict(old.skill_revisions) != dict(new.skill_revisions):
        changed.append(DIMENSION_SKILL_REVISIONS)
    if old.prompt_revision != new.prompt_revision:
        changed.append(DIMENSION_PROMPT_REVISION)
    if tuple(old.tools) != tuple(new.tools):
        changed.append(DIMENSION_TOOLS)
    return tuple(changed)


def _proof_matches_version(proof: CapabilityProof, identity: ExecutionIdentity) -> bool:
    if proof.harness != identity.harness or proof.model_family != identity.model_family:
        return False
    if proof.resolved_release != identity.resolved_release:
        return False
    if proof.cli_version != identity.cli_version:
        return False
    if proof.effort != identity.effort:
        return False
    if proof.permission_profile != identity.permission_profile:
        return False
    if proof.prompt_revision != identity.prompt_revision:
        return False
    return not _skills_mismatch(proof, identity)


def _receipt_matches_version(receipt: UsageReceipt, identity: ExecutionIdentity) -> bool:
    ri = receipt.identity
    return (
        ri.provider == identity.provider
        and ri.model_family == identity.model_family
        and ri.requested_alias == identity.requested_alias
        and ri.resolved_release == identity.resolved_release
        and ri.harness == identity.harness
        and ri.cli_version == identity.cli_version
        and ri.effort == identity.effort
        and ri.permission_profile == identity.permission_profile
        and ri.prompt_revision == identity.prompt_revision
        and dict(ri.skill_revisions) == dict(identity.skill_revisions)
    )


class CapabilityRegistry:
    def __init__(self, store: LedgerStore, *, clock: Clock | None = None) -> None:
        self._store = store
        self._clock: Clock = clock if clock is not None else SystemClock()

    def _baseline_version_for(self, candidate: CatalogCandidate, observed_at: str) -> StoredCandidateVersion:
        eligible = candidate.enabled and candidate.lifecycle not in {"retired", "deprecated"}
        return StoredCandidateVersion(
            version_id=f"{candidate.candidate_id}@v1",
            candidate_id=candidate.candidate_id,
            cohort_id=compute_cohort_id(candidate.candidate_id, candidate.identity),
            version_seq=1,
            identity=candidate.identity,
            lifecycle=candidate.lifecycle,
            enabled=candidate.enabled,
            eligible_for_revert=eligible,
            source="catalog_initial",
            observed_at=observed_at,
            is_current=True,
            superseded_at=None,
            changed_dimensions=(),
        )

    def record_evidence(
        self,
        proof: CapabilityProof | Mapping[str, Any] | None = None,
        *,
        candidate_id: str | None = None,
        capability: str | None = None,
        mode: str = "direct",
        outcome: str = "pass",
        fixture_id: str | None = None,
        scope: str | None = None,
        verified_at: str | None = None,
        expires_at: str | None = None,
        proof_id: str | None = None,
        cli_version: str | None | _UnsetType = _UNSET,
        resolved_release: str | None | _UnsetType = _UNSET,
        effort: str | None = None,
        permission_profile: str | None = None,
        skill_revisions: Mapping[str, str] | None = None,
        prompt_revision: str | None | _UnsetType = _UNSET,
        actor: str = "service",
    ) -> CapabilityProof:
        with self._store.atomic_write():
            now_iso = self._clock.now_iso()
            if proof is not None:
                if isinstance(proof, Mapping):
                    if "schema_version" in proof:
                        assert_write_schema_version(proof)
                    assert_no_sensitive_payload(proof)
                    parsed = CapabilityProof.from_dict(proof)
                else:
                    assert_no_sensitive_payload(proof.to_dict())
                    parsed = proof
                normalized = CapabilityProof(
                    proof_id=parsed.proof_id,
                    candidate_id=parsed.candidate_id,
                    capability=parsed.capability,
                    mode=parsed.mode,
                    outcome=parsed.outcome,
                    fixture_id=parsed.fixture_id,
                    scope=parsed.scope,
                    verified_at=format_utc(parse_utc(parsed.verified_at)),
                    expires_at=format_utc(parse_utc(parsed.expires_at)) if parsed.expires_at is not None else None,
                    harness=parsed.harness,
                    cli_version=parsed.cli_version,
                    model_family=parsed.model_family,
                    resolved_release=parsed.resolved_release,
                    effort=parsed.effort,
                    permission_profile=parsed.permission_profile,
                    skill_revisions=dict(parsed.skill_revisions),
                    prompt_revision=parsed.prompt_revision,
                    invalidated=parsed.invalidated,
                    invalidation_reason=parsed.invalidation_reason,
                )
                saved, _rev = self._store.record_capability_proof(
                    normalized,
                    recorded_at=now_iso,
                    actor=actor,
                )
                return saved

            if not candidate_id or not capability or not fixture_id or not scope:
                raise ContractError(
                    "candidate_id, capability, fixture_id, and scope are required when proof object is not supplied"
                )
            candidate = self._store.get_candidate(candidate_id)
            if candidate is None:
                raise ContractError(f"Unknown candidate {candidate_id!r}")

            ident = candidate.identity
            eff_verified = format_utc(parse_utc(verified_at)) if verified_at is not None else now_iso
            eff_expires = format_utc(parse_utc(expires_at)) if expires_at is not None else None
            eff_cli = ident.cli_version if isinstance(cli_version, _UnsetType) else cli_version
            eff_release = ident.resolved_release if isinstance(resolved_release, _UnsetType) else resolved_release
            eff_effort = ident.effort if effort is None else effort
            eff_perm = ident.permission_profile if permission_profile is None else permission_profile
            eff_skills = dict(ident.skill_revisions) if skill_revisions is None else dict(skill_revisions)
            eff_prompt = ident.prompt_revision if isinstance(prompt_revision, _UnsetType) else prompt_revision

            eff_proof_id = proof_id
            if eff_proof_id is None:
                seed = {
                    "candidate_id": candidate_id,
                    "capability": capability,
                    "mode": mode,
                    "outcome": outcome,
                    "fixture_id": fixture_id,
                    "scope": scope,
                    "verified_at": eff_verified,
                    "expires_at": eff_expires,
                    "cli_version": eff_cli,
                    "resolved_release": eff_release,
                    "effort": eff_effort,
                    "permission_profile": eff_perm,
                    "skill_revisions": dict(sorted(eff_skills.items())),
                    "prompt_revision": eff_prompt,
                }
                eff_proof_id = f"proof-{canonical_payload_hash(seed)[:16]}"

            built = CapabilityProof(
                proof_id=eff_proof_id,
                candidate_id=candidate_id,
                capability=capability,
                mode=mode,
                outcome=outcome,
                fixture_id=fixture_id,
                scope=scope,
                verified_at=eff_verified,
                expires_at=eff_expires,
                harness=ident.harness,
                cli_version=eff_cli,
                model_family=ident.model_family,
                resolved_release=eff_release,
                effort=eff_effort,
                permission_profile=eff_perm,
                skill_revisions=eff_skills,
                prompt_revision=eff_prompt,
                invalidated=False,
                invalidation_reason=None,
            )
            assert_no_sensitive_payload(built.to_dict())
            saved, _rev = self._store.record_capability_proof(
                built,
                recorded_at=now_iso,
                actor=actor,
            )
            return saved

    def discover_release_change(
        self,
        candidate_id: str,
        *,
        requested_alias: str | None = None,
        resolved_release: str | None | _UnsetType = _UNSET,
        cli_version: str | None | _UnsetType = _UNSET,
        effort: str | None = None,
        permission_profile: str | None = None,
        skill_revisions: Mapping[str, str] | None = None,
        prompt_revision: str | None | _UnsetType = _UNSET,
        tools: Sequence[str] | None = None,
        lifecycle: str | None = None,
        source: str = "catalog_discovery",
        actor: str = "operator",
    ) -> ReleaseChangeResult:
        with self._store.atomic_write():
            candidate = self._store.get_candidate(candidate_id)
            if candidate is None:
                raise ContractError(f"Unknown candidate {candidate_id!r}")
            if lifecycle is not None and lifecycle not in ALLOWED_LIFECYCLES:
                raise ContractError(f"Unsupported lifecycle {lifecycle!r}")

            old_ident = candidate.identity
            new_ident = ExecutionIdentity(
                provider=old_ident.provider,
                model_family=old_ident.model_family,
                requested_alias=old_ident.requested_alias if requested_alias is None else requested_alias,
                resolved_release=(
                    old_ident.resolved_release if isinstance(resolved_release, _UnsetType) else resolved_release
                ),
                harness=old_ident.harness,
                cli_version=old_ident.cli_version if isinstance(cli_version, _UnsetType) else cli_version,
                effort=old_ident.effort if effort is None else effort,
                role=old_ident.role,
                tools=old_ident.tools if tools is None else tuple(tools),
                permission_profile=(
                    old_ident.permission_profile if permission_profile is None else permission_profile
                ),
                skill_revisions=(
                    dict(old_ident.skill_revisions) if skill_revisions is None else dict(skill_revisions)
                ),
                prompt_revision=(
                    old_ident.prompt_revision if isinstance(prompt_revision, _UnsetType) else prompt_revision
                ),
            )
            assert_no_sensitive_payload(new_ident.to_dict())

            if lifecycle is None:
                shifted = (old_ident.requested_alias, old_ident.resolved_release) != (
                    new_ident.requested_alias, new_ident.resolved_release
                )
                lifecycle = "discovered" if shifted else candidate.lifecycle
            return self._transition(
                candidate, replace(candidate, identity=new_ident, lifecycle=lifecycle),
                source=source, actor=actor,
            )

    def apply_catalog_change(
        self, previous: CatalogCandidate, updated: CatalogCandidate, revision: int
    ) -> None:
        with self._store.atomic_write():
            self._transition(previous, updated, source="catalog_sync", actor="service", catalog_revision=revision)

    def _transition(
        self, candidate: CatalogCandidate, updated_candidate: CatalogCandidate, *,
        source: str, actor: str, catalog_revision: int | None = None,
    ) -> ReleaseChangeResult:
        candidate_id = candidate.candidate_id
        now_iso = self._clock.now_iso()
        new_ident = updated_candidate.identity
        changed_dims = _diff_identities(candidate.identity, new_ident)
        alias_shifted = (
            DIMENSION_REQUESTED_ALIAS in changed_dims or DIMENSION_RESOLVED_RELEASE in changed_dims
        )
        effective_lifecycle = updated_candidate.lifecycle
        existing_versions = self._store.list_candidate_versions(candidate_id)
        baseline_to_insert: StoredCandidateVersion | None = None
        if existing_versions:
            current_ver = next((v for v in existing_versions if v.is_current), existing_versions[-1])
            next_seq = max(v.version_seq for v in existing_versions) + 1
        else:
            current_ver = self._baseline_version_for(candidate, now_iso)
            baseline_to_insert = current_ver
            next_seq = 2

        if not changed_dims and effective_lifecycle == candidate.lifecycle and updated_candidate.enabled == candidate.enabled:
            valid_proof_ids = tuple(
                p.proof_id
                for p in self._store.list_capability_proofs(candidate_id=candidate_id)
                if not p.invalidated
            )
            return ReleaseChangeResult(
                candidate_id=candidate_id,
                changed=False,
                changed_dimensions=(),
                alias_shifted=False,
                previous_version_id=current_ver.version_id,
                current_version_id=current_ver.version_id,
                previous_cohort_id=current_ver.cohort_id,
                current_cohort_id=current_ver.cohort_id,
                invalidated_proof_ids=(),
                preserved_valid_proof_ids=valid_proof_ids,
                probes_launched=0,
                snapshot_revision=self._store.get_snapshot_revision(),
                candidate=candidate,
            )

        new_cohort_id = compute_cohort_id(candidate_id, new_ident)
        new_version = StoredCandidateVersion(
            version_id=f"{candidate_id}@v{next_seq}",
            candidate_id=candidate_id,
            cohort_id=new_cohort_id,
            version_seq=next_seq,
            identity=new_ident,
            lifecycle=effective_lifecycle,
            enabled=updated_candidate.enabled,
            eligible_for_revert=updated_candidate.enabled and effective_lifecycle not in {"retired", "deprecated"},
            source=source,
            observed_at=now_iso,
            is_current=True,
            superseded_at=None,
            changed_dimensions=changed_dims,
        )

        proofs = self._store.list_capability_proofs(candidate_id=candidate_id)
        proof_updates: list[tuple[str, bool, str | None]] = []
        invalidated_ids: list[str] = []
        preserved_ids: list[str] = []
        for proof in proofs:
            if proof.invalidated:
                continue
            affected = _proof_affected_by_change(proof, new_ident, changed_dims)
            if affected:
                reason = f"dimension_changed:{','.join(sorted(affected))}"
                proof_updates.append((proof.proof_id, True, reason))
                invalidated_ids.append(proof.proof_id)
            else:
                preserved_ids.append(proof.proof_id)

        next_rev = self._store.apply_candidate_version_transition(
            updated_candidate=updated_candidate,
            baseline_version=baseline_to_insert,
            catalog_revision=catalog_revision,
            new_version=new_version,
            proof_updates=proof_updates,
            event_type="release_change_discovered",
            event_detail={
                "source": source,
                "changed_dimensions": list(changed_dims),
                "alias_shifted": alias_shifted,
                "previous_version_id": current_ver.version_id,
                "current_version_id": new_version.version_id,
                "previous_cohort_id": current_ver.cohort_id,
                "current_cohort_id": new_version.cohort_id,
                "invalidated_count": len(invalidated_ids),
                "probes_launched": 0,
            },
            recorded_at=now_iso,
            actor=actor,
        )
        return ReleaseChangeResult(
            candidate_id=candidate_id,
            changed=True,
            changed_dimensions=changed_dims,
            alias_shifted=alias_shifted,
            previous_version_id=current_ver.version_id,
            current_version_id=new_version.version_id,
            previous_cohort_id=current_ver.cohort_id,
            current_cohort_id=new_version.cohort_id,
            invalidated_proof_ids=tuple(invalidated_ids),
            preserved_valid_proof_ids=tuple(preserved_ids),
            probes_launched=0,
            snapshot_revision=next_rev,
            candidate=updated_candidate,
        )

    def discover_catalog_changes(
        self,
        entries: Sequence[CatalogCandidate | Mapping[str, Any]],
        *,
        source: str = "catalog_discovery",
        actor: str = "operator",
    ) -> tuple[ReleaseChangeResult, ...]:
        with self._store.atomic_write():
            results: list[ReleaseChangeResult] = []
            for entry in entries:
                if isinstance(entry, CatalogCandidate):
                    ident = entry.identity
                    results.append(
                        self.discover_release_change(
                            entry.candidate_id,
                            requested_alias=ident.requested_alias,
                            resolved_release=ident.resolved_release,
                            cli_version=ident.cli_version,
                            effort=ident.effort,
                            permission_profile=ident.permission_profile,
                            skill_revisions=ident.skill_revisions,
                            prompt_revision=ident.prompt_revision,
                            tools=ident.tools,
                            lifecycle=entry.lifecycle,
                            source=source,
                            actor=actor,
                        )
                    )
                else:
                    results.append(self.discover_release_change_from_mapping(entry, source=source, actor=actor))
            return tuple(results)

    def discover_release_change_from_mapping(
        self,
        entry: Mapping[str, Any],
        *,
        source: str | None = None,
        actor: str | None = None,
    ) -> ReleaseChangeResult:
        assert_no_sensitive_payload(entry)
        raw_cid = entry.get("candidate_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ContractError("Expected non-empty string for 'candidate_id'")
        raw_ident = entry.get("identity")
        if raw_ident is not None and not isinstance(raw_ident, Mapping):
            raise ContractError("Expected mapping for 'identity'")
        fields: Mapping[str, Any] = raw_ident if isinstance(raw_ident, Mapping) else entry

        eff_source = source if source is not None else (_opt_str_field(entry, "source") or "catalog_discovery")
        eff_actor = actor if actor is not None else (_opt_str_field(entry, "actor") or "operator")
        return self.discover_release_change(
            raw_cid,
            requested_alias=_opt_str_field(fields, "requested_alias"),
            resolved_release=_unset_or_opt_str_field(fields, "resolved_release"),
            cli_version=_unset_or_opt_str_field(fields, "cli_version"),
            effort=_opt_str_field(fields, "effort"),
            permission_profile=_opt_str_field(fields, "permission_profile"),
            skill_revisions=_opt_str_dict_field(fields, "skill_revisions"),
            prompt_revision=_unset_or_opt_str_field(fields, "prompt_revision"),
            tools=_opt_str_tuple_field(fields, "tools"),
            lifecycle=_opt_str_field(entry, "lifecycle"),
            source=eff_source,
            actor=eff_actor,
        )

    def revert_candidate_version_from_mapping(
        self,
        payload: Mapping[str, Any],
    ) -> RevertVersionResult:
        assert_no_sensitive_payload(payload)
        raw_cid = payload.get("candidate_id")
        if not isinstance(raw_cid, str) or not raw_cid.strip():
            raise ContractError("Expected non-empty string for 'candidate_id'")
        return self.revert_candidate_version(
            raw_cid,
            target_version_id=_opt_str_field(payload, "target_version_id"),
            target_resolved_release=_opt_str_field(payload, "target_resolved_release"),
            target_cohort_id=_opt_str_field(payload, "target_cohort_id"),
            actor=_opt_str_field(payload, "actor") or "operator",
        )

    def revert_candidate_version(
        self,
        candidate_id: str,
        *,
        target_version_id: str | None = None,
        target_resolved_release: str | None = None,
        target_cohort_id: str | None = None,
        actor: str = "operator",
    ) -> RevertVersionResult:
        with self._store.atomic_write():
            candidate = self._store.get_candidate(candidate_id)
            if candidate is None:
                raise ContractError(f"Unknown candidate {candidate_id!r}")

            versions = self._store.list_candidate_versions(candidate_id)
            if not versions:
                raise ContractError(f"No observed version history available for candidate {candidate_id!r}")

            current_ver = next((v for v in versions if v.is_current), versions[-1])
            matches: list[StoredCandidateVersion] = []
            for ver in versions:
                if target_version_id is not None and ver.version_id != target_version_id:
                    continue
                if target_resolved_release is not None and ver.identity.resolved_release != target_resolved_release:
                    continue
                if target_cohort_id is not None and ver.cohort_id != target_cohort_id:
                    continue
                matches.append(ver)

            if target_version_id is None and target_resolved_release is None and target_cohort_id is None:
                matches = [
                    v
                    for v in versions
                    if v.version_id != current_ver.version_id
                    and v.eligible_for_revert
                    and v.enabled
                    and v.lifecycle not in {"retired", "deprecated"}
                ]

            if not matches:
                raise ContractError(
                    f"No previously observed version matches revert target for candidate {candidate_id!r}"
                )

            non_current = [v for v in matches if v.version_id != current_ver.version_id]
            target = non_current[-1] if non_current else matches[-1]
            if target.version_id == current_ver.version_id:
                raise ContractError(
                    f"Target version {target.version_id!r} is already active for candidate {candidate_id!r}"
                )
            if not target.eligible_for_revert or not target.enabled or target.lifecycle in {"retired", "deprecated"}:
                raise ContractError(
                    f"Observed version {target.version_id!r} is not eligible for revert"
                )

            now_iso = self._clock.now_iso()
            reverted_candidate = replace(
                candidate,
                identity=target.identity,
                lifecycle=target.lifecycle,
                enabled=target.enabled,
            )

            proofs = self._store.list_capability_proofs(candidate_id=candidate_id)
            proof_updates: list[tuple[str, bool, str | None]] = []
            restored_ids: list[str] = []
            invalidated_ids: list[str] = []
            for proof in proofs:
                mismatched = _mismatched_dependent_dimensions(proof, target.identity)
                if proof.invalidated:
                    reason = proof.invalidation_reason or ""
                    if reason.startswith(("dimension_changed:", "reverted_to:")) and not mismatched:
                        proof_updates.append((proof.proof_id, False, None))
                        restored_ids.append(proof.proof_id)
                elif mismatched:
                    proof_updates.append((proof.proof_id, True, f"reverted_to:{target.version_id}"))
                    invalidated_ids.append(proof.proof_id)

            next_rev = self._store.apply_candidate_version_transition(
                updated_candidate=reverted_candidate,
                activate_version_id=target.version_id,
                proof_updates=proof_updates,
                event_type="candidate_version_reverted",
                event_detail={
                    "reverted_from_version_id": current_ver.version_id,
                    "reverted_to_version_id": target.version_id,
                    "restored_cohort_id": target.cohort_id,
                    "restored_proof_count": len(restored_ids),
                    "invalidated_proof_count": len(invalidated_ids),
                },
                recorded_at=now_iso,
                actor=actor,
            )
            return RevertVersionResult(
                candidate_id=candidate_id,
                reverted_from_version_id=current_ver.version_id,
                reverted_to_version_id=target.version_id,
                restored_cohort_id=target.cohort_id,
                restored_proof_ids=tuple(restored_ids),
                invalidated_proof_ids=tuple(invalidated_ids),
                snapshot_revision=next_rev,
                candidate=reverted_candidate,
            )

    def set_version_eligibility(
        self,
        candidate_id: str,
        version_id: str,
        *,
        eligible: bool,
        reason: str | None = None,
        actor: str = "operator",
    ) -> CandidateVersion:
        updated = self._store.set_candidate_version_eligibility(
            candidate_id,
            version_id,
            eligible_for_revert=eligible,
            reason=reason,
            recorded_at=self._clock.now_iso(),
            actor=actor,
        )
        return CandidateVersion.from_stored(updated)

    def list_candidate_versions(self, candidate_id: str) -> tuple[CandidateVersion, ...]:
        candidate = self._store.get_candidate(candidate_id)
        if candidate is None:
            raise ContractError(f"Unknown candidate {candidate_id!r}")
        stored = self._store.list_candidate_versions(candidate_id)
        if not stored:
            return (CandidateVersion.from_stored(self._baseline_version_for(candidate, self._clock.now_iso())),)
        return tuple(CandidateVersion.from_stored(v) for v in stored)

    def get_version_statistics(
        self,
        candidate_id: str,
        *,
        version_id: str | None = None,
    ) -> tuple[VersionStatistics, ...]:
        versions = self.list_candidate_versions(candidate_id)
        if version_id is not None:
            versions = tuple(v for v in versions if v.version_id == version_id)
            if not versions:
                raise ContractError(f"Unknown version {version_id!r} for candidate {candidate_id!r}")

        proofs = self._store.list_capability_proofs(candidate_id=candidate_id)
        receipts = self._store.list_receipts()

        now = self._clock.now()
        stats: list[VersionStatistics] = []
        for ver in versions:
            ver_proofs = [p for p in proofs if _proof_matches_version(p, ver.identity)]
            pass_count = sum(1 for p in ver_proofs if p.outcome == "pass")
            fail_count = sum(1 for p in ver_proofs if p.outcome == "fail")
            unknown_count = sum(1 for p in ver_proofs if p.outcome == "unknown")
            invalidated_count = sum(1 for p in ver_proofs if p.invalidated)
            verified_caps = tuple(sorted({
                p.capability for p in ver_proofs
                if p.outcome == "pass" and not p.invalidated
                and (p.expires_at is None or parse_utc(p.expires_at) > now)
            }))

            ver_receipts = [r for r in receipts if _receipt_matches_version(r, ver.identity)]
            accepted_count = sum(1 for r in ver_receipts if r.outcome == "accepted")
            receipt_totals = [r.tokens.computed_total() for r in ver_receipts]
            known_totals = [t for t in receipt_totals if t is not None]
            unknown_token_receipt_count = len(receipt_totals) - len(known_totals)
            if unknown_token_receipt_count == 0:
                total_tokens: int | None = sum(known_totals)
                partial_tokens_sum: int | None = None
            else:
                total_tokens = None
                partial_tokens_sum = sum(known_totals) if known_totals else None
            latencies = [r.latency.end_to_end_ms for r in ver_receipts if r.latency.end_to_end_ms is not None]
            mean_latency = (sum(latencies) / len(latencies)) if latencies else None

            stats.append(
                VersionStatistics(
                    version_id=ver.version_id,
                    candidate_id=ver.candidate_id,
                    cohort_id=ver.cohort_id,
                    resolved_release=ver.identity.resolved_release,
                    cli_version=ver.identity.cli_version,
                    effort=ver.identity.effort,
                    permission_profile=ver.identity.permission_profile,
                    prompt_revision=ver.identity.prompt_revision,
                    skill_revisions=dict(ver.identity.skill_revisions),
                    is_current=ver.is_current,
                    eligible_for_revert=ver.eligible_for_revert,
                    total_proofs=len(ver_proofs),
                    pass_proofs=pass_count,
                    fail_proofs=fail_count,
                    unknown_proofs=unknown_count,
                    invalidated_proofs=invalidated_count,
                    capabilities_verified=verified_caps,
                    receipt_count=len(ver_receipts),
                    accepted_receipt_count=accepted_count,
                    total_tokens=total_tokens,
                    mean_end_to_end_ms=mean_latency,
                    unknown_token_receipt_count=unknown_token_receipt_count,
                    partial_tokens_sum=partial_tokens_sum,
                )
            )
        return tuple(stats)

    def evaluate_capability(
        self,
        candidate_id: str,
        capability: str,
        *,
        now: datetime.datetime | str | None = None,
        required_mode: str | None = None,
    ) -> CapabilityEvaluation:
        if capability not in ALLOWED_CAPABILITIES:
            raise ContractError(f"Unsupported capability {capability!r}")
        if required_mode is not None and required_mode not in ALLOWED_CAPABILITY_MODES:
            raise ContractError(f"Unsupported capability mode {required_mode!r}")

        candidate = self._store.get_candidate(candidate_id)
        if candidate is None:
            raise ContractError(f"Unknown candidate {candidate_id!r}")

        if now is None:
            now_dt = self._clock.now()
        elif isinstance(now, str):
            now_dt = parse_utc(now)
        else:
            now_dt = now.astimezone(datetime.UTC) if now.tzinfo is not None else now.replace(tzinfo=datetime.UTC)
        evaluated_at = format_utc(now_dt)

        all_proofs = self._store.list_capability_proofs(candidate_id=candidate_id, capability=capability)
        matching_mode = [p for p in all_proofs if required_mode is None or p.mode == required_mode]
        if not matching_mode:
            reason = f"no_evidence_for_mode:{required_mode}" if required_mode is not None else "no_evidence"
            return CapabilityEvaluation(
                candidate_id=candidate_id,
                capability=capability,
                status="unknown",
                mode=None,
                required_mode=required_mode,
                proof=None,
                reason=reason,
                evaluated_at=evaluated_at,
            )

        current_proofs: list[CapabilityProof] = []
        invalid_proofs: list[tuple[CapabilityProof, str]] = []
        for proof in matching_mode:
            if proof.invalidated:
                invalid_proofs.append((proof, proof.invalidation_reason or "invalidated"))
                continue
            mismatched = _mismatched_dependent_dimensions(proof, candidate.identity)
            if mismatched:
                invalid_proofs.append((proof, f"dimension_mismatch:{','.join(mismatched)}"))
                continue
            current_proofs.append(proof)

        if current_proofs:
            mode_order = (required_mode,) if required_mode is not None else ("direct", "tool_assisted")
            mode_results: list[CapabilityEvaluation] = []
            for m in mode_order:
                for_mode = [p for p in current_proofs if p.mode == m]
                if not for_mode:
                    continue
                latest = max(for_mode, key=lambda p: (parse_utc(p.verified_at), p.proof_id))
                if latest.expires_at is not None and parse_utc(latest.expires_at) <= now_dt:
                    mode_results.append(
                        CapabilityEvaluation(
                            candidate_id=candidate_id,
                            capability=capability,
                            status="expired",
                            mode=latest.mode,
                            required_mode=required_mode,
                            proof=latest,
                            reason=f"proof_expired:{latest.expires_at}",
                            evaluated_at=evaluated_at,
                        )
                    )
                elif latest.outcome == "pass":
                    mode_results.append(
                        CapabilityEvaluation(
                            candidate_id=candidate_id,
                            capability=capability,
                            status="verified",
                            mode=latest.mode,
                            required_mode=required_mode,
                            proof=latest,
                            reason="verified",
                            evaluated_at=evaluated_at,
                        )
                    )
                elif latest.outcome == "fail":
                    mode_results.append(
                        CapabilityEvaluation(
                            candidate_id=candidate_id,
                            capability=capability,
                            status="invalid",
                            mode=latest.mode,
                            required_mode=required_mode,
                            proof=latest,
                            reason="proof_failed",
                            evaluated_at=evaluated_at,
                        )
                    )
                else:
                    mode_results.append(
                        CapabilityEvaluation(
                            candidate_id=candidate_id,
                            capability=capability,
                            status="unknown",
                            mode=latest.mode,
                            required_mode=required_mode,
                            proof=latest,
                            reason="outcome_unknown",
                            evaluated_at=evaluated_at,
                        )
                    )

            for desired in ("verified", "expired", "invalid", "unknown"):
                for ev in mode_results:
                    if ev.status == desired:
                        return ev

        latest_invalid, invalid_reason = max(
            invalid_proofs,
            key=lambda item: (parse_utc(item[0].verified_at), item[0].proof_id),
        )
        return CapabilityEvaluation(
            candidate_id=candidate_id,
            capability=capability,
            status="invalid",
            mode=latest_invalid.mode,
            required_mode=required_mode,
            proof=latest_invalid,
            reason=invalid_reason,
            evaluated_at=evaluated_at,
        )
