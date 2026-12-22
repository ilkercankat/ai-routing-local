from __future__ import annotations

import datetime
import re
from dataclasses import dataclass

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import (
    CapabilityProof,
    CatalogCandidate,
    PoolState,
    ProjectPolicyV1,
    SnapshotV1,
    TaskDescriptionV1,
)
from ai_routing.ledger.capabilities import (
    DIMENSION_SKILL_REVISIONS,
    mismatched_dependent_dimensions,
)
from ai_routing.router.priors import (
    DEFAULT_QUALITY_FLOOR_BY_RISK,
    EFFORT_RANKS,
    FamilyPriors,
    is_flash_lite,
    meets_quality_floor,
)

_RISK_RANKS: dict[str, int] = {"low": 0, "medium": 1, "high": 2, "critical": 3}

_MODALITY_TO_CAPABILITY: dict[str, str] = {
    "audio": "native_audio",
    "native_audio": "native_audio",
    "video": "temporal_video",
    "temporal_video": "temporal_video",
    "image": "image",
    "png": "image",
    "transcript": "transcript",
    "browser": "browser",
    "interactive_ui": "computer_use",
    "computer_use": "computer_use",
    "offline_isolation": "offline_isolation",
}

_KNOWN_OPEN_PRIVACY_LEVELS: frozenset[str] = frozenset({"standard", "public", "open"})
_LOCAL_PRIVACY_LEVELS: frozenset[str] = frozenset({"local_only"})
_STRICT_PRIVACY_LEVELS: frozenset[str] = frozenset(
    {"strict", "restricted", "confidential", "airgapped", "offline_only"}
)
_EXTERNAL_PATH_TOKENS: frozenset[str] = frozenset(
    {"cloud", "remote", "external", "public", "hosted", "untrusted", "saas", "web"}
)
_DENIED_PERMISSION_PROFILES: frozenset[str] = frozenset({"denied", "none", "forbidden"})
_NO_TOOL_PERMISSION_PROFILES: frozenset[str] = frozenset({"denied", "none", "forbidden", "no-tools", "no_tools"})
_CRITICAL_RISK_LEVELS: frozenset[str] = frozenset({"high", "critical", "unknown"})
_CRITICAL_ARCH_IMPACTS: frozenset[str] = frozenset({"high", "critical"})
_CRITICAL_BLAST_RADII: frozenset[str] = frozenset({"org", "global", "production"})
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")


def is_experiment_eligible(task: TaskDescriptionV1, policy: ProjectPolicyV1) -> bool:
    if not policy.allow_experimental:
        return False
    if task.risk in _CRITICAL_RISK_LEVELS:
        return False
    if task.architecture_impact.strip().lower() in _CRITICAL_ARCH_IMPACTS:
        return False
    if task.blast_radius.strip().lower() in _CRITICAL_BLAST_RADII:
        return False
    return True


def _has_external_path_marker(value: str) -> bool:
    tokens = {tok for tok in _TOKEN_SPLIT_RE.split(value.strip().lower()) if tok}
    return bool(tokens & _EXTERNAL_PATH_TOKENS)


def _is_external_candidate(candidate: CatalogCandidate) -> bool:
    ident = candidate.identity
    return _has_external_path_marker(ident.harness) or _has_external_path_marker(ident.permission_profile)


def _is_tool_assisted_authorized(candidate: CatalogCandidate) -> bool:
    ident = candidate.identity
    if not ident.tools:
        return False
    return ident.permission_profile.strip().lower() not in _NO_TOOL_PERMISSION_PROFILES


def _verify_capability_proof(
    *,
    candidate: CatalogCandidate,
    capability: str,
    proofs: tuple[CapabilityProof, ...],
    now: datetime.datetime,
) -> tuple[CapabilityProof | None, str | None]:
    relevant = [
        proof for proof in proofs if proof.candidate_id == candidate.candidate_id and proof.capability == capability
    ]
    if not relevant:
        return None, f"missing_capability_proof:{capability}"

    valid: list[CapabilityProof] = []
    failure_ranks: list[tuple[int, str]] = []

    for proof in relevant:
        if proof.invalidated:
            failure_ranks.append((0, f"capability_proof_invalidated:{capability}"))
            continue
        mismatched = mismatched_dependent_dimensions(proof, candidate.identity)
        if mismatched:
            if mismatched == (DIMENSION_SKILL_REVISIONS,):
                failure_ranks.append((5, f"capability_proof_skill_drift:{capability}"))
            else:
                failure_ranks.append((6, f"capability_proof_runtime_mismatch:{capability}"))
            continue
        if proof.outcome != "pass":
            failure_ranks.append((1, f"capability_proof_failed:{capability}"))
            continue
        if proof.expires_at is not None and parse_utc(proof.expires_at) <= now:
            failure_ranks.append((2, f"capability_proof_expired:{capability}"))
            continue
        if proof.mode == "tool_assisted" and not _is_tool_assisted_authorized(candidate):
            failure_ranks.append((3, f"capability_proof_unauthorized_tool_path:{capability}"))
            continue
        valid.append(proof)

    if valid:
        best = sorted(valid, key=lambda p: (0 if p.mode == "direct" else 1, p.proof_id))[0]
        if len(valid) > 1:
            direct = [p for p in valid if p.mode == "direct"]
            pool = direct if direct else valid
            best = sorted(pool, key=lambda p: (p.verified_at, p.proof_id), reverse=True)[0]
        return best, None

    failure_ranks.sort(key=lambda item: (item[0], item[1]))
    return None, failure_ranks[0][1]


def _check_required_skill_freshness(
    *,
    candidate: CatalogCandidate,
    req_skill: str,
    proofs: tuple[CapabilityProof, ...],
    now: datetime.datetime,
) -> str | None:
    ident = candidate.identity
    expected_rev = ident.skill_revisions.get(req_skill)
    if expected_rev is None or not expected_rev.strip():
        return f"missing_skill:{req_skill}"

    skill_exp_proofs = [
        proof
        for proof in proofs
        if proof.candidate_id == candidate.candidate_id
        and proof.capability == "skill_expansion"
        and (
            req_skill in proof.skill_revisions
            or proof.scope in {req_skill, f"skill:{req_skill}"}
            or (not proof.skill_revisions and proof.scope in {"skills", "all"})
        )
    ]
    if skill_exp_proofs:
        relevant = skill_exp_proofs
    else:
        relevant = [
            proof
            for proof in proofs
            if proof.candidate_id == candidate.candidate_id and req_skill in proof.skill_revisions
        ]

    if not relevant:
        return None

    failure_ranks: list[tuple[int, str]] = []
    for proof in relevant:
        if proof.invalidated:
            failure_ranks.append((0, f"invalidated_skill_proof:{req_skill}"))
            continue
        non_skill_mismatches = [
            dim
            for dim in mismatched_dependent_dimensions(proof, candidate.identity)
            if dim != DIMENSION_SKILL_REVISIONS
        ]
        skill_rev_match = (
            req_skill not in proof.skill_revisions or proof.skill_revisions[req_skill] == expected_rev
        )
        if non_skill_mismatches:
            failure_ranks.append((5, f"skill_proof_runtime_mismatch:{req_skill}"))
            continue
        if not skill_rev_match:
            failure_ranks.append((2, f"skill_revision_drift:{req_skill}"))
            continue
        if proof.outcome != "pass":
            failure_ranks.append((3, f"failed_skill_proof:{req_skill}"))
            continue
        if proof.expires_at is not None and parse_utc(proof.expires_at) <= now:
            failure_ranks.append((1, f"expired_skill_proof:{req_skill}"))
            continue
        return None

    failure_ranks.sort(key=lambda item: (item[0], item[1]))
    return failure_ranks[0][1]


@dataclass(frozen=True)
class GateEvaluation:
    candidate_id: str
    candidate: CatalogCandidate
    segment: str | None
    quality_floor: str
    passed: bool
    hard_reasons: tuple[str, ...]
    matched_proofs: dict[str, CapabilityProof]
    experiment_allowed: bool


@dataclass(frozen=True)
class GateDecisionMetadata:
    quality_floor: str
    experiment_allowed: bool
    mandatory_capabilities: tuple[str, ...]
    evaluations: tuple[GateEvaluation, ...]
    passing_candidate_ids: tuple[str, ...]
    required_candidate_id: str | None

    def selection_reason(self, candidate_id: str, tie_break: str) -> str:
        return "sole_required_candidate" if self.required_candidate_id == candidate_id else tie_break

    def evaluation_for(self, candidate_id: str) -> GateEvaluation | None:
        for ev in self.evaluations:
            if ev.candidate_id == candidate_id:
                return ev
        return None


def _append_review_lineage_conflicts(
    *,
    candidate: CatalogCandidate,
    other: CatalogCandidate,
    hard_reasons: list[str],
    same_family_flagged: bool,
    same_provider_flagged: bool,
) -> tuple[bool, bool]:
    cand_id = candidate.identity
    other_id = other.identity
    if not same_family_flagged and other_id.model_family.strip().lower() == cand_id.model_family.strip().lower():
        hard_reasons.append("independent_review_same_family")
        same_family_flagged = True
    elif (
        not same_family_flagged
        and not same_provider_flagged
        and other_id.provider.strip().lower() == cand_id.provider.strip().lower()
    ):
        hard_reasons.append("independent_review_same_provider")
        same_provider_flagged = True
    return same_family_flagged, same_provider_flagged


class EligibilityGateEngine:
    def __init__(self, *, priors: FamilyPriors | None = None) -> None:
        self._default_priors = priors if priors is not None else FamilyPriors.default()

    def is_experiment_eligible(self, task: TaskDescriptionV1, policy: ProjectPolicyV1) -> bool:
        return is_experiment_eligible(task, policy)

    def collect_mandatory_capabilities(self, task: TaskDescriptionV1) -> tuple[str, ...]:
        caps: list[str] = []
        seen: set[str] = set()
        for cap in task.required_capabilities:
            norm = cap.strip().lower()
            if norm and norm not in seen:
                seen.add(norm)
                caps.append(norm)
        for mod in task.required_modalities:
            norm = mod.strip().lower()
            if not norm or norm == "text":
                continue
            mapped = _MODALITY_TO_CAPABILITY.get(norm, norm)
            if mapped not in seen:
                seen.add(mapped)
                caps.append(mapped)
        privacy = task.privacy_level.strip().lower()
        strict_privacy = privacy in _STRICT_PRIVACY_LEVELS or (
            privacy not in _LOCAL_PRIVACY_LEVELS and privacy not in _KNOWN_OPEN_PRIVACY_LEVELS
        )
        if (task.offline_required or strict_privacy) and "offline_isolation" not in seen:
            seen.add("offline_isolation")
            caps.append("offline_isolation")
        return tuple(caps)

    def evaluate(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        now: datetime.datetime | None = None,
        priors: FamilyPriors | None = None,
    ) -> GateDecisionMetadata:
        active_priors = priors if priors is not None else self._default_priors
        eval_now = now if now is not None else parse_utc(snapshot.generated_at)
        floor = policy.quality_floor_by_risk.get(
            task.risk,
            DEFAULT_QUALITY_FLOOR_BY_RISK.get(task.risk, "A"),
        )
        experiment_allowed = self.is_experiment_eligible(task, policy)
        mandatory_caps = self.collect_mandatory_capabilities(task)
        pools_by_id = {pool.pool_id: pool for pool in snapshot.pools}
        candidates_by_id = {cand.candidate_id: cand for cand in snapshot.candidates}
        snapshot_dedicated_roles = frozenset(
            {c.identity.role for c in snapshot.candidates if c.dedicated_role} | set(policy.dedicated_roles)
        )

        evaluations = tuple(
            self.evaluate_candidate(
                candidate=cand,
                task=task,
                policy=policy,
                snapshot=snapshot,
                pools_by_id=pools_by_id,
                candidates_by_id=candidates_by_id,
                priors=active_priors,
                floor=floor,
                mandatory_capabilities=mandatory_caps,
                experiment_allowed=experiment_allowed,
                now=eval_now,
                snapshot_dedicated_roles=snapshot_dedicated_roles,
            )
            for cand in sorted(snapshot.candidates, key=lambda c: c.candidate_id)
        )
        passing_ids = tuple(ev.candidate_id for ev in evaluations if ev.passed)
        required_candidate_id = passing_ids[0] if len(passing_ids) == 1 else None
        return GateDecisionMetadata(
            quality_floor=floor,
            experiment_allowed=experiment_allowed,
            mandatory_capabilities=mandatory_caps,
            evaluations=evaluations,
            passing_candidate_ids=passing_ids,
            required_candidate_id=required_candidate_id,
        )

    def evaluate_candidate(
        self,
        *,
        candidate: CatalogCandidate,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        pools_by_id: dict[str, PoolState],
        candidates_by_id: dict[str, CatalogCandidate],
        priors: FamilyPriors,
        floor: str,
        mandatory_capabilities: tuple[str, ...],
        experiment_allowed: bool,
        now: datetime.datetime,
        snapshot_dedicated_roles: frozenset[str] | None = None,
    ) -> GateEvaluation:
        hard_reasons: list[str] = []
        matched_proofs: dict[str, CapabilityProof] = {}
        identity = candidate.identity

        if is_flash_lite(identity.model_family, identity.requested_alias, identity.resolved_release):
            hard_reasons.append("excluded_flash_lite")
        dedicated_roles = (
            snapshot_dedicated_roles
            if snapshot_dedicated_roles is not None
            else frozenset(
                {c.identity.role for c in candidates_by_id.values() if c.dedicated_role}
                | set(policy.dedicated_roles)
            )
        )
        if (candidate.dedicated_role or task.role in dedicated_roles) and identity.role != task.role:
            hard_reasons.append("dedicated_role_mismatch")
        if candidate.min_risk is not None and policy.strict_pin != candidate.candidate_id:
            min_rank = _RISK_RANKS.get(candidate.min_risk)
            task_rank = _RISK_RANKS.get(task.risk)
            if min_rank is None or task_rank is None or task_rank < min_rank:
                hard_reasons.append(f"below_min_risk:{task.risk}<{candidate.min_risk}")
        if candidate.mandatory_capabilities:
            merged_caps = list(mandatory_capabilities)
            for cap in candidate.mandatory_capabilities:
                norm = cap.strip().lower()
                if norm and norm not in merged_caps:
                    merged_caps.append(norm)
            mandatory_capabilities = tuple(merged_caps)
        if not candidate.enabled:
            hard_reasons.append("candidate_disabled")
        if candidate.lifecycle == "canary":
            if not experiment_allowed:
                hard_reasons.append("canary_not_permitted")
        elif candidate.lifecycle != "active":
            hard_reasons.append(f"lifecycle_{candidate.lifecycle}")

        if candidate.candidate_id in policy.banned_candidates:
            hard_reasons.append("banned_candidate")
        banned_families_norm = {f.strip().lower() for f in policy.banned_families}
        if identity.model_family.strip().lower() in banned_families_norm:
            hard_reasons.append("banned_family")

        excluded_families_norm = {f.strip().lower() for f in task.excluded_families}
        if (
            identity.model_family.strip().lower() in excluded_families_norm
            or identity.requested_alias.strip().lower() in excluded_families_norm
        ):
            hard_reasons.append("task_excluded_family")

        excluded_writers_norm = {w.strip().lower() for w in task.excluded_writers}
        if (
            candidate.candidate_id.strip().lower() in excluded_writers_norm
            or identity.harness.strip().lower() in excluded_writers_norm
        ):
            hard_reasons.append("excluded_writer")

        if policy.permitted_candidates and candidate.candidate_id not in policy.permitted_candidates:
            hard_reasons.append("not_in_permitted_candidates")
        if policy.permitted_providers and identity.provider not in policy.permitted_providers:
            hard_reasons.append("provider_not_permitted")

        project_limit = snapshot.project_limits.get(task.project_id)
        if project_limit is not None:
            if project_limit.allowed_providers and identity.provider not in project_limit.allowed_providers:
                hard_reasons.append("project_limit_provider_not_allowed")
            if project_limit.allowed_models:
                allowed_models_norm = {m.strip().lower() for m in project_limit.allowed_models}
                if (
                    identity.model_family.strip().lower() not in allowed_models_norm
                    and identity.requested_alias.strip().lower() not in allowed_models_norm
                    and candidate.candidate_id.strip().lower() not in allowed_models_norm
                ):
                    hard_reasons.append("project_limit_model_not_allowed")
            if candidate.cost_tier == "paid_api" and not project_limit.allow_paid_fallback:
                hard_reasons.append("paid_fallback_not_allowed")

        perm_norm = identity.permission_profile.strip().lower()
        if not perm_norm or perm_norm in _DENIED_PERMISSION_PROFILES:
            hard_reasons.append("permission_profile_denied")

        privacy_norm = task.privacy_level.strip().lower()
        external_candidate = _is_external_candidate(candidate)
        if task.offline_required and external_candidate:
            hard_reasons.append("offline_blocks_external_path")
        if privacy_norm not in _KNOWN_OPEN_PRIVACY_LEVELS and external_candidate:
            hard_reasons.append("privacy_blocks_external_path")

        for req_tool in task.required_tools:
            if req_tool not in identity.tools:
                hard_reasons.append(f"missing_tool:{req_tool}")

        for req_skill in task.required_skills:
            skill_failure = _check_required_skill_freshness(
                candidate=candidate,
                req_skill=req_skill,
                proofs=snapshot.capabilities,
                now=now,
            )
            if skill_failure is not None:
                hard_reasons.append(skill_failure)

        final_review = task.role == "final_review"
        if final_review:
            if identity.effort != "xhigh" or identity.role != "final_review":
                hard_reasons.append("final_review_requires_xhigh_reviewer")
            if not (
                task.prior_owner_candidate_id in candidates_by_id
                or task.prior_owner_harness in {c.identity.harness for c in candidates_by_id.values()}
                or any(writer in candidates_by_id for writer in task.excluded_writers)
            ):
                hard_reasons.append("final_review_unknown_writer")

        if task.independent_review_required or final_review:
            same_harness_flagged = False
            same_family_flagged = False
            same_provider_flagged = False
            if task.prior_owner_candidate_id:
                if candidate.candidate_id == task.prior_owner_candidate_id:
                    hard_reasons.append("independent_review_same_candidate")
                prior_cand = candidates_by_id.get(task.prior_owner_candidate_id)
                if prior_cand is not None:
                    same_family_flagged, same_provider_flagged = _append_review_lineage_conflicts(
                        candidate=candidate,
                        other=prior_cand,
                        hard_reasons=hard_reasons,
                        same_family_flagged=same_family_flagged,
                        same_provider_flagged=same_provider_flagged,
                    )
                    if prior_cand.identity.harness.strip().lower() == identity.harness.strip().lower():
                        hard_reasons.append("independent_review_same_harness")
                        same_harness_flagged = True
            if task.prior_owner_harness and not same_harness_flagged:
                if identity.harness.strip().lower() == task.prior_owner_harness.strip().lower():
                    hard_reasons.append("independent_review_same_harness")
                    same_harness_flagged = True
            if not same_family_flagged or not same_provider_flagged:
                for writer_id in task.excluded_writers:
                    writer_cand = candidates_by_id.get(writer_id)
                    if writer_cand is None or writer_cand.candidate_id == candidate.candidate_id:
                        continue
                    same_family_flagged, same_provider_flagged = _append_review_lineage_conflicts(
                        candidate=candidate,
                        other=writer_cand,
                        hard_reasons=hard_reasons,
                        same_family_flagged=same_family_flagged,
                        same_provider_flagged=same_provider_flagged,
                    )
                    if same_family_flagged and same_provider_flagged:
                        break

        for cap in mandatory_capabilities:
            proof, failure = _verify_capability_proof(
                candidate=candidate,
                capability=cap,
                proofs=snapshot.capabilities,
                now=now,
            )
            if proof is not None:
                matched_proofs[cap] = proof
            elif failure is not None:
                hard_reasons.append(failure)

        effort_norm = identity.effort.strip().lower()
        if effort_norm not in EFFORT_RANKS:
            hard_reasons.append(f"unsupported_effort:{identity.effort}")

        segment = priors.segment_for(
            identity.model_family,
            provider=identity.provider,
            fallback=candidate.segment_prior,
        )
        if segment is None:
            hard_reasons.append("unknown_segment_prior")
        elif not meets_quality_floor(segment, floor):
            hard_reasons.append(f"below_quality_floor:{segment}<{floor}")

        if candidate.pool_id not in pools_by_id:
            hard_reasons.append("pool_not_found")

        return GateEvaluation(
            candidate_id=candidate.candidate_id,
            candidate=candidate,
            segment=segment,
            quality_floor=floor,
            passed=not hard_reasons,
            hard_reasons=tuple(hard_reasons),
            matched_proofs=matched_proofs,
            experiment_allowed=experiment_allowed,
        )
