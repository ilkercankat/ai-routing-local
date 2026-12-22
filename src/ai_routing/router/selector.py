from __future__ import annotations

import datetime
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ai_routing.clock import Clock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    AlternativeOutcomeV1,
    CatalogCandidate,
    PoolState,
    ProjectPolicyV1,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
    canonical_payload_hash,
)
from ai_routing.router._primitives import (
    DEFAULT_NEAR_TIE_DELTA,
    apply_near_tie_preferences,
    assess_pool_availability,
    check_context_issues,
    compute_switch_penalty,
)
from ai_routing.router.benchmarks import LocalOutcomeRecord, MatchedReleaseComparator
from ai_routing.router.gates import (
    EligibilityGateEngine,
    GateDecisionMetadata,
    GateEvaluation,
)
from ai_routing.router.priors import (
    FamilyPriors,
    effort_rank,
    preference_index,
    segment_distance,
    target_effort_for,
)
from ai_routing.router.ranking import (
    DeliveryOutcomeRanker,
    EscalationRecommendation,
    FailureClassification,
    RankedCandidateOutcome,
)

_COST_TIER_SCORES: dict[str, float] = {
    "free": 0.12,
    "subscription": 0.08,
    "included_credits": 0.04,
    "paid_api": 0.0,
}

_SEGMENT_QUALITY_RANGE: dict[str, tuple[float, float]] = {
    "S": (0.86, 0.96),
    "A": (0.78, 0.90),
    "B": (0.68, 0.82),
    "C": (0.55, 0.72),
}

_EFFORT_ELAPSED_MS: dict[str, int] = {
    "low": 12_000,
    "medium": 28_000,
    "high": 55_000,
    "xhigh": 95_000,
}

_EFFORT_TOKENS: dict[str, int] = {
    "low": 3_500,
    "medium": 9_000,
    "high": 18_000,
    "xhigh": 32_000,
}

_SEGMENT_DRAW: dict[str, float] = {
    "S": 4.0,
    "A": 2.5,
    "B": 1.5,
    "C": 0.8,
}

_EFFORT_DRAW_MULTIPLIER: dict[str, float] = {
    "low": 0.7,
    "medium": 1.0,
    "high": 1.5,
    "xhigh": 2.2,
}


@dataclass(frozen=True)
class _CandidateEvaluation:
    candidate: CatalogCandidate
    segment: str | None
    hard_reasons: tuple[str, ...]
    temp_reasons: tuple[str, ...]
    retry_at: datetime.datetime | None
    usable_ratio: float
    estimated_draw: float
    preference_index: int | None
    score: float | None

    @property
    def eligible_now(self) -> bool:
        return not self.hard_reasons and not self.temp_reasons

    @property
    def qualifying_but_temporarily_unavailable(self) -> bool:
        return not self.hard_reasons and bool(self.temp_reasons)

    @property
    def all_reasons(self) -> tuple[str, ...]:
        return self.hard_reasons + self.temp_reasons


class RouteSelector:
    def __init__(
        self,
        *,
        priors: FamilyPriors | None = None,
        clock: Clock | None = None,
        decision_ttl_seconds: int = 300,
        gate_engine: EligibilityGateEngine | None = None,
        ranker: DeliveryOutcomeRanker | None = None,
    ) -> None:
        self._default_priors = priors if priors is not None else FamilyPriors.default()
        self._default_clock = clock
        self._decision_ttl_seconds = decision_ttl_seconds
        self._gate_engine = (
            gate_engine if gate_engine is not None else EligibilityGateEngine(priors=self._default_priors)
        )
        self._default_ranker = ranker

    @property
    def gate_engine(self) -> EligibilityGateEngine:
        return self._gate_engine

    @property
    def ranker(self) -> DeliveryOutcomeRanker | None:
        return self._default_ranker

    def evaluate_gates(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> GateDecisionMetadata:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        return self._gate_engine.evaluate(task, policy, snapshot, now=now, priors=active_priors)

    def select(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
        ranker: DeliveryOutcomeRanker | None = None,
    ) -> RouteDecisionV1:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        active_ranker = ranker if ranker is not None else self._default_ranker
        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        valid_until = parse_utc(snapshot.valid_until)
        ttl_expiry = now + datetime.timedelta(seconds=self._decision_ttl_seconds)
        expires_at = format_utc(min(ttl_expiry, valid_until) if now <= valid_until else now)
        evidence_revision = (
            active_ranker.evidence_revision(active_priors)
            if active_ranker is not None
            else f"priors-v1:{active_priors.fingerprint()[:12]}"
        )

        if now >= valid_until:
            stale_alts = tuple(
                AlternativeOutcomeV1(
                    candidate_id=cand.candidate_id,
                    identity=cand.identity,
                    eligible=False,
                    score=None,
                    rejection_reasons=("snapshot_expired",),
                )
                for cand in sorted(snapshot.candidates, key=lambda c: c.candidate_id)
            )
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=stale_alts,
                escalation_conditions=("refresh_snapshot_before_dispatch",),
                tie_break="snapshot_expired",
                reason=f"snapshot_expired: valid_until {snapshot.valid_until} elapsed at {format_utc(now)}",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        clarify_reasons = check_context_issues(task)
        if clarify_reasons:
            clarify_alts = tuple(
                AlternativeOutcomeV1(
                    candidate_id=cand.candidate_id,
                    identity=cand.identity,
                    eligible=False,
                    score=None,
                    rejection_reasons=("clarification_required",),
                )
                for cand in sorted(snapshot.candidates, key=lambda c: c.candidate_id)
            )
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                now=now,
                outcome="clarify",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=clarify_alts,
                escalation_conditions=("clarify_missing_or_contradictory_metadata",),
                tie_break="clarification_required",
                reason=f"clarification_required: {'; '.join(clarify_reasons)}",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        gate_meta = self._gate_engine.evaluate(task, policy, snapshot, now=now, priors=active_priors)
        floor = gate_meta.quality_floor
        target_effort = target_effort_for(task)
        pools_by_id = {pool.pool_id: pool for pool in snapshot.pools}

        evaluations = [
            self._evaluate_candidate(
                gate_eval=gate_ev,
                task=task,
                policy=policy,
                snapshot=snapshot,
                pools_by_id=pools_by_id,
                floor=floor,
                target_effort=target_effort,
                now=now,
            )
            for gate_ev in gate_meta.evaluations
        ]

        if policy.strict_pin is not None:
            return self._resolve_strict_pin(
                pin_id=policy.strict_pin,
                evaluations=evaluations,
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                floor=floor,
                evidence_revision=evidence_revision,
                now=now,
                expires_at=expires_at,
                ranker=active_ranker,
            )

        eligible = [ev for ev in evaluations if ev.eligible_now]
        if eligible:
            if active_ranker is not None:
                ranked_outcomes = active_ranker.rank_candidates(
                    candidates=[ev.candidate for ev in eligible],
                    task=task,
                    policy=policy,
                    usable_ratios={ev.candidate.candidate_id: ev.usable_ratio for ev in eligible},
                    priors=active_priors,
                )
                chosen_outcome = ranked_outcomes[0]
                chosen_profile = chosen_outcome.profile
                sole_required = gate_meta.required_candidate_id == chosen_outcome.candidate.candidate_id
                tie_break = gate_meta.selection_reason(
                    chosen_outcome.candidate.candidate_id, _determine_outcome_tie_break(ranked_outcomes)
                )
                alternatives = _build_outcome_alternatives(
                    ranked_outcomes=ranked_outcomes,
                    evaluations=evaluations,
                    selected_id=chosen_outcome.candidate.candidate_id,
                )
                seg = chosen_profile.segment
                req_tag = f", required_candidate_id={gate_meta.required_candidate_id}" if sole_required else ""
                reason = (
                    f"selected {chosen_outcome.candidate.candidate_id} "
                    f"({chosen_outcome.reasoning}, floor={floor}, tie_break={tie_break}{req_tag})"
                )
                return self._build_decision(
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    priors=active_priors,
                    now=now,
                    outcome="selected",
                    evidence_revision=chosen_profile.evidence_revision,
                    selected=chosen_outcome.candidate,
                    predicted_quality_range=chosen_profile.predicted_quality_range,
                    predicted_elapsed_ms=chosen_profile.expected_end_to_end_ms,
                    predicted_tokens=chosen_profile.expected_tokens_per_accepted,
                    predicted_pool_draw=round(chosen_profile.expected_pool_draw, 4),
                    alternatives=alternatives,
                    escalation_conditions=_escalation_conditions(policy, seg, chosen_outcome.candidate.identity.effort),
                    tie_break=tie_break,
                    reason=reason,
                    earliest_retry_at=None,
                    expires_at=expires_at,
                )
            ranked = _rank_evaluations(eligible)
            chosen = ranked[0]
            sole_required = gate_meta.required_candidate_id == chosen.candidate.candidate_id
            tie_break = gate_meta.selection_reason(chosen.candidate.candidate_id, _determine_tie_break(ranked))
            alternatives = _build_alternatives(evaluations, selected_id=chosen.candidate.candidate_id)
            seg = chosen.segment or floor
            quality_range = _predict_quality_range(seg, chosen.candidate.identity.effort, task.uncertainty)
            elapsed_ms = _EFFORT_ELAPSED_MS.get(chosen.candidate.identity.effort.lower(), 28_000)
            tokens = _EFFORT_TOKENS.get(chosen.candidate.identity.effort.lower(), 9_000)
            req_tag = f", required_candidate_id={gate_meta.required_candidate_id}" if sole_required else ""
            reason = (
                f"selected {chosen.candidate.candidate_id} "
                f"(segment={seg}, floor={floor}, effort={chosen.candidate.identity.effort}, "
                f"tie_break={tie_break}{req_tag})"
            )
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                now=now,
                outcome="selected",
                evidence_revision=evidence_revision,
                selected=chosen.candidate,
                predicted_quality_range=quality_range,
                predicted_elapsed_ms=elapsed_ms,
                predicted_tokens=tokens,
                predicted_pool_draw=round(chosen.estimated_draw, 4),
                alternatives=alternatives,
                escalation_conditions=_escalation_conditions(policy, seg, chosen.candidate.identity.effort),
                tie_break=tie_break,
                reason=reason,
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        alternatives = _build_alternatives(evaluations, selected_id=None)
        waiting = [ev for ev in evaluations if ev.qualifying_but_temporarily_unavailable]
        retry_times = [ev.retry_at for ev in waiting if ev.retry_at is not None and ev.retry_at > now]
        req_id = gate_meta.required_candidate_id
        if retry_times:
            earliest_retry = min(retry_times)
            earliest_iso = format_utc(earliest_retry)
            waiting_ids = ", ".join(ev.candidate.candidate_id for ev in waiting)
            req_note = f" required_candidate_id={req_id}" if req_id is not None else ""
            if policy.wait_max_minutes > 0 and (earliest_retry - now) <= datetime.timedelta(
                minutes=policy.wait_max_minutes
            ):
                return self._build_decision(
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    priors=active_priors,
                    now=now,
                    outcome="wait",
                    evidence_revision=evidence_revision,
                    selected=None,
                    predicted_quality_range=None,
                    predicted_elapsed_ms=None,
                    predicted_tokens=None,
                    predicted_pool_draw=None,
                    alternatives=alternatives,
                    escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                    tie_break="sole_required_candidate_wait" if req_id is not None else "wait_earliest_reset",
                    reason=(
                        f"wait_for_pool_reset:{req_note} qualifying candidate(s) [{waiting_ids}] "
                        f"temporarily unavailable until {earliest_iso}"
                    ),
                    earliest_retry_at=earliest_iso,
                    expires_at=expires_at,
                )
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=alternatives,
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="wait_exceeds_policy_limit",
                reason=(
                    f"wait_exceeds_policy_limit:{req_note} earliest qualifying reset {earliest_iso} "
                    f"exceeds wait_max_minutes={policy.wait_max_minutes}"
                ),
                earliest_retry_at=earliest_iso,
                expires_at=expires_at,
            )

        if waiting and req_id is not None:
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=active_priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=alternatives,
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="sole_required_candidate_unavailable",
                reason=(
                    f"sole_required_candidate_unavailable: required_candidate_id={req_id} "
                    f"is temporarily scarce with no known reset"
                ),
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        return self._build_decision(
            task=task,
            policy=policy,
            snapshot=snapshot,
            priors=active_priors,
            now=now,
            outcome="decline",
            evidence_revision=evidence_revision,
            selected=None,
            predicted_quality_range=None,
            predicted_elapsed_ms=None,
            predicted_tokens=None,
            predicted_pool_draw=None,
            alternatives=alternatives,
            escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
            tie_break="no_eligible_candidate",
            reason=f"no_eligible_candidate: none cleared quality floor {floor}",
            earliest_retry_at=None,
            expires_at=expires_at,
        )

    def _resolve_strict_pin(
        self,
        *,
        pin_id: str,
        evaluations: list[_CandidateEvaluation],
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        priors: FamilyPriors,
        floor: str,
        evidence_revision: str,
        now: datetime.datetime,
        expires_at: str,
        ranker: DeliveryOutcomeRanker | None = None,
    ) -> RouteDecisionV1:
        pinned = next((ev for ev in evaluations if ev.candidate.candidate_id == pin_id), None)
        if pinned is None:
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_impossible",
                reason=f"impossible_strict_pin: candidate {pin_id!r} not found in snapshot",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        if pinned.hard_reasons:
            reasons_text = ", ".join(pinned.hard_reasons)
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_impossible",
                reason=f"impossible_strict_pin: candidate {pin_id!r} ineligible ({reasons_text})",
                earliest_retry_at=None,
                expires_at=expires_at,
            )

        if pinned.temp_reasons:
            retry_iso = format_utc(pinned.retry_at) if pinned.retry_at is not None else None
            reasons_text = ", ".join(pinned.temp_reasons)
            if (
                pinned.retry_at is not None
                and policy.wait_max_minutes > 0
                and (pinned.retry_at - now) <= datetime.timedelta(minutes=policy.wait_max_minutes)
            ):
                return self._build_decision(
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    priors=priors,
                    now=now,
                    outcome="wait",
                    evidence_revision=evidence_revision,
                    selected=None,
                    predicted_quality_range=None,
                    predicted_elapsed_ms=None,
                    predicted_tokens=None,
                    predicted_pool_draw=None,
                    alternatives=_build_alternatives(evaluations, selected_id=None),
                    escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                    tie_break="strict_pin_wait",
                    reason=f"strict_pin_wait: pinned candidate {pin_id!r} unavailable ({reasons_text}) until {retry_iso}",
                    earliest_retry_at=retry_iso,
                    expires_at=expires_at,
                )
            return self._build_decision(
                task=task,
                policy=policy,
                snapshot=snapshot,
                priors=priors,
                now=now,
                outcome="decline",
                evidence_revision=evidence_revision,
                selected=None,
                predicted_quality_range=None,
                predicted_elapsed_ms=None,
                predicted_tokens=None,
                predicted_pool_draw=None,
                alternatives=_build_alternatives(evaluations, selected_id=None),
                escalation_conditions=(f"max_escalation_steps:{policy.escalation_max_steps}",),
                tie_break="strict_pin_unavailable",
                reason=f"impossible_strict_pin: pinned candidate {pin_id!r} unavailable ({reasons_text})",
                earliest_retry_at=retry_iso,
                expires_at=expires_at,
            )

        seg = pinned.segment or floor
        alternatives = tuple(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=ev.eligible_now,
                score=ev.score,
                rejection_reasons=("superseded_by_strict_pin",) if ev.eligible_now else ev.all_reasons,
            )
            for ev in evaluations
            if ev.candidate.candidate_id != pin_id
        )
        if ranker is not None:
            pin_profile = ranker.estimate_profile(
                candidate=pinned.candidate,
                task=task,
                policy=policy,
                priors=priors,
            )
            pin_quality = pin_profile.predicted_quality_range
            pin_elapsed_ms = pin_profile.expected_end_to_end_ms
            pin_tokens = pin_profile.expected_tokens_per_accepted
            pin_draw = round(pin_profile.expected_pool_draw, 4)
            pin_ev_rev = pin_profile.evidence_revision
        else:
            pin_quality = _predict_quality_range(seg, pinned.candidate.identity.effort, task.uncertainty)
            pin_elapsed_ms = _EFFORT_ELAPSED_MS.get(pinned.candidate.identity.effort.lower(), 28_000)
            pin_tokens = _EFFORT_TOKENS.get(pinned.candidate.identity.effort.lower(), 9_000)
            pin_draw = round(pinned.estimated_draw, 4)
            pin_ev_rev = evidence_revision
        return self._build_decision(
            task=task,
            policy=policy,
            snapshot=snapshot,
            priors=priors,
            now=now,
            outcome="selected",
            evidence_revision=pin_ev_rev,
            selected=pinned.candidate,
            predicted_quality_range=pin_quality,
            predicted_elapsed_ms=pin_elapsed_ms,
            predicted_tokens=pin_tokens,
            predicted_pool_draw=pin_draw,
            alternatives=alternatives,
            escalation_conditions=_escalation_conditions(policy, seg, pinned.candidate.identity.effort),
            tie_break="strict_pin",
            reason=f"strict_pin: selected pinned candidate {pin_id} (segment={seg}, floor={floor})",
            earliest_retry_at=None,
            expires_at=expires_at,
        )

    def _evaluate_candidate(
        self,
        *,
        gate_eval: GateEvaluation,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        pools_by_id: dict[str, PoolState],
        floor: str,
        target_effort: str,
        now: datetime.datetime,
    ) -> _CandidateEvaluation:
        candidate = gate_eval.candidate
        segment = gate_eval.segment
        hard_reasons = gate_eval.hard_reasons
        temp_reasons: list[str] = []

        effort_norm = candidate.identity.effort.strip().lower()
        estimated_draw = _estimate_pool_draw(segment or "B", effort_norm)
        pool = pools_by_id.get(candidate.pool_id)
        usable_ratio = 0.0
        retry_at: datetime.datetime | None = None

        if pool is not None:
            usable_ratio, pool_temp, retry_at = assess_pool_availability(
                pool=pool,
                snapshot=snapshot,
                task=task,
                policy=policy,
                estimated_draw=estimated_draw,
                now=now,
            )
            temp_reasons.extend(pool_temp)

        pref_idx = preference_index(candidate, task, policy)
        score: float | None = None
        if not hard_reasons and not temp_reasons and segment is not None:
            score = _score_candidate(
                candidate=candidate,
                segment=segment,
                floor=floor,
                target_effort=target_effort,
                task=task,
                policy=policy,
                usable_ratio=usable_ratio,
            )

        return _CandidateEvaluation(
            candidate=candidate,
            segment=segment,
            hard_reasons=hard_reasons,
            temp_reasons=tuple(temp_reasons),
            retry_at=retry_at,
            usable_ratio=usable_ratio,
            estimated_draw=estimated_draw,
            preference_index=pref_idx,
            score=score,
        )

    def _build_decision(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        priors: FamilyPriors,
        now: datetime.datetime,
        outcome: str,
        evidence_revision: str,
        selected: CatalogCandidate | None,
        predicted_quality_range: tuple[float, float] | None,
        predicted_elapsed_ms: int | None,
        predicted_tokens: int | None,
        predicted_pool_draw: float | None,
        alternatives: tuple[AlternativeOutcomeV1, ...],
        escalation_conditions: tuple[str, ...],
        tie_break: str,
        reason: str,
        earliest_retry_at: str | None,
        expires_at: str,
    ) -> RouteDecisionV1:
        canonical_snapshot = {
            "revision": snapshot.revision,
            "policy_revision": snapshot.policy_revision,
            "generated_at": snapshot.generated_at,
            "valid_until": snapshot.valid_until,
            "candidates": sorted((c.to_dict() for c in snapshot.candidates), key=lambda d: str(d["candidate_id"])),
            "capabilities": sorted((p.to_dict() for p in snapshot.capabilities), key=lambda d: str(d["proof_id"])),
            "pools": sorted((p.to_dict() for p in snapshot.pools), key=lambda d: str(d["pool_id"])),
            "project_limits": {k: v.to_dict() for k, v in sorted(snapshot.project_limits.items())},
            "active_holds": sorted((h.to_dict() for h in snapshot.active_holds), key=lambda d: str(d["hold_id"])),
            "protected_shares": sorted(
                (s.to_dict() for s in snapshot.protected_shares), key=lambda d: str(d["share_id"])
            ),
        }
        decision_seed: dict[str, Any] = {
            "task": task.to_dict(),
            "policy": policy.to_dict(),
            "snapshot_hash": canonical_payload_hash(canonical_snapshot),
            "priors_fingerprint": priors.fingerprint(),
            "evidence_revision": evidence_revision,
            "now": format_utc(now),
            "outcome": outcome,
            "selected_candidate_id": selected.candidate_id if selected else None,
            "tie_break": tie_break,
        }
        decision_id = f"dec-{canonical_payload_hash(decision_seed)[:16]}"
        return RouteDecisionV1(
            decision_id=decision_id,
            outcome=outcome,
            policy_revision=policy.policy_revision,
            evidence_revision=evidence_revision,
            snapshot_revision=snapshot.revision,
            selected_candidate_id=selected.candidate_id if selected else None,
            selected_identity=selected.identity if selected else None,
            selected_pool_id=selected.pool_id if selected else None,
            predicted_quality_range=predicted_quality_range,
            predicted_elapsed_ms=predicted_elapsed_ms,
            predicted_tokens=predicted_tokens,
            predicted_pool_draw=predicted_pool_draw,
            alternatives=alternatives,
            escalation_conditions=escalation_conditions,
            tie_break=tie_break,
            reason=reason,
            earliest_retry_at=earliest_retry_at,
            expires_at=expires_at,
            experiment_assignment=None,
            shadow_decision=None,
        )


def _estimate_pool_draw(segment: str, effort: str) -> float:
    base = _SEGMENT_DRAW.get(segment, 1.5)
    mult = _EFFORT_DRAW_MULTIPLIER.get(effort, 1.0)
    return base * mult


def _score_candidate(
    *,
    candidate: CatalogCandidate,
    segment: str,
    floor: str,
    target_effort: str,
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    usable_ratio: float,
) -> float:
    distance = segment_distance(task, segment, floor)
    eff_diff = effort_rank(candidate.identity.effort) - effort_rank(target_effort)
    effort_penalty = abs(eff_diff) * 0.14 + (0.04 if eff_diff < 0 else 0.0)
    role_bonus = 0.25 if candidate.identity.role == task.role else 0.0
    cost_bonus = _COST_TIER_SCORES.get(candidate.cost_tier, 0.0)
    headroom_bonus = 0.30 * usable_ratio
    _, switch_penalty = compute_switch_penalty(candidate, task, policy)

    raw = 1.0 - (0.18 * distance) - effort_penalty + role_bonus + cost_bonus + headroom_bonus - switch_penalty
    return round(raw, 6)


def _rank_evaluations(items: Sequence[_CandidateEvaluation]) -> list[_CandidateEvaluation]:
    return apply_near_tie_preferences(
        items,
        score_fn=lambda ev: ev.score if ev.score is not None else -1_000_000.0,
        preference_fn=lambda ev: ev.preference_index,
        key_fn=lambda ev: ev.candidate.candidate_id,
        delta=DEFAULT_NEAR_TIE_DELTA,
    )


def _determine_tie_break(ranked: list[_CandidateEvaluation]) -> str:
    chosen = ranked[0]
    if chosen.preference_index is not None:
        if len(ranked) > 1 and ranked[1].preference_index == chosen.preference_index:
            if ranked[1].score == chosen.score:
                return f"ordered_preference:{chosen.preference_index}:lexicographic_candidate_id"
            return f"ordered_preference:{chosen.preference_index}:score"
        return f"ordered_preference:{chosen.preference_index}"
    if len(ranked) > 1 and ranked[1].score == chosen.score:
        return "lexicographic_candidate_id"
    return "score_unique"


def _build_alternatives(
    evaluations: list[_CandidateEvaluation],
    *,
    selected_id: str | None,
) -> tuple[AlternativeOutcomeV1, ...]:
    eligible_others = _rank_evaluations(
        [ev for ev in evaluations if ev.eligible_now and ev.candidate.candidate_id != selected_id]
    )
    ineligible = sorted(
        (ev for ev in evaluations if not ev.eligible_now and ev.candidate.candidate_id != selected_id),
        key=lambda ev: ev.candidate.candidate_id,
    )
    out: list[AlternativeOutcomeV1] = []
    for ev in eligible_others:
        out.append(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=True,
                score=ev.score,
                rejection_reasons=("ranked_below_selected",) if selected_id is not None else (),
            )
        )
    for ev in ineligible:
        out.append(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=False,
                score=ev.score,
                rejection_reasons=ev.all_reasons,
            )
        )
    return tuple(out)


def _predict_quality_range(segment: str, effort: str, uncertainty: str) -> tuple[float, float]:
    lo, hi = _SEGMENT_QUALITY_RANGE.get(segment, (0.65, 0.80))
    eff_adj = (effort_rank(effort) - 2) * 0.02
    unc_widen = 0.04 if uncertainty in {"high", "unknown"} else (0.02 if uncertainty == "medium" else 0.0)
    return (round(max(0.05, lo + eff_adj - unc_widen), 3), round(min(0.99, hi + eff_adj), 3))


def _escalation_conditions(policy: ProjectPolicyV1, segment: str, effort: str) -> tuple[str, ...]:
    conditions = [
        "reasoning_failure_after_retry",
        f"max_escalation_steps:{policy.escalation_max_steps}",
    ]
    if policy.escalation_max_steps <= 0 or (segment == "S" and effort == "xhigh"):
        conditions.append("halt_and_escalate_to_human")
    else:
        if effort != "xhigh":
            conditions.append("escalate_effort_before_segment_upgrade")
        if segment != "S":
            conditions.append("escalate_segment_on_repeated_failure")
    return tuple(conditions)



def _determine_outcome_tie_break(
    ranked: tuple[RankedCandidateOutcome, ...],
) -> str:
    chosen = ranked[0]
    if len(ranked) > 1 and abs(chosen.score - ranked[1].score) <= DEFAULT_NEAR_TIE_DELTA:
        if chosen.preference_index is not None and chosen.preference_index != ranked[1].preference_index:
            return f"ordered_preference:{chosen.preference_index}:near_tie"
        if chosen.score == ranked[1].score:
            return "outcome_score_lexicographic_candidate_id"
    if chosen.is_prior_owner and len(ranked) > 1 and ranked[1].switch_cost_penalty > 0.0:
        if (ranked[1].score + ranked[1].switch_cost_penalty) > chosen.score:
            return "continuity_prior_owner"
    return "expected_delivery_outcome"


def _build_outcome_alternatives(
    *,
    ranked_outcomes: tuple[RankedCandidateOutcome, ...],
    evaluations: list[_CandidateEvaluation],
    selected_id: str,
) -> tuple[AlternativeOutcomeV1, ...]:
    out: list[AlternativeOutcomeV1] = []
    for item in ranked_outcomes:
        if item.candidate.candidate_id == selected_id:
            continue
        out.append(
            AlternativeOutcomeV1(
                candidate_id=item.candidate.candidate_id,
                identity=item.candidate.identity,
                eligible=True,
                score=item.score,
                rejection_reasons=("ranked_below_selected",),
            )
        )
    ineligible = sorted(
        (ev for ev in evaluations if not ev.eligible_now and ev.candidate.candidate_id != selected_id),
        key=lambda ev: ev.candidate.candidate_id,
    )
    for ev in ineligible:
        out.append(
            AlternativeOutcomeV1(
                candidate_id=ev.candidate.candidate_id,
                identity=ev.candidate.identity,
                eligible=False,
                score=ev.score,
                rejection_reasons=ev.all_reasons,
            )
        )
    return tuple(out)


class OutcomeRankedRouteSelector(RouteSelector):
    def __init__(
        self,
        *,
        comparator: MatchedReleaseComparator | None = None,
        outcomes: Sequence[LocalOutcomeRecord] = (),
        ranker: DeliveryOutcomeRanker | None = None,
        priors: FamilyPriors | None = None,
        clock: Clock | None = None,
        decision_ttl_seconds: int = 300,
        gate_engine: EligibilityGateEngine | None = None,
    ) -> None:
        active_priors = priors if priors is not None else FamilyPriors.default()
        active_ranker = (
            ranker
            if ranker is not None
            else DeliveryOutcomeRanker(comparator=comparator, outcomes=outcomes, priors=active_priors)
        )
        super().__init__(
            priors=active_priors,
            clock=clock,
            decision_ttl_seconds=decision_ttl_seconds,
            gate_engine=gate_engine,
            ranker=active_ranker,
        )
        self._outcome_ranker = active_ranker

    @property
    def outcome_ranker(self) -> DeliveryOutcomeRanker:
        return self._outcome_ranker

    def rank(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> tuple[RankedCandidateOutcome, ...]:
        active_priors = priors if priors is not None else self._default_priors
        active_clock = clock if clock is not None else self._default_clock
        now = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        gate_meta = self._gate_engine.evaluate(task, policy, snapshot, now=now, priors=active_priors)
        pools_by_id = {pool.pool_id: pool for pool in snapshot.pools}
        target_effort = target_effort_for(task)
        eligible = [
            ev
            for ev in (
                self._evaluate_candidate(
                    gate_eval=gate_ev,
                    task=task,
                    policy=policy,
                    snapshot=snapshot,
                    pools_by_id=pools_by_id,
                    floor=gate_meta.quality_floor,
                    target_effort=target_effort,
                    now=now,
                )
                for gate_ev in gate_meta.evaluations
            )
            if ev.eligible_now
        ]
        if not eligible:
            return ()
        return self._outcome_ranker.rank_candidates(
            candidates=[ev.candidate for ev in eligible],
            task=task,
            policy=policy,
            usable_ratios={ev.candidate.candidate_id: ev.usable_ratio for ev in eligible},
            priors=active_priors,
        )

    def recommend_escalation(
        self,
        *,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        failure: FailureClassification,
        current_candidate_id: str | None = None,
        prior_reasoning_failures: int | None = None,
        current_escalation_step: int | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> EscalationRecommendation:
        active_clock = clock if clock is not None else self._default_clock
        active_priors = priors if priors is not None else self._default_priors
        return self._outcome_ranker.recommend_escalation(
            task=task,
            policy=policy,
            snapshot=snapshot,
            failure=failure,
            current_candidate_id=current_candidate_id,
            prior_reasoning_failures=prior_reasoning_failures,
            current_escalation_step=current_escalation_step,
            clock=active_clock,
            priors=active_priors,
            gate_engine=self._gate_engine,
        )
