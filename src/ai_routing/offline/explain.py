from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from ai_routing.clock import Clock, FakeClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    CatalogCandidate,
    ContractError,
    ExecutionIdentity,
    ProjectPolicyV1,
    RouteDecisionV1,
    SnapshotV1,
    TaskDescriptionV1,
)
from ai_routing.router._primitives import compute_switch_penalty
from ai_routing.router.benchmarks import ReleaseComparisonSummary
from ai_routing.router.forecast import (
    DemandForecaster,
    ForecastContext,
    ForecastRouteSelector,
    PoolPressure,
)
from ai_routing.router.gates import EligibilityGateEngine, _verify_capability_proof
from ai_routing.router.priors import DEFAULT_QUALITY_FLOOR_BY_RISK, FamilyPriors
from ai_routing.router.selector import RouteSelector
from ai_routing.router.shadow import (
    ObservedOutcomeRecord,
    ShadowPredictionRecord,
    assert_no_private_shadow_material,
)
from ai_routing.router.explain import (
    AlternativeExplanation,
    DecisionExplanationView,
    MatchedReleaseComparisonView,
    OUTCOME_LABEL_OBSERVED_TR,
    OUTCOME_LABEL_UNOBSERVED_TR,
    OverrideStore,
    ReplayVerificationResult,
    ShadowDisagreementView,
    StoredDecisionEnvelope,
    _find_candidate,
    _format_identity_model,
)


def _compute_evidence_age(
    task: TaskDescriptionV1,
    snapshot: SnapshotV1,
    decision: RouteDecisionV1,
    *,
    now_iso: str,
) -> tuple[float | None, float, str]:
    now = parse_utc(now_iso)
    generated_at = parse_utc(snapshot.generated_at)
    valid_until = parse_utc(snapshot.valid_until)
    snapshot_age = max(0.0, (now - generated_at).total_seconds())

    ages: list[float] = []
    freshness = "expired" if now >= valid_until else "fresh"

    selected_pool_id = decision.selected_pool_id
    selected_pool = next((p for p in snapshot.pools if p.pool_id == selected_pool_id), None)
    relevant_pools = [selected_pool] if selected_pool is not None else list(snapshot.pools)
    for pool in relevant_pools:
        for window in pool.windows:
            obs_dt = parse_utc(window.observed_at)
            age_s = max(0.0, (now - obs_dt).total_seconds())
            ages.append(age_s)
            if window.freshness == "expired":
                freshness = "expired"
            elif freshness != "expired" and (window.freshness in {"stale", "missing"} or age_s > window.validity_seconds):
                freshness = "stale"

    candidate = _find_candidate(snapshot, decision.selected_candidate_id)
    if candidate is not None:
        for capability in EligibilityGateEngine().collect_mandatory_capabilities(task):
            proof, _ = _verify_capability_proof(
                candidate=candidate, capability=capability, proofs=snapshot.capabilities, now=now
            )
            if proof is None:
                return None, round(snapshot_age, 3), "missing"
            ages.append(max(0.0, (now - parse_utc(proof.verified_at)).total_seconds()))

    if ages:
        return round(max(ages), 3), round(snapshot_age, 3), freshness
    return round(snapshot_age, 3), round(snapshot_age, 3), freshness


def _compute_switch_cost(
    task: TaskDescriptionV1,
    policy: ProjectPolicyV1,
    decision: RouteDecisionV1,
    snapshot: SnapshotV1,
) -> tuple[bool, float]:
    if decision.selected_candidate_id is None:
        return False, 0.0
    if task.independent_review_required or task.role.strip().lower() == "final_review":
        return False, 0.0
    if not task.prior_owner_candidate_id and not task.prior_owner_harness:
        return False, 0.0

    selected_cand = next(
        (c for c in snapshot.candidates if c.candidate_id == decision.selected_candidate_id),
        None,
    )
    if selected_cand is None:
        if decision.selected_identity is None:
            return False, 0.0
        selected_cand = CatalogCandidate(
            candidate_id=decision.selected_candidate_id,
            pool_id=decision.selected_pool_id or "",
            entitlement_id="",
            identity=decision.selected_identity,
        )
    is_prior_owner, penalty = compute_switch_penalty(selected_cand, task, policy)
    return (not is_prior_owner), penalty


def _resolve_quality_floor(task: TaskDescriptionV1, policy: ProjectPolicyV1) -> str:
    raw = policy.quality_floor_by_risk.get(task.risk)
    if raw is not None and raw.strip():
        return raw.strip().upper()
    return DEFAULT_QUALITY_FLOOR_BY_RISK.get(task.risk, "A")


def _build_shadow_view(
    decision: RouteDecisionV1,
    shadow_record: ShadowPredictionRecord | None,
    proposed_decision: RouteDecisionV1 | None,
    observed_outcome: ObservedOutcomeRecord | None,
) -> ShadowDisagreementView | None:
    raw = shadow_record.to_dict() if shadow_record is not None else decision.shadow_decision
    if raw is None:
        if proposed_decision is None:
            return None
        raw = {
            "shadow_candidate_id": proposed_decision.selected_candidate_id,
            "shadow_outcome": proposed_decision.outcome,
            "shadow_policy_revision": proposed_decision.policy_revision,
        }
    active = raw.get("active_candidate_id", decision.selected_candidate_id)
    shadow = raw.get("shadow_candidate_id")
    active_outcome = str(raw.get("active_outcome", decision.outcome))
    shadow_outcome = str(raw.get("shadow_outcome", "decline"))
    executed = observed_outcome.executed_candidate_id if observed_outcome else None
    shadow_obs = executed is not None and executed == shadow
    return ShadowDisagreementView(
        prediction_id=str(raw["prediction_id"]) if raw.get("prediction_id") is not None else None,
        disagreement=bool(raw.get("disagreement", active != shadow or active_outcome != shadow_outcome)),
        active_candidate_id=active,
        active_outcome=active_outcome,
        shadow_candidate_id=shadow,
        shadow_outcome=shadow_outcome,
        active_policy_revision=str(raw.get("active_policy_revision", decision.policy_revision)),
        shadow_policy_revision=str(raw.get("shadow_policy_revision", decision.policy_revision)),
        active_outcome_observed=executed is not None and executed == active,
        shadow_outcome_observed=shadow_obs,
        shadow_outcome_label_tr=OUTCOME_LABEL_OBSERVED_TR if shadow_obs else OUTCOME_LABEL_UNOBSERVED_TR,
    )


class DecisionExplainer:
    def __init__(
        self,
        *,
        selector: RouteSelector | ForecastRouteSelector | None = None,
        override_store: OverrideStore | None = None,
        priors: FamilyPriors | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._priors = priors if priors is not None else FamilyPriors.default()
        self._clock = clock
        self._selector: RouteSelector | ForecastRouteSelector = (
            selector if selector is not None else ForecastRouteSelector(priors=self._priors, clock=clock)
        )
        self._override_store = override_store if override_store is not None else OverrideStore(clock=clock)
        self._envelopes: dict[str, StoredDecisionEnvelope] = {}

    @property
    def override_store(self) -> OverrideStore:
        return self._override_store

    @property
    def envelopes(self) -> tuple[StoredDecisionEnvelope, ...]:
        return tuple(self._envelopes.values())

    def _run_selector(
        self,
        selector: RouteSelector | ForecastRouteSelector,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        forecast_context: ForecastContext | None,
        clock: Clock | None,
        priors: FamilyPriors | None,
        pressure_ratios: dict[str, float] | None = None,
    ) -> RouteDecisionV1:
        if isinstance(selector, ForecastRouteSelector):
            return selector.select(
                task,
                policy,
                snapshot,
                context=forecast_context,
                pressure_ratios=pressure_ratios,
                clock=clock,
                priors=priors,
            )
        return selector.select(
            task,
            policy,
            snapshot,
            clock=clock,
            priors=priors,
        )

    def record_decision_envelope(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        decision: RouteDecisionV1,
        *,
        forecast_context: ForecastContext | None = None,
        applied_override_ids: Sequence[str] = (),
        shadow_record: ShadowPredictionRecord | None = None,
        recorded_at: str | None = None,
        priors: FamilyPriors | None = None,
        base_policy: ProjectPolicyV1 | None = None,
        pool_pressures: Mapping[str, float] | None = None,
    ) -> StoredDecisionEnvelope:
        active_priors = priors if priors is not None else self._priors
        if recorded_at is not None:
            ts = recorded_at
        elif self._clock is not None:
            ts = format_utc(self._clock.now())
        else:
            ts = snapshot.generated_at
        envelope = StoredDecisionEnvelope(
            decision_id=decision.decision_id,
            recorded_at=ts,
            task=task,
            policy=policy,
            snapshot=snapshot,
            decision=decision,
            forecast_context=forecast_context,
            applied_override_ids=tuple(applied_override_ids),
            shadow_record=shadow_record,
            priors_fingerprint=active_priors.fingerprint(),
            base_policy=base_policy or policy,
            pool_pressures=dict(pool_pressures or {}),
        )
        self._envelopes[envelope.decision_id] = envelope
        return envelope

    def get_decision_envelope(self, decision_id: str) -> StoredDecisionEnvelope | None:
        return self._envelopes.get(decision_id)

    def decide_and_record(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        *,
        forecast_context: ForecastContext | None = None,
        shadow_record: ShadowPredictionRecord | None = None,
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> tuple[RouteDecisionV1, StoredDecisionEnvelope]:
        active_clock = clock if clock is not None else self._clock
        active_priors = priors if priors is not None else self._priors
        matching_overrides = self._override_store.active_overrides_for(task)
        effective_policy = self._override_store.apply_overrides(policy, task)
        recorded_ts = (
            format_utc(active_clock.now()) if active_clock is not None else snapshot.generated_at
        )
        pressure_ratios: dict[str, float] = {}
        decision = self._run_selector(
            self._selector,
            task,
            effective_policy,
            snapshot,
            forecast_context=forecast_context,
            clock=FakeClock(recorded_ts),
            pressure_ratios=pressure_ratios,
            priors=active_priors,
        )
        envelope = self.record_decision_envelope(
            task,
            effective_policy,
            snapshot,
            decision,
            forecast_context=forecast_context,
            applied_override_ids=tuple(ov.override_id for ov in matching_overrides),
            base_policy=policy,
            pool_pressures=pressure_ratios,
            shadow_record=shadow_record,
            recorded_at=recorded_ts,
            priors=active_priors,
        )
        return decision, envelope

    def replay_stored_decision(
        self,
        decision_id: str,
        *,
        selector: RouteSelector | ForecastRouteSelector | None = None,
        priors: FamilyPriors | None = None,
    ) -> ReplayVerificationResult:
        envelope = self._envelopes.get(decision_id)
        if envelope is None:
            raise ContractError(f"Unknown stored decision_id {decision_id!r}")
        active_selector = selector if selector is not None else self._selector
        active_priors = priors if priors is not None else self._priors
        replayed = self._run_selector(
            active_selector,
            envelope.task,
            envelope.policy,
            envelope.snapshot,
            forecast_context=envelope.forecast_context,
            clock=FakeClock(envelope.recorded_at),
            priors=active_priors,
        )
        mismatches: list[str] = []
        if active_priors.fingerprint() != envelope.priors_fingerprint:
            mismatches.append("priors_fingerprint")
        if replayed.decision_id != envelope.decision.decision_id:
            mismatches.append(f"decision_id:{envelope.decision.decision_id}!={replayed.decision_id}")
        if replayed.outcome != envelope.decision.outcome:
            mismatches.append(f"outcome:{envelope.decision.outcome}!={replayed.outcome}")
        if replayed.selected_candidate_id != envelope.decision.selected_candidate_id:
            mismatches.append(
                f"selected_candidate_id:{envelope.decision.selected_candidate_id}!={replayed.selected_candidate_id}"
            )
        if replayed.tie_break != envelope.decision.tie_break:
            mismatches.append(f"tie_break:{envelope.decision.tie_break}!={replayed.tie_break}")
        return ReplayVerificationResult(
            decision_id=envelope.decision_id,
            original_decision=envelope.decision,
            replayed_decision=replayed,
            exact_match=(len(mismatches) == 0),
            original_policy_revision=envelope.policy.policy_revision,
            replayed_policy_revision=replayed.policy_revision,
            snapshot_revision=envelope.snapshot.revision,
            mismatches=tuple(mismatches),
        )

    def explain_stored_decision(
        self,
        decision_id: str,
        *,
        observed_outcome: ObservedOutcomeRecord | None = None,
        release_comparison: ReleaseComparisonSummary | None = None,
        proposed_decision: RouteDecisionV1 | None = None,
    ) -> DecisionExplanationView:
        envelope = self._envelopes.get(decision_id)
        if envelope is None:
            raise ContractError(f"Unknown stored decision_id {decision_id!r}")
        return self.explain_decision(
            envelope.task,
            envelope.policy,
            envelope.snapshot,
            envelope.decision,
            shadow_record=envelope.shadow_record,
            proposed_decision=proposed_decision,
            observed_outcome=observed_outcome,
            release_comparison=release_comparison,
            forecast_context=envelope.forecast_context,
            applied_override_ids=envelope.applied_override_ids,
            pool_pressures=envelope.pool_pressures,
            clock=FakeClock(envelope.recorded_at),
        )

    def explain_decision(
        self,
        task: TaskDescriptionV1,
        policy: ProjectPolicyV1,
        snapshot: SnapshotV1,
        decision: RouteDecisionV1,
        *,
        shadow_record: ShadowPredictionRecord | None = None,
        proposed_decision: RouteDecisionV1 | None = None,
        observed_outcome: ObservedOutcomeRecord | None = None,
        release_comparison: ReleaseComparisonSummary | None = None,
        forecast_context: ForecastContext | None = None,
        pool_pressures: Mapping[str, PoolPressure | float] | None = None,
        switch_cost: float | None = None,
        applied_override_ids: tuple[str, ...] = (),
        clock: Clock | None = None,
        priors: FamilyPriors | None = None,
    ) -> DecisionExplanationView:
        assert_no_private_shadow_material(task.to_dict(), path="$.task")
        assert_no_private_shadow_material(policy.to_dict(), path="$.policy")
        assert_no_private_shadow_material(decision.to_dict(), path="$.decision")

        active_clock = clock if clock is not None else self._clock
        active_priors = priors if priors is not None else self._priors
        now_dt = active_clock.now() if active_clock is not None else parse_utc(snapshot.generated_at)
        now_iso = format_utc(now_dt)

        if pool_pressures is None:
            forecaster = DemandForecaster(priors=active_priors)
            computed_pressures: Mapping[str, PoolPressure | float] = forecaster.forecast(
                task,
                snapshot,
                context=forecast_context,
                policy=policy,
                clock=active_clock,
            )
        else:
            computed_pressures = dict(pool_pressures)

        pressure_ratios = {
            pid: p.pressure_ratio if isinstance(p, PoolPressure) else p
            for pid, p in sorted(computed_pressures.items())
        }
        selected_pressure: float | None = None
        if decision.selected_pool_id is not None and decision.selected_pool_id in pressure_ratios:
            selected_pressure = pressure_ratios[decision.selected_pool_id]
        elif pressure_ratios:
            selected_pressure = max(pressure_ratios.values())

        switched_owner, computed_switch_cost = _compute_switch_cost(task, policy, decision, snapshot)
        effective_switch_cost = switch_cost if switch_cost is not None else computed_switch_cost

        evidence_age_s, snapshot_age_s, freshness = _compute_evidence_age(
            task,
            snapshot,
            decision,
            now_iso=now_iso,
        )

        shadow_view = _build_shadow_view(decision, shadow_record, proposed_decision, observed_outcome)

        actual_candidate_id = decision.selected_candidate_id
        actual_identity: ExecutionIdentity | None = decision.selected_identity
        if observed_outcome is not None and observed_outcome.executed_candidate_id:
            actual_candidate_id = observed_outcome.executed_candidate_id
            obs_cand = _find_candidate(snapshot, actual_candidate_id)
            actual_identity = obs_cand.identity if obs_cand is not None else None

        proposed_candidate_id: str | None = decision.selected_candidate_id
        proposed_identity: ExecutionIdentity | None = decision.selected_identity
        if shadow_view is not None:
            proposed_identity = None
            proposed_candidate_id = shadow_view.shadow_candidate_id
            prop_cand = _find_candidate(snapshot, proposed_candidate_id)
            if prop_cand is not None:
                proposed_identity = prop_cand.identity
            elif proposed_decision is not None and proposed_candidate_id == proposed_decision.selected_candidate_id:
                proposed_identity = proposed_decision.selected_identity

        executed = observed_outcome.executed_candidate_id if observed_outcome else None
        alternatives = tuple(
            AlternativeExplanation(
                candidate_id=alt.candidate_id,
                model=_format_identity_model(alt.identity) or alt.candidate_id,
                model_family=alt.identity.model_family,
                resolved_release=alt.identity.resolved_release,
                harness=alt.identity.harness,
                effort=alt.identity.effort,
                eligible=alt.eligible,
                score=alt.score,
                rejection_reasons=alt.rejection_reasons,
                outcome_observed=executed == alt.candidate_id,
                outcome_status_tr=OUTCOME_LABEL_OBSERVED_TR if executed == alt.candidate_id else OUTCOME_LABEL_UNOBSERVED_TR,
            )
            for alt in decision.alternatives
        )

        outcome_observed = executed is not None and executed == decision.selected_candidate_id
        outcome_status_tr = OUTCOME_LABEL_OBSERVED_TR if outcome_observed else OUTCOME_LABEL_UNOBSERVED_TR

        target_for_controls = actual_candidate_id or proposed_candidate_id or "<candidate_id>"
        controls = (
            f"Tercih: preference -> {target_for_controls} (kapsam: project={task.project_id}, task_class={task.task_class})",
            f"Sabitleme: strict_pin -> {target_for_controls}",
            f"Yasaklama: ban -> {target_for_controls}",
            f"Geri Alma: policy_rollback -> {policy.policy_revision}",
        )

        comparison_view = (
            MatchedReleaseComparisonView.from_summary(release_comparison)
            if release_comparison is not None
            else None
        )

        return DecisionExplanationView(
            decision_id=decision.decision_id,
            project_id=task.project_id,
            work_unit_id=task.work_unit_id,
            role=task.role,
            domain=task.domain,
            task_class=task.task_class,
            outcome=decision.outcome,
            policy_revision=decision.policy_revision,
            evidence_revision=decision.evidence_revision,
            snapshot_revision=decision.snapshot_revision,
            tie_break=decision.tie_break,
            reason=decision.reason,
            actual_candidate_id=actual_candidate_id,
            actual_model=_format_identity_model(actual_identity),
            actual_harness=actual_identity.harness if actual_identity is not None else None,
            actual_effort=actual_identity.effort if actual_identity is not None else None,
            proposed_candidate_id=proposed_candidate_id,
            proposed_model=_format_identity_model(proposed_identity),
            proposed_harness=proposed_identity.harness if proposed_identity is not None else None,
            proposed_effort=proposed_identity.effort if proposed_identity is not None else None,
            quality_floor=_resolve_quality_floor(task, policy),
            selected_pool_id=decision.selected_pool_id,
            pool_pressure_ratio=selected_pressure,
            pool_pressures=pressure_ratios,
            switch_cost=effective_switch_cost,
            switched_owner=switched_owner,
            prior_owner_candidate_id=task.prior_owner_candidate_id,
            evidence_age_seconds=evidence_age_s,
            snapshot_age_seconds=snapshot_age_s,
            evidence_freshness=freshness,
            alternatives=alternatives,
            outcome_observed=outcome_observed,
            outcome_status_tr=outcome_status_tr,
            observed_accepted=observed_outcome.accepted if outcome_observed and observed_outcome is not None else None,
            observed_escaped_defect=observed_outcome.escaped_defect if outcome_observed and observed_outcome is not None else None,
            shadow_disagreement=shadow_view,
            release_comparison=comparison_view,
            applied_override_ids=applied_override_ids,
            operator_controls_tr=controls,
        )


def _format_costs(costs: dict[str, dict[str, dict[str, int]]]) -> str:
    return ", ".join(
        f"{funding} {unit} {revision} {amount}"
        for funding, units in sorted(costs.items())
        for unit, revisions in sorted(units.items())
        for revision, amount in sorted(revisions.items())
    ) or "veri yok"


def _fmt_pct(value: float | None) -> str:
    if value is None or not math.isfinite(value):
        return "bilinmiyor"
    return f"%{value * 100.0:.1f}"


def _fmt_float(value: float | None, suffix: str = "") -> str:
    if value is None or not math.isfinite(value):
        return "bilinmiyor"
    return f"{value:.1f}{suffix}"


def render_turkish_decision_view(view: DecisionExplanationView) -> str:
    assert_no_private_shadow_material(view.to_dict())

    lines: list[str] = [
        f"Karar Açıklaması: {view.decision_id} ({view.outcome})",
        f"Proje: {view.project_id} | İş Birimi: {view.work_unit_id} | Rol: {view.role} | Alan: {view.domain}",
        f"Görev Sınıfı: {view.task_class} | Politika: {view.policy_revision} | Kanıt: {view.evidence_revision} | Snapshot: r{view.snapshot_revision}",
        (
            f"Gerçekleşen: aday={view.actual_candidate_id or 'yok'} | "
            f"Model: {view.actual_model or 'yok'} | "
            f"Harness: {view.actual_harness or 'yok'} | "
            f"Efor: {view.actual_effort or 'yok'}"
        ),
        (
            f"Önerilen: aday={view.proposed_candidate_id or 'yok'} | "
            f"Model: {view.proposed_model or 'yok'} | "
            f"Harness: {view.proposed_harness or 'yok'} | "
            f"Efor: {view.proposed_effort or 'yok'}"
        ),
        (
            f"Kalite Tabanı: {view.quality_floor} | "
            f"Havuz Baskısı ({view.selected_pool_id or 'genel'}): {_fmt_pct(view.pool_pressure_ratio)} | "
            f"Geçiş Maliyeti: {view.switch_cost:.4f} (sahip değişimi: {'evet' if view.switched_owner else 'hayır'})"
        ),
        (
            f"Kanıt Yaşı: {_fmt_float(view.evidence_age_seconds, ' sn')} "
            f"(tazelik: {view.evidence_freshness}, snapshot yaşı: {view.snapshot_age_seconds:.1f} sn)"
        ),
        f"Sonuç Durumu: {view.outcome_status_tr}",
    ]

    if view.outcome_observed:
        kabul_str = "evet" if view.observed_accepted else "hayır"
        kusur_str = "evet" if view.observed_escaped_defect else "hayır"
        lines.append(f"Gözlenen Yürütme: kabul={kabul_str} | kaçan kusur={kusur_str}")

    if view.shadow_disagreement is not None:
        sd = view.shadow_disagreement
        lines.append(
            f"Gölge Uyuşmazlığı: {'evet' if sd.disagreement else 'hayır'} | "
            f"Aktif: {sd.active_candidate_id or sd.active_outcome} ({sd.active_policy_revision}) | "
            f"Gölge: {sd.shadow_candidate_id or sd.shadow_outcome} ({sd.shadow_policy_revision}) | "
            f"Gölge Sonucu: {sd.shadow_outcome_label_tr}"
        )

    lines.append(f"Eşitlik Bozucu: {view.tie_break} | Gerekçe: {view.reason}")

    if view.applied_override_ids:
        lines.append(f"Uygulanan Operatör Müdahaleleri: {', '.join(view.applied_override_ids)}")

    lines.append("Reddedilen ve Diğer Alternatifler:")
    if not view.alternatives:
        lines.append("- Alternatif kaydı yok.")
    else:
        for alt in view.alternatives:
            reasons_text = ", ".join(alt.rejection_reasons) if alt.rejection_reasons else "yok"
            score_text = f"{alt.score:.4f}" if alt.score is not None else "yok"
            lines.append(
                f"- {alt.candidate_id} (model={alt.model}, harness={alt.harness}, efor={alt.effort}, "
                f"uygun={'evet' if alt.eligible else 'hayır'}, puan={score_text}, "
                f"ret nedenleri=[{reasons_text}], sonuç={alt.outcome_status_tr})"
            )

    if view.release_comparison is not None:
        rc = view.release_comparison
        lines.extend([
            f"Eşleşmiş Sürüm Karşılaştırması: {rc.baseline_release} -> {rc.candidate_release}",
            f"  Simpson paradoksu: {'evet' if rc.simpson_reversal_detected else 'hayır'}",
            f"  Eksik veri oranı: önceki {_fmt_pct(rc.baseline_missingness_rate)}, yeni {_fmt_pct(rc.candidate_missingness_rate)}",
            f"  Kabul başına maliyet (mikro birim): önceki {_format_costs(rc.baseline_cost_per_accepted)}, "
            f"yeni {_format_costs(rc.candidate_cost_per_accepted)}",
            (
                f"  Eşleşen Görev Sayısı: {rc.matched_task_count} | "
                f"Eşleşen Katman Örneği: {rc.matched_stratum_sample_count} | "
                f"Kazanan: {rc.matched_winner or 'belirsiz'} | Yöntem: {rc.comparison_method}"
            ),
            (
                f"  Önceki ({rc.baseline_release}): Kabul={_fmt_pct(rc.baseline_acceptance_rate)} | "
                f"Belirsizlik=±{_fmt_pct(rc.baseline_uncertainty)} | "
                f"Token Ort/P95={_fmt_float(rc.baseline_tokens_mean)}/{_fmt_float(rc.baseline_tokens_p95)} | "
                f"Süre/Kabul={_fmt_float(rc.baseline_time_ms_per_accepted, ' ms')} | "
                f"Sonraki Kusur={rc.baseline_later_defects} ({_fmt_pct(rc.baseline_later_defect_rate)})"
            ),
            (
                f"  Yeni ({rc.candidate_release}): Kabul={_fmt_pct(rc.candidate_acceptance_rate)} | "
                f"Belirsizlik=±{_fmt_pct(rc.candidate_uncertainty)} | "
                f"Token Ort/P95={_fmt_float(rc.candidate_tokens_mean)}/{_fmt_float(rc.candidate_tokens_p95)} | "
                f"Süre/Kabul={_fmt_float(rc.candidate_time_ms_per_accepted, ' ms')} | "
                f"Sonraki Kusur={rc.candidate_later_defects} ({_fmt_pct(rc.candidate_later_defect_rate)})"
            ),
            (
                f"  Harness Kayması: {'evet' if rc.harness_drift_detected else 'hayır'} | "
                f"Yerel Kanıt Oranı: {_fmt_pct(rc.local_evidence_share)}"
            ),
        ])

    if view.operator_controls_tr:
        lines.append("Geri Alınabilir Kontroller:")
        for ctrl in view.operator_controls_tr:
            lines.append(f"- {ctrl}")

    rendered = "\n".join(lines)
    assert_no_private_shadow_material(rendered)
    return rendered
