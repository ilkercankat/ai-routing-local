from __future__ import annotations

from collections.abc import Sequence

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import ContractError
from ai_routing.router.shadow import (
    DelayedDefectCorrection,
    OUTCOME_STATUS_OBSERVED,
    OUTCOME_STATUS_UNOBSERVED,
    ObservedOutcomeRecord,
    PolicyMetricsSnapshot,
    ReplayComparisonReport,
    ReplayEntry,
    ShadowPredictionRecord,
    SplitDataset,
    TeacherHypothesis,
    assert_no_private_shadow_material,
    split_grouped_holdout,
)


class ShadowReplayEngine:
    def __init__(
        self,
        *,
        predictions: Sequence[ShadowPredictionRecord] = (),
        min_evidence_samples: int = 5,
    ) -> None:
        if min_evidence_samples <= 0:
            raise ContractError("min_evidence_samples must be positive")
        self._min_evidence_samples = min_evidence_samples
        self._predictions: dict[str, ShadowPredictionRecord] = {}
        self._outcomes: dict[str, ObservedOutcomeRecord] = {}
        self._teacher_hypotheses: dict[str, list[TeacherHypothesis]] = {}
        self._defect_corrections: dict[str, list[DelayedDefectCorrection]] = {}
        for pred in predictions:
            self.record_prediction(pred)

    @property
    def predictions(self) -> tuple[ShadowPredictionRecord, ...]:
        return tuple(
            sorted(
                self._predictions.values(),
                key=lambda r: (parse_utc(r.recorded_at), r.prediction_id),
            )
        )

    def get_prediction(self, prediction_id: str) -> ShadowPredictionRecord:
        pred = self._predictions.get(prediction_id)
        if pred is None:
            raise ContractError(f"Unknown prediction_id {prediction_id!r}")
        return pred

    def record_prediction(self, prediction: ShadowPredictionRecord) -> ShadowPredictionRecord:
        assert_no_private_shadow_material(prediction.to_dict())
        existing = self._predictions.get(prediction.prediction_id)
        if existing is not None:
            if existing != prediction:
                raise ContractError(f"Conflicting ShadowPredictionRecord for {prediction.prediction_id!r}")
            return existing
        self._predictions[prediction.prediction_id] = prediction
        return prediction

    def record_outcome(self, outcome: ObservedOutcomeRecord) -> ObservedOutcomeRecord:
        assert_no_private_shadow_material(outcome.to_dict())
        pred = self.get_prediction(outcome.prediction_id)
        if outcome.executed_candidate_id not in (pred.active_candidate_id, pred.shadow_candidate_id):
            raise ContractError("Executed candidate matches neither active nor shadow candidate")
        if outcome.work_unit_id != pred.work_unit_id:
            raise ContractError(
                f"Outcome work_unit_id {outcome.work_unit_id!r} does not match prediction {pred.work_unit_id!r}"
            )
        if parse_utc(outcome.observed_at) < parse_utc(pred.recorded_at):
            raise ContractError(
                f"Outcome observed_at {outcome.observed_at!r} precedes prediction recorded_at {pred.recorded_at!r}"
            )
        existing = self._outcomes.get(outcome.prediction_id)
        if existing is not None:
            if existing != outcome:
                raise ContractError(f"Conflicting ObservedOutcomeRecord for {outcome.prediction_id!r}")
            return existing
        self._outcomes[outcome.prediction_id] = outcome
        return outcome

    def record_teacher_hypothesis(self, hypothesis: TeacherHypothesis) -> TeacherHypothesis:
        if hypothesis.is_ground_truth:
            raise ContractError("TeacherHypothesis can never be ground truth")
        assert_no_private_shadow_material(hypothesis.to_dict())
        pred = self.get_prediction(hypothesis.prediction_id)
        if hypothesis.work_unit_id != pred.work_unit_id:
            raise ContractError(
                f"TeacherHypothesis work_unit_id {hypothesis.work_unit_id!r} does not match {pred.work_unit_id!r}"
            )
        bucket = self._teacher_hypotheses.setdefault(hypothesis.prediction_id, [])
        for existing in bucket:
            if existing.hypothesis_id == hypothesis.hypothesis_id:
                if existing != hypothesis:
                    raise ContractError(f"Conflicting TeacherHypothesis {hypothesis.hypothesis_id!r}")
                return existing
        bucket.append(hypothesis)
        return hypothesis

    def apply_delayed_defect_correction(
        self,
        correction: DelayedDefectCorrection,
    ) -> DelayedDefectCorrection:
        assert_no_private_shadow_material(correction.to_dict())
        pred = self.get_prediction(correction.prediction_id)
        if correction.work_unit_id != pred.work_unit_id:
            raise ContractError(
                f"DelayedDefectCorrection work_unit_id {correction.work_unit_id!r} "
                f"does not match {pred.work_unit_id!r}"
            )
        outcome = self._outcomes.get(correction.prediction_id)
        if outcome is None:
            raise ContractError(
                f"Cannot apply delayed defect correction before observed outcome for {correction.prediction_id!r}"
            )
        if correction.remediation_cost_micros and correction.cost_unit != outcome.cost_unit:
            raise ContractError("Correction cost unit differs from outcome")
        if correction.executed_candidate_id != outcome.executed_candidate_id:
            raise ContractError(
                f"DelayedDefectCorrection candidate {correction.executed_candidate_id!r} "
                f"does not match executed candidate {outcome.executed_candidate_id!r}"
            )
        if parse_utc(correction.discovered_at) < parse_utc(outcome.observed_at):
            raise ContractError(
                f"DelayedDefectCorrection discovered_at {correction.discovered_at!r} "
                f"precedes outcome observed_at {outcome.observed_at!r}"
            )
        bucket = self._defect_corrections.setdefault(correction.prediction_id, [])
        for existing in bucket:
            if existing.correction_id == correction.correction_id:
                if existing != correction:
                    raise ContractError(f"Conflicting DelayedDefectCorrection {correction.correction_id!r}")
                return existing
        bucket.append(correction)
        return correction

    def split_holdout(self, *, holdout_fraction: float = 0.2) -> SplitDataset:
        return split_grouped_holdout(self.predictions, holdout_fraction=holdout_fraction)

    def replay(
        self,
        predictions: Sequence[ShadowPredictionRecord] | None = None,
        *,
        min_evidence_samples: int | None = None,
    ) -> ReplayComparisonReport:
        target_predictions = (
            tuple(sorted(predictions, key=lambda r: (parse_utc(r.recorded_at), r.prediction_id)))
            if predictions is not None
            else self.predictions
        )
        eff_min_samples = min_evidence_samples if min_evidence_samples is not None else self._min_evidence_samples
        if eff_min_samples <= 0:
            raise ContractError("min_evidence_samples must be positive")

        entries: list[ReplayEntry] = []
        agreement_count = 0
        disagreement_count = 0
        active_observed_count = 0
        active_unobserved_count = 0
        shadow_observed_count = 0
        shadow_unobserved_count = 0
        infra_fault_count = 0
        teacher_hypothesis_count = 0
        teacher_disagreement_count = 0
        delayed_defect_correction_count = 0

        pre_reasoning_count = 0
        pre_accepted_count = 0
        pre_escaped_defect_count = 0
        pre_cost_micros = 0
        pre_tokens = 0
        pre_elapsed_ms = 0

        post_reasoning_count = 0
        post_accepted_count = 0
        post_escaped_defect_count = 0
        post_cost_micros = 0
        post_tokens = 0
        post_elapsed_ms = 0

        shadow_reasoning_count = 0
        shadow_accepted_count = 0
        weighted_accepts = shadow_weight = 0.0
        missing_propensity = False
        overhead_ms_total = 0.0
        overhead_tokens_total = 0
        has_unobserved_counterfactual = False
        has_zero_propensity_disagreement = False

        cost_fields: dict[str, str] = {}
        for pred in target_predictions:
            outcome = self._outcomes.get(pred.prediction_id)
            hypotheses = tuple(self._teacher_hypotheses.get(pred.prediction_id, ()))
            corrections = tuple(self._defect_corrections.get(pred.prediction_id, ()))

            if pred.disagreement:
                disagreement_count += 1
                if pred.assignment_probability == 0.0:
                    has_zero_propensity_disagreement = True
            else:
                agreement_count += 1

            teacher_hypothesis_count += len(hypotheses)
            teacher_disagreement_count += any(
                h.teacher_candidate_id != pred.active_candidate_id for h in hypotheses
            )
            delayed_defect_correction_count += len(corrections)

            overhead_ms_total += pred.shadow_overhead_ms
            overhead_tokens_total += pred.shadow_overhead_tokens

            active_executed = (
                outcome is not None
                and pred.active_candidate_id is not None
                and outcome.executed_candidate_id == pred.active_candidate_id
            )
            shadow_executed = (
                outcome is not None
                and pred.shadow_candidate_id is not None
                and outcome.executed_candidate_id == pred.shadow_candidate_id
            )

            active_status = OUTCOME_STATUS_OBSERVED if active_executed else OUTCOME_STATUS_UNOBSERVED
            shadow_status = OUTCOME_STATUS_OBSERVED if shadow_executed else OUTCOME_STATUS_UNOBSERVED

            if active_executed:
                active_observed_count += 1
            else:
                active_unobserved_count += 1

            if shadow_executed:
                shadow_observed_count += 1
            else:
                shadow_unobserved_count += 1

            uncertain_cf = pred.disagreement and shadow_status == OUTCOME_STATUS_UNOBSERVED
            if uncertain_cf:
                has_unobserved_counterfactual = True

            infra_excluded = outcome.effective_infra_fault if outcome is not None else False
            if infra_excluded:
                infra_fault_count += 1

            remediation_cost = sum(c.remediation_cost_micros for c in corrections)
            remediation_tokens = sum(c.remediation_tokens for c in corrections)
            remediation_ms = sum(c.remediation_elapsed_ms for c in corrections)

            base_cost = outcome.cost_micros if outcome is not None else 0
            base_tokens = outcome.total_tokens if outcome is not None else None
            base_ms = outcome.elapsed_ms if outcome is not None else 0

            if active_executed and not infra_excluded and outcome is not None:
                if any(outcome.cost_unit):
                    if cost_fields and cost_fields != outcome.cost_fields():
                        raise ContractError("Cannot aggregate different cost units")
                    cost_fields = outcome.cost_fields()
                pre_cost_micros += base_cost
                pre_tokens += outcome.total_tokens
                pre_elapsed_ms += base_ms

                post_cost_micros += base_cost + remediation_cost
                post_tokens += outcome.total_tokens + remediation_tokens
                post_elapsed_ms += base_ms + remediation_ms

            active_acc_pre: bool | None = None
            active_acc_post: bool | None = None
            shadow_acc: bool | None = None

            if active_executed and outcome is not None and not infra_excluded:
                active_acc_pre = outcome.accepted
                reverted = any(c.reverts_acceptance for c in corrections)
                active_acc_post = False if reverted else outcome.accepted

                pre_reasoning_count += 1
                post_reasoning_count += 1
                if active_acc_pre:
                    pre_accepted_count += 1
                if active_acc_post:
                    post_accepted_count += 1
                if outcome.escaped_defect:
                    pre_escaped_defect_count += 1
                if outcome.escaped_defect or bool(corrections):
                    post_escaped_defect_count += 1

            if shadow_executed and outcome is not None and not infra_excluded:
                reverted = any(c.reverts_acceptance for c in corrections)
                shadow_acc = False if reverted else outcome.accepted
                shadow_reasoning_count += 1
                if pred.assignment_probability > 0:
                    weight = 1 / pred.assignment_probability
                    shadow_weight += weight
                    if shadow_acc:
                        weighted_accepts += weight
                else:
                    missing_propensity = True
                if shadow_acc:
                    shadow_accepted_count += 1

            entries.append(
                ReplayEntry(
                    **(outcome.cost_fields() if outcome else {}),
                    prediction_id=pred.prediction_id,
                    work_unit_id=pred.work_unit_id,
                    job_id=pred.job_id,
                    group_id=pred.group_id,
                    recorded_at=pred.recorded_at,
                    active_candidate_id=pred.active_candidate_id,
                    shadow_candidate_id=pred.shadow_candidate_id,
                    disagreement=pred.disagreement,
                    assignment_probability=pred.assignment_probability,
                    active_outcome_status=active_status,
                    shadow_outcome_status=shadow_status,
                    active_accepted_pre_defect=active_acc_pre,
                    active_accepted_post_defect=active_acc_post,
                    shadow_accepted=shadow_acc,
                    infra_fault_excluded_from_reasoning=infra_excluded,
                    delivery_cost_micros=base_cost + remediation_cost,
                    delivery_tokens=None if base_tokens is None else base_tokens + remediation_tokens,
                    delivery_elapsed_ms=base_ms + remediation_ms,
                    shadow_overhead_ms=pred.shadow_overhead_ms,
                    shadow_overhead_tokens=pred.shadow_overhead_tokens,
                    delayed_defect_count=len(corrections),
                    delayed_defect_ids=tuple(c.correction_id for c in corrections),
                    teacher_hypotheses=hypotheses,
                    uncertain_counterfactual=uncertain_cf,
                )
            )

        total_predictions = len(target_predictions)
        disagreement_rate = (disagreement_count / total_predictions) if total_predictions > 0 else 0.0
        overhead_ms_mean = (overhead_ms_total / total_predictions) if total_predictions > 0 else 0.0

        pre_metrics = PolicyMetricsSnapshot(
            **cost_fields,
            observed_reasoning_count=pre_reasoning_count,
            accepted_count=pre_accepted_count,
            acceptance_rate=(pre_accepted_count / pre_reasoning_count) if pre_reasoning_count > 0 else None,
            escaped_defect_count=pre_escaped_defect_count,
            escaped_defect_rate=(
                (pre_escaped_defect_count / pre_reasoning_count) if pre_reasoning_count > 0 else None
            ),
            total_cost_micros=pre_cost_micros,
            total_tokens=pre_tokens,
            total_elapsed_ms=pre_elapsed_ms,
            cost_per_accepted_micros=(pre_cost_micros // pre_accepted_count) if pre_accepted_count > 0 else None,
        )
        post_metrics = PolicyMetricsSnapshot(
            **cost_fields,
            observed_reasoning_count=post_reasoning_count,
            accepted_count=post_accepted_count,
            acceptance_rate=(post_accepted_count / post_reasoning_count) if post_reasoning_count > 0 else None,
            escaped_defect_count=post_escaped_defect_count,
            escaped_defect_rate=(
                (post_escaped_defect_count / post_reasoning_count) if post_reasoning_count > 0 else None
            ),
            total_cost_micros=post_cost_micros,
            total_tokens=post_tokens,
            total_elapsed_ms=post_elapsed_ms,
            cost_per_accepted_micros=(
                (post_cost_micros // post_accepted_count) if post_accepted_count > 0 else None
            ),
        )

        uncertainty_reasons: list[str] = []
        if has_unobserved_counterfactual:
            uncertainty_reasons.append("unobserved_shadow_counterfactuals")
        if pre_reasoning_count < eff_min_samples:
            uncertainty_reasons.append("insufficient_active_samples")
        if shadow_reasoning_count < eff_min_samples:
            uncertainty_reasons.append("insufficient_shadow_samples")
        if has_zero_propensity_disagreement:
            uncertainty_reasons.append("zero_propensity_disagreements")

        return ReplayComparisonReport(
            total_predictions=total_predictions,
            agreement_count=agreement_count,
            disagreement_count=disagreement_count,
            disagreement_rate=disagreement_rate,
            active_observed_count=active_observed_count,
            active_unobserved_count=active_unobserved_count,
            shadow_observed_count=shadow_observed_count,
            shadow_unobserved_count=shadow_unobserved_count,
            infra_fault_count=infra_fault_count,
            teacher_hypothesis_count=teacher_hypothesis_count,
            teacher_disagreement_count=teacher_disagreement_count,
            delayed_defect_correction_count=delayed_defect_correction_count,
            pre_defect_metrics=pre_metrics,
            post_defect_metrics=post_metrics,
            shadow_ipw_acceptance_rate=(
                weighted_accepts / shadow_weight
                if shadow_weight and not missing_propensity and not has_zero_propensity_disagreement
                else None
            ),
            shadow_observed_acceptance_rate=(
                (shadow_accepted_count / shadow_reasoning_count) if shadow_reasoning_count > 0 else None
            ),
            shadow_routing_overhead_ms_total=round(overhead_ms_total, 4),
            shadow_routing_overhead_ms_mean=round(overhead_ms_mean, 4),
            shadow_routing_overhead_tokens_total=overhead_tokens_total,
            uncertain_estimate=bool(uncertainty_reasons),
            uncertainty_reasons=tuple(uncertainty_reasons),
            entries=tuple(entries),
        )
