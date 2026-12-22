from __future__ import annotations

import datetime
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ai_routing.clock import parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_FUNDING_CLASSES,
    ContractError,
    ExecutionIdentity,
    UsageReceipt,
    assert_no_sensitive_payload,
)
from ai_routing.ledger.reporting import DistributionStats, compute_distribution, normalize_token_total

ALLOWED_BENCHMARK_TASK_TYPES = frozenset({
    "coding",
    "debugging",
    "architecture",
    "tool_use",
    "modality",
    "language",
    "instruction_adherence",
})
ALLOWED_DIFFICULTIES = frozenset({"easy", "medium", "hard"})
ALLOWED_OUTCOME_CLASSES = frozenset({
    "accepted", "model_failure", "escaped_defect", "infra_fault", "unclassified_failure",
})

__all__ = [
    "ALLOWED_BENCHMARK_TASK_TYPES",
    "ALLOWED_DIFFICULTIES",
    "ALLOWED_OUTCOME_CLASSES",
    "AliasReleaseCounts",
    "BenchmarkAggregate",
    "BenchmarkProvenance",
    "BenchmarkRecord",
    "ColdStartPrior",
    "DifficultyBucketMetrics",
    "DifficultyStratumComparison",
    "DomainPreference",
    "HarnessDriftSlice",
    "LocalOutcomeRecord",
    "MatchedReleaseComparator",
    "OmittedBenchmark",
    "ReleaseCohortMetrics",
    "ReleaseComparisonSummary",
    "render_turkish_comparison",
]


def _require_non_empty(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"Expected non-empty string for {field_name!r}")
    return value.strip()


def _normalize_tools(tools: Sequence[str]) -> tuple[str, ...]:
    cleaned: list[str] = []
    for item in tools:
        if not isinstance(item, str) or not item.strip():
            raise ContractError("Tool names must be non-empty strings")
        cleaned.append(item.strip().lower())
    return tuple(sorted(dict.fromkeys(cleaned)))


@dataclass(frozen=True)
class BenchmarkProvenance:
    source: str
    observed_date: str
    dataset: str
    scoring_method: str
    harness: str
    effort: str
    tools: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "source", _require_non_empty(self.source, "source"))
        object.__setattr__(self, "observed_date", _require_non_empty(self.observed_date, "observed_date"))
        object.__setattr__(self, "dataset", _require_non_empty(self.dataset, "dataset"))
        object.__setattr__(self, "scoring_method", _require_non_empty(self.scoring_method, "scoring_method"))
        object.__setattr__(self, "harness", _require_non_empty(self.harness, "harness"))
        object.__setattr__(self, "effort", _require_non_empty(self.effort, "effort").lower())
        object.__setattr__(self, "tools", _normalize_tools(self.tools))

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "observed_date": self.observed_date,
            "dataset": self.dataset,
            "scoring_method": self.scoring_method,
            "harness": self.harness,
            "effort": self.effort,
            "tools": list(self.tools),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkProvenance:
        assert_no_sensitive_payload(data)
        raw_tools = data.get("tools", ())
        if not isinstance(raw_tools, Sequence) or isinstance(raw_tools, (str, bytes)):
            raise ContractError("Expected sequence of strings for 'tools'")
        return cls(
            source=str(data.get("source", "")),
            observed_date=str(data.get("observed_date", "")),
            dataset=str(data.get("dataset", "")),
            scoring_method=str(data.get("scoring_method", "")),
            harness=str(data.get("harness", "")),
            effort=str(data.get("effort", "")),
            tools=tuple(str(t) for t in raw_tools),
        )


@dataclass(frozen=True)
class BenchmarkRecord:
    record_id: str
    model_family: str
    resolved_release: str
    task_type: str
    score: float
    uncertainty: float
    sample_size: int
    provenance: BenchmarkProvenance

    def __post_init__(self) -> None:
        object.__setattr__(self, "record_id", _require_non_empty(self.record_id, "record_id"))
        object.__setattr__(self, "model_family", _require_non_empty(self.model_family, "model_family").lower())
        object.__setattr__(
            self, "resolved_release", _require_non_empty(self.resolved_release, "resolved_release")
        )
        norm_task = _require_non_empty(self.task_type, "task_type").lower()
        if norm_task not in ALLOWED_BENCHMARK_TASK_TYPES:
            raise ContractError(
                f"Unsupported benchmark task_type {self.task_type!r}; expected one of {sorted(ALLOWED_BENCHMARK_TASK_TYPES)}"
            )
        object.__setattr__(self, "task_type", norm_task)
        if isinstance(self.score, bool) or not isinstance(self.score, (int, float)) or not math.isfinite(self.score):
            raise ContractError("Benchmark score must be a finite number")
        object.__setattr__(self, "score", float(self.score))
        if (
            isinstance(self.uncertainty, bool)
            or not isinstance(self.uncertainty, (int, float))
            or not math.isfinite(self.uncertainty)
            or self.uncertainty < 0.0
        ):
            raise ContractError("Benchmark uncertainty must be a finite non-negative number")
        object.__setattr__(self, "uncertainty", float(self.uncertainty))
        if isinstance(self.sample_size, bool) or not isinstance(self.sample_size, int) or self.sample_size < 1:
            raise ContractError("Benchmark sample_size must be a positive integer")

    @property
    def source(self) -> str:
        return self.provenance.source

    @property
    def observed_date(self) -> str:
        return self.provenance.observed_date

    @property
    def dataset(self) -> str:
        return self.provenance.dataset

    @property
    def scoring_method(self) -> str:
        return self.provenance.scoring_method

    @property
    def harness(self) -> str:
        return self.provenance.harness

    @property
    def effort(self) -> str:
        return self.provenance.effort

    @property
    def tools(self) -> tuple[str, ...]:
        return self.provenance.tools

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "task_type": self.task_type,
            "score": self.score,
            "uncertainty": self.uncertainty,
            "sample_size": self.sample_size,
            "provenance": self.provenance.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> BenchmarkRecord:
        assert_no_sensitive_payload(data)
        raw_prov = data.get("provenance")
        if not isinstance(raw_prov, Mapping):
            raise ContractError("BenchmarkRecord.provenance must be a mapping")
        score = data.get("score")
        uncertainty = data.get("uncertainty")
        sample_size = data.get("sample_size")
        if isinstance(score, bool) or not isinstance(score, (int, float)):
            raise ContractError("Expected numeric 'score'")
        if isinstance(uncertainty, bool) or not isinstance(uncertainty, (int, float)):
            raise ContractError("Expected numeric 'uncertainty'")
        if isinstance(sample_size, bool) or not isinstance(sample_size, int):
            raise ContractError("Expected int 'sample_size'")
        return cls(
            record_id=str(data.get("record_id", "")),
            model_family=str(data.get("model_family", "")),
            resolved_release=str(data.get("resolved_release", "")),
            task_type=str(data.get("task_type", "")),
            score=float(score),
            uncertainty=float(uncertainty),
            sample_size=sample_size,
            provenance=BenchmarkProvenance.from_dict(raw_prov),
        )


@dataclass(frozen=True)
class OmittedBenchmark:
    record_id: str
    reasons: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {"record_id": self.record_id, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class BenchmarkAggregate:
    resolved_release: str
    task_type: str
    dataset: str | None
    scoring_method: str | None
    effort: str | None
    tools: tuple[str, ...] | None
    weighted_score: float | None
    combined_uncertainty: float | None
    included_count: int
    total_sample_size: int
    omitted_incompatible_count: int
    omitted_records: tuple[OmittedBenchmark, ...]
    omitted_reasons: tuple[str, ...]
    included_records: tuple[BenchmarkRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolved_release": self.resolved_release,
            "task_type": self.task_type,
            "dataset": self.dataset,
            "scoring_method": self.scoring_method,
            "effort": self.effort,
            "tools": list(self.tools) if self.tools is not None else None,
            "weighted_score": self.weighted_score,
            "combined_uncertainty": self.combined_uncertainty,
            "included_count": self.included_count,
            "total_sample_size": self.total_sample_size,
            "omitted_incompatible_count": self.omitted_incompatible_count,
            "omitted_records": [o.to_dict() for o in self.omitted_records],
            "omitted_reasons": list(self.omitted_reasons),
            "included_records": [r.to_dict() for r in self.included_records],
        }


def common_benchmark_basis(groups: Sequence[Sequence[BenchmarkRecord]]) -> tuple[str, str] | None:
    if not groups:
        return None
    shared = set.intersection(*({(r.dataset, r.scoring_method) for r in group} for group in groups))
    weights = {basis: 0 for basis in shared}
    for group in groups:
        for record in group:
            key = (record.dataset, record.scoring_method)
            if key in weights:
                weights[key] += record.sample_size
    return min(shared, key=lambda key: (-weights[key], key)) if shared else None


class MatchedReleaseComparator:
    def __init__(self, *, min_sample_size: int = 5) -> None:
        if min_sample_size < 1:
            raise ValueError("min_sample_size must be at least 1")
        self._min_sample_size = min_sample_size
        self._benchmarks: list[BenchmarkRecord] = []
        self._benchmark_ids: set[str] = set()
        self._outcomes: list[LocalOutcomeRecord] = []
        self._outcome_ids: set[str] = set()

    @property
    def min_sample_size(self) -> int:
        return self._min_sample_size

    def import_benchmarks(self, records: Sequence[BenchmarkRecord | Mapping[str, Any]]) -> int:
        added = 0
        for item in records:
            parsed = BenchmarkRecord.from_dict(item) if isinstance(item, Mapping) else item
            assert_no_sensitive_payload(parsed.to_dict())
            if parsed.record_id in self._benchmark_ids:
                continue
            self._benchmark_ids.add(parsed.record_id)
            self._benchmarks.append(parsed)
            added += 1
        return added

    def record_outcomes(self, outcomes: Sequence[LocalOutcomeRecord]) -> int:
        added = 0
        for record in outcomes:
            assert_no_sensitive_payload(record.to_dict())
            if record.outcome_id in self._outcome_ids:
                continue
            self._outcome_ids.add(record.outcome_id)
            self._outcomes.append(record)
            added += 1
        return added

    def list_benchmarks(self, *, resolved_release: str | None = None) -> tuple[BenchmarkRecord, ...]:
        if resolved_release is None:
            return tuple(self._benchmarks)
        return tuple(r for r in self._benchmarks if r.resolved_release == resolved_release)

    def list_outcomes(self, *, resolved_release: str | None = None) -> tuple[LocalOutcomeRecord, ...]:
        if resolved_release is None:
            return tuple(self._outcomes)
        return tuple(r for r in self._outcomes if r.resolved_release == resolved_release)

    def aggregate_benchmarks(
        self,
        *,
        resolved_release: str,
        task_type: str,
        dataset: str | None = None,
        scoring_method: str | None = None,
        effort: str | None = None,
        tools: Sequence[str] | None = None,
        harness: str | None = None,
        model_family: str | None = None,
    ) -> BenchmarkAggregate:
        norm_task = _require_non_empty(task_type, "task_type").lower()
        if norm_task not in ALLOWED_BENCHMARK_TASK_TYPES:
            raise ContractError(f"Unsupported benchmark task_type {task_type!r}")
        norm_effort = effort.strip().lower() if effort is not None else None
        norm_tools = _normalize_tools(tools) if tools is not None else None

        release_records = [r for r in self._benchmarks if r.resolved_release == resolved_release]
        if not release_records:
            return BenchmarkAggregate(
                resolved_release=resolved_release,
                task_type=norm_task,
                dataset=dataset,
                scoring_method=scoring_method,
                effort=norm_effort,
                tools=norm_tools,
                weighted_score=None,
                combined_uncertainty=None,
                included_count=0,
                total_sample_size=0,
                omitted_incompatible_count=0,
                omitted_records=(),
                omitted_reasons=(),
                included_records=(),
            )

        target_dataset = dataset
        target_scoring = scoring_method
        target_effort = norm_effort
        target_tools = norm_tools

        if (
            target_dataset is None
            or target_scoring is None
            or target_effort is None
            or target_tools is None
        ):
            basis_candidates = [
                r
                for r in release_records
                if r.task_type == norm_task
                and (target_dataset is None or r.dataset == target_dataset)
                and (target_scoring is None or r.scoring_method == target_scoring)
                and (target_effort is None or r.effort == target_effort)
                and (target_tools is None or r.tools == target_tools)
                and (harness is None or r.harness == harness)
                and (model_family is None or r.model_family == model_family)
            ]
            if basis_candidates:
                basis_groups: dict[tuple[str, str, str, tuple[str, ...]], int] = {}
                for rec in basis_candidates:
                    key = (rec.dataset, rec.scoring_method, rec.effort, rec.tools)
                    basis_groups[key] = basis_groups.get(key, 0) + rec.sample_size
                chosen = sorted(basis_groups.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
                if target_dataset is None:
                    target_dataset = chosen[0]
                if target_scoring is None:
                    target_scoring = chosen[1]
                if target_effort is None:
                    target_effort = chosen[2]
                if target_tools is None:
                    target_tools = chosen[3]

        included: list[BenchmarkRecord] = []
        omitted: list[OmittedBenchmark] = []
        reason_set: set[str] = set()

        for rec in release_records:
            reasons: list[str] = []
            if rec.task_type != norm_task:
                reasons.append("incompatible_task_type")
            if target_dataset is not None and rec.dataset != target_dataset:
                reasons.append("incompatible_dataset")
            if target_scoring is not None and rec.scoring_method != target_scoring:
                reasons.append("incompatible_scoring_method")
            if target_effort is not None and rec.effort != target_effort:
                reasons.append("incompatible_effort")
            if target_tools is not None and rec.tools != target_tools:
                reasons.append("incompatible_tools")
            if harness is not None and rec.harness != harness:
                reasons.append("incompatible_harness")
            if model_family is not None and rec.model_family != model_family:
                reasons.append("incompatible_family")
            if reasons:
                reason_set.update(reasons)
                omitted.append(OmittedBenchmark(record_id=rec.record_id, reasons=tuple(reasons)))
            else:
                included.append(rec)

        if not included:
            return BenchmarkAggregate(
                resolved_release=resolved_release,
                task_type=norm_task,
                dataset=target_dataset,
                scoring_method=target_scoring,
                effort=target_effort,
                tools=target_tools,
                weighted_score=None,
                combined_uncertainty=None,
                included_count=0,
                total_sample_size=0,
                omitted_incompatible_count=len(omitted),
                omitted_records=tuple(omitted),
                omitted_reasons=tuple(sorted(reason_set)),
                included_records=(),
            )

        total_n = sum(r.sample_size for r in included)
        weighted_score = sum(r.score * r.sample_size for r in included) / total_n
        weighted_var = sum(((r.sample_size / total_n) ** 2) * (r.uncertainty ** 2) for r in included)
        between_studies = sum(r.sample_size * (r.score - weighted_score) ** 2 for r in included) / total_n
        combined_uncertainty = math.sqrt(weighted_var + between_studies)

        return BenchmarkAggregate(
            resolved_release=resolved_release,
            task_type=norm_task,
            dataset=target_dataset,
            scoring_method=target_scoring,
            effort=target_effort,
            tools=target_tools,
            weighted_score=weighted_score,
            combined_uncertainty=combined_uncertainty,
            included_count=len(included),
            total_sample_size=total_n,
            omitted_incompatible_count=len(omitted),
            omitted_records=tuple(omitted),
            omitted_reasons=tuple(sorted(reason_set)),
            included_records=tuple(included),
        )

    def compute_cold_start_prior(
        self,
        *,
        model_family: str,
        resolved_release: str,
        predecessor_release: str | None,
        task_type: str,
        discount_factor: float = 0.5,
        max_prior_weight: float = 8.0,
        external_weight_cap: float = 3.0,
        dataset: str | None = None,
        scoring_method: str | None = None,
        effort: str | None = None,
        tools: Sequence[str] | None = None,
    ) -> ColdStartPrior:
        norm_family = _require_non_empty(model_family, "model_family").lower()
        norm_release = _require_non_empty(resolved_release, "resolved_release")
        norm_task = _require_non_empty(task_type, "task_type").lower()
        if norm_task not in ALLOWED_BENCHMARK_TASK_TYPES:
            raise ContractError(f"Unsupported task_type {task_type!r}")
        if (
            isinstance(discount_factor, bool)
            or not isinstance(discount_factor, (int, float))
            or not (0.0 < float(discount_factor) < 1.0)
        ):
            raise ValueError("discount_factor must be strictly between 0.0 and 1.0")
        if max_prior_weight <= 0.0 or external_weight_cap < 0.0:
            raise ValueError("prior weight caps must be positive")
        df = float(discount_factor)

        pred_eval: list[LocalOutcomeRecord] = []
        if predecessor_release is not None:
            pred_eval = [
                r
                for r in self._outcomes
                if r.model_family == norm_family
                and r.resolved_release == predecessor_release
                and r.task_type == norm_task
                and r.is_reasoning_evaluated
            ]

        pred_count = len(pred_eval)
        pred_score: float | None = None
        pred_unc: float | None = None
        borrowed_weight = 0.0
        family_prior_unc: float | None = None
        if pred_count > 0:
            pred_score = sum(1 for r in pred_eval if r.is_clean_accepted) / pred_count
            pred_unc = _binomial_uncertainty(pred_score, pred_count)
            borrowed_weight = min(max_prior_weight, pred_count * df)
            family_prior_unc = min(1.0, pred_unc / df + 0.05 * (1.0 - df))

        ext_agg = self.aggregate_benchmarks(
            resolved_release=norm_release,
            task_type=norm_task,
            dataset=dataset,
            scoring_method=scoring_method,
            effort=effort,
            tools=tools,
        )
        ext_score: float | None = None
        ext_weight = 0.0
        ext_unc: float | None = None
        if external_weight_cap > 0 and ext_agg.weighted_score is not None and 0.0 <= ext_agg.weighted_score <= 1.0:
            ext_score = ext_agg.weighted_score
            ext_weight = min(external_weight_cap, ext_agg.total_sample_size * 0.05)
            ext_unc = min(1.0, (ext_agg.combined_uncertainty or 0.1) + 0.1)

        total_prior_weight = borrowed_weight + ext_weight
        prior_score: float | None = None
        prior_unc: float | None = None
        if total_prior_weight > 0.0:
            weighted_sum = 0.0
            if pred_score is not None and borrowed_weight > 0.0:
                weighted_sum += pred_score * borrowed_weight
            if ext_score is not None and ext_weight > 0.0:
                weighted_sum += ext_score * ext_weight
            prior_score = weighted_sum / total_prior_weight
            if family_prior_unc is not None and ext_unc is not None:
                prior_unc = (family_prior_unc * borrowed_weight + ext_unc * ext_weight) / total_prior_weight
            elif family_prior_unc is not None:
                prior_unc = family_prior_unc
            else:
                prior_unc = ext_unc

        local_eval = [
            r
            for r in self._outcomes
            if r.model_family == norm_family
            and r.resolved_release == norm_release
            and r.task_type == norm_task
            and r.is_reasoning_evaluated
        ]
        local_count = len(local_eval)
        local_score = (
            sum(1 for r in local_eval if r.is_clean_accepted) / local_count if local_count > 0 else None
        )

        total_weight = total_prior_weight + local_count
        if total_weight == 0.0:
            local_share = 0.0
            blended_score: float | None = None
            blended_unc: float | None = None
            prior_source = "uninformative"
        else:
            local_share = local_count / total_weight
            blended_score = (
                (local_score or 0.0) * local_count + (prior_score or 0.0) * total_prior_weight
            ) / total_weight
            if prior_unc is not None:
                blended_unc = prior_unc / math.sqrt(1.0 + local_count / max(total_prior_weight, 1.0))
            else:
                blended_unc = _binomial_uncertainty(local_score or 0.0, local_count)

            if borrowed_weight > 0.0 and ext_weight > 0.0:
                prior_source = "external_benchmark_plus_family_prior"
            elif borrowed_weight > 0.0:
                prior_source = "discounted_family_prior"
            elif ext_weight > 0.0:
                prior_source = "external_benchmark_prior"
            else:
                prior_source = "local_only"

        return ColdStartPrior(
            model_family=norm_family,
            resolved_release=norm_release,
            predecessor_release=predecessor_release,
            task_type=norm_task,
            discount_factor=df,
            predecessor_score=pred_score,
            predecessor_uncertainty=pred_unc,
            predecessor_sample_count=pred_count,
            borrowed_effective_weight=borrowed_weight,
            prior_score=prior_score,
            prior_uncertainty=prior_unc,
            external_benchmark_score=ext_score,
            external_benchmark_weight=ext_weight,
            local_score=local_score,
            local_sample_count=local_count,
            blended_score=blended_score,
            blended_uncertainty=blended_unc,
            local_evidence_share=local_share,
            prior_source=prior_source,
        )

    def _filter_outcomes(
        self,
        *,
        resolved_release: str | None = None,
        task_type: str | None = None,
        domain: str | None = None,
        harness: str | None = None,
        cli_version: str | None = None,
    ) -> list[LocalOutcomeRecord]:
        norm_task = task_type.strip().lower() if task_type is not None else None
        norm_domain = domain.strip().lower() if domain is not None else None
        out: list[LocalOutcomeRecord] = []
        for rec in self._outcomes:
            if resolved_release is not None and rec.resolved_release != resolved_release:
                continue
            if norm_task is not None and rec.task_type != norm_task:
                continue
            if norm_domain is not None and rec.domain != norm_domain:
                continue
            if harness is not None and rec.harness != harness:
                continue
            if cli_version is not None and rec.cli_version != cli_version:
                continue
            out.append(rec)
        return out

    def summarize_release(
        self,
        *,
        resolved_release: str,
        task_type: str | None = None,
        domain: str | None = None,
        harness: str | None = None,
        cli_version: str | None = None,
    ) -> ReleaseCohortMetrics:
        filtered = self._filter_outcomes(
            resolved_release=resolved_release,
            task_type=task_type,
            domain=domain,
            harness=harness,
            cli_version=cli_version,
        )
        return _summarize_records(
            filtered,
            resolved_release=resolved_release,
            task_type=task_type.strip().lower() if task_type is not None else None,
            domain=domain.strip().lower() if domain is not None else None,
            harness=harness,
            cli_version=cli_version,
            min_sample_size=self._min_sample_size,
        )

    def alias_history(self, requested_alias: str) -> tuple[AliasReleaseCounts, ...]:
        norm_alias = _require_non_empty(requested_alias, "requested_alias")
        matching = [r for r in self._outcomes if r.requested_alias == norm_alias]
        if not matching:
            return ()

        grouped: dict[str, list[LocalOutcomeRecord]] = {}
        order_index: dict[str, int] = {}
        for idx, rec in enumerate(matching):
            grouped.setdefault(rec.resolved_release, []).append(rec)
            order_index[rec.resolved_release] = idx

        def instant(value: str) -> datetime.datetime:
            try:
                return parse_utc(value)
            except ValueError:
                return datetime.datetime.min.replace(tzinfo=datetime.UTC)

        latest_release = max(
            grouped.keys(),
            key=lambda rel: (
                max(instant(r.observed_at) for r in grouped[rel]),
                order_index[rel],
            ),
        )

        entries: list[AliasReleaseCounts] = []
        for rel, items in grouped.items():
            accepted = sum(1 for r in items if r.is_clean_accepted)
            failures = sum(1 for r in items if r.is_model_failure)
            defects = sum(1 for r in items if r.is_escaped_defect)
            infra = sum(1 for r in items if r.is_infra_fault)
            timestamps = [r.observed_at for r in items if r.observed_at]
            first_ts = min(timestamps, key=instant) if timestamps else ""
            last_ts = max(timestamps, key=instant) if timestamps else ""
            entries.append(
                AliasReleaseCounts(
                    requested_alias=norm_alias,
                    resolved_release=rel,
                    total_attempts=len(items),
                    reasoning_evaluated_count=len(items) - infra,
                    accepted_clean_count=accepted,
                    model_failure_count=failures,
                    escaped_defect_count=defects,
                    infra_fault_count=infra,
                    first_observed_at=first_ts,
                    last_observed_at=last_ts,
                    is_latest=(rel == latest_release),
                )
            )
        entries.sort(key=lambda e: (instant(e.first_observed_at), e.resolved_release))
        return tuple(entries)

    def detect_harness_drift(
        self,
        *,
        resolved_release: str,
        task_type: str | None = None,
        domain: str | None = None,
    ) -> tuple[HarnessDriftSlice, ...]:
        filtered = self._filter_outcomes(
            resolved_release=resolved_release,
            task_type=task_type,
            domain=domain,
        )
        grouped: dict[tuple[str, str | None], list[LocalOutcomeRecord]] = {}
        for rec in filtered:
            grouped.setdefault((rec.harness, rec.cli_version), []).append(rec)

        slices: list[HarnessDriftSlice] = []
        for (harness, cli_version) in sorted(grouped.keys(), key=lambda k: (k[0], k[1] or "")):
            items = grouped[(harness, cli_version)]
            metrics = _summarize_records(
                items,
                resolved_release=resolved_release,
                task_type=task_type.strip().lower() if task_type is not None else None,
                domain=domain.strip().lower() if domain is not None else None,
                harness=harness,
                cli_version=cli_version,
                min_sample_size=self._min_sample_size,
            )
            slices.append(
                HarnessDriftSlice(
                    resolved_release=resolved_release,
                    harness=harness,
                    cli_version=cli_version,
                    total_attempts=metrics.total_attempts,
                    reasoning_evaluated_count=metrics.reasoning_evaluated_count,
                    accepted_clean_count=metrics.accepted_clean_count,
                    model_failure_count=metrics.model_failure_count,
                    escaped_defect_count=metrics.escaped_defect_count,
                    infra_fault_count=metrics.infra_fault_count,
                    reasoning_acceptance_rate=metrics.reasoning_acceptance_rate,
                    token_distribution=metrics.token_distribution,
                    time_ms_per_accepted_task=metrics.time_ms_per_accepted_task,
                )
            )
        return tuple(slices)

    def _infer_model_family(self, resolved_release: str) -> str | None:
        for rec in self._outcomes:
            if rec.resolved_release == resolved_release:
                return rec.model_family
        for bm in self._benchmarks:
            if bm.resolved_release == resolved_release:
                return bm.model_family
        return None

    def compare_releases(
        self,
        *,
        baseline_release: str,
        candidate_release: str,
        task_type: str | None = None,
        domain: str | None = None,
        harness: str | None = None,
        cli_version: str | None = None,
        require_same_harness: bool = False,
        discount_factor: float = 0.5,
    ) -> ReleaseComparisonSummary:
        norm_task = task_type.strip().lower() if task_type is not None else None
        norm_domain = domain.strip().lower() if domain is not None else None

        base_records = self._filter_outcomes(
            resolved_release=baseline_release,
            task_type=norm_task,
            domain=norm_domain,
            harness=harness,
            cli_version=cli_version,
        )
        cand_records = self._filter_outcomes(
            resolved_release=candidate_release,
            task_type=norm_task,
            domain=norm_domain,
            harness=harness,
            cli_version=cli_version,
        )

        baseline_metrics = _summarize_records(
            base_records,
            resolved_release=baseline_release,
            task_type=norm_task,
            domain=norm_domain,
            harness=harness,
            cli_version=cli_version,
            min_sample_size=self._min_sample_size,
        )
        candidate_metrics = _summarize_records(
            cand_records,
            resolved_release=candidate_release,
            task_type=norm_task,
            domain=norm_domain,
            harness=harness,
            cli_version=cli_version,
            min_sample_size=self._min_sample_size,
        )

        base_slices = self.detect_harness_drift(
            resolved_release=baseline_release,
            task_type=norm_task,
            domain=norm_domain,
        )
        cand_slices = self.detect_harness_drift(
            resolved_release=candidate_release,
            task_type=norm_task,
            domain=norm_domain,
        )

        base_h = {(r.harness, r.cli_version) for r in base_records}
        cand_h = {(r.harness, r.cli_version) for r in cand_records}
        shared_h = base_h & cand_h
        matched_harness_keys = tuple(sorted(shared_h, key=lambda k: (k[0], k[1] or "")))
        harness_drift_detected = base_h != cand_h

        if matched_harness_keys:
            comp_base = [r for r in base_records if (r.harness, r.cli_version) in shared_h]
            comp_cand = [r for r in cand_records if (r.harness, r.cli_version) in shared_h]
        elif require_same_harness:
            comp_base = []
            comp_cand = []
        else:
            comp_base = list(base_records)
            comp_cand = list(cand_records)

        comp_base_eval = [r for r in comp_base if r.is_reasoning_evaluated]
        comp_cand_eval = [r for r in comp_cand if r.is_reasoning_evaluated]

        base_by_task: dict[str, list[LocalOutcomeRecord]] = {}
        for rec in comp_base_eval:
            base_by_task.setdefault(rec.task_id, []).append(rec)
        cand_by_task: dict[str, list[LocalOutcomeRecord]] = {}
        for rec in comp_cand_eval:
            cand_by_task.setdefault(rec.task_id, []).append(rec)

        shared_tasks = sorted(set(base_by_task.keys()) & set(cand_by_task.keys()))
        matched_task_count = len(shared_tasks)
        matched_task_base_rate: float | None = None
        matched_task_cand_rate: float | None = None
        if matched_task_count > 0:
            base_task_scores = [
                sum(1 for r in base_by_task[tid] if r.is_clean_accepted) / len(base_by_task[tid])
                for tid in shared_tasks
            ]
            cand_task_scores = [
                sum(1 for r in cand_by_task[tid] if r.is_clean_accepted) / len(cand_by_task[tid])
                for tid in shared_tasks
            ]
            matched_task_base_rate = sum(base_task_scores) / matched_task_count
            matched_task_cand_rate = sum(cand_task_scores) / matched_task_count

        raw_strata: list[tuple[str, int, int, float, float]] = []
        total_shared_stratum_samples = 0
        for diff in ("easy", "medium", "hard"):
            b_sub = [r for r in comp_base_eval if r.difficulty == diff]
            c_sub = [r for r in comp_cand_eval if r.difficulty == diff]
            if not b_sub or not c_sub:
                continue
            b_rate = sum(1 for r in b_sub if r.is_clean_accepted) / len(b_sub)
            c_rate = sum(1 for r in c_sub if r.is_clean_accepted) / len(c_sub)
            raw_strata.append((diff, len(b_sub), len(c_sub), b_rate, c_rate))
            total_shared_stratum_samples += len(b_sub) + len(c_sub)

        strata: list[DifficultyStratumComparison] = []
        strat_base_rate: float | None = None
        strat_cand_rate: float | None = None
        if raw_strata and total_shared_stratum_samples > 0:
            b_weighted = 0.0
            c_weighted = 0.0
            for diff, b_n, c_n, b_r, c_r in raw_strata:
                weight = (b_n + c_n) / total_shared_stratum_samples
                b_weighted += weight * b_r
                c_weighted += weight * c_r
                strata.append(
                    DifficultyStratumComparison(
                        difficulty=diff,
                        baseline_count=b_n,
                        candidate_count=c_n,
                        baseline_rate=b_r,
                        candidate_rate=c_r,
                        weight=weight,
                        winner=_pick_winner(baseline_release, b_r, candidate_release, c_r),
                    )
                )
            strat_base_rate = b_weighted
            strat_cand_rate = c_weighted

        raw_base_rate = baseline_metrics.reasoning_acceptance_rate
        raw_cand_rate = candidate_metrics.reasoning_acceptance_rate
        raw_winner = _pick_winner(baseline_release, raw_base_rate, candidate_release, raw_cand_rate)

        if matched_task_count >= self._min_sample_size:
            comparison_method = "matched_tasks"
            matched_winner = _pick_winner(
                baseline_release,
                matched_task_base_rate,
                candidate_release,
                matched_task_cand_rate,
            )
        elif (
            sum(row.baseline_count for row in strata) >= self._min_sample_size
            and sum(row.candidate_count for row in strata) >= self._min_sample_size
        ):
            comparison_method = "difficulty_stratified"
            matched_winner = _pick_winner(
                baseline_release,
                strat_base_rate,
                candidate_release,
                strat_cand_rate,
            )
        else:
            comparison_method = "insufficient_overlap"
            matched_winner = None

        simpson_reversal = (
            raw_winner is not None and matched_winner is not None and raw_winner != matched_winner
        )

        cold_prior: ColdStartPrior | None = None
        local_share = 1.0 if candidate_metrics.reasoning_evaluated_count > 0 else 0.0
        if norm_task is not None:
            cand_family = self._infer_model_family(candidate_release)
            base_family = self._infer_model_family(baseline_release)
            if cand_family is not None:
                pred_rel = baseline_release if base_family == cand_family else None
                basis = common_benchmark_basis([
                    [r for r in self.list_benchmarks(resolved_release=rel) if r.task_type == norm_task]
                    for rel in (baseline_release, candidate_release)
                ])
                cold_prior = self.compute_cold_start_prior(
                    dataset=basis[0] if basis else None,
                    scoring_method=basis[1] if basis else None,
                    external_weight_cap=3.0 if basis else 0.0,
                    model_family=cand_family,
                    resolved_release=candidate_release,
                    predecessor_release=pred_rel,
                    task_type=norm_task,
                    discount_factor=discount_factor,
                )
                local_share = cold_prior.local_evidence_share

        def unique_id(records: Sequence[LocalOutcomeRecord]) -> str | None:
            ids = {r.candidate_id for r in records if r.candidate_id}
            return next(iter(ids)) if len(ids) == 1 else None

        return ReleaseComparisonSummary(
            baseline_candidate_id=unique_id(base_records),
            candidate_id=unique_id(cand_records),
            baseline_release=baseline_release,
            candidate_release=candidate_release,
            task_type=norm_task,
            domain=norm_domain,
            baseline_metrics=baseline_metrics,
            candidate_metrics=candidate_metrics,
            matched_task_count=matched_task_count,
            matched_stratum_sample_count=total_shared_stratum_samples,
            matched_harness_keys=matched_harness_keys,
            harness_drift_detected=harness_drift_detected,
            baseline_harness_slices=base_slices,
            candidate_harness_slices=cand_slices,
            difficulty_strata=tuple(strata),
            raw_baseline_rate=raw_base_rate,
            raw_candidate_rate=raw_cand_rate,
            raw_winner=raw_winner,
            stratified_baseline_rate=strat_base_rate,
            stratified_candidate_rate=strat_cand_rate,
            matched_task_baseline_rate=matched_task_base_rate,
            matched_task_candidate_rate=matched_task_cand_rate,
            matched_winner=matched_winner,
            comparison_method=comparison_method,
            simpson_reversal_detected=simpson_reversal,
            local_evidence_share=local_share,
            candidate_cold_start_prior=cold_prior,
        )

    def rank_domain_preferences(
        self,
        *,
        task_type: str | None = None,
        min_sample_size: int | None = None,
    ) -> dict[str, DomainPreference]:
        threshold = self._min_sample_size if min_sample_size is None else min_sample_size
        if threshold < 1:
            raise ValueError("min_sample_size must be at least 1")
        norm_task = task_type.strip().lower() if task_type is not None else None
        filtered = [
            r
            for r in self._filter_outcomes(task_type=norm_task)
            if r.is_reasoning_evaluated
        ]
        by_domain: dict[str, list[LocalOutcomeRecord]] = {}
        for rec in filtered:
            if rec.domain is not None:
                by_domain.setdefault(rec.domain, []).append(rec)

        result: dict[str, DomainPreference] = {}
        for domain in sorted(by_domain.keys()):
            domain_records = by_domain[domain]
            total_domain = len(domain_records)
            diff_counts: dict[str, int] = {}
            for rec in domain_records:
                if rec.difficulty is not None:
                    diff_counts[rec.difficulty] = diff_counts.get(rec.difficulty, 0) + 1
            diff_weights = {d: c / total_domain for d, c in diff_counts.items()}

            by_release: dict[str, list[LocalOutcomeRecord]] = {}
            for rec in domain_records:
                by_release.setdefault(rec.resolved_release, []).append(rec)

            qualifying = {rel: recs for rel, recs in by_release.items() if len(recs) >= threshold}
            insufficient = False
            if not qualifying:
                qualifying = by_release
                insufficient = True

            release_rates: dict[str, float] = {}
            release_counts: dict[str, int] = {}
            for rel, recs in qualifying.items():
                release_counts[rel] = len(recs)
                covered_w = 0.0
                weighted_acc = 0.0
                for diff, w in diff_weights.items():
                    sub = [r for r in recs if r.difficulty == diff]
                    if not sub:
                        continue
                    rate = sum(1 for r in sub if r.is_clean_accepted) / len(sub)
                    weighted_acc += w * rate
                    covered_w += w
                release_rates[rel] = (
                    weighted_acc / covered_w
                    if covered_w > 0.0
                    else sum(1 for r in recs if r.is_clean_accepted) / len(recs)
                )

            ranked = sorted(
                qualifying.keys(),
                key=lambda rel: (-release_rates[rel], -release_counts[rel], rel),
            )
            if len(ranked) >= 2:
                pairwise = self.compare_releases(
                    baseline_release=ranked[1],
                    candidate_release=ranked[0],
                    task_type=norm_task,
                    domain=domain,
                )
                if pairwise.matched_winner == ranked[1]:
                    ranked[0], ranked[1] = ranked[1], ranked[0]

            top = ranked[0]
            runner = ranked[1] if len(ranked) >= 2 else None
            result[domain] = DomainPreference(
                domain=domain,
                task_type=norm_task,
                preferred_release=top,
                preferred_rate=release_rates[top],
                preferred_sample_count=release_counts[top],
                runner_up_release=runner,
                runner_up_rate=release_rates[runner] if runner is not None else None,
                runner_up_sample_count=release_counts[runner] if runner is not None else 0,
                release_rates=dict(sorted(release_rates.items())),
                insufficient_evidence=insufficient,
            )
        return result

    def preferred_release_for(
        self,
        *,
        domain: str,
        task_type: str | None = None,
        min_sample_size: int | None = None,
    ) -> DomainPreference | None:
        norm_domain = _require_non_empty(domain, "domain").lower()
        prefs = self.rank_domain_preferences(task_type=task_type, min_sample_size=min_sample_size)
        return prefs.get(norm_domain)



def _binomial_uncertainty(rate: float, sample_count: int) -> float:
    if sample_count <= 0:
        return 1.0
    clamped = min(1.0, max(0.0, rate))
    se = math.sqrt((clamped * (1.0 - clamped) + 0.01) / sample_count)
    return min(1.0, 1.96 * se)


@dataclass(frozen=True)
class LocalOutcomeRecord:
    outcome_id: str
    task_id: str
    task_type: str
    domain: str | None
    difficulty: str | None
    requested_alias: str
    model_family: str
    resolved_release: str
    harness: str
    cli_version: str | None = None
    effort: str = "medium"
    tools: tuple[str, ...] = ()
    outcome: str = "accepted"
    escaped_defect: bool = False
    fault_class: str | None = None
    total_tokens: int | None = None
    end_to_end_ms: int | None = None
    active_ms: int | None = None
    cost_micros: int | None = None
    funding_class: str = "subscription"
    currency: str = "USD"
    observed_at: str = ""
    review_severity: str | None = None
    escalated: bool = False
    teacher_disagreement: bool = False
    role: str | None = None
    tariff_revision: str | None = None
    execution_identity: ExecutionIdentity | None = None
    candidate_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "outcome_id", _require_non_empty(self.outcome_id, "outcome_id"))
        object.__setattr__(self, "task_id", _require_non_empty(self.task_id, "task_id"))
        norm_task = _require_non_empty(self.task_type, "task_type").lower()
        if norm_task not in ALLOWED_BENCHMARK_TASK_TYPES:
            raise ContractError(f"Unsupported task_type {self.task_type!r}")
        object.__setattr__(self, "task_type", norm_task)
        if self.domain is not None:
            object.__setattr__(self, "domain", _require_non_empty(self.domain, "domain").lower())
        if self.difficulty is not None:
            norm_diff = _require_non_empty(self.difficulty, "difficulty").lower()
            if norm_diff not in ALLOWED_DIFFICULTIES:
                raise ContractError(f"Unsupported difficulty {self.difficulty!r}")
            object.__setattr__(self, "difficulty", norm_diff)
        if self.role is not None:
            object.__setattr__(self, "role", _require_non_empty(self.role, "role").lower())
        object.__setattr__(self, "requested_alias", _require_non_empty(self.requested_alias, "requested_alias"))
        object.__setattr__(self, "model_family", _require_non_empty(self.model_family, "model_family").lower())
        object.__setattr__(
            self, "resolved_release", _require_non_empty(self.resolved_release, "resolved_release")
        )
        object.__setattr__(self, "harness", _require_non_empty(self.harness, "harness"))
        object.__setattr__(self, "effort", _require_non_empty(self.effort, "effort").lower())
        object.__setattr__(self, "tools", _normalize_tools(self.tools))
        norm_outcome = _require_non_empty(self.outcome, "outcome").lower()
        if norm_outcome not in ALLOWED_OUTCOME_CLASSES:
            raise ContractError(f"Unsupported outcome {self.outcome!r}")
        object.__setattr__(self, "outcome", norm_outcome)
        if norm_outcome == "escaped_defect":
            object.__setattr__(self, "escaped_defect", True)
        if self.funding_class not in ALLOWED_FUNDING_CLASSES:
            raise ContractError(f"Unsupported funding_class {self.funding_class!r}")
        if self.total_tokens is not None and (isinstance(self.total_tokens, bool) or self.total_tokens < 0):
            raise ContractError("total_tokens must be a non-negative integer or None")
        if self.end_to_end_ms is not None and (isinstance(self.end_to_end_ms, bool) or self.end_to_end_ms < 0):
            raise ContractError("end_to_end_ms must be a non-negative integer or None")
        if self.active_ms is not None and (isinstance(self.active_ms, bool) or self.active_ms < 0):
            raise ContractError("active_ms must be a non-negative integer or None")
        if self.cost_micros is not None and (isinstance(self.cost_micros, bool) or self.cost_micros < 0):
            raise ContractError("cost_micros must be a non-negative integer or None")
        assert_no_sensitive_payload(self.to_dict())

    @property
    def is_infra_fault(self) -> bool:
        return self.outcome == "infra_fault"

    @property
    def is_escaped_defect(self) -> bool:
        return self.is_reasoning_evaluated and (self.outcome == "escaped_defect" or self.escaped_defect)

    @property
    def is_model_failure(self) -> bool:
        return self.outcome == "model_failure"

    @property
    def is_clean_accepted(self) -> bool:
        return self.outcome == "accepted" and not self.escaped_defect

    @property
    def is_reasoning_evaluated(self) -> bool:
        return self.outcome not in {"infra_fault", "unclassified_failure"}

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome_id": self.outcome_id,
            "task_id": self.task_id,
            "task_type": self.task_type,
            "domain": self.domain,
            "difficulty": self.difficulty,
            "requested_alias": self.requested_alias,
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "effort": self.effort,
            "tools": list(self.tools),
            "outcome": self.outcome,
            "escaped_defect": self.escaped_defect,
            "fault_class": self.fault_class,
            "total_tokens": self.total_tokens,
            "end_to_end_ms": self.end_to_end_ms,
            "active_ms": self.active_ms,
            "cost_micros": self.cost_micros,
            "funding_class": self.funding_class,
            "currency": self.currency,
            "observed_at": self.observed_at,
            "review_severity": self.review_severity,
            "escalated": self.escalated,
            "teacher_disagreement": self.teacher_disagreement,
            "role": self.role,
            "tariff_revision": self.tariff_revision,
            "candidate_id": self.candidate_id,
            "execution_identity": self.execution_identity.to_dict() if self.execution_identity is not None else None,
        }

    @classmethod
    def from_receipt(
        cls,
        receipt: UsageReceipt,
        *,
        task_type: str,
        domain: str | None,
        difficulty: str | None,
        outcome: str | None = None,
        escaped_defect: bool = False,
        fault_class: str | None = None,
        review_severity: str | None = None,
        escalated: bool = False,
        teacher_disagreement: bool = False,
        candidate_id: str | None = None,
    ) -> LocalOutcomeRecord:
        raw_outcome = (outcome if outcome is not None else receipt.outcome).strip().lower()
        if raw_outcome not in ALLOWED_OUTCOME_CLASSES:
            if raw_outcome in {"infra_error", "provider_fault", "provider_error", "timeout", "rate_limited"}:
                raw_outcome = "infra_fault"
            elif raw_outcome in {"failed", "error", "rejected"}:
                raw_outcome = "model_failure"
            elif raw_outcome in {"missed_defect", "defect"}:
                raw_outcome = "escaped_defect"
        tokens_total, _ = normalize_token_total(receipt.tokens)
        return cls(
            outcome_id=receipt.receipt_id,
            task_id=receipt.parent_work_unit_id or receipt.work_unit_id,
            task_type=task_type,
            domain=domain,
            difficulty=difficulty,
            requested_alias=receipt.identity.requested_alias,
            model_family=receipt.identity.model_family,
            resolved_release=receipt.identity.resolved_release or receipt.identity.requested_alias,
            harness=receipt.identity.harness,
            cli_version=receipt.identity.cli_version,
            effort=receipt.identity.effort,
            tools=receipt.identity.tools,
            outcome=raw_outcome,
            escaped_defect=escaped_defect,
            fault_class=fault_class,
            total_tokens=tokens_total,
            end_to_end_ms=receipt.latency.end_to_end_ms,
            active_ms=receipt.latency.execution_ms,
            cost_micros=receipt.cost.amount_micros,
            funding_class=receipt.cost.funding_class,
            currency=receipt.cost.currency or "UNKNOWN",
            observed_at=receipt.observed_at,
            review_severity=review_severity,
            escalated=escalated,
            teacher_disagreement=teacher_disagreement,
            role=receipt.role,
            tariff_revision=receipt.cost.tariff_revision,
            execution_identity=receipt.identity,
            candidate_id=candidate_id,
        )


@dataclass(frozen=True)
class ColdStartPrior:
    model_family: str
    resolved_release: str
    predecessor_release: str | None
    task_type: str
    discount_factor: float
    predecessor_score: float | None
    predecessor_uncertainty: float | None
    predecessor_sample_count: int
    borrowed_effective_weight: float
    prior_score: float | None
    prior_uncertainty: float | None
    external_benchmark_score: float | None
    external_benchmark_weight: float
    local_score: float | None
    local_sample_count: int
    blended_score: float | None
    blended_uncertainty: float | None
    local_evidence_share: float
    prior_source: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_family": self.model_family,
            "resolved_release": self.resolved_release,
            "predecessor_release": self.predecessor_release,
            "task_type": self.task_type,
            "discount_factor": self.discount_factor,
            "predecessor_score": self.predecessor_score,
            "predecessor_uncertainty": self.predecessor_uncertainty,
            "predecessor_sample_count": self.predecessor_sample_count,
            "borrowed_effective_weight": self.borrowed_effective_weight,
            "prior_score": self.prior_score,
            "prior_uncertainty": self.prior_uncertainty,
            "external_benchmark_score": self.external_benchmark_score,
            "external_benchmark_weight": self.external_benchmark_weight,
            "local_score": self.local_score,
            "local_sample_count": self.local_sample_count,
            "blended_score": self.blended_score,
            "blended_uncertainty": self.blended_uncertainty,
            "local_evidence_share": self.local_evidence_share,
            "prior_source": self.prior_source,
        }



@dataclass(frozen=True)
class DifficultyBucketMetrics:
    difficulty: str
    total_attempts: int
    reasoning_evaluated_count: int
    accepted_clean_count: int
    model_failure_count: int
    escaped_defect_count: int
    infra_fault_count: int
    reasoning_acceptance_rate: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty,
            "total_attempts": self.total_attempts,
            "reasoning_evaluated_count": self.reasoning_evaluated_count,
            "accepted_clean_count": self.accepted_clean_count,
            "model_failure_count": self.model_failure_count,
            "escaped_defect_count": self.escaped_defect_count,
            "infra_fault_count": self.infra_fault_count,
            "reasoning_acceptance_rate": self.reasoning_acceptance_rate,
        }


@dataclass(frozen=True)
class ReleaseCohortMetrics:
    resolved_release: str
    task_type: str | None
    domain: str | None
    harness: str | None
    cli_version: str | None
    total_attempts: int
    reasoning_evaluated_count: int
    accepted_clean_count: int
    model_failure_count: int
    escaped_defect_count: int
    infra_fault_count: int
    reasoning_acceptance_rate: float | None
    model_failure_rate: float | None
    escaped_defect_rate: float | None
    infra_fault_rate: float
    escalation_count: int
    teacher_disagreement_count: int
    missingness_rate: float
    token_missingness_rate: float
    latency_missingness_rate: float
    token_distribution: DistributionStats
    latency_distribution: DistributionStats
    tokens_per_accepted_task: float | None
    time_ms_per_accepted_task: float | None
    cost_micros_by_funding_class: dict[str, dict[str, dict[str, int]]]
    cost_micros_per_accepted_by_funding_class: dict[str, dict[str, dict[str, int]]]
    by_difficulty: dict[str, DifficultyBucketMetrics]

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolved_release": self.resolved_release,
            "task_type": self.task_type,
            "domain": self.domain,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "total_attempts": self.total_attempts,
            "reasoning_evaluated_count": self.reasoning_evaluated_count,
            "accepted_clean_count": self.accepted_clean_count,
            "model_failure_count": self.model_failure_count,
            "escaped_defect_count": self.escaped_defect_count,
            "infra_fault_count": self.infra_fault_count,
            "reasoning_acceptance_rate": self.reasoning_acceptance_rate,
            "model_failure_rate": self.model_failure_rate,
            "escaped_defect_rate": self.escaped_defect_rate,
            "infra_fault_rate": self.infra_fault_rate,
            "escalation_count": self.escalation_count,
            "teacher_disagreement_count": self.teacher_disagreement_count,
            "missingness_rate": self.missingness_rate,
            "token_missingness_rate": self.token_missingness_rate,
            "latency_missingness_rate": self.latency_missingness_rate,
            "token_distribution": self.token_distribution.to_dict(),
            "latency_distribution": self.latency_distribution.to_dict(),
            "tokens_per_accepted_task": self.tokens_per_accepted_task,
            "time_ms_per_accepted_task": self.time_ms_per_accepted_task,
            "cost_micros_by_funding_class": {
                fc: dict(sorted(cur.items()))
                for fc, cur in sorted(self.cost_micros_by_funding_class.items())
            },
            "cost_micros_per_accepted_by_funding_class": {
                fc: dict(sorted(cur.items()))
                for fc, cur in sorted(self.cost_micros_per_accepted_by_funding_class.items())
            },
            "by_difficulty": {k: v.to_dict() for k, v in sorted(self.by_difficulty.items())},
        }


@dataclass(frozen=True)
class AliasReleaseCounts:
    requested_alias: str
    resolved_release: str
    total_attempts: int
    reasoning_evaluated_count: int
    accepted_clean_count: int
    model_failure_count: int
    escaped_defect_count: int
    infra_fault_count: int
    first_observed_at: str
    last_observed_at: str
    is_latest: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested_alias": self.requested_alias,
            "resolved_release": self.resolved_release,
            "total_attempts": self.total_attempts,
            "reasoning_evaluated_count": self.reasoning_evaluated_count,
            "accepted_clean_count": self.accepted_clean_count,
            "model_failure_count": self.model_failure_count,
            "escaped_defect_count": self.escaped_defect_count,
            "infra_fault_count": self.infra_fault_count,
            "first_observed_at": self.first_observed_at,
            "last_observed_at": self.last_observed_at,
            "is_latest": self.is_latest,
        }


@dataclass(frozen=True)
class HarnessDriftSlice:
    resolved_release: str
    harness: str
    cli_version: str | None
    total_attempts: int
    reasoning_evaluated_count: int
    accepted_clean_count: int
    model_failure_count: int
    escaped_defect_count: int
    infra_fault_count: int
    reasoning_acceptance_rate: float | None
    token_distribution: DistributionStats
    time_ms_per_accepted_task: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "resolved_release": self.resolved_release,
            "harness": self.harness,
            "cli_version": self.cli_version,
            "total_attempts": self.total_attempts,
            "reasoning_evaluated_count": self.reasoning_evaluated_count,
            "accepted_clean_count": self.accepted_clean_count,
            "model_failure_count": self.model_failure_count,
            "escaped_defect_count": self.escaped_defect_count,
            "infra_fault_count": self.infra_fault_count,
            "reasoning_acceptance_rate": self.reasoning_acceptance_rate,
            "token_distribution": self.token_distribution.to_dict(),
            "time_ms_per_accepted_task": self.time_ms_per_accepted_task,
        }


def _summarize_records(
    records: Sequence[LocalOutcomeRecord],
    *,
    resolved_release: str,
    task_type: str | None,
    domain: str | None,
    harness: str | None,
    cli_version: str | None,
    min_sample_size: int,
) -> ReleaseCohortMetrics:
    total = len(records)
    accepted_clean = sum(1 for r in records if r.is_clean_accepted)
    model_failures = sum(1 for r in records if r.is_model_failure)
    escaped_defects = sum(1 for r in records if r.is_escaped_defect)
    infra_faults = sum(1 for r in records if r.is_infra_fault)
    reasoning_eval = sum(r.is_reasoning_evaluated for r in records)

    reasoning_rate = (accepted_clean / reasoning_eval) if reasoning_eval > 0 else None
    failure_rate = (model_failures / reasoning_eval) if reasoning_eval > 0 else None
    defect_rate = (escaped_defects / reasoning_eval) if reasoning_eval > 0 else None
    infra_rate = (infra_faults / total) if total > 0 else 0.0

    token_dist = compute_distribution([r.total_tokens for r in records], min_sample_size=min_sample_size)
    latency_dist = compute_distribution([r.end_to_end_ms for r in records], min_sample_size=min_sample_size)

    missing_any = sum(1 for r in records if r.total_tokens is None or r.end_to_end_ms is None)
    missingness_rate = (missing_any / total) if total > 0 else 0.0
    token_missingness_rate = (token_dist.unknown_count / total) if total > 0 else 0.0
    latency_missingness_rate = (latency_dist.unknown_count / total) if total > 0 else 0.0

    accepted = [r for r in records if r.is_clean_accepted]
    known_tokens = [r.total_tokens for r in accepted if r.total_tokens is not None]
    known_latencies = [r.end_to_end_ms for r in accepted if r.end_to_end_ms is not None]
    tokens_per_accepted = sum(known_tokens) / len(known_tokens) if known_tokens else None
    time_per_accepted = sum(known_latencies) / len(known_latencies) if known_latencies else None

    cost_by_class: dict[str, dict[str, dict[str, int]]] = {}
    accepted_costs: dict[tuple[str, str, str], list[int]] = {}
    for rec in records:
        if rec.cost_micros is None:
            continue
        revision = rec.tariff_revision or "UNKNOWN"
        bucket = cost_by_class.setdefault(rec.funding_class, {}).setdefault(rec.currency, {})
        bucket[revision] = bucket.get(revision, 0) + rec.cost_micros
        if rec.is_clean_accepted:
            accepted_costs.setdefault((rec.funding_class, rec.currency, revision), []).append(rec.cost_micros)

    cost_per_accepted: dict[str, dict[str, dict[str, int]]] = {}
    for (funding, currency, revision), values in accepted_costs.items():
        averages = cost_per_accepted.setdefault(funding, {}).setdefault(currency, {})
        whole, remainder = divmod(sum(values), len(values))
        averages[revision] = whole + int(2 * remainder >= len(values))

    by_diff: dict[str, DifficultyBucketMetrics] = {}
    for diff in ("easy", "medium", "hard"):
        subset = [r for r in records if r.difficulty == diff]
        if not subset:
            continue
        d_total = len(subset)
        d_acc = sum(1 for r in subset if r.is_clean_accepted)
        d_fail = sum(1 for r in subset if r.is_model_failure)
        d_def = sum(1 for r in subset if r.is_escaped_defect)
        d_infra = sum(1 for r in subset if r.is_infra_fault)
        d_eval = sum(r.is_reasoning_evaluated for r in subset)
        by_diff[diff] = DifficultyBucketMetrics(
            difficulty=diff,
            total_attempts=d_total,
            reasoning_evaluated_count=d_eval,
            accepted_clean_count=d_acc,
            model_failure_count=d_fail,
            escaped_defect_count=d_def,
            infra_fault_count=d_infra,
            reasoning_acceptance_rate=(d_acc / d_eval) if d_eval > 0 else None,
        )

    return ReleaseCohortMetrics(
        resolved_release=resolved_release,
        task_type=task_type,
        domain=domain,
        harness=harness,
        cli_version=cli_version,
        total_attempts=total,
        reasoning_evaluated_count=reasoning_eval,
        accepted_clean_count=accepted_clean,
        model_failure_count=model_failures,
        escaped_defect_count=escaped_defects,
        infra_fault_count=infra_faults,
        reasoning_acceptance_rate=reasoning_rate,
        model_failure_rate=failure_rate,
        escaped_defect_rate=defect_rate,
        infra_fault_rate=infra_rate,
        escalation_count=sum(1 for r in records if r.escalated),
        teacher_disagreement_count=sum(1 for r in records if r.teacher_disagreement),
        missingness_rate=missingness_rate,
        token_missingness_rate=token_missingness_rate,
        latency_missingness_rate=latency_missingness_rate,
        token_distribution=token_dist,
        latency_distribution=latency_dist,
        tokens_per_accepted_task=tokens_per_accepted,
        time_ms_per_accepted_task=time_per_accepted,
        cost_micros_by_funding_class=cost_by_class,
        cost_micros_per_accepted_by_funding_class=cost_per_accepted,
        by_difficulty=by_diff,
    )



def _pick_winner(
    baseline_release: str,
    baseline_rate: float | None,
    candidate_release: str,
    candidate_rate: float | None,
    *,
    tolerance: float = 1e-9,
) -> str | None:
    if baseline_rate is None or candidate_rate is None:
        return None
    diff = candidate_rate - baseline_rate
    if abs(diff) <= tolerance:
        return None
    return candidate_release if diff > 0.0 else baseline_release


@dataclass(frozen=True)
class DifficultyStratumComparison:
    difficulty: str
    baseline_count: int
    candidate_count: int
    baseline_rate: float
    candidate_rate: float
    weight: float
    winner: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "difficulty": self.difficulty,
            "baseline_count": self.baseline_count,
            "candidate_count": self.candidate_count,
            "baseline_rate": self.baseline_rate,
            "candidate_rate": self.candidate_rate,
            "weight": self.weight,
            "winner": self.winner,
        }


@dataclass(frozen=True)
class ReleaseComparisonSummary:
    baseline_release: str
    candidate_release: str
    task_type: str | None
    domain: str | None
    baseline_metrics: ReleaseCohortMetrics
    candidate_metrics: ReleaseCohortMetrics
    matched_task_count: int
    matched_stratum_sample_count: int
    matched_harness_keys: tuple[tuple[str, str | None], ...]
    harness_drift_detected: bool
    baseline_harness_slices: tuple[HarnessDriftSlice, ...]
    candidate_harness_slices: tuple[HarnessDriftSlice, ...]
    difficulty_strata: tuple[DifficultyStratumComparison, ...]
    raw_baseline_rate: float | None
    raw_candidate_rate: float | None
    raw_winner: str | None
    stratified_baseline_rate: float | None
    stratified_candidate_rate: float | None
    matched_task_baseline_rate: float | None
    matched_task_candidate_rate: float | None
    matched_winner: str | None
    comparison_method: str
    simpson_reversal_detected: bool
    local_evidence_share: float
    candidate_cold_start_prior: ColdStartPrior | None = None
    baseline_candidate_id: str | None = None
    candidate_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_release": self.baseline_release,
            "baseline_candidate_id": self.baseline_candidate_id,
            "candidate_id": self.candidate_id,
            "candidate_release": self.candidate_release,
            "task_type": self.task_type,
            "domain": self.domain,
            "baseline_metrics": self.baseline_metrics.to_dict(),
            "candidate_metrics": self.candidate_metrics.to_dict(),
            "matched_task_count": self.matched_task_count,
            "matched_stratum_sample_count": self.matched_stratum_sample_count,
            "matched_harness_keys": [[h, c] for h, c in self.matched_harness_keys],
            "harness_drift_detected": self.harness_drift_detected,
            "baseline_harness_slices": [s.to_dict() for s in self.baseline_harness_slices],
            "candidate_harness_slices": [s.to_dict() for s in self.candidate_harness_slices],
            "difficulty_strata": [s.to_dict() for s in self.difficulty_strata],
            "raw_baseline_rate": self.raw_baseline_rate,
            "raw_candidate_rate": self.raw_candidate_rate,
            "raw_winner": self.raw_winner,
            "stratified_baseline_rate": self.stratified_baseline_rate,
            "stratified_candidate_rate": self.stratified_candidate_rate,
            "matched_task_baseline_rate": self.matched_task_baseline_rate,
            "matched_task_candidate_rate": self.matched_task_candidate_rate,
            "matched_winner": self.matched_winner,
            "comparison_method": self.comparison_method,
            "simpson_reversal_detected": self.simpson_reversal_detected,
            "local_evidence_share": self.local_evidence_share,
            "candidate_cold_start_prior": (
                self.candidate_cold_start_prior.to_dict()
                if self.candidate_cold_start_prior is not None
                else None
            ),
        }



@dataclass(frozen=True)
class DomainPreference:
    domain: str
    task_type: str | None
    preferred_release: str
    preferred_rate: float
    preferred_sample_count: int
    runner_up_release: str | None
    runner_up_rate: float | None
    runner_up_sample_count: int
    release_rates: dict[str, float]
    insufficient_evidence: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "task_type": self.task_type,
            "preferred_release": self.preferred_release,
            "preferred_rate": self.preferred_rate,
            "preferred_sample_count": self.preferred_sample_count,
            "runner_up_release": self.runner_up_release,
            "runner_up_rate": self.runner_up_rate,
            "runner_up_sample_count": self.runner_up_sample_count,
            "release_rates": dict(sorted(self.release_rates.items())),
            "insufficient_evidence": self.insufficient_evidence,
        }


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "bilinmiyor"
    return f"%{value * 100.0:.1f}"


def _fmt_num(value: float | None, suffix: str = "") -> str:
    if value is None:
        return "bilinmiyor"
    return f"{value:.1f}{suffix}"


def render_turkish_comparison(summary: ReleaseComparisonSummary) -> str:
    base = summary.baseline_metrics
    cand = summary.candidate_metrics
    lines: list[str] = [
        f"Sürüm Karşılaştırması: {summary.baseline_release} -> {summary.candidate_release}",
        f"Görev Türü: {summary.task_type or 'tümü'} | Alan: {summary.domain or 'tümü'}",
        (
            f"Eşleşen Görev Sayısı: {summary.matched_task_count} | "
            f"Eşleşen Katman Örneği: {summary.matched_stratum_sample_count} | "
            f"Yöntem: {summary.comparison_method}"
        ),
        (
            f"Eşleşmiş Kazanan: {summary.matched_winner or 'belirsiz'} | "
            f"Ham Kazanan: {summary.raw_winner or 'belirsiz'} | "
            f"Yerel Kanıt Oranı: {_fmt_pct(summary.local_evidence_share)}"
        ),
    ]
    if summary.simpson_reversal_detected:
        lines.append("Uyarı: Simpson paradoksu tespit edildi; ham sıralama eşleşmiş karşılaştırmada tersine döndü.")
    lines.append(
        f"Harness/CLI Kayması: {'evet' if summary.harness_drift_detected else 'hayır'} "
        f"(önceki dilim: {len(summary.baseline_harness_slices)}, yeni dilim: {len(summary.candidate_harness_slices)})"
    )
    for label, metrics in (("Önceki", base), ("Yeni", cand)):
        td = metrics.token_distribution
        lines.extend([
            f"- {label} ({metrics.resolved_release}):",
            (
                f"  Kabul Oranı: {_fmt_pct(metrics.reasoning_acceptance_rate)} | "
                f"Model Hatası: {_fmt_pct(metrics.model_failure_rate)} | "
                f"Kaçan Kusur: {_fmt_pct(metrics.escaped_defect_rate)} | "
                f"Altyapı Arızası: {metrics.infra_fault_count}/{metrics.total_attempts}"
            ),
            (
                f"  Eksiklik Oranı: {_fmt_pct(metrics.missingness_rate)} | "
                f"Token Ortalama/Medyan/P90/P95: "
                f"{_fmt_num(td.mean)} / {_fmt_num(td.median)} / {_fmt_num(td.p90)} / {_fmt_num(td.p95)}"
            ),
            (
                f"  Kabul Başına Token: {_fmt_num(metrics.tokens_per_accepted_task)} | "
                f"Kabul Başına Süre: {_fmt_num(metrics.time_ms_per_accepted_task, ' ms')} | "
                f"Yükseltme: {metrics.escalation_count} | Öğretmen Uyuşmazlığı: {metrics.teacher_disagreement_count}"
            ),
        ])
    if summary.baseline_candidate_id and summary.candidate_id:
        lines.append(
            f"İşlemler: Sabitleme (strict_pin={summary.baseline_candidate_id!r}), "
            f"Devre dışı bırakma (banned_candidates=[{summary.candidate_id!r}]), "
            f"Geri alma (revert -> {summary.baseline_candidate_id!r})."
        )
    else:
        lines.append("Sabitleme ve geri alma için aday kimlikleri belirlenemedi.")
    return "\n".join(lines)
