from __future__ import annotations

import math
from copy import deepcopy
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from ai_routing.clock import Clock, SystemClock, format_utc, parse_utc
from ai_routing.contracts.v1 import (
    ALLOWED_COMPLEXITY_LEVELS,
    ALLOWED_COST_TIERS,
    ALLOWED_RISK_LEVELS,
    CONTRACT_VERSION,
    ContractError,
    ProjectPolicyV1,
    TaskDescriptionV1,
    assert_no_sensitive_payload,
    canonical_payload_hash,
)
from ai_routing.router.priors import EFFORT_RANKS, SEGMENT_RANKS, FamilyPriors, is_flash_lite
from ai_routing.router.shadow import EvaluationCost, TeacherHypothesis, assert_no_private_shadow_material

_RISK_ORDINAL: dict[str, float] = {
    "low": 0.2,
    "medium": 0.5,
    "high": 0.8,
    "critical": 1.0,
    "unknown": 0.7,
}
_COMPLEXITY_ORDINAL: dict[str, float] = {
    "low": 0.25,
    "medium": 0.55,
    "high": 0.9,
    "unknown": 0.65,
}
_BLAST_RADIUS_ORDINAL: dict[str, float] = {
    "local": 0.2,
    "module": 0.5,
    "service": 0.8,
    "system": 1.0,
}
_ARCH_IMPACT_ORDINAL: dict[str, float] = {
    "low": 0.2,
    "medium": 0.6,
    "high": 1.0,
}
_COST_TIER_ORDINAL: dict[str, float] = {
    "free": 0.0,
    "subscription": 0.33,
    "included_credits": 0.66,
    "paid_api": 1.0,
}


class ClassifierError(ContractError):
    pass


def _validate_unit_interval(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"Expected numeric value for {name!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0 or fval > 1.0:
        raise ContractError(f"{name!r} must be within [0.0, 1.0], got {value!r}")
    return fval


def _validate_non_negative_float(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ContractError(f"Expected numeric value for {name!r}")
    fval = float(value)
    if not math.isfinite(fval) or fval < 0.0:
        raise ContractError(f"{name!r} must be non-negative and finite, got {value!r}")
    return fval


def _validate_non_negative_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ContractError(f"{name!r} must be a non-negative integer, got {value!r}")
    return value


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-min(z, 60.0))
        return 1.0 / (1.0 + ez)
    ez = math.exp(max(z, -60.0))
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class CandidateOutcome(EvaluationCost):
    candidate_id: str
    accepted: bool
    quality_score: float = 1.0
    cost_micros: int = 0
    tokens: int = 0
    elapsed_ms: int = 0
    is_infra_fault: bool = False
    failure_cause: str | None = None

    def __post_init__(self) -> None:
        self.validate_cost(self.cost_micros)
        if not self.candidate_id.strip():
            raise ContractError("candidate_id must be non-empty")
        _validate_unit_interval(self.quality_score, "quality_score")
        _validate_non_negative_int(self.tokens, "tokens")
        _validate_non_negative_int(self.elapsed_ms, "elapsed_ms")

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "accepted": self.accepted,
            "quality_score": self.quality_score,
            **self.cost_fields(),
            "cost_micros": self.cost_micros,
            "tokens": self.tokens,
            "elapsed_ms": self.elapsed_ms,
            "is_infra_fault": self.is_infra_fault,
            "failure_cause": self.failure_cause,
        }


@dataclass(frozen=True)
class ClassifierFeatures:
    task_class: str
    risk: str
    domain: str
    complexity: str = "medium"
    uncertainty: str = "medium"
    role: str = "implement"
    blast_radius: str = "local"
    architecture_impact: str = "low"
    prior_attempts: int = 0
    required_capability_count: int = 0
    owner_match: bool = False
    candidate_id: str = ""
    candidate_segment: str = "B"
    candidate_effort: str = "medium"
    candidate_cost_tier: str = "subscription"
    numeric_extras: dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_class.strip():
            raise ContractError("task_class must be non-empty")
        if self.risk not in ALLOWED_RISK_LEVELS:
            raise ContractError(f"Unsupported risk {self.risk!r}")
        if not self.domain.strip():
            raise ContractError("domain must be non-empty")
        if self.complexity not in ALLOWED_COMPLEXITY_LEVELS:
            raise ContractError(f"Unsupported complexity {self.complexity!r}")
        if self.uncertainty not in ALLOWED_COMPLEXITY_LEVELS:
            raise ContractError(f"Unsupported uncertainty {self.uncertainty!r}")
        _validate_non_negative_int(self.prior_attempts, "prior_attempts")
        _validate_non_negative_int(self.required_capability_count, "required_capability_count")
        norm_seg = self.candidate_segment.strip().upper()
        if norm_seg not in SEGMENT_RANKS:
            raise ContractError(f"Unsupported candidate_segment {self.candidate_segment!r}")
        norm_effort = self.candidate_effort.strip().lower()
        if norm_effort not in EFFORT_RANKS:
            raise ContractError(f"Unsupported candidate_effort {self.candidate_effort!r}")
        if self.candidate_cost_tier not in ALLOWED_COST_TIERS:
            raise ContractError(f"Unsupported candidate_cost_tier {self.candidate_cost_tier!r}")
        cleaned_extras: dict[str, float] = {}
        for key, raw_val in self.numeric_extras.items():
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)) or not math.isfinite(raw_val):
                raise ContractError(f"numeric_extras[{key!r}] must be a finite number")
            cleaned_extras[str(key)] = float(raw_val)
        object.__setattr__(self, "candidate_segment", norm_seg)
        object.__setattr__(self, "candidate_effort", norm_effort)
        object.__setattr__(self, "numeric_extras", cleaned_extras)
        assert_no_private_shadow_material(self.to_dict())

    @classmethod
    def from_task_and_candidate(
        cls,
        task: TaskDescriptionV1,
        candidate_id: str,
        *,
        candidate_segment: str = "B",
        candidate_effort: str = "medium",
        candidate_cost_tier: str = "subscription",
        numeric_extras: Mapping[str, float] | None = None,
    ) -> ClassifierFeatures:
        return cls(
            task_class=task.task_class,
            risk=task.risk,
            domain=task.domain,
            complexity=task.complexity,
            uncertainty=task.uncertainty,
            role=task.role,
            blast_radius=task.blast_radius,
            architecture_impact=task.architecture_impact,
            prior_attempts=task.prior_attempts,
            required_capability_count=len(task.required_capabilities) + len(task.required_modalities),
            owner_match=(task.prior_owner_candidate_id == candidate_id),
            candidate_id=candidate_id,
            candidate_segment=candidate_segment,
            candidate_effort=candidate_effort,
            candidate_cost_tier=candidate_cost_tier,
            numeric_extras=dict(numeric_extras) if numeric_extras is not None else {},
        )

    def categorical_tokens(self) -> tuple[str, ...]:
        tc = self.task_class.strip().lower()
        rk = self.risk.strip().lower()
        dm = self.domain.strip().lower()
        cid = self.candidate_id.strip().lower()
        rl = self.role.strip().lower()
        return (
            f"tc={tc}",
            f"rk={rk}",
            f"dm={dm}",
            f"rl={rl}",
            f"cid={cid}",
            f"seg={self.candidate_segment}",
            f"eff={self.candidate_effort}",
            f"tc_cid={tc}|{cid}",
            f"dm_cid={dm}|{cid}",
            f"rk_cid={rk}|{cid}",
            f"tc_rk_cid={tc}|{rk}|{cid}",
            f"tc_dm_cid={tc}|{dm}|{cid}",
        )

    def base_numeric_vector(self) -> tuple[float, ...]:
        return (
            _RISK_ORDINAL.get(self.risk, 0.5),
            _COMPLEXITY_ORDINAL.get(self.complexity, 0.5),
            _COMPLEXITY_ORDINAL.get(self.uncertainty, 0.5),
            _BLAST_RADIUS_ORDINAL.get(self.blast_radius.strip().lower(), 0.5),
            _ARCH_IMPACT_ORDINAL.get(self.architecture_impact.strip().lower(), 0.5),
            min(float(self.prior_attempts), 5.0) / 5.0,
            min(float(self.required_capability_count), 6.0) / 6.0,
            1.0 if self.owner_match else 0.0,
            SEGMENT_RANKS[self.candidate_segment] / 4.0,
            EFFORT_RANKS[self.candidate_effort] / 4.0,
            _COST_TIER_ORDINAL.get(self.candidate_cost_tier, 0.5),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_class": self.task_class,
            "risk": self.risk,
            "domain": self.domain,
            "complexity": self.complexity,
            "uncertainty": self.uncertainty,
            "role": self.role,
            "blast_radius": self.blast_radius,
            "architecture_impact": self.architecture_impact,
            "prior_attempts": self.prior_attempts,
            "required_capability_count": self.required_capability_count,
            "owner_match": self.owner_match,
            "candidate_id": self.candidate_id,
            "candidate_segment": self.candidate_segment,
            "candidate_effort": self.candidate_effort,
            "candidate_cost_tier": self.candidate_cost_tier,
            "numeric_extras": dict(sorted(self.numeric_extras.items())),
        }


@dataclass(frozen=True)
class ClassifierPrediction:
    strategy_name: str
    candidate_id: str
    acceptance_probability: float
    confidence: float
    uncertainty: float
    estimated_latency_ms: float = 0.0
    overhead_tokens: int = 0
    overhead_micros: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.strategy_name.strip():
            raise ContractError("strategy_name must be non-empty")
        if not self.candidate_id.strip():
            raise ContractError("candidate_id must be non-empty")
        _validate_unit_interval(self.acceptance_probability, "acceptance_probability")
        _validate_unit_interval(self.confidence, "confidence")
        _validate_unit_interval(self.uncertainty, "uncertainty")
        _validate_non_negative_float(self.estimated_latency_ms, "estimated_latency_ms")
        _validate_non_negative_int(self.overhead_tokens, "overhead_tokens")
        _validate_non_negative_int(self.overhead_micros, "overhead_micros")
        assert_no_private_shadow_material(self.metadata)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "candidate_id": self.candidate_id,
            "acceptance_probability": self.acceptance_probability,
            "confidence": self.confidence,
            "uncertainty": self.uncertainty,
            "estimated_latency_ms": self.estimated_latency_ms,
            "overhead_tokens": self.overhead_tokens,
            "overhead_micros": self.overhead_micros,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class CohortExample:
    example_id: str
    group_id: str
    recorded_at: str
    task_class: str
    risk: str
    domain: str
    candidate_features: dict[str, ClassifierFeatures]
    baseline_candidate_id: str
    candidate_outcomes: dict[str, CandidateOutcome]
    schema_version: str = CONTRACT_VERSION

    def __post_init__(self) -> None:
        if not self.example_id.strip():
            raise ContractError("example_id must be non-empty")
        if not self.group_id.strip():
            raise ContractError("group_id must be non-empty")
        try:
            parse_utc(self.recorded_at)
        except ValueError as exc:
            raise ContractError(f"Invalid recorded_at timestamp {self.recorded_at!r}") from exc
        if any(cid != value.candidate_id for cid, value in self.candidate_outcomes.items()):
            raise ContractError("Outcome candidate ID does not match its key")
        if not self.candidate_features:
            raise ContractError("candidate_features must be non-empty")
        if self.baseline_candidate_id not in self.candidate_features:
            raise ContractError(
                f"baseline_candidate_id {self.baseline_candidate_id!r} must exist in candidate_features"
            )
        assert_no_private_shadow_material(self.to_dict())

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "example_id": self.example_id,
            "group_id": self.group_id,
            "recorded_at": self.recorded_at,
            "task_class": self.task_class,
            "risk": self.risk,
            "domain": self.domain,
            "candidate_features": {k: v.to_dict() for k, v in sorted(self.candidate_features.items())},
            "baseline_candidate_id": self.baseline_candidate_id,
            "candidate_outcomes": {k: v.to_dict() for k, v in sorted(self.candidate_outcomes.items())},
        }


@runtime_checkable
class RouteClassifier(Protocol):
    @property
    def name(self) -> str: ...

    def fit(self, examples: Sequence[CohortExample]) -> None: ...

    def predict(self, features: ClassifierFeatures) -> ClassifierPrediction: ...

    def score_candidates(
        self,
        candidates: Mapping[str, ClassifierFeatures],
    ) -> tuple[ClassifierPrediction, ...]: ...


def _extract_training_pairs(examples: Sequence[CohortExample]) -> list[tuple[ClassifierFeatures, float]]:
    pairs: list[tuple[ClassifierFeatures, float]] = []
    for ex in examples:
        for cid in sorted(ex.candidate_features):
            outcome = ex.candidate_outcomes.get(cid)
            if outcome is None or outcome.is_infra_fault:
                continue
            pairs.append((ex.candidate_features[cid], 1.0 if outcome.accepted else 0.0))
    return pairs


def _rank_predictions(
    classifier: RouteClassifier,
    candidates: Mapping[str, ClassifierFeatures],
) -> tuple[ClassifierPrediction, ...]:
    preds = [classifier.predict(candidates[cid]) for cid in sorted(candidates)]
    preds.sort(key=lambda p: (-p.acceptance_probability, -p.confidence, p.candidate_id))
    return tuple(preds)


class EmpiricalStatsClassifier:
    def __init__(
        self,
        *,
        name: str = "empirical_stats",
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        simulated_overhead_ms: float = 0.0,
        simulated_overhead_tokens: int = 0,
        simulated_overhead_micros: int = 0,
    ) -> None:
        if (
            not _validate_non_negative_float(prior_alpha, "prior_alpha")
            or not _validate_non_negative_float(prior_beta, "prior_beta")
        ):
            raise ContractError("prior_alpha and prior_beta must be positive")
        self._name = name
        self._prior_alpha = float(prior_alpha)
        self._prior_beta = float(prior_beta)
        self._simulated_overhead_ms = _validate_non_negative_float(simulated_overhead_ms, "simulated_overhead_ms")
        self._simulated_overhead_tokens = _validate_non_negative_int(
            simulated_overhead_tokens, "simulated_overhead_tokens"
        )
        self._simulated_overhead_micros = _validate_non_negative_int(
            simulated_overhead_micros, "simulated_overhead_micros"
        )
        self._exact_counts: dict[tuple[str, str, str, str], list[int]] = {}
        self._tc_dom_counts: dict[tuple[str, str, str], list[int]] = {}
        self._tc_counts: dict[tuple[str, str], list[int]] = {}
        self._cand_counts: dict[str, list[int]] = {}
        self._global_accepted = 0
        self._global_total = 0

    @property
    def name(self) -> str:
        return self._name

    def fit(self, examples: Sequence[CohortExample]) -> None:
        self._exact_counts.clear()
        self._tc_dom_counts.clear()
        self._tc_counts.clear()
        self._cand_counts.clear()
        self._global_accepted = 0
        self._global_total = 0

        for feats, label in _extract_training_pairs(examples):
            acc = 1 if label >= 0.5 else 0
            tc = feats.task_class.strip().lower()
            rk = feats.risk.strip().lower()
            dm = feats.domain.strip().lower()
            cid = feats.candidate_id

            for key_exact in ((tc, rk, dm, cid),):
                bucket = self._exact_counts.setdefault(key_exact, [0, 0])
                bucket[0] += acc
                bucket[1] += 1
            bucket_td = self._tc_dom_counts.setdefault((tc, dm, cid), [0, 0])
            bucket_td[0] += acc
            bucket_td[1] += 1
            bucket_tc = self._tc_counts.setdefault((tc, cid), [0, 0])
            bucket_tc[0] += acc
            bucket_tc[1] += 1
            bucket_c = self._cand_counts.setdefault(cid, [0, 0])
            bucket_c[0] += acc
            bucket_c[1] += 1
            self._global_accepted += acc
            self._global_total += 1

    def predict(self, features: ClassifierFeatures) -> ClassifierPrediction:
        tc = features.task_class.strip().lower()
        rk = features.risk.strip().lower()
        dm = features.domain.strip().lower()
        cid = features.candidate_id

        bucket = (
            self._exact_counts.get((tc, rk, dm, cid))
            or self._tc_dom_counts.get((tc, dm, cid))
            or self._tc_counts.get((tc, cid))
            or self._cand_counts.get(cid)
        )
        if bucket is not None:
            accepted, total = bucket
        else:
            accepted, total = self._global_accepted, self._global_total

        prior_strength = self._prior_alpha + self._prior_beta
        prob = (accepted + self._prior_alpha) / (total + prior_strength)
        confidence = abs(2.0 * prob - 1.0)
        return ClassifierPrediction(
            strategy_name=self._name,
            candidate_id=cid or "unknown",
            acceptance_probability=max(0.0, min(1.0, prob)),
            confidence=max(0.0, min(1.0, confidence)),
            uncertainty=max(0.0, min(1.0, 1.0 - confidence)),
            estimated_latency_ms=self._simulated_overhead_ms,
            overhead_tokens=self._simulated_overhead_tokens,
            overhead_micros=self._simulated_overhead_micros,
            metadata={"support_samples": total},
        )

    def score_candidates(
        self,
        candidates: Mapping[str, ClassifierFeatures],
    ) -> tuple[ClassifierPrediction, ...]:
        return _rank_predictions(self, candidates)


class _FeatureVectorizer:
    def __init__(self) -> None:
        self._token_index: dict[str, int] = {}
        self._extra_keys: tuple[str, ...] = ()

    def fit(self, items: Sequence[ClassifierFeatures]) -> None:
        tokens: set[str] = set()
        extras: set[str] = set()
        for feat in items:
            tokens.update(feat.categorical_tokens())
            extras.update(feat.numeric_extras.keys())
        self._token_index = {tok: idx for idx, tok in enumerate(sorted(tokens))}
        self._extra_keys = tuple(sorted(extras))

    @property
    def dim(self) -> int:
        return 11 + len(self._extra_keys) + len(self._token_index)

    def transform(self, feat: ClassifierFeatures) -> list[float]:
        vec = list(feat.base_numeric_vector())
        for key in self._extra_keys:
            value = feat.numeric_extras.get(key, 0.0)
            vec.append(value / (1.0 + abs(value)))
        cat_vec = [0.0] * len(self._token_index)
        for tok in feat.categorical_tokens():
            idx = self._token_index.get(tok)
            if idx is not None:
                cat_vec[idx] = 1.0
        vec.extend(cat_vec)
        return vec


class LogisticRouteClassifier:
    def __init__(
        self,
        *,
        name: str = "logistic_regression",
        learning_rate: float = 0.25,
        l2_reg: float = 0.01,
        epochs: int = 120,
        simulated_overhead_ms: float = 0.0,
        simulated_overhead_tokens: int = 0,
        simulated_overhead_micros: int = 0,
    ) -> None:
        if not _validate_non_negative_float(learning_rate, "learning_rate"):
            raise ContractError("learning_rate must be positive and finite")
        _validate_non_negative_float(l2_reg, "l2_reg")
        if not _validate_non_negative_int(epochs, "epochs"):
            raise ContractError("epochs must be positive")
        self._name = name
        self._learning_rate = float(learning_rate)
        self._l2_reg = float(l2_reg)
        self._epochs = int(epochs)
        self._simulated_overhead_ms = _validate_non_negative_float(simulated_overhead_ms, "simulated_overhead_ms")
        self._simulated_overhead_tokens = _validate_non_negative_int(
            simulated_overhead_tokens, "simulated_overhead_tokens"
        )
        self._simulated_overhead_micros = _validate_non_negative_int(
            simulated_overhead_micros, "simulated_overhead_micros"
        )
        self._vectorizer = _FeatureVectorizer()
        self._weights: list[float] = []
        self._bias: float = 0.0
        self._sample_count: int = 0

    @property
    def name(self) -> str:
        return self._name

    def fit(self, examples: Sequence[CohortExample]) -> None:
        pairs = _extract_training_pairs(examples)
        self._sample_count = len(pairs)
        if not pairs:
            self._weights = []
            self._bias = 0.0
            return

        self._vectorizer.fit([f for f, _ in pairs])
        dim = self._vectorizer.dim
        xs = [self._vectorizer.transform(f) for f, _ in pairs]
        ys = [y for _, y in pairs]

        weights = [0.0] * dim
        bias = 0.0
        n = float(len(xs))

        for _ in range(self._epochs):
            grad_w = [0.0] * dim
            grad_b = 0.0
            for x_vec, y in zip(xs, ys, strict=True):
                z = bias + sum(w * x for w, x in zip(weights, x_vec, strict=True))
                err = _sigmoid(z) - y
                grad_b += err
                for j, x_val in enumerate(x_vec):
                    if x_val != 0.0:
                        grad_w[j] += err * x_val
            bias -= self._learning_rate * (grad_b / n)
            for j in range(dim):
                weights[j] -= self._learning_rate * ((grad_w[j] / n) + self._l2_reg * weights[j])

        self._weights = weights
        self._bias = bias

    def predict(self, features: ClassifierFeatures) -> ClassifierPrediction:
        cid = features.candidate_id or "unknown"
        if not self._weights or self._sample_count == 0:
            return ClassifierPrediction(
                strategy_name=self._name,
                candidate_id=cid,
                acceptance_probability=0.5,
                confidence=0.0,
                uncertainty=1.0,
                estimated_latency_ms=self._simulated_overhead_ms,
                overhead_tokens=self._simulated_overhead_tokens,
                overhead_micros=self._simulated_overhead_micros,
                metadata={"training_samples": 0},
            )
        x_vec = self._vectorizer.transform(features)
        z = self._bias + sum(w * x for w, x in zip(self._weights, x_vec, strict=True))
        prob = _sigmoid(z)
        confidence = abs(2.0 * prob - 1.0)
        return ClassifierPrediction(
            strategy_name=self._name,
            candidate_id=cid,
            acceptance_probability=max(0.0, min(1.0, prob)),
            confidence=confidence,
            uncertainty=max(0.0, min(1.0, 1.0 - confidence)),
            estimated_latency_ms=self._simulated_overhead_ms,
            overhead_tokens=self._simulated_overhead_tokens,
            overhead_micros=self._simulated_overhead_micros,
            metadata={"training_samples": self._sample_count},
        )

    def score_candidates(
        self,
        candidates: Mapping[str, ClassifierFeatures],
    ) -> tuple[ClassifierPrediction, ...]:
        return _rank_predictions(self, candidates)


class SimilarityRouteClassifier:
    def __init__(
        self,
        *,
        name: str = "similarity_knn",
        k: int = 5,
        simulated_overhead_ms: float = 0.0,
        simulated_overhead_tokens: int = 0,
        simulated_overhead_micros: int = 0,
    ) -> None:
        if not _validate_non_negative_int(k, "k"):
            raise ContractError("k must be positive")
        self._name = name
        self._k = int(k)
        self._simulated_overhead_ms = _validate_non_negative_float(simulated_overhead_ms, "simulated_overhead_ms")
        self._simulated_overhead_tokens = _validate_non_negative_int(
            simulated_overhead_tokens, "simulated_overhead_tokens"
        )
        self._simulated_overhead_micros = _validate_non_negative_int(
            simulated_overhead_micros, "simulated_overhead_micros"
        )
        self._vectorizer = _FeatureVectorizer()
        self._memory: list[tuple[list[float], float, float]] = []

    @property
    def name(self) -> str:
        return self._name

    def fit(self, examples: Sequence[CohortExample]) -> None:
        pairs = _extract_training_pairs(examples)
        self._memory.clear()
        if not pairs:
            return
        self._vectorizer.fit([f for f, _ in pairs])
        for feat, label in pairs:
            vec = self._vectorizer.transform(feat)
            norm = math.sqrt(sum(v * v for v in vec))
            self._memory.append((vec, norm, label))

    def predict(self, features: ClassifierFeatures) -> ClassifierPrediction:
        cid = features.candidate_id or "unknown"
        if not self._memory:
            return ClassifierPrediction(
                strategy_name=self._name,
                candidate_id=cid,
                acceptance_probability=0.5,
                confidence=0.0,
                uncertainty=1.0,
                estimated_latency_ms=self._simulated_overhead_ms,
                overhead_tokens=self._simulated_overhead_tokens,
                overhead_micros=self._simulated_overhead_micros,
                metadata={"neighbors_used": 0},
            )
        q_vec = self._vectorizer.transform(features)
        q_norm = math.sqrt(sum(v * v for v in q_vec))
        scored: list[tuple[float, int, float]] = []
        for idx, (m_vec, m_norm, label) in enumerate(self._memory):
            if q_norm == 0.0 or m_norm == 0.0:
                sim = 0.0
            else:
                dot = sum(a * b for a, b in zip(q_vec, m_vec, strict=True))
                sim = max(0.0, dot / (q_norm * m_norm))
            scored.append((sim, idx, label))

        scored.sort(key=lambda item: (-item[0], item[1]))
        top_k = scored[: min(self._k, len(scored))]
        weight_sum = sum(item[0] for item in top_k)
        if weight_sum <= 0.0:
            prob = sum(item[2] for item in top_k) / len(top_k)
        else:
            prob = sum(item[0] * item[2] for item in top_k) / weight_sum

        confidence = abs(2.0 * prob - 1.0)
        return ClassifierPrediction(
            strategy_name=self._name,
            candidate_id=cid,
            acceptance_probability=max(0.0, min(1.0, prob)),
            confidence=confidence,
            uncertainty=max(0.0, min(1.0, 1.0 - confidence)),
            estimated_latency_ms=self._simulated_overhead_ms,
            overhead_tokens=self._simulated_overhead_tokens,
            overhead_micros=self._simulated_overhead_micros,
            metadata={"neighbors_used": len(top_k)},
        )

    def score_candidates(
        self,
        candidates: Mapping[str, ClassifierFeatures],
    ) -> tuple[ClassifierPrediction, ...]:
        return _rank_predictions(self, candidates)


@dataclass(frozen=True)
class _TreeNode:
    prediction: float
    sample_count: int
    accepted_count: int
    feature_index: int | None = None
    threshold: float | None = None
    left: _TreeNode | None = None
    right: _TreeNode | None = None


def _gini_impurity(accepted: int, total: int) -> float:
    if total <= 0:
        return 0.0
    p = accepted / total
    return 1.0 - (p * p + (1.0 - p) * (1.0 - p))


class DecisionTreeRouteClassifier:
    def __init__(
        self,
        *,
        name: str = "decision_tree",
        max_depth: int = 2,
        min_samples_leaf: int = 2,
        prior_alpha: float = 1.0,
        prior_beta: float = 1.0,
        simulated_overhead_ms: float = 0.0,
        simulated_overhead_tokens: int = 0,
        simulated_overhead_micros: int = 0,
    ) -> None:
        if not _validate_non_negative_int(max_depth, "max_depth"):
            raise ContractError("max_depth must be a positive integer")
        if not _validate_non_negative_int(min_samples_leaf, "min_samples_leaf"):
            raise ContractError("min_samples_leaf must be a positive integer")
        if (
            not _validate_non_negative_float(prior_alpha, "prior_alpha")
            or not _validate_non_negative_float(prior_beta, "prior_beta")
        ):
            raise ContractError("prior_alpha and prior_beta must be positive")
        self._name = name
        self._max_depth = int(max_depth)
        self._min_samples_leaf = int(min_samples_leaf)
        self._prior_alpha = float(prior_alpha)
        self._prior_beta = float(prior_beta)
        self._simulated_overhead_ms = _validate_non_negative_float(simulated_overhead_ms, "simulated_overhead_ms")
        self._simulated_overhead_tokens = _validate_non_negative_int(
            simulated_overhead_tokens, "simulated_overhead_tokens"
        )
        self._simulated_overhead_micros = _validate_non_negative_int(
            simulated_overhead_micros, "simulated_overhead_micros"
        )
        self._vectorizer = _FeatureVectorizer()
        self._root: _TreeNode | None = None

    @property
    def name(self) -> str:
        return self._name

    def _smoothed_prob(self, accepted: int, total: int) -> float:
        return (accepted + self._prior_alpha) / (total + self._prior_alpha + self._prior_beta)

    def _build_node(self, samples: list[tuple[list[float], int]], depth: int) -> _TreeNode:
        total = len(samples)
        accepted = sum(lbl for _, lbl in samples)
        prob = self._smoothed_prob(accepted, total)
        if (
            depth >= self._max_depth
            or total < 2 * self._min_samples_leaf
            or accepted == 0
            or accepted == total
        ):
            return _TreeNode(prediction=prob, sample_count=total, accepted_count=accepted)

        parent_gini = _gini_impurity(accepted, total)
        best_gain = 0.0
        best_feat: int | None = None
        best_thresh: float | None = None
        dim = self._vectorizer.dim

        for feat_idx in range(dim):
            ordered = sorted(((vec[feat_idx], lbl) for vec, lbl in samples), key=lambda item: item[0])
            left_n = 0
            left_acc = 0
            for pos in range(total - 1):
                val, lbl = ordered[pos]
                left_n += 1
                left_acc += lbl
                next_val = ordered[pos + 1][0]
                if val == next_val:
                    continue
                right_n = total - left_n
                if left_n < self._min_samples_leaf or right_n < self._min_samples_leaf:
                    continue
                right_acc = accepted - left_acc
                weighted_gini = (left_n / total) * _gini_impurity(left_acc, left_n) + (
                    right_n / total
                ) * _gini_impurity(right_acc, right_n)
                gain = parent_gini - weighted_gini
                if gain > best_gain + 1e-12:
                    best_gain = gain
                    best_feat = feat_idx
                    best_thresh = (val + next_val) / 2.0

        if best_feat is None or best_thresh is None:
            return _TreeNode(prediction=prob, sample_count=total, accepted_count=accepted)

        left_samples = [item for item in samples if item[0][best_feat] <= best_thresh]
        right_samples = [item for item in samples if item[0][best_feat] > best_thresh]
        return _TreeNode(
            prediction=prob,
            sample_count=total,
            accepted_count=accepted,
            feature_index=best_feat,
            threshold=best_thresh,
            left=self._build_node(left_samples, depth + 1),
            right=self._build_node(right_samples, depth + 1),
        )

    def fit(self, examples: Sequence[CohortExample]) -> None:
        pairs = _extract_training_pairs(examples)
        if not pairs:
            self._root = None
            return
        self._vectorizer.fit([f for f, _ in pairs])
        encoded = [(self._vectorizer.transform(feat), 1 if label >= 0.5 else 0) for feat, label in pairs]
        self._root = self._build_node(encoded, depth=0)

    def predict(self, features: ClassifierFeatures) -> ClassifierPrediction:
        cid = features.candidate_id or "unknown"
        if self._root is None:
            return ClassifierPrediction(
                strategy_name=self._name,
                candidate_id=cid,
                acceptance_probability=0.5,
                confidence=0.0,
                uncertainty=1.0,
                estimated_latency_ms=self._simulated_overhead_ms,
                overhead_tokens=self._simulated_overhead_tokens,
                overhead_micros=self._simulated_overhead_micros,
                metadata={"tree_depth": 0, "leaf_samples": 0},
            )

        vec = self._vectorizer.transform(features)
        node = self._root
        depth = 0
        while node.feature_index is not None and node.threshold is not None:
            if vec[node.feature_index] <= node.threshold and node.left is not None:
                node = node.left
            elif node.right is not None:
                node = node.right
            else:
                break
            depth += 1

        prob = max(0.0, min(1.0, node.prediction))
        confidence = abs(2.0 * prob - 1.0)
        return ClassifierPrediction(
            strategy_name=self._name,
            candidate_id=cid,
            acceptance_probability=prob,
            confidence=confidence,
            uncertainty=max(0.0, min(1.0, 1.0 - confidence)),
            estimated_latency_ms=self._simulated_overhead_ms,
            overhead_tokens=self._simulated_overhead_tokens,
            overhead_micros=self._simulated_overhead_micros,
            metadata={"tree_depth": depth, "leaf_samples": node.sample_count},
        )

    def score_candidates(
        self,
        candidates: Mapping[str, ClassifierFeatures],
    ) -> tuple[ClassifierPrediction, ...]:
        return _rank_predictions(self, candidates)


@dataclass(frozen=True)
class CohortSplit:
    train: tuple[CohortExample, ...]
    holdout: tuple[CohortExample, ...]
    train_group_ids: tuple[str, ...]
    holdout_group_ids: tuple[str, ...]
    boundary_recorded_at: str | None
    group_overlap_count: int
    temporal_leakage_count: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "train_example_ids": [e.example_id for e in self.train],
            "holdout_example_ids": [e.example_id for e in self.holdout],
            "train_group_ids": list(self.train_group_ids),
            "holdout_group_ids": list(self.holdout_group_ids),
            "boundary_recorded_at": self.boundary_recorded_at,
            "group_overlap_count": self.group_overlap_count,
            "temporal_leakage_count": self.temporal_leakage_count,
        }


def split_cohort_holdout(
    examples: Sequence[CohortExample],
    *,
    holdout_fraction: float = 0.2,
) -> CohortSplit:
    if (
        isinstance(holdout_fraction, bool)
        or not isinstance(holdout_fraction, (int, float))
        or not math.isfinite(holdout_fraction)
        or holdout_fraction <= 0.0
        or holdout_fraction >= 1.0
    ):
        raise ContractError(f"holdout_fraction must be in (0.0, 1.0), got {holdout_fraction!r}")

    if not examples:
        return CohortSplit(
            train=(),
            holdout=(),
            train_group_ids=(),
            holdout_group_ids=(),
            boundary_recorded_at=None,
            group_overlap_count=0,
            temporal_leakage_count=0,
        )

    grouped: dict[str, list[CohortExample]] = {}
    for ex in examples:
        grouped.setdefault(ex.group_id, []).append(ex)

    ordered_groups: list[tuple[str, list[CohortExample]]] = []
    for gid, items in grouped.items():
        items_sorted = sorted(items, key=lambda e: (parse_utc(e.recorded_at), e.example_id))
        ordered_groups.append((gid, items_sorted))

    ordered_groups.sort(
        key=lambda entry: (
            parse_utc(entry[1][0].recorded_at),
            parse_utc(entry[1][-1].recorded_at),
            entry[0],
        )
    )

    if len(ordered_groups) == 1:
        gid, items_sorted = ordered_groups[0]
        return CohortSplit(
            train=tuple(items_sorted),
            holdout=(),
            train_group_ids=(gid,),
            holdout_group_ids=(),
            boundary_recorded_at=None,
            group_overlap_count=0,
            temporal_leakage_count=0,
        )

    target_holdout = max(1, round(len(examples) * holdout_fraction))
    cut_idx = len(ordered_groups) - 1
    accumulated = len(ordered_groups[cut_idx][1])
    while cut_idx > 1 and accumulated < target_holdout:
        next_count = accumulated + len(ordered_groups[cut_idx - 1][1])
        if abs(next_count - target_holdout) <= abs(accumulated - target_holdout):
            cut_idx -= 1
            accumulated = next_count
        else:
            break

    def _leakage_at(idx: int) -> int:
        max_train_ts = max(parse_utc(e.recorded_at) for _, grp in ordered_groups[:idx] for e in grp)
        return sum(1 for _, grp in ordered_groups[idx:] for e in grp if parse_utc(e.recorded_at) < max_train_ts)

    if _leakage_at(cut_idx) > 0:
        best_idx = cut_idx
        best_leak = _leakage_at(cut_idx)
        for cand_idx in range(1, len(ordered_groups)):
            size = sum(len(group) for _, group in ordered_groups[cand_idx:])
            if abs(size - target_holdout) > max(abs(accumulated - target_holdout), target_holdout // 4):
                continue
            leak = _leakage_at(cand_idx)
            if leak < best_leak or (
                leak == best_leak and abs(cand_idx - cut_idx) < abs(best_idx - cut_idx)
            ):
                best_leak = leak
                best_idx = cand_idx
        cut_idx = best_idx

    train_groups = ordered_groups[:cut_idx]
    holdout_groups = ordered_groups[cut_idx:]

    train_items = tuple(
        sorted(
            (e for _, grp in train_groups for e in grp),
            key=lambda e: (parse_utc(e.recorded_at), e.example_id),
        )
    )
    holdout_items = tuple(
        sorted(
            (e for _, grp in holdout_groups for e in grp),
            key=lambda e: (parse_utc(e.recorded_at), e.example_id),
        )
    )
    train_gids = tuple(gid for gid, _ in train_groups)
    holdout_gids = tuple(gid for gid, _ in holdout_groups)
    overlap = len(set(train_gids) & set(holdout_gids))

    max_train_dt = parse_utc(train_items[-1].recorded_at)
    temporal_leakage = sum(1 for e in holdout_items if parse_utc(e.recorded_at) < max_train_dt)
    boundary = holdout_items[0].recorded_at

    return CohortSplit(
        train=train_items,
        holdout=holdout_items,
        train_group_ids=train_gids,
        holdout_group_ids=holdout_gids,
        boundary_recorded_at=boundary,
        group_overlap_count=overlap,
        temporal_leakage_count=temporal_leakage,
    )


@dataclass(frozen=True)
class StrategyEvalReport(EvaluationCost):
    strategy_name: str
    is_baseline: bool
    sample_count: int
    infra_fault_count: int
    accepted_count: int
    accepted_work_rate: float
    quality_per_accepted_job: float
    gross_accepted_work_score: float
    overhead_penalty_score: float
    net_accepted_work_score: float
    net_gain_vs_baseline: float
    classification_latency_ms: float
    total_classification_latency_ms: float
    resource_overhead_tokens: int
    resource_overhead_micros: int
    delivery_cost_micros: int
    delivery_tokens: int
    delivery_elapsed_ms: int
    cost_per_accepted_micros: int | None
    vendor_dependencies: tuple[str, ...] = ()
    paired_gain_ci95: tuple[float, float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_name": self.strategy_name,
            "is_baseline": self.is_baseline,
            "sample_count": self.sample_count,
            "infra_fault_count": self.infra_fault_count,
            "accepted_count": self.accepted_count,
            "accepted_work_rate": self.accepted_work_rate,
            "quality_per_accepted_job": self.quality_per_accepted_job,
            "gross_accepted_work_score": self.gross_accepted_work_score,
            "overhead_penalty_score": self.overhead_penalty_score,
            "net_accepted_work_score": self.net_accepted_work_score,
            "net_gain_vs_baseline": self.net_gain_vs_baseline,
            "classification_latency_ms": self.classification_latency_ms,
            "total_classification_latency_ms": self.total_classification_latency_ms,
            "resource_overhead_tokens": self.resource_overhead_tokens,
            "resource_overhead_micros": self.resource_overhead_micros,
            **self.cost_fields(),
            "delivery_cost_micros": self.delivery_cost_micros,
            "delivery_tokens": self.delivery_tokens,
            "delivery_elapsed_ms": self.delivery_elapsed_ms,
            "cost_per_accepted_micros": self.cost_per_accepted_micros,
            "paired_gain_ci95": self.paired_gain_ci95,
            "vendor_dependencies": list(self.vendor_dependencies),
        }


@dataclass(frozen=True)
class ClassifierComparisonResult:
    baseline_report: StrategyEvalReport
    reports: tuple[StrategyEvalReport, ...]
    split: CohortSplit
    holdout_example_ids: tuple[str, ...]
    train_count: int
    holdout_count: int
    group_overlap_count: int
    temporal_leakage_count: int

    @property
    def reports_by_name(self) -> dict[str, StrategyEvalReport]:
        return {r.strategy_name: r for r in self.reports}

    def to_dict(self) -> dict[str, Any]:
        return {
            "baseline_report": self.baseline_report.to_dict(),
            "reports": [r.to_dict() for r in self.reports],
            "split": self.split.to_dict(),
            "holdout_example_ids": list(self.holdout_example_ids),
            "train_count": self.train_count,
            "holdout_count": self.holdout_count,
            "group_overlap_count": self.group_overlap_count,
            "temporal_leakage_count": self.temporal_leakage_count,
        }


class ClassifierEvaluator:
    def __init__(
        self,
        *,
        min_evidence_samples: int = 5,
        holdout_fraction: float = 0.25,
        latency_penalty_per_ms: float = 0.0005,
        token_penalty_per_1k: float = 0.02,
        cost_penalty_per_1k_micros: float = 0.01,
        min_net_gain: float = 0.0,
        timer: Callable[[], float] | None = None,
    ) -> None:
        if not _validate_non_negative_int(min_evidence_samples, "min_evidence_samples"):
            raise ContractError("min_evidence_samples must be positive")
        self._min_evidence_samples = int(min_evidence_samples)
        self._holdout_fraction = _validate_unit_interval(holdout_fraction, "holdout_fraction")
        self._latency_penalty_per_ms = _validate_non_negative_float(
            latency_penalty_per_ms, "latency_penalty_per_ms"
        )
        self._token_penalty_per_1k = _validate_non_negative_float(token_penalty_per_1k, "token_penalty_per_1k")
        self._cost_penalty_per_1k_micros = _validate_non_negative_float(
            cost_penalty_per_1k_micros, "cost_penalty_per_1k_micros"
        )
        self._min_net_gain = _validate_non_negative_float(min_net_gain, "min_net_gain")
        self._timer: Callable[[], float] = timer if timer is not None else (lambda: 0.0)

    def _compute_overhead_penalty(
        self,
        *,
        mean_latency_ms: float,
        mean_overhead_tokens: float,
        mean_overhead_micros: float,
    ) -> float:
        return (
            mean_latency_ms * self._latency_penalty_per_ms
            + (mean_overhead_tokens / 1000.0) * self._token_penalty_per_1k
            + (mean_overhead_micros / 1000.0) * self._cost_penalty_per_1k_micros
        )

    def _evaluate_one(
        self,
        *,
        strategy_name: str,
        is_baseline: bool,
        holdout: Sequence[CohortExample],
        classifier: RouteClassifier | None,
        baseline_net_score: float | None,
    ) -> StrategyEvalReport:
        reasoning_samples = 0
        infra_faults = 0
        accepted_count = 0
        accepted_quality_sum = 0.0
        delivery_cost_micros = 0
        delivery_tokens = 0
        delivery_elapsed_ms = 0
        total_latency_ms = 0.0
        overhead_tokens = 0
        overhead_micros = 0

        cost_fields: dict[str, str] = {}
        paired_groups: dict[str, int] = {}
        for ex in holdout:
            if is_baseline or classifier is None:
                chosen_id = ex.baseline_candidate_id
            else:
                started = self._timer()
                ranked = classifier.score_candidates(ex.candidate_features)
                measured_ms = max(0.0, (self._timer() - started) * 1000.0)
                if not ranked:
                    chosen_id = ex.baseline_candidate_id
                else:
                    top = ranked[0]
                    chosen_id = top.candidate_id
                    total_latency_ms += measured_ms + top.estimated_latency_ms
                    overhead_tokens += top.overhead_tokens
                    overhead_micros += top.overhead_micros

            outcome = ex.candidate_outcomes.get(chosen_id)
            if outcome is None:
                raise ContractError(f"missing outcome for {chosen_id}")
            if any(outcome.cost_unit):
                if cost_fields and outcome.cost_fields() != cost_fields:
                    raise ContractError("Cannot aggregate different cost units")
                cost_fields = outcome.cost_fields()
            delivery_cost_micros += outcome.cost_micros
            delivery_tokens += outcome.tokens
            delivery_elapsed_ms += outcome.elapsed_ms
            if any(ex.candidate_outcomes[cid].is_infra_fault for cid in ex.candidate_features):
                infra_faults += 1
                continue
            paired_groups[ex.group_id] = paired_groups.get(ex.group_id, 0) + 1
            reasoning_samples += 1
            if outcome.accepted:
                accepted_count += 1
                accepted_quality_sum += outcome.quality_score

        evaluated_decisions = len(holdout)
        mean_latency_ms = (total_latency_ms / evaluated_decisions) if evaluated_decisions > 0 else 0.0
        mean_tokens = (overhead_tokens / evaluated_decisions) if evaluated_decisions > 0 else 0.0
        mean_micros = (overhead_micros / evaluated_decisions) if evaluated_decisions > 0 else 0.0

        accepted_work_rate = (accepted_count / reasoning_samples) if reasoning_samples > 0 else 0.0
        quality_per_accepted = (accepted_quality_sum / accepted_count) if accepted_count > 0 else 0.0
        gross_score = (accepted_quality_sum / reasoning_samples) if reasoning_samples > 0 else 0.0
        overhead_penalty = (
            0.0
            if is_baseline
            else self._compute_overhead_penalty(
                mean_latency_ms=mean_latency_ms,
                mean_overhead_tokens=mean_tokens,
                mean_overhead_micros=mean_micros,
            )
        )
        net_score = gross_score - overhead_penalty
        net_gain = 0.0 if (is_baseline or baseline_net_score is None) else (net_score - baseline_net_score)
        cost_per_accepted = (delivery_cost_micros // accepted_count) if accepted_count > 0 else None

        interval = None
        if not is_baseline and reasoning_samples:
            # Hoeffding for paired quality differences in [-1, 1], independent across groups only.
            weight_sq = sum((n / reasoning_samples) ** 2 for n in paired_groups.values())
            radius = math.sqrt(2 * math.log(40) * weight_sq)
            interval = (net_gain - radius, net_gain + radius)

        return StrategyEvalReport(
            **cost_fields,
            paired_gain_ci95=interval,
            strategy_name=strategy_name,
            is_baseline=is_baseline,
            sample_count=reasoning_samples,
            infra_fault_count=infra_faults,
            accepted_count=accepted_count,
            accepted_work_rate=accepted_work_rate,
            quality_per_accepted_job=quality_per_accepted,
            gross_accepted_work_score=gross_score,
            overhead_penalty_score=overhead_penalty,
            net_accepted_work_score=net_score,
            net_gain_vs_baseline=net_gain,
            classification_latency_ms=round(mean_latency_ms, 6),
            total_classification_latency_ms=round(total_latency_ms, 6),
            resource_overhead_tokens=overhead_tokens,
            resource_overhead_micros=overhead_micros,
            delivery_cost_micros=delivery_cost_micros,
            delivery_tokens=delivery_tokens,
            delivery_elapsed_ms=delivery_elapsed_ms,
            cost_per_accepted_micros=cost_per_accepted,
            vendor_dependencies=(),
        )

    def compare(
        self,
        examples: Sequence[CohortExample],
        classifiers: Sequence[RouteClassifier],
        *,
        train_examples: Sequence[CohortExample] | None = None,
        holdout_examples: Sequence[CohortExample] | None = None,
    ) -> ClassifierComparisonResult:
        if (train_examples is None) != (holdout_examples is None):
            raise ContractError("train_examples and holdout_examples must both be provided or both omitted")

        if train_examples is not None and holdout_examples is not None:
            train_tuple = tuple(sorted(train_examples, key=lambda e: (parse_utc(e.recorded_at), e.example_id)))
            holdout_tuple = tuple(sorted(holdout_examples, key=lambda e: (parse_utc(e.recorded_at), e.example_id)))
            train_gids = tuple(sorted({e.group_id for e in train_tuple}))
            holdout_gids = tuple(sorted({e.group_id for e in holdout_tuple}))
            overlap = len(set(train_gids) & set(holdout_gids))
            if overlap > 0:
                raise ContractError(f"Explicit train/holdout split has {overlap} overlapping group_ids")
            max_train_dt = parse_utc(train_tuple[-1].recorded_at) if train_tuple else None
            temporal_leakage = (
                sum(1 for e in holdout_tuple if parse_utc(e.recorded_at) < max_train_dt)
                if max_train_dt is not None
                else 0
            )
            split = CohortSplit(
                train=train_tuple,
                holdout=holdout_tuple,
                train_group_ids=train_gids,
                holdout_group_ids=holdout_gids,
                boundary_recorded_at=holdout_tuple[0].recorded_at if holdout_tuple else None,
                group_overlap_count=overlap,
                temporal_leakage_count=temporal_leakage,
            )
        else:
            split = split_cohort_holdout(examples, holdout_fraction=self._holdout_fraction)

        seen_names: set[str] = {"deterministic_baseline"}
        for clf in classifiers:
            if clf.name in seen_names:
                raise ContractError(f"Duplicate classifier strategy name {clf.name!r}")
            seen_names.add(clf.name)

        for ex in split.holdout:
            missing = ex.candidate_features.keys() - ex.candidate_outcomes.keys()
            if missing:
                raise ContractError(f"missing counterfactual outcomes for {ex.example_id}: {sorted(missing)}")

        baseline_report = self._evaluate_one(
            strategy_name="deterministic_baseline",
            is_baseline=True,
            holdout=split.holdout,
            classifier=None,
            baseline_net_score=None,
        )

        reports: list[StrategyEvalReport] = [baseline_report]
        for original in classifiers:
            clf = deepcopy(original)
            clf.fit(split.train)
            reports.append(
                self._evaluate_one(
                    strategy_name=clf.name,
                    is_baseline=False,
                    holdout=split.holdout,
                    classifier=clf,
                    baseline_net_score=baseline_report.net_accepted_work_score,
                )
            )

        return ClassifierComparisonResult(
            baseline_report=baseline_report,
            reports=tuple(reports),
            split=split,
            holdout_example_ids=tuple(e.example_id for e in split.holdout),
            train_count=len(split.train),
            holdout_count=len(split.holdout),
            group_overlap_count=split.group_overlap_count,
            temporal_leakage_count=split.temporal_leakage_count,
        )

    def select_active_strategy(
        self,
        comparison: ClassifierComparisonResult,
        *,
        min_evidence_samples: int | None = None,
        min_net_gain: float | None = None,
    ) -> ActiveStrategySelection:
        eff_min_samples = (
            min_evidence_samples if min_evidence_samples is not None else self._min_evidence_samples
        )
        if not _validate_non_negative_int(eff_min_samples, "eff_min_samples"):
            raise ContractError("min_evidence_samples must be positive")
        eff_min_gain = min_net_gain if min_net_gain is not None else self._min_net_gain
        baseline = comparison.baseline_report
        non_baseline = [r for r in comparison.reports if not r.is_baseline]

        _validate_non_negative_float(eff_min_gain, "min_net_gain")
        if comparison.temporal_leakage_count or baseline.sample_count < eff_min_samples or not non_baseline:
            return ActiveStrategySelection(
                selected_strategy=baseline.strategy_name,
                used_deterministic_fallback=True,
                reason="temporal_leakage" if comparison.temporal_leakage_count else "insufficient_evidence",
                net_gain_vs_baseline=0.0,
                selected_report=baseline,
                baseline_report=baseline,
            )

        best = min(
            non_baseline,
            key=lambda r: (
                -r.net_accepted_work_score,
                r.classification_latency_ms,
                r.strategy_name,
            ),
        )
        if best.sample_count < eff_min_samples or (
            best.net_gain_vs_baseline > eff_min_gain
            and (best.paired_gain_ci95 is None or best.paired_gain_ci95[0] <= eff_min_gain)
        ):
            return ActiveStrategySelection(
                selected_strategy=baseline.strategy_name,
                used_deterministic_fallback=True,
                reason="insufficient_evidence",
                net_gain_vs_baseline=0.0,
                selected_report=baseline,
                baseline_report=baseline,
            )

        if best.net_gain_vs_baseline <= eff_min_gain:
            reason = (
                "overhead_outweighs_gain"
                if best.gross_accepted_work_score > baseline.gross_accepted_work_score
                else "no_net_improvement"
            )
            return ActiveStrategySelection(
                selected_strategy=baseline.strategy_name,
                used_deterministic_fallback=True,
                reason=reason,
                net_gain_vs_baseline=0.0,
                selected_report=baseline,
                baseline_report=baseline,
            )

        return ActiveStrategySelection(
            selected_strategy=best.strategy_name,
            used_deterministic_fallback=False,
            reason="classifier_promoted",
            net_gain_vs_baseline=best.net_gain_vs_baseline,
            selected_report=best,
            baseline_report=baseline,
        )


@dataclass(frozen=True)
class ActiveStrategySelection:
    selected_strategy: str
    used_deterministic_fallback: bool
    reason: str
    net_gain_vs_baseline: float
    selected_report: StrategyEvalReport
    baseline_report: StrategyEvalReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_strategy": self.selected_strategy,
            "used_deterministic_fallback": self.used_deterministic_fallback,
            "reason": self.reason,
            "net_gain_vs_baseline": self.net_gain_vs_baseline,
            "selected_report": self.selected_report.to_dict(),
            "baseline_report": self.baseline_report.to_dict(),
        }


ALLOWED_TEACHER_TRIGGERS: frozenset[str] = frozenset({
    "disagreement",
    "new_category",
    "failure",
    "audit_sample",
})

PERMITTED_ASSISTANCE_METADATA_KEYS: frozenset[str] = frozenset({
    "work_unit_id",
    "job_id",
    "project_id",
    "task_class",
    "role",
    "domain",
    "risk",
    "complexity",
    "uncertainty",
    "active_candidate_id",
    "shadow_candidate_id",
    "classifier_candidate_id",
    "candidate_ids",
    "disagreement",
    "failure_cause",
    "trigger_reason",
    "prior_attempts",
    "required_capabilities",
    "required_modalities",
    "predicted_probabilities",
    "policy_revision",
    "snapshot_revision",
    "language",
    "blast_radius",
    "architecture_impact",
    "testability",
})

_FORBIDDEN_S_FAMILIES: frozenset[str] = frozenset({"astra", "fable", "carbon"})


class SRoutingForbiddenError(ClassifierError):
    pass


class RecursiveRoutingError(ClassifierError):
    pass


class BudgetExhaustedError(ClassifierError):
    pass


class TransientAssistanceError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        tokens_used: int | None = None,
        cost_micros: int | None = None,
        latency_ms: float = 0.0,
    ) -> None:
        super().__init__(message)
        self.tokens_used = tokens_used
        self.cost_micros = cost_micros
        self.latency_ms = latency_ms


@dataclass(frozen=True)
class ModelAssistanceBudget:
    eval_budget_calls: int | None = 0
    eval_budget_tokens: int | None = 0
    max_spend_micros: int = 0
    max_retries_per_request: int = 2
    currency: str = "USD"

    def __post_init__(self) -> None:
        if self.eval_budget_calls is not None:
            _validate_non_negative_int(self.eval_budget_calls, "eval_budget_calls")
        if self.eval_budget_tokens is not None:
            _validate_non_negative_int(self.eval_budget_tokens, "eval_budget_tokens")
        _validate_non_negative_int(self.max_spend_micros, "max_spend_micros")
        _validate_non_negative_int(self.max_retries_per_request, "max_retries_per_request")
        if not self.currency.strip():
            raise ContractError("currency must be non-empty")

    @property
    def call_cap(self) -> int | None:
        return self.eval_budget_calls

    @property
    def token_cap(self) -> int | None:
        return self.eval_budget_tokens

    @property
    def spend_cap_micros(self) -> int:
        return self.max_spend_micros

    @classmethod
    def from_policy(
        cls,
        policy: ProjectPolicyV1,
        *,
        max_spend_micros: int = 0,
        max_retries_per_request: int = 2,
        currency: str = "USD",
    ) -> ModelAssistanceBudget:
        return cls(
            eval_budget_calls=policy.eval_budget_calls,
            eval_budget_tokens=policy.eval_budget_tokens,
            max_spend_micros=max_spend_micros,
            max_retries_per_request=max_retries_per_request,
            currency=currency,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "eval_budget_calls": self.eval_budget_calls,
            "eval_budget_tokens": self.eval_budget_tokens,
            "max_spend_micros": self.max_spend_micros,
            "max_retries_per_request": self.max_retries_per_request,
            "currency": self.currency,
        }


@dataclass(frozen=True)
class SimulatedModelResponse:
    recommended_candidate_id: str
    rationale_code: str
    tokens_used: int
    cost_micros: int = 0
    latency_ms: float = 0.0
    confidence: float | None = None

    def __post_init__(self) -> None:
        if not self.recommended_candidate_id.strip():
            raise ContractError("recommended_candidate_id must be non-empty")
        if not self.rationale_code.strip():
            raise ContractError("rationale_code must be non-empty")
        _validate_non_negative_int(self.tokens_used, "tokens_used")
        _validate_non_negative_int(self.cost_micros, "cost_micros")
        _validate_non_negative_float(self.latency_ms, "latency_ms")
        if self.confidence is not None:
            _validate_unit_interval(self.confidence, "confidence")
        assert_no_sensitive_payload(
            {
                "recommended_candidate_id": self.recommended_candidate_id,
                "rationale_code": self.rationale_code,
            }
        )


@dataclass(frozen=True)
class AssistanceCallResult:
    executed: bool
    status: str
    assistant_role: str
    model_family: str
    model_segment: str
    selected_candidate_id: str | None
    rationale_code: str | None
    attempts_made: int
    tokens_used: int
    cost_micros: int
    latency_ms: float
    rejection_reason: str | None = None
    teacher_hypothesis: TeacherHypothesis | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "executed": self.executed,
            "status": self.status,
            "assistant_role": self.assistant_role,
            "model_family": self.model_family,
            "model_segment": self.model_segment,
            "selected_candidate_id": self.selected_candidate_id,
            "rationale_code": self.rationale_code,
            "attempts_made": self.attempts_made,
            "tokens_used": self.tokens_used,
            "cost_micros": self.cost_micros,
            "latency_ms": self.latency_ms,
            "rejection_reason": self.rejection_reason,
            "teacher_hypothesis": self.teacher_hypothesis.to_dict() if self.teacher_hypothesis is not None else None,
        }


def _validate_compact_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    assert_no_sensitive_payload(metadata, path="$.assistance_metadata")
    assert_no_private_shadow_material(metadata, path="$.assistance_metadata")
    sanitized: dict[str, Any] = {}
    for key, value in metadata.items():
        key_str = str(key)
        if key_str not in PERMITTED_ASSISTANCE_METADATA_KEYS:
            raise ContractError(
                f"Metadata key {key_str!r} is not in permitted compact assistance metadata keys"
            )
        sanitized[key_str] = value
    return sanitized


def _check_not_recursive(
    *,
    is_routing_call: bool,
    recursion_depth: int,
    metadata: Mapping[str, Any],
) -> None:
    if is_routing_call:
        raise RecursiveRoutingError("Recursive routing call is forbidden (is_routing_call=True)")
    if isinstance(recursion_depth, bool) or recursion_depth < 0:
        raise ContractError(f"recursion_depth must be a non-negative integer, got {recursion_depth!r}")
    if recursion_depth > 0:
        raise RecursiveRoutingError(
            f"Recursive routing call is forbidden (recursion_depth={recursion_depth})"
        )
    if metadata.get("is_routing_call") is True:
        raise RecursiveRoutingError("Recursive routing call is forbidden via metadata")
    meta_depth = metadata.get("recursion_depth")
    if isinstance(meta_depth, int) and not isinstance(meta_depth, bool) and meta_depth > 0:
        raise RecursiveRoutingError(f"Recursive routing call is forbidden (metadata recursion_depth={meta_depth})")
    role_val = metadata.get("role")
    if isinstance(role_val, str) and role_val.strip().lower() in {"router", "route_classifier", "routing"}:
        raise RecursiveRoutingError(f"Recursive routing call is forbidden for role {role_val!r}")


def _resolve_and_validate_segment(
    *,
    model_family: str,
    model_segment: str | None,
    required_segment: str,
    priors: FamilyPriors,
    assistant_role: str,
) -> str:
    norm_family = model_family.strip().lower()
    if not norm_family:
        raise ContractError("model_family must be non-empty")
    if is_flash_lite(norm_family):
        raise ClassifierError(f"Model {model_family!r} is excluded by flash-lite policy")

    explicit_seg = model_segment.strip().upper() if model_segment is not None else None
    inferred_seg = priors.segment_for(norm_family, fallback=explicit_seg)
    effective_seg = explicit_seg if explicit_seg is not None else inferred_seg

    if (
        effective_seg == "S"
        or inferred_seg == "S"
        or norm_family in _FORBIDDEN_S_FAMILIES
        or any(s_name in norm_family for s_name in _FORBIDDEN_S_FAMILIES)
    ):
        raise SRoutingForbiddenError(
            f"S-segment model {model_family!r} is strictly forbidden for {assistant_role}"
        )

    if effective_seg != required_segment:
        raise ClassifierError(
            f"{assistant_role} requires strictly {required_segment}-segment model; "
            f"got {model_family!r} (segment={effective_seg!r})"
        )
    return effective_seg


class BoundedModelAssistant:
    def __init__(
        self,
        *,
        budget: ModelAssistanceBudget | None = None,
        priors: FamilyPriors | None = None,
        clock: Clock | None = None,
        ambiguity_margin_threshold: float = 0.15,
        uncertainty_threshold: float = 0.35,
    ) -> None:
        self._budget = budget if budget is not None else ModelAssistanceBudget()
        self._priors = priors if priors is not None else FamilyPriors.default()
        self._clock: Clock = clock if clock is not None else SystemClock()
        self._ambiguity_margin_threshold = _validate_unit_interval(
            ambiguity_margin_threshold, "ambiguity_margin_threshold"
        )
        self._uncertainty_threshold = _validate_unit_interval(
            uncertainty_threshold, "uncertainty_threshold"
        )
        self._calls_used: int = 0
        self._tokens_used: int = 0
        self._spend_micros_used: int = 0
        self._audit_log: list[AssistanceCallResult] = []

    @property
    def budget(self) -> ModelAssistanceBudget:
        return self._budget

    @property
    def calls_used(self) -> int:
        return self._calls_used

    @property
    def tokens_used(self) -> int:
        return self._tokens_used

    @property
    def spend_micros_used(self) -> int:
        return self._spend_micros_used

    @property
    def remaining_calls(self) -> int | None:
        if self._budget.eval_budget_calls is None:
            return None
        return max(0, self._budget.eval_budget_calls - self._calls_used)

    @property
    def remaining_tokens(self) -> int | None:
        if self._budget.eval_budget_tokens is None:
            return None
        return max(0, self._budget.eval_budget_tokens - self._tokens_used)

    @property
    def remaining_spend_micros(self) -> int:
        return max(0, self._budget.max_spend_micros - self._spend_micros_used)

    @property
    def audit_log(self) -> tuple[AssistanceCallResult, ...]:
        return tuple(self._audit_log)

    def _is_ambiguous(self, predictions: Sequence[ClassifierPrediction]) -> bool:
        if not predictions:
            return False
        ordered = sorted(predictions, key=lambda p: (-p.acceptance_probability, -p.confidence, p.candidate_id))
        if ordered[0].uncertainty >= self._uncertainty_threshold:
            return True
        if len(ordered) >= 2:
            margin = ordered[0].acceptance_probability - ordered[1].acceptance_probability
            if margin <= self._ambiguity_margin_threshold:
                return True
        return False

    def _budget_rejection_reason(
        self,
        *,
        estimated_tokens: int,
        estimated_cost_micros: int,
    ) -> str | None:
        if self._budget.eval_budget_calls is not None and self._calls_used + 1 > self._budget.eval_budget_calls:
            return "call_cap_exhausted"
        if self._budget.eval_budget_tokens is not None and self._tokens_used + estimated_tokens > self._budget.eval_budget_tokens:
            return "token_cap_exhausted"
        if self._spend_micros_used + estimated_cost_micros > self._budget.max_spend_micros:
            return "spend_cap_exhausted"
        return None

    def _charge_actual(self, tokens: int, cost: int) -> None:
        self._tokens_used += _validate_non_negative_int(tokens, "tokens_used")
        self._spend_micros_used += _validate_non_negative_int(cost, "cost_micros")
        cap = self._budget.eval_budget_tokens
        if cap is not None and self._tokens_used > cap:
            raise BudgetExhaustedError("token_cap_exceeded")
        if self._spend_micros_used > self._budget.max_spend_micros:
            raise BudgetExhaustedError("spend_cap_exceeded")

    def _execute_bounded(
        self,
        *,
        assistant_role: str,
        model_family: str,
        model_segment: str,
        compact_metadata: dict[str, Any],
        invoker: Callable[[Mapping[str, Any]], SimulatedModelResponse],
        estimated_tokens: int,
        estimated_cost_micros: int,
        max_retries: int | None,
    ) -> tuple[SimulatedModelResponse | None, str, str | None, int, int, int, float]:
        eff_max_retries = (
            self._budget.max_retries_per_request
            if max_retries is None
            else _validate_non_negative_int(max_retries, "max_retries")
        )
        attempts_made = 0
        call_tokens = 0
        call_cost_micros = 0
        call_latency_ms = 0.0
        last_error: str | None = None

        for _ in range(eff_max_retries + 1):
            rejection = self._budget_rejection_reason(
                estimated_tokens=estimated_tokens,
                estimated_cost_micros=estimated_cost_micros,
            )
            if rejection is not None:
                return (
                    None,
                    "budget_exhausted",
                    rejection,
                    attempts_made,
                    call_tokens,
                    call_cost_micros,
                    call_latency_ms,
                )

            attempts_made += 1
            self._calls_used += 1
            try:
                response = invoker(dict(compact_metadata))
                assert_no_sensitive_payload(
                    {
                        "recommended_candidate_id": response.recommended_candidate_id,
                        "rationale_code": response.rationale_code,
                    }
                )
            except TransientAssistanceError as exc:
                used_tok = exc.tokens_used if exc.tokens_used is not None else estimated_tokens
                used_cost = exc.cost_micros if exc.cost_micros is not None else estimated_cost_micros
                self._charge_actual(used_tok, used_cost)
                call_tokens += used_tok
                call_cost_micros += used_cost
                call_latency_ms += max(0.0, exc.latency_ms)
                last_error = str(exc) or "transient_assistance_error"
                continue
            self._charge_actual(response.tokens_used, response.cost_micros)
            call_tokens += response.tokens_used
            call_cost_micros += response.cost_micros
            call_latency_ms += response.latency_ms
            return (
                response,
                "ok",
                None,
                attempts_made,
                call_tokens,
                call_cost_micros,
                call_latency_ms,
            )

        return (
            None,
            "failed_after_retries",
            last_error or "retries_exhausted",
            attempts_made,
            call_tokens,
            call_cost_micros,
            call_latency_ms,
        )

    def resolve_ambiguity(
        self,
        *,
        predictions: Sequence[ClassifierPrediction],
        metadata: Mapping[str, Any],
        model_family: str,
        invoker: Callable[[Mapping[str, Any]], SimulatedModelResponse],
        model_segment: str | None = None,
        estimated_tokens: int = 250,
        estimated_cost_micros: int = 0,
        max_retries: int | None = None,
        is_routing_call: bool = False,
        recursion_depth: int = 0,
    ) -> AssistanceCallResult:
        _check_not_recursive(
            is_routing_call=is_routing_call,
            recursion_depth=recursion_depth,
            metadata=metadata,
        )
        assert_no_sensitive_payload(metadata, path="$.assistance_metadata")
        segment = _resolve_and_validate_segment(
            model_family=model_family,
            model_segment=model_segment,
            required_segment="C",
            priors=self._priors,
            assistant_role="c_disambiguator",
        )
        compact_meta = _validate_compact_metadata(metadata)
        _validate_non_negative_int(estimated_tokens, "estimated_tokens")
        _validate_non_negative_int(estimated_cost_micros, "estimated_cost_micros")

        if not self._is_ambiguous(predictions):
            top_id = (
                sorted(predictions, key=lambda p: (-p.acceptance_probability, -p.confidence, p.candidate_id))[0].candidate_id
                if predictions
                else None
            )
            result = AssistanceCallResult(
                executed=False,
                status="skipped_no_ambiguity",
                assistant_role="c_disambiguator",
                model_family=model_family.strip().lower(),
                model_segment=segment,
                selected_candidate_id=top_id,
                rationale_code="clear_winner_no_disambiguation_needed",
                attempts_made=0,
                tokens_used=0,
                cost_micros=0,
                latency_ms=0.0,
                rejection_reason=None,
            )
            self._audit_log.append(result)
            return result

        response, exec_status, rej_reason, attempts, tok, cost, lat = self._execute_bounded(
            assistant_role="c_disambiguator",
            model_family=model_family.strip().lower(),
            model_segment=segment,
            compact_metadata=compact_meta,
            invoker=invoker,
            estimated_tokens=estimated_tokens,
            estimated_cost_micros=estimated_cost_micros,
            max_retries=max_retries,
        )
        if response is None:
            result = AssistanceCallResult(
                executed=False,
                status=exec_status,
                assistant_role="c_disambiguator",
                model_family=model_family.strip().lower(),
                model_segment=segment,
                selected_candidate_id=None,
                rationale_code=None,
                attempts_made=attempts,
                tokens_used=tok,
                cost_micros=cost,
                latency_ms=round(lat, 4),
                rejection_reason=rej_reason,
            )
            self._audit_log.append(result)
            return result

        result = AssistanceCallResult(
            executed=True,
            status="resolved",
            assistant_role="c_disambiguator",
            model_family=model_family.strip().lower(),
            model_segment=segment,
            selected_candidate_id=response.recommended_candidate_id,
            rationale_code=response.rationale_code,
            attempts_made=attempts,
            tokens_used=tok,
            cost_micros=cost,
            latency_ms=round(lat, 4),
            rejection_reason=None,
        )
        self._audit_log.append(result)
        return result

    def label_teacher_sample(
        self,
        *,
        prediction_id: str,
        work_unit_id: str,
        trigger_reason: str,
        metadata: Mapping[str, Any],
        model_family: str,
        invoker: Callable[[Mapping[str, Any]], SimulatedModelResponse],
        model_segment: str | None = None,
        estimated_tokens: int = 400,
        estimated_cost_micros: int = 0,
        max_retries: int | None = None,
        is_routing_call: bool = False,
        recursion_depth: int = 0,
    ) -> AssistanceCallResult:
        _check_not_recursive(
            is_routing_call=is_routing_call,
            recursion_depth=recursion_depth,
            metadata=metadata,
        )
        assert_no_sensitive_payload(metadata, path="$.assistance_metadata")
        segment = _resolve_and_validate_segment(
            model_family=model_family,
            model_segment=model_segment,
            required_segment="B",
            priors=self._priors,
            assistant_role="b_teacher",
        )
        compact_meta = _validate_compact_metadata(metadata)
        _validate_non_negative_int(estimated_tokens, "estimated_tokens")
        _validate_non_negative_int(estimated_cost_micros, "estimated_cost_micros")

        norm_trigger = trigger_reason.strip().lower()
        if norm_trigger not in ALLOWED_TEACHER_TRIGGERS:
            result = AssistanceCallResult(
                executed=False,
                status="skipped_ineligible_trigger",
                assistant_role="b_teacher",
                model_family=model_family.strip().lower(),
                model_segment=segment,
                selected_candidate_id=None,
                rationale_code=None,
                attempts_made=0,
                tokens_used=0,
                cost_micros=0,
                latency_ms=0.0,
                rejection_reason=f"ineligible_teacher_trigger:{norm_trigger}",
            )
            self._audit_log.append(result)
            return result

        compact_meta["trigger_reason"] = norm_trigger
        compact_meta.setdefault("work_unit_id", work_unit_id)

        response, exec_status, rej_reason, attempts, tok, cost, lat = self._execute_bounded(
            assistant_role="b_teacher",
            model_family=model_family.strip().lower(),
            model_segment=segment,
            compact_metadata=compact_meta,
            invoker=invoker,
            estimated_tokens=estimated_tokens,
            estimated_cost_micros=estimated_cost_micros,
            max_retries=max_retries,
        )
        if response is None:
            result = AssistanceCallResult(
                executed=False,
                status=exec_status,
                assistant_role="b_teacher",
                model_family=model_family.strip().lower(),
                model_segment=segment,
                selected_candidate_id=None,
                rationale_code=None,
                attempts_made=attempts,
                tokens_used=tok,
                cost_micros=cost,
                latency_ms=round(lat, 4),
                rejection_reason=rej_reason,
            )
            self._audit_log.append(result)
            return result

        recorded_at = format_utc(self._clock.now())
        hyp_seed = {
            "prediction_id": prediction_id,
            "work_unit_id": work_unit_id,
            "teacher_model": model_family.strip().lower(),
            "teacher_candidate_id": response.recommended_candidate_id,
            "trigger_reason": norm_trigger,
            "recorded_at": recorded_at,
        }
        hypothesis = TeacherHypothesis(
            hypothesis_id=f"thyp-{canonical_payload_hash(hyp_seed)[:16]}",
            prediction_id=prediction_id,
            work_unit_id=work_unit_id,
            teacher_candidate_id=response.recommended_candidate_id,
            teacher_model=model_family.strip().lower(),
            rationale_code=response.rationale_code,
            recorded_at=recorded_at,
            is_ground_truth=False,
            teacher_segment=segment,
            confidence=response.confidence,
            overhead_ms=round(lat, 4),
            overhead_tokens=tok,
            metadata={"trigger_reason": norm_trigger},
        )
        result = AssistanceCallResult(
            executed=True,
            status="labeled",
            assistant_role="b_teacher",
            model_family=model_family.strip().lower(),
            model_segment=segment,
            selected_candidate_id=response.recommended_candidate_id,
            rationale_code=response.rationale_code,
            attempts_made=attempts,
            tokens_used=tok,
            cost_micros=cost,
            latency_ms=round(lat, 4),
            rejection_reason=None,
            teacher_hypothesis=hypothesis,
        )
        self._audit_log.append(result)
        return result
