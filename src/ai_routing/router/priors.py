from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ai_routing.contracts.v1 import CatalogCandidate, ProjectPolicyV1, TaskDescriptionV1, canonical_payload_hash

SEGMENTS: tuple[str, ...] = ("C", "B", "A", "S")
SEGMENT_RANKS: dict[str, int] = {"C": 1, "B": 2, "A": 3, "S": 4}

EFFORT_LEVELS: tuple[str, ...] = ("low", "medium", "high", "xhigh")
EFFORT_RANKS: dict[str, int] = {"low": 1, "medium": 2, "high": 3, "xhigh": 4}

DEFAULT_QUALITY_FLOOR_BY_RISK: dict[str, str] = {
    "low": "C",
    "medium": "B",
    "high": "A",
    "critical": "S",
    "unknown": "A",
}

_FLASH_LITE_MARKERS: tuple[str, ...] = ("flash-lite", "flash_lite")

_DEFAULT_SEGMENT_TABLE: dict[str, dict[str, str | None]] = {
    "S": {"openai": "astra", "anthropic": "fable", "google": "carbon"},
    "A": {"openai": "sol", "anthropic": "opus", "google": "neon"},
    "B": {"openai": "terra", "anthropic": "sonnet", "google": "hydrogen"},
    "C": {"openai": "luna", "anthropic": "haiku", "google": None},
}


def is_flash_lite(
    model_family: str,
    requested_alias: str = "",
    resolved_release: str | None = None,
) -> bool:
    fields = (model_family, requested_alias, resolved_release or "")
    for value in fields:
        lowered = value.lower()
        if any(marker in lowered for marker in _FLASH_LITE_MARKERS):
            return True
    return False


def segment_rank(segment: str) -> int:
    normalized = segment.strip().upper()
    if normalized not in SEGMENT_RANKS:
        raise ValueError(f"Unsupported segment {segment!r}; expected one of {SEGMENTS}")
    return SEGMENT_RANKS[normalized]


def meets_quality_floor(segment: str | None, floor: str) -> bool:
    if segment is None:
        return False
    return segment_rank(segment) >= segment_rank(floor)


def effort_rank(effort: str) -> int:
    normalized = effort.strip().lower()
    if normalized not in EFFORT_RANKS:
        raise ValueError(f"Unsupported effort {effort!r}; expected one of {EFFORT_LEVELS}")
    return EFFORT_RANKS[normalized]


def _validate_segment(segment: str) -> str:
    normalized = segment.strip().upper()
    if normalized not in SEGMENT_RANKS:
        raise ValueError(f"Unsupported segment {segment!r}; expected one of {SEGMENTS}")
    return normalized


def _validate_not_flash_lite(family: str) -> str:
    normalized = family.strip().lower()
    if not normalized:
        raise ValueError("Family name must be non-empty")
    if is_flash_lite(normalized):
        raise ValueError(f"Family {family!r} is excluded by flash-lite policy")
    return normalized


@dataclass(frozen=True)
class FamilyPriors:
    segment_table: dict[str, dict[str, str | None]] = field(default_factory=dict)
    family_segments: dict[str, str] = field(default_factory=dict)

    def __post_init__(self) -> None:
        normalized_table: dict[str, dict[str, str | None]] = {}
        derived_families: dict[str, str] = {}
        for seg, providers in self.segment_table.items():
            norm_seg = _validate_segment(seg)
            slot: dict[str, str | None] = {}
            for provider, family in providers.items():
                norm_provider = provider.strip().lower()
                if family is None:
                    slot[norm_provider] = None
                else:
                    norm_family = _validate_not_flash_lite(family)
                    slot[norm_provider] = norm_family
                    derived_families[norm_family] = norm_seg
            normalized_table[norm_seg] = slot

        for family, seg in self.family_segments.items():
            norm_family = _validate_not_flash_lite(family)
            norm_seg = _validate_segment(seg)
            derived_families[norm_family] = norm_seg

        object.__setattr__(self, "segment_table", normalized_table)
        object.__setattr__(self, "family_segments", derived_families)

    @classmethod
    def default(cls) -> FamilyPriors:
        table = {seg: dict(providers) for seg, providers in _DEFAULT_SEGMENT_TABLE.items()}
        return cls(segment_table=table)

    def default_family(self, segment: str, provider: str) -> str | None:
        norm_seg = _validate_segment(segment)
        norm_provider = provider.strip().lower()
        return self.segment_table.get(norm_seg, {}).get(norm_provider)

    def segment_for(
        self,
        model_family: str,
        *,
        provider: str | None = None,
        fallback: str | None = None,
    ) -> str | None:
        norm_family = model_family.strip().lower()
        if is_flash_lite(norm_family):
            return None
        if norm_family in self.family_segments:
            return self.family_segments[norm_family]
        if provider is not None:
            norm_provider = provider.strip().lower()
            for seg, providers in self.segment_table.items():
                if providers.get(norm_provider) == norm_family:
                    return seg
        if fallback is not None:
            normalized_fallback = fallback.strip().upper()
            if normalized_fallback in SEGMENT_RANKS:
                return normalized_fallback
        return None

    def with_family_segment(
        self,
        family: str,
        segment: str,
        *,
        provider: str | None = None,
    ) -> FamilyPriors:
        norm_family = _validate_not_flash_lite(family)
        norm_seg = _validate_segment(segment)
        new_table = {seg: dict(providers) for seg, providers in self.segment_table.items()}
        new_families = dict(self.family_segments)
        new_families[norm_family] = norm_seg
        if provider is not None:
            norm_provider = provider.strip().lower()
            for seg, providers in new_table.items():
                if providers.get(norm_provider) == norm_family and seg != norm_seg:
                    providers[norm_provider] = None
            new_table.setdefault(norm_seg, {})[norm_provider] = norm_family
        return FamilyPriors(segment_table=new_table, family_segments=new_families)

    def with_provider_slot(
        self,
        segment: str,
        provider: str,
        family: str | None,
    ) -> FamilyPriors:
        norm_seg = _validate_segment(segment)
        norm_provider = provider.strip().lower()
        new_table = {seg: dict(providers) for seg, providers in self.segment_table.items()}
        new_families = dict(self.family_segments)
        old_family = new_table.get(norm_seg, {}).get(norm_provider)
        if old_family is not None and new_families.get(old_family) == norm_seg:
            del new_families[old_family]
        if family is None:
            new_table.setdefault(norm_seg, {})[norm_provider] = None
        else:
            norm_family = _validate_not_flash_lite(family)
            new_table.setdefault(norm_seg, {})[norm_provider] = norm_family
            new_families[norm_family] = norm_seg
        return FamilyPriors(segment_table=new_table, family_segments=new_families)

    def to_dict(self) -> dict[str, Any]:
        return {
            "segment_table": {
                seg: dict(sorted(providers.items()))
                for seg, providers in sorted(self.segment_table.items())
            },
            "family_segments": dict(sorted(self.family_segments.items())),
        }

    def fingerprint(self) -> str:
        return canonical_payload_hash(self.to_dict())

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> FamilyPriors:
        raw_table = data.get("segment_table", {})
        raw_families = data.get("family_segments", {})
        table: dict[str, dict[str, str | None]] = {
            str(seg): {str(p): (None if f is None else str(f)) for p, f in providers.items()}
            for seg, providers in raw_table.items()
        }
        families: dict[str, str] = {str(k): str(v) for k, v in raw_families.items()}
        return cls(segment_table=table, family_segments=families)


def target_effort_for(task: TaskDescriptionV1) -> str:
    if task.role == "final_review" or task.prior_attempts >= 2:
        return "xhigh"
    if task.complexity == "high" and task.uncertainty == "high" and task.risk == "critical":
        return "xhigh"
    if task.role == "implement" and task.risk == "critical":
        return "high"
    if task.complexity == "high" or task.uncertainty == "high" or task.prior_attempts == 1:
        return "high"
    if task.complexity == "low" and task.uncertainty == "low" and task.risk == "low":
        return "low"
    return "medium"


def segment_distance(task: TaskDescriptionV1, segment: str, floor: str) -> int:
    preferred = floor
    if task.role == "planning":
        preferred = "S"
    elif task.role == "judgment" or (
        task.role == "implement" and (task.prior_attempts > 0 or task.complexity == "high" or task.uncertainty == "high")
    ):
        preferred = "A"
    return abs(segment_rank(segment) - max(segment_rank(floor), segment_rank(preferred)))


def preference_index(candidate: CatalogCandidate, task: TaskDescriptionV1, policy: ProjectPolicyV1) -> int | None:
    ordered_preferences = policy.ordered_preferences or policy.role_preferences.get(task.role, ())
    if ordered_preferences:
        cand_id = candidate.candidate_id
        alias = candidate.identity.requested_alias.lower()
        family = candidate.identity.model_family.lower()
        for idx, pref in enumerate(ordered_preferences):
            pref_norm = pref.strip().lower()
            if pref == cand_id or pref_norm == cand_id.lower() or pref_norm == alias or pref_norm == family:
                return idx
        return None
    return candidate.preference_rank
