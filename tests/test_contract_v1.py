from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from ai_routing.contracts.v1 import (
    ALLOWED_ATTRIBUTION_KINDS,
    ALLOWED_RECEIPT_OUTCOMES,
    AlternativeOutcomeV1,
    CatalogCandidate,
    ContractError,
    ExecutionIdentity,
    IncompatibleSchemaError,
    ProjectLimit,
    ProjectPolicyV1,
    ProtectedShare,
    RouteDecisionV1,
    SensitiveDataError,
    SnapshotV1,
    TokenBreakdown,
    UsageReceipt,
    WindowReading,
    assert_no_sensitive_payload,
    assert_write_schema_version,
)
from ai_routing.ledger.service import DEFAULT_FIXTURE_PATH as FIXTURE


def test_frozen_example_snapshot_round_trips_identically() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snapshot = SnapshotV1.from_dict(raw)
    assert snapshot.schema_version == "v1"
    assert snapshot.revision == 1
    assert snapshot.to_dict() == raw


def test_aliases_share_entitlement_and_independent_pools_remain_distinct() -> None:
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    snapshot = SnapshotV1.from_dict(raw)
    pool_a = [c for c in snapshot.candidates if c.pool_id == "demo-a"]
    pool_b = [c for c in snapshot.candidates if c.pool_id == "demo-b"]
    assert len({c.entitlement_id for c in pool_a}) == 1
    assert len({c.entitlement_id for c in pool_b}) == 1
    assert pool_a[0].entitlement_id != pool_b[0].entitlement_id


def test_incompatible_write_schema_version_is_rejected() -> None:
    with pytest.raises(IncompatibleSchemaError):
        assert_write_schema_version({"schema_version": "v2"})


def test_sensitive_keys_and_credentials_are_rejected() -> None:
    with pytest.raises(SensitiveDataError):
        assert_no_sensitive_payload({"prompt": "secret user text"})
    with pytest.raises(SensitiveDataError):
        assert_no_sensitive_payload({"note": "sk-" + "x" * 16})

    credential = "sk-" + "x" * 16
    with pytest.raises(SensitiveDataError) as error:
        assert_no_sensitive_payload({"role_preferences": {credential: []}})
    assert credential not in str(error.value)


def test_token_breakdown_never_double_counts_nested_fields() -> None:
    nested = TokenBreakdown(
        input_tokens=1000,
        output_tokens=500,
        cache_read_tokens=400,
        reasoning_tokens=200,
        reasoning_included_in_output=True,
        cache_read_included_in_input=True,
    )
    assert nested.computed_total() == 1500
    separate = TokenBreakdown(
        input_tokens=1000,
        output_tokens=500,
        cache_read_tokens=400,
        reasoning_tokens=200,
        reasoning_included_in_output=False,
        cache_read_included_in_input=False,
    )
    assert separate.computed_total() == 2100
    unknown = TokenBreakdown()
    assert unknown.computed_total() is None
    missing_output = TokenBreakdown(input_tokens=300, output_tokens=None)
    assert missing_output.computed_total() is None
    missing_input = TokenBreakdown(input_tokens=None, output_tokens=200)
    assert missing_input.computed_total() is None
    with_reported = TokenBreakdown(input_tokens=300, output_tokens=None, reported_total=350)
    assert with_reported.computed_total() == 350


def test_older_receipt_remains_readable_when_non_strict() -> None:
    old = {
        "schema_version": "v0",
        "receipt_id": "rcpt-old-1",
        "idempotency_key": "idem-old-1",
        "attempt_id": "att-1",
        "provider_receipt_id": None,
        "project_id": "demo",
        "run_id": "run-1",
        "work_unit_id": "t01",
        "parent_work_unit_id": None,
        "role": "implement",
        "task_class": "code",
        "attribution_kind": "direct",
        "outcome": "accepted",
        "identity": {
            "provider": "anthropic",
            "model_family": "opus",
            "requested_alias": "claude-opus-5-5",
            "resolved_release": None,
            "harness": "claude",
            "cli_version": "2.1.346",
            "effort": "medium",
            "role": "implement",
            "tools": [],
            "permission_profile": "acceptEdits",
            "skill_revisions": {},
            "prompt_revision": None,
        },
        "pool_id": "claude",
        "hold_id": None,
        "tokens": {"input_tokens": 10, "output_tokens": 5},
        "cost": {"funding_class": "subscription", "amount_micros": 0},
        "latency": {"execution_ms": 120},
        "observed_at": "2026-12-13T12:00:00Z",
        "source": "claude-cli",
    }
    parsed = UsageReceipt.from_dict(old, strict_write=False)
    assert parsed.schema_version == "v0"
    with pytest.raises(IncompatibleSchemaError):
        UsageReceipt.from_dict(old, strict_write=True)


def _base_v1_receipt_dict() -> dict[str, object]:
    return {
        "schema_version": "v1",
        "receipt_id": "rcpt-v1-1",
        "idempotency_key": "idem-v1-1",
        "attempt_id": "att-1",
        "provider_receipt_id": None,
        "project_id": "demo",
        "run_id": "run-1",
        "work_unit_id": "t01",
        "parent_work_unit_id": None,
        "role": "implement",
        "task_class": "code",
        "attribution_kind": "direct",
        "outcome": "accepted",
        "identity": {
            "provider": "anthropic",
            "model_family": "opus",
            "requested_alias": "claude-opus-5-5",
            "resolved_release": None,
            "harness": "claude",
            "cli_version": "2.1.346",
            "effort": "medium",
            "role": "implement",
            "tools": [],
            "permission_profile": "acceptEdits",
            "skill_revisions": {},
            "prompt_revision": None,
        },
        "pool_id": "claude",
        "hold_id": None,
        "tokens": {"input_tokens": 10, "output_tokens": 5},
        "cost": {"funding_class": "subscription", "amount_micros": 0},
        "latency": {"execution_ms": 120},
        "observed_at": "2026-12-13T12:00:00Z",
        "source": "claude-cli",
    }


@pytest.mark.parametrize("bad_num", [math.nan, math.inf, -math.inf])
def test_non_finite_floats_are_rejected_across_v1_parsers(bad_num: float) -> None:
    with pytest.raises(ContractError):
        ProtectedShare.from_dict({
            "share_id": "s1",
            "pool_id": "claude",
            "purpose": "interactive",
            "project_id": None,
            "run_id": None,
            "amount": bad_num,
            "unit": "percent",
        })
    with pytest.raises(ContractError):
        WindowReading.from_dict({
            "window_id": "5h",
            "remaining": bad_num,
            "limit": 100.0,
            "used": 0.0,
            "unit": "percent",
            "resets_at": None,
            "observed_at": "2026-12-13T12:00:00Z",
            "source": "local",
            "freshness": "fresh",
            "confidence": "high",
            "validity_seconds": 300,
        })
    with pytest.raises(ContractError):
        ProjectLimit.from_dict({
            "project_id": "demo",
            "max_cash_micros": 0,
            "pool_caps": {"claude": bad_num},
        })
    with pytest.raises(ContractError):
        AlternativeOutcomeV1.from_dict({
            "candidate_id": "c1",
            "identity": {
                "provider": "anthropic",
                "model_family": "opus",
                "requested_alias": "claude-opus-5-5",
                "resolved_release": None,
                "harness": "claude",
                "cli_version": None,
                "effort": "medium",
                "role": "implement",
                "tools": [],
                "permission_profile": "default",
                "skill_revisions": {},
                "prompt_revision": None,
            },
            "eligible": True,
            "score": bad_num,
        })
    decision_raw = {
        "schema_version": "v1",
        "decision_id": "dec-1",
        "outcome": "selected",
        "policy_revision": "pol-1",
        "evidence_revision": "ev-1",
        "snapshot_revision": 1,
        "selected_candidate_id": None,
        "selected_identity": None,
        "selected_pool_id": None,
        "predicted_quality_range": [bad_num, 0.9],
        "predicted_elapsed_ms": None,
        "predicted_tokens": None,
        "predicted_pool_draw": None,
        "alternatives": [],
        "escalation_conditions": [],
        "tie_break": "none",
        "reason": "test",
        "earliest_retry_at": None,
        "expires_at": "2026-12-13T12:05:00Z",
    }
    with pytest.raises(ContractError):
        RouteDecisionV1.from_dict(decision_raw)
    with pytest.raises(ContractError):
        RouteDecisionV1(
            decision_id="dec-1",
            outcome="selected",
            policy_revision="pol-1",
            evidence_revision="ev-1",
            snapshot_revision=1,
            selected_candidate_id=None,
            selected_identity=None,
            selected_pool_id=None,
            predicted_quality_range=(0.5, bad_num),
            predicted_elapsed_ms=None,
            predicted_tokens=None,
            predicted_pool_draw=None,
            alternatives=(),
            escalation_conditions=(),
            tie_break="none",
            reason="test",
            earliest_retry_at=None,
            expires_at="2026-12-13T12:05:00Z",
        )


def test_usage_receipt_strict_write_validates_outcome_and_attribution_kind() -> None:
    expected_outcomes = {
        "abandoned",
        "accepted",
        "completed",
        "failed",
        "model_failure",
        "pass",
        "provider_infra",
        "rejected",
        "success",
    }
    expected_attributions = {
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
    }
    assert ALLOWED_RECEIPT_OUTCOMES == expected_outcomes
    assert ALLOWED_ATTRIBUTION_KINDS == expected_attributions

    for outcome in expected_outcomes:
        raw = _base_v1_receipt_dict()
        raw["outcome"] = outcome
        assert UsageReceipt.from_dict(raw, strict_write=True).outcome == outcome

    for attr in expected_attributions:
        raw = _base_v1_receipt_dict()
        raw["attribution_kind"] = attr
        assert UsageReceipt.from_dict(raw, strict_write=True).attribution_kind == attr

    bad_outcome = _base_v1_receipt_dict()
    bad_outcome["outcome"] = "invented_outcome"
    with pytest.raises(ContractError):
        UsageReceipt.from_dict(bad_outcome, strict_write=True)

    bad_attr = _base_v1_receipt_dict()
    bad_attr["attribution_kind"] = "invented_kind"
    with pytest.raises(ContractError):
        UsageReceipt.from_dict(bad_attr, strict_write=True)

    legacy = _base_v1_receipt_dict()
    legacy["schema_version"] = "v0"
    legacy["outcome"] = "legacy_custom_outcome"
    legacy["attribution_kind"] = "legacy_custom_kind"
    parsed_legacy = UsageReceipt.from_dict(legacy, strict_write=False)
    assert parsed_legacy.outcome == "legacy_custom_outcome"
    assert parsed_legacy.attribution_kind == "legacy_custom_kind"


def test_project_policy_eval_budget_none_unlimited_zero_disabled_round_trip() -> None:
    default_pol = ProjectPolicyV1(policy_revision="p1", project_id="demo")
    assert default_pol.eval_budget_calls == 0
    assert default_pol.eval_budget_tokens == 0

    missing_fields = ProjectPolicyV1.from_dict({"policy_revision": "p1", "project_id": "demo"})
    assert missing_fields.eval_budget_calls == 0
    assert missing_fields.eval_budget_tokens == 0

    unlimited = ProjectPolicyV1(
        policy_revision="p2",
        project_id="demo",
        eval_budget_calls=None,
        eval_budget_tokens=None,
    )
    wire = unlimited.to_dict()
    assert wire["eval_budget_calls"] is None
    assert wire["eval_budget_tokens"] is None
    reloaded = ProjectPolicyV1.from_dict(wire)
    assert reloaded.eval_budget_calls is None
    assert reloaded.eval_budget_tokens is None

    with pytest.raises(ContractError):
        ProjectPolicyV1(policy_revision="p3", project_id="demo", eval_budget_calls=-1)
    with pytest.raises(ContractError):
        ProjectPolicyV1(policy_revision="p3", project_id="demo", eval_budget_tokens=-5)


def test_declarative_candidate_and_policy_fields_round_trip_and_validate(tmp_path: Path) -> None:
    from ai_routing.contracts.v1 import PoolState
    from ai_routing.ledger.store import LedgerStore

    ident = ExecutionIdentity(
        provider="openai",
        model_family="astra",
        requested_alias="gpt-6.3-astra",
        resolved_release="gpt-6.3-astra-2026-11",
        harness="codex",
        cli_version="0.178.0",
        effort="high",
        role="implement",
    )
    plain = CatalogCandidate(
        candidate_id="plain-cand",
        pool_id="codex",
        entitlement_id="ent-codex",
        identity=ident,
    )
    plain_dict = plain.to_dict()
    assert "dedicated_role" not in plain_dict
    assert "min_risk" not in plain_dict
    assert "mandatory_capabilities" not in plain_dict
    assert "preference_rank" not in plain_dict
    assert CatalogCandidate.from_dict(plain_dict) == plain

    declared = CatalogCandidate(
        candidate_id="declared-cand",
        pool_id="codex",
        entitlement_id="ent-codex",
        identity=ident,
        dedicated_role=True,
        min_risk="critical",
        mandatory_capabilities=("repo_writes",),
        preference_rank=0,
    )
    declared_dict = declared.to_dict()
    assert declared_dict["dedicated_role"] is True
    assert declared_dict["min_risk"] == "critical"
    assert declared_dict["mandatory_capabilities"] == ["repo_writes"]
    assert declared_dict["preference_rank"] == 0
    assert CatalogCandidate.from_dict(declared_dict) == declared

    with pytest.raises(ContractError):
        CatalogCandidate(
            candidate_id="bad-risk",
            pool_id="codex",
            entitlement_id="ent-codex",
            identity=ident,
            min_risk="extreme",
        )
    with pytest.raises(ContractError):
        CatalogCandidate(
            candidate_id="bad-cap",
            pool_id="codex",
            entitlement_id="ent-codex",
            identity=ident,
            mandatory_capabilities=("telepathy",),
        )
    with pytest.raises(ContractError):
        CatalogCandidate(
            candidate_id="bad-rank-neg",
            pool_id="codex",
            entitlement_id="ent-codex",
            identity=ident,
            preference_rank=-1,
        )
    with pytest.raises(ContractError):
        CatalogCandidate(
            candidate_id="bad-rank-bool",
            pool_id="codex",
            entitlement_id="ent-codex",
            identity=ident,
            preference_rank=True,  # type: ignore[arg-type]
        )

    default_policy = ProjectPolicyV1(policy_revision="p1", project_id="proj")
    default_policy_dict = default_policy.to_dict()
    assert "dedicated_roles" not in default_policy_dict
    assert "role_preferences" not in default_policy_dict
    assert ProjectPolicyV1.from_dict(default_policy_dict) == default_policy

    custom_policy = ProjectPolicyV1(
        policy_revision="p2",
        project_id="proj",
        dedicated_roles=("triage", "release"),
        role_preferences={"planning": ("cand-a", "cand-b")},
    )
    custom_policy_dict = custom_policy.to_dict()
    assert custom_policy_dict["dedicated_roles"] == ["triage", "release"]
    assert custom_policy_dict["role_preferences"] == {"planning": ["cand-a", "cand-b"]}
    assert ProjectPolicyV1.from_dict(custom_policy_dict) == custom_policy

    with pytest.raises(ContractError):
        ProjectPolicyV1.from_dict(
            {"policy_revision": "p3", "project_id": "proj", "role_preferences": {"planning": "cand-a"}}
        )

    pool = PoolState(
        pool_id="codex",
        entitlement_id="ent-codex",
        provider="openai",
        account_id="acct",
        kind="subscription",
        windows=(),
        concurrency_limit=2,
    )
    with LedgerStore(tmp_path / "ledger.sqlite3") as store:
        store.replace_catalog_state(
            requested_revision=1,
            policy_revision="p1",
            candidates=(plain, declared),
            capabilities=(),
            pools=(pool,),
            project_limits={},
            active_holds=(),
            protected_shares=(),
            recorded_at="2026-12-15T00:00:00Z",
        )
        reloaded = {c.candidate_id: c for c in store.get_catalog_state().candidates}
        assert reloaded["plain-cand"] == plain
        assert reloaded["declared-cand"] == declared

    import sqlite3

    legacy_db = tmp_path / "legacy.sqlite3"
    conn = sqlite3.connect(legacy_db)
    try:
        conn.executescript(
            """
            CREATE TABLE schema_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO schema_meta(key, value) VALUES
                ('storage_schema_version', '1'),
                ('contract_version', 'v1'),
                ('snapshot_revision', '1'),
                ('policy_revision', 'p1');
            CREATE TABLE pools (
                pool_id TEXT PRIMARY KEY, entitlement_id TEXT NOT NULL, provider TEXT NOT NULL,
                account_id TEXT NOT NULL, kind TEXT NOT NULL, windows_json TEXT NOT NULL,
                concurrency_limit INTEGER NOT NULL, active_concurrency INTEGER NOT NULL DEFAULT 0,
                safety_margin REAL NOT NULL DEFAULT 0.0, unexplained_delta REAL NOT NULL DEFAULT 0.0,
                authority TEXT NOT NULL DEFAULT 'shared',
                protected_shares_json TEXT NOT NULL DEFAULT '[]',
                offline_allocations_json TEXT NOT NULL DEFAULT '[]',
                sort_order INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE candidates (
                candidate_id TEXT PRIMARY KEY, pool_id TEXT NOT NULL REFERENCES pools(pool_id),
                entitlement_id TEXT NOT NULL, provider TEXT NOT NULL, model_family TEXT NOT NULL,
                requested_alias TEXT NOT NULL, resolved_release TEXT, harness TEXT NOT NULL,
                cli_version TEXT, effort TEXT NOT NULL, role TEXT NOT NULL,
                tools_json TEXT NOT NULL, permission_profile TEXT NOT NULL,
                skill_revisions_json TEXT NOT NULL, prompt_revision TEXT,
                lifecycle TEXT NOT NULL DEFAULT 'active', segment_prior TEXT,
                enabled INTEGER NOT NULL DEFAULT 1, cost_tier TEXT NOT NULL DEFAULT 'subscription',
                tariff_revision TEXT, currency TEXT, sort_order INTEGER NOT NULL DEFAULT 0
            );
            INSERT INTO pools(pool_id, entitlement_id, provider, account_id, kind, windows_json, concurrency_limit)
            VALUES ('codex', 'ent-codex', 'openai', 'acct', 'subscription', '[]', 2);
            INSERT INTO candidates(
                candidate_id, pool_id, entitlement_id, provider, model_family,
                requested_alias, resolved_release, harness, cli_version, effort, role,
                tools_json, permission_profile, skill_revisions_json, prompt_revision
            ) VALUES (
                'legacy-cand', 'codex', 'ent-codex', 'openai', 'astra',
                'gpt-6.3-astra', 'gpt-6.3-astra-2026-11', 'codex', '0.178.0', 'high', 'implement',
                '[]', 'default', '{}', NULL
            );
            """
        )
        conn.commit()
    finally:
        conn.close()
    with LedgerStore(legacy_db) as migrated:
        legacy_cand = migrated.get_candidate("legacy-cand")
        assert legacy_cand is not None
        assert legacy_cand.dedicated_role is False
        assert legacy_cand.min_risk is None
        assert legacy_cand.mandatory_capabilities == ()
        assert legacy_cand.preference_rank is None
