from __future__ import annotations

import hmac
import ipaddress
import json
import re
import socket
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, unquote, urlsplit

from ai_routing.contracts.v1 import (
    CONTRACT_VERSION,
    ContractError,
    IncompatibleSchemaError,
    ProjectPolicyV1,
    RouteDecisionV1,
    SensitiveDataError,
    SnapshotV1,
    TaskDescriptionV1,
    assert_no_sensitive_payload,
    assert_write_schema_version,
)
from ai_routing.ledger.capabilities import _UNSET, _UnsetType
from ai_routing.ledger.errors import (
    HoldNotFoundError,
    HoldStateError,
    IdempotencyConflictError,
    StaleSnapshotRevisionError,
    UnauthorizedError,
)
from ai_routing.ledger.service import ResourceLedgerService
from ai_routing.ledger.usage_view import UsageFilter

if TYPE_CHECKING:
    from ai_routing.router.explain import OperatorOverride, OverrideStore
    from ai_routing.router.ranking import DeliveryOutcomeRanker
    from ai_routing.router.shadow import ShadowPredictionRecord, ShadowRouter

_MAX_BODY_BYTES = 2 * 1024 * 1024
_HOLD_ACTIONS = frozenset({"start", "renew", "settle", "release", "reconcile"})
_ALLOWED_DECIDE_MODES = frozenset({"active", "observe", "shadow", "adaptive"})


def evaluate_route_decide_payload(
    body: Mapping[str, Any],
    snapshot: SnapshotV1,
    shadow_router: ShadowRouter,
    *,
    override_store: OverrideStore | None = None,
    load_ranker: Callable[[TaskDescriptionV1, SnapshotV1], DeliveryOutcomeRanker | None] | None = None,
) -> RouteDecisionV1:
    from ai_routing.router.forecast import ForecastContext
    from ai_routing.router.shadow import assert_no_private_shadow_material

    assert_write_schema_version(body)
    assert_no_private_shadow_material(body)

    raw_mode = body.get("mode", "active")
    if not isinstance(raw_mode, str) or raw_mode not in _ALLOWED_DECIDE_MODES:
        raise ContractError(f"Unsupported routing mode {raw_mode!r}")

    raw_snap_rev = body.get("snapshot_revision")
    if raw_snap_rev is not None:
        if isinstance(raw_snap_rev, bool) or not isinstance(raw_snap_rev, int) or raw_snap_rev < 0:
            raise ContractError("Expected non-negative int or null for 'snapshot_revision'")
        if raw_snap_rev != snapshot.revision:
            raise StaleSnapshotRevisionError(
                f"Stale snapshot_revision {raw_snap_rev}: current snapshot revision is {snapshot.revision}"
            )

    raw_task = body.get("task")
    if not isinstance(raw_task, Mapping):
        raise ContractError("Expected object for 'task'")
    task_data = dict(raw_task)
    if "schema_version" not in task_data:
        task_data["schema_version"] = CONTRACT_VERSION
    task = TaskDescriptionV1.from_dict(task_data)

    raw_policy = body.get("project_policy")
    if raw_policy is not None:
        if not isinstance(raw_policy, Mapping):
            raise ContractError("Expected object or null for 'project_policy'")
        policy = ProjectPolicyV1.from_dict(raw_policy)
    else:
        raw_policy_rev = body.get("policy_revision")
        if raw_policy_rev is not None and (not isinstance(raw_policy_rev, str) or not raw_policy_rev.strip()):
            raise ContractError("Expected non-empty string or null for 'policy_revision'")
        policy_rev = raw_policy_rev if isinstance(raw_policy_rev, str) else snapshot.policy_revision
        policy = ProjectPolicyV1(policy_revision=policy_rev, project_id=task.project_id)

    raw_shadow_policy = body.get("shadow_policy")
    shadow_policy: ProjectPolicyV1 | None = None
    if raw_shadow_policy is not None:
        if not isinstance(raw_shadow_policy, Mapping):
            raise ContractError("Expected object or null for 'shadow_policy'")
        shadow_policy = ProjectPolicyV1.from_dict(raw_shadow_policy)

    raw_group_id = body.get("group_id")
    if raw_group_id is not None and not isinstance(raw_group_id, str):
        raise ContractError("Expected string or null for 'group_id'")

    raw_prob = body.get("assignment_probability", 1.0)
    if isinstance(raw_prob, bool) or not isinstance(raw_prob, (int, float)):
        raise ContractError("Expected number for 'assignment_probability'")

    raw_forecast_ctx = body.get("forecast_context")
    if raw_forecast_ctx is None:
        forecast_context = ForecastContext()
    else:
        if not isinstance(raw_forecast_ctx, Mapping):
            raise ContractError("Expected object or null for 'forecast_context'")
        forecast_context = ForecastContext.from_dict(raw_forecast_ctx)

    effective_policy = override_store.apply_overrides(policy, task) if override_store is not None else policy

    decision, shadow_record = shadow_router.decide_with_record(
        task,
        effective_policy,
        snapshot,
        shadow_enabled=(raw_mode == "shadow"),
        shadow_policy=shadow_policy,
        group_id=raw_group_id,
        assignment_probability=float(raw_prob),
        context=forecast_context,
        ranker=load_ranker(task, snapshot) if load_ranker is not None else None,
    )
    if raw_mode == "shadow" and shadow_record is not None:
        return replace(decision, shadow_decision=shadow_record.to_dict())
    return decision


def evaluate_route_override_payload(
    body: Mapping[str, Any],
    override_store: OverrideStore,
) -> tuple[int, OperatorOverride]:
    from ai_routing.router.shadow import assert_no_private_shadow_material

    assert_write_schema_version(body)
    assert_no_private_shadow_material(body)

    raw_op = body.get("operation")
    raw_action = body.get("action")
    if (isinstance(raw_op, str) and raw_op.strip().lower() == "revert") or (
        isinstance(raw_action, str) and raw_action.strip().lower() == "revert"
    ):
        override_id = body.get("override_id")
        actor = body.get("actor")
        if not isinstance(override_id, str) or not override_id.strip():
            raise ContractError("Expected non-empty string for 'override_id'")
        if not isinstance(actor, str) or not actor.strip():
            raise ContractError("Expected non-empty string for 'actor'")
        raw_reason = body.get("reason", "reverted")
        if not isinstance(raw_reason, str) or not raw_reason.strip():
            raise ContractError("Expected non-empty string for 'reason'")
        raw_reverted_at = body.get("reverted_at")
        if raw_reverted_at is not None and not isinstance(raw_reverted_at, str):
            raise ContractError("Expected string or null for 'reverted_at'")
        reverted = override_store.revert_override(
            override_id,
            actor=actor,
            reason=raw_reason,
            reverted_at=raw_reverted_at,
        )
        return 200, reverted

    if not isinstance(raw_action, str) or not raw_action.strip():
        raise ContractError("Expected non-empty string for 'action'")
    raw_scope = body.get("scope", {})
    if not isinstance(raw_scope, Mapping):
        raise ContractError("Expected object for 'scope'")
    actor = body.get("actor")
    if not isinstance(actor, str) or not actor.strip():
        raise ContractError("Expected non-empty string for 'actor'")
    policy_revision = body.get("policy_revision")
    if not isinstance(policy_revision, str) or not policy_revision.strip():
        raise ContractError("Expected non-empty string for 'policy_revision'")
    reason = body.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ContractError("Expected non-empty string for 'reason'")

    raw_cand = body.get("candidate_id")
    if raw_cand is not None and not isinstance(raw_cand, str):
        raise ContractError("Expected string or null for 'candidate_id'")
    raw_fam = body.get("family")
    if raw_fam is not None and not isinstance(raw_fam, str):
        raise ContractError("Expected string or null for 'family'")
    raw_prefs = body.get("ordered_preferences", ())
    if not isinstance(raw_prefs, list) or not all(isinstance(p, str) for p in raw_prefs):
        if raw_prefs != ():
            raise ContractError("Expected list of strings for 'ordered_preferences'")
    raw_rb = body.get("rollback_policy")
    rb_policy: ProjectPolicyV1 | None = None
    if raw_rb is not None:
        if not isinstance(raw_rb, Mapping):
            raise ContractError("Expected object or null for 'rollback_policy'")
        rb_policy = ProjectPolicyV1.from_dict(raw_rb)
    raw_target_rev = body.get("target_policy_revision")
    if raw_target_rev is not None and not isinstance(raw_target_rev, str):
        raise ContractError("Expected string or null for 'target_policy_revision'")
    raw_oid = body.get("override_id")
    if raw_oid is not None and not isinstance(raw_oid, str):
        raise ContractError("Expected string or null for 'override_id'")
    raw_created_at = body.get("created_at")
    if raw_created_at is not None and not isinstance(raw_created_at, str):
        raise ContractError("Expected string or null for 'created_at'")

    created = override_store.create_override(
        action=raw_action,
        scope=raw_scope,
        actor=actor,
        policy_revision=policy_revision,
        reason=reason,
        candidate_id=raw_cand,
        family=raw_fam,
        ordered_preferences=tuple(raw_prefs),
        rollback_policy=rb_policy,
        target_policy_revision=raw_target_rev,
        override_id=raw_oid,
        created_at=raw_created_at,
    )
    return 201, created


_CLIENT_ID_RE = re.compile(r"[a-z0-9][a-z0-9._-]{0,63}")


def _match_hold_action(path: str) -> tuple[str, str] | None:
    parts = path.split("/")
    if len(parts) == 5 and parts[1] == "v1" and parts[2] == "holds" and parts[4] in _HOLD_ACTIONS:
        hold_id = unquote(parts[3])
        if hold_id:
            return hold_id, parts[4]
    return None


def _match_pool_capacity(path: str) -> str | None:
    parts = path.split("/")
    if len(parts) == 5 and parts[1] == "v1" and parts[2] == "pools" and parts[4] == "capacity":
        pool_id = unquote(parts[3])
        if pool_id:
            return pool_id
    return None


def _match_cutover_status(path: str) -> str | None:
    parts = path.split("/")
    if len(parts) == 5 and parts[1] == "v1" and parts[2] == "cutover" and parts[3] == "status":
        pool_id = unquote(parts[4])
        if pool_id:
            return pool_id
    return None


def _parse_query_bool(raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in {"1", "true", "yes"}:
        return True
    if lowered in {"0", "false", "no"}:
        return False
    raise ContractError(f"Expected boolean query parameter, got {raw!r}")


def _parse_query_int(raw: str, name: str) -> int:
    try:
        return int(raw)
    except ValueError as exc:
        raise ContractError(f"Expected int for {name!r}") from exc


def _parse_usage_filter_query(query: dict[str, list[str]]) -> UsageFilter:
    retention_days = (
        _parse_query_int(query["retention_days"][0], "retention_days")
        if "retention_days" in query
        else None
    )
    min_sample_size = (
        _parse_query_int(query["min_sample_size"][0], "min_sample_size")
        if "min_sample_size" in query
        else 5
    )
    return UsageFilter(
        project_id=query["project_id"][0] if "project_id" in query else None,
        run_id=query["run_id"][0] if "run_id" in query else None,
        role=query["role"][0] if "role" in query else None,
        task_class=query["task_class"][0] if "task_class" in query else None,
        period_start=query["period_start"][0] if "period_start" in query else None,
        period_end=query["period_end"][0] if "period_end" in query else None,
        resolved_release=query["resolved_release"][0] if "resolved_release" in query else None,
        harness=query["harness"][0] if "harness" in query else None,
        effort=query["effort"][0] if "effort" in query else None,
        pool_id=query["pool_id"][0] if "pool_id" in query else None,
        retention_days=retention_days,
        min_sample_size=min_sample_size,
    )


def _req_non_empty_str(body: dict[str, Any], key: str) -> str:
    val = body.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ContractError(f"Expected non-empty string for {key!r}")
    return val


def _req_str_default(body: dict[str, Any], key: str, default: str) -> str:
    val = body.get(key, default)
    if not isinstance(val, str):
        raise ContractError(f"Expected string for {key!r}")
    return val


def _req_bool_default(body: dict[str, Any], key: str, default: bool) -> bool:
    val = body.get(key, default)
    if not isinstance(val, bool):
        raise ContractError(f"Expected bool for {key!r}")
    return val


def _req_dict_list(body: dict[str, Any], key: str) -> list[dict[str, Any]]:
    raw_list = body.get(key)
    if not isinstance(raw_list, list):
        raise ContractError(f"Expected list for {key!r}")
    for item in raw_list:
        if not isinstance(item, dict):
            raise ContractError(f"Expected object items in {key!r}")
    return raw_list


def is_loopback_host(host: str) -> bool:
    cleaned = host.strip()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned.lower() == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def _extract_bearer_token(header_value: str | None) -> str | None:
    if header_value is None:
        return None
    parts = header_value.strip().split(" ")
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token if token else None


class _ThreadingLedgerServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        handler_class: type[BaseHTTPRequestHandler],
        *,
        service: ResourceLedgerService,
        auth_token: str,
        shadow_router: ShadowRouter,
        override_store: OverrideStore,
        use_ledger_evidence: bool,
        use_ipv6: bool = False,
    ) -> None:
        if use_ipv6:
            self.address_family = socket.AF_INET6
        self.ledger_service = service
        self.auth_token = auth_token
        self.shadow_router = shadow_router
        self.override_store = override_store
        self.use_ledger_evidence = use_ledger_evidence
        self.shadow_lock = threading.Lock()
        super().__init__(server_address, handler_class)


class _LedgerRequestHandler(BaseHTTPRequestHandler):
    timeout = 10.0
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        return

    @property
    def _ledger_server(self) -> _ThreadingLedgerServer:
        assert isinstance(self.server, _ThreadingLedgerServer)
        return self.server

    def _authenticate(self) -> tuple[bool, str | None]:
        provided = _extract_bearer_token(self.headers.get("Authorization"))
        expected = self._ledger_server.auth_token
        if provided is None or not hmac.compare_digest(provided, expected):
            self._send_json(
                401,
                {"error": "unauthorized", "message": "Invalid or missing bearer token"},
                extra_headers={"WWW-Authenticate": "Bearer"},
            )
            return False, None
        svc_token = self._ledger_server.ledger_service.auth_token
        return True, provided if svc_token is not None else None

    def _send_json(
        self,
        status_code: int,
        payload: dict[str, Any],
        *,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        encoded = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Connection", "close")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(encoded)

    def _read_json_body(self) -> dict[str, Any] | None:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            self._send_json(400, {"error": "invalid_request", "message": "Content-Length header is required"})
            return None
        try:
            length = int(raw_len)
        except ValueError:
            self._send_json(400, {"error": "invalid_request", "message": "Invalid Content-Length header"})
            return None
        if length < 0 or length > _MAX_BODY_BYTES:
            self._send_json(400, {"error": "invalid_request", "message": "Request body size out of bounds"})
            return None
        raw_bytes = self.rfile.read(length)
        try:
            decoded = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, {"error": "invalid_json", "message": str(exc)})
            return None
        if not isinstance(decoded, dict):
            self._send_json(400, {"error": "invalid_json", "message": "JSON body must be an object"})
            return None
        return decoded

    def _serve_dashboard(self, path: str) -> None:
        hosts = self.headers.get_all("Host", [])
        raw = hosts[0] if len(hosts) == 1 else ""
        try:
            parsed = urlsplit("//" + raw)
            host = parsed.hostname or ""
            authority = f"[{host}]" if ":" in host else host
            if parsed.port is not None:
                authority += f":{parsed.port}"
            valid = raw.lower() == authority
        except ValueError:
            valid = False
        if not valid or not is_loopback_host(str(self.client_address[0])) or not is_loopback_host(host):
            self._send_json(403, {"error": "forbidden", "message": "Dashboard is loopback-only"})
            return
        from ai_routing.ledger import dashboard

        service = self._ledger_server.ledger_service
        if path == "/pano/data":
            try:
                self._send_json(200, dashboard.build_dashboard_data(service, service.auth_token))
            except Exception as exc:  # noqa: BLE001
                self._send_json(500, {"error": "dashboard_failed", "message": str(exc)})
            return
        target = dashboard.resolve_static(path)
        if target is None:
            self._send_json(404, {"error": "not_found", "message": "Dashboard asset not found"})
            return
        body = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", dashboard.content_type(target))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store" if target.name == "index.html" else "max-age=31536000, immutable")
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        request_path = urlsplit(self.path).path
        if not request_path.startswith("/v1/"):
            self._serve_dashboard(request_path)
            return
        ok, svc_token = self._authenticate()
        if not ok:
            return
        parsed = urlsplit(self.path)
        service = self._ledger_server.ledger_service
        try:
            if parsed.path == "/v1/snapshot":
                snapshot = service.get_snapshot(auth_token=svc_token)
                self._send_json(200, snapshot.to_dict())
                return
            if parsed.path == "/v1/receipts":
                query = parse_qs(parsed.query, keep_blank_values=False)
                receipts = service.list_receipts(
                    project_id=query["project_id"][0] if "project_id" in query else None,
                    pool_id=query["pool_id"][0] if "pool_id" in query else None,
                    run_id=query["run_id"][0] if "run_id" in query else None,
                    auth_token=svc_token,
                )
                self._send_json(
                    200,
                    {
                        "schema_version": CONTRACT_VERSION,
                        "receipts": [item.to_dict() for item in receipts],
                    },
                )
                return
            if parsed.path.startswith("/v1/holds/by-key/"):
                raw_key = parsed.path[len("/v1/holds/by-key/") :]
                if raw_key and "/" not in raw_key:
                    lookup = service.lookup_hold_by_key(unquote(raw_key), auth_token=svc_token)
                    self._send_json(200, lookup.to_dict())
                    return
            pool_capacity_id = _match_pool_capacity(parsed.path)
            if pool_capacity_id is not None:
                query = parse_qs(parsed.query, keep_blank_values=False)
                refresh_permitted = (
                    _parse_query_bool(query["refresh_permitted"][0])
                    if "refresh_permitted" in query
                    else False
                )
                bounded_allowance: float | None = None
                if "bounded_allowance" in query:
                    try:
                        bounded_allowance = float(query["bounded_allowance"][0])
                    except ValueError as exc:
                        raise ContractError("Expected float for 'bounded_allowance'") from exc
                role = query["role"][0] if "role" in query else "background"
                now_param = query["now"][0] if "now" in query else None
                evaluation = service.evaluate_pool_capacity(
                    pool_capacity_id,
                    refresh_permitted=refresh_permitted,
                    bounded_allowance=bounded_allowance,
                    role=role,
                    now=now_param,
                    auth_token=svc_token,
                )
                self._send_json(200, evaluation.to_dict())
                return
            cutover_status_pool_id = _match_cutover_status(parsed.path)
            if cutover_status_pool_id is not None:
                status = service.get_authority_status(cutover_status_pool_id, auth_token=svc_token)
                self._send_json(200, status.to_dict())
                return
            if parsed.path == "/v1/usage/report":
                query = parse_qs(parsed.query, keep_blank_values=False)
                usage_filter = _parse_usage_filter_query(query)
                view = service.get_usage_view(usage_filter, auth_token=svc_token)
                self._send_json(200, view.to_dict())
                return
            if parsed.path == "/v1/usage/export":
                query = parse_qs(parsed.query, keep_blank_values=False)
                usage_filter = _parse_usage_filter_query(query)
                exported = service.export_usage(usage_filter, auth_token=svc_token)
                self._send_json(200, exported.to_dict())
                return
            if parsed.path == "/v1/route/overrides":
                query = parse_qs(parsed.query, keep_blank_values=False)
                active_only = (
                    _parse_query_bool(query["active_only"][0])
                    if "active_only" in query
                    else False
                )
                project_id = query["project_id"][0] if "project_id" in query else None
                with self._ledger_server.shadow_lock:
                    overrides = self._ledger_server.override_store.list_overrides(
                        active_only=active_only,
                        project_id=project_id,
                    )
                self._send_json(
                    200,
                    {
                        "schema_version": CONTRACT_VERSION,
                        "overrides": [ov.to_dict() for ov in overrides],
                    },
                )
                return
        except UnauthorizedError as exc:
            self._send_json(401, {"error": "unauthorized", "message": str(exc)})
            return
        except SensitiveDataError as exc:
            self._send_json(400, {"error": "sensitive_data_rejected", "message": str(exc)})
            return
        except ContractError as exc:
            self._send_json(400, {"error": "contract_error", "message": str(exc)})
            return
        self._send_json(404, {"error": "not_found", "message": f"Unknown endpoint {parsed.path!r}"})

    @staticmethod
    def _note_client(service: Any, token: str | None, endpoint: str, body: dict[str, Any]) -> None:
        task = body.get("task")
        raw = body.get("project_id")
        if endpoint == "/v1/route/decide" and isinstance(task, dict):
            raw = task.get("project_id")
        if not isinstance(raw, str) or not _CLIENT_ID_RE.fullmatch(raw):
            return
        try:
            service.record_client_activity(raw, endpoint, auth_token=token)
        except Exception:  # noqa: BLE001
            return

    def do_POST(self) -> None:
        ok, svc_token = self._authenticate()
        if not ok:
            return
        parsed = urlsplit(self.path)
        allowed_post_paths = {
            "/v1/usage/prune",
            "/v1/receipts",
            "/v1/gateway/events",
            "/v1/reserve",
            "/v1/protected-shares",
            "/v1/capabilities/evidence",
            "/v1/capabilities/discover",
            "/v1/capabilities/revert",
            "/v1/holds/sweep",
            "/v1/readings",
            "/v1/cutover/mirror",
            "/v1/cutover/reconcile",
            "/v1/cutover/switch",
            "/v1/offline/allocate",
            "/v1/offline/replay",
            "/v1/route/decide",
            "/v1/route/benchmarks",
            "/v1/route/overrides",
        }
        hold_action = _match_hold_action(parsed.path)
        if parsed.path not in allowed_post_paths and hold_action is None:
            self._send_json(404, {"error": "not_found", "message": f"Unknown endpoint {parsed.path!r}"})
            return
        body = self._read_json_body()
        if body is None:
            return
        service = self._ledger_server.ledger_service

        try:
            if parsed.path == "/v1/usage/prune":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                if set(body) - {"schema_version", "retention_days"}:
                    raise ContractError("Unexpected prune fields")
                days = body.get("retention_days")
                if "retention_days" in body and type(days) is not int:
                    raise ContractError("retention_days must be a positive integer")
                count = service.prune_expired_usage(retention_days=days, auth_token=svc_token)
                self._send_json(200, {"pruned": count})
                return
            if hold_action is not None:
                hold_id, action = hold_action
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                actor = str(body.get("actor", "service")) if isinstance(body.get("actor"), str) else "service"
                if action == "start":
                    raw_key = body.get("idempotency_key")
                    if raw_key is not None and not isinstance(raw_key, str):
                        raise ContractError("Expected string or null for 'idempotency_key'")
                    hold = service.start_hold(hold_id, idempotency_key=raw_key, actor=actor, auth_token=svc_token)
                    self._send_json(200, hold.to_dict())
                    return
                if action == "renew":
                    extend_raw = body.get("extend_seconds")
                    if isinstance(extend_raw, bool) or not isinstance(extend_raw, int):
                        raise ContractError("Expected int for 'extend_seconds'")
                    raw_key = body.get("idempotency_key")
                    if not isinstance(raw_key, str):
                        raise ContractError("Expected string for 'idempotency_key'")
                    hold = service.renew_hold(
                        hold_id, extend_seconds=extend_raw, idempotency_key=raw_key, actor=actor, auth_token=svc_token
                    )
                    self._send_json(200, hold.to_dict())
                    return
                if action == "release":
                    raw_reason = body.get("reason")
                    if not isinstance(raw_reason, str):
                        raise ContractError("Expected string for 'reason'")
                    hold = service.release_hold(hold_id, reason=raw_reason, actor=actor, auth_token=svc_token)
                    self._send_json(200, hold.to_dict())
                    return
                if action == "settle":
                    if "receipt" in body:
                        raw_receipt = body.get("receipt")
                        if not isinstance(raw_receipt, dict):
                            raise ContractError("Expected object for 'receipt'")
                    elif "receipt_id" in body:
                        raw_receipt = body
                    else:
                        raise ContractError("Expected 'receipt' object")
                    actual_windows = body.get("actual_windows")
                    if actual_windows is not None and not isinstance(actual_windows, dict):
                        raise ContractError("Expected mapping or null for 'actual_windows'")
                    settled = service.settle_hold(
                        hold_id,
                        raw_receipt,
                        actual_windows=actual_windows,
                        actor=actor,
                        auth_token=svc_token,
                    )
                    self._send_json(200, settled.to_dict())
                    return
                if action == "reconcile":
                    raw_late = body.get("late_receipt")
                    if raw_late is not None and not isinstance(raw_late, dict):
                        raise ContractError("Expected object or null for 'late_receipt'")
                    confirmed_unused = body.get("confirmed_unused", False)
                    if not isinstance(confirmed_unused, bool):
                        raise ContractError("Expected bool for 'confirmed_unused'")
                    raw_reason = body.get("reason", "")
                    if not isinstance(raw_reason, str):
                        raise ContractError("Expected string for 'reason'")
                    actual_windows = body.get("actual_windows")
                    if actual_windows is not None and not isinstance(actual_windows, dict):
                        raise ContractError("Expected mapping or null for 'actual_windows'")
                    reconciled = service.reconcile_hold(
                        hold_id,
                        late_receipt=raw_late,
                        confirmed_unused=confirmed_unused,
                        reason=raw_reason,
                        actual_windows=actual_windows,
                        actor=actor,
                        auth_token=svc_token,
                    )
                    self._send_json(200, reconciled.to_dict())
                    return
                self._send_json(404, {"error": "not_found", "message": f"Unknown endpoint {parsed.path!r}"})
                return
            if parsed.path == "/v1/holds/sweep":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                sweep = service.sweep_expired_holds(auth_token=svc_token)
                self._send_json(200, sweep.to_dict())
                return
            if parsed.path == "/v1/receipts":
                saved = service.record_receipt(body, auth_token=svc_token)
                self._note_client(service, svc_token, parsed.path, body)
                self._send_json(201, saved.to_dict())
                return
            if parsed.path == "/v1/gateway/events":
                gw_result = service.record_gateway_event(body, auth_token=svc_token)
                self._note_client(service, svc_token, parsed.path, body)
                self._send_json(200 if gw_result.idempotent else 201, gw_result.to_dict())
                return
            if parsed.path == "/v1/reserve":
                response = service.reserve(body, auth_token=svc_token)
                self._note_client(service, svc_token, parsed.path, body)
                self._send_json(201 if response.granted else 200, response.to_dict())
                return
            if parsed.path == "/v1/route/benchmarks":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                imported = service.import_route_benchmarks(_req_dict_list(body, "records"), auth_token=svc_token)
                self._send_json(201 if imported else 200, {"imported": imported})
                return
            if parsed.path == "/v1/route/decide":
                snapshot = service.get_snapshot(auth_token=svc_token)
                load_ranker = (partial(service.route_ranker, auth_token=svc_token)
                               if self._ledger_server.use_ledger_evidence else None)
                with self._ledger_server.shadow_lock:
                    decision = evaluate_route_decide_payload(
                        body,
                        snapshot,
                        self._ledger_server.shadow_router,
                        override_store=self._ledger_server.override_store,
                        load_ranker=load_ranker,
                    )
                self._note_client(service, svc_token, parsed.path, body)
                self._send_json(200, decision.to_dict())
                return
            if parsed.path == "/v1/route/overrides":
                with self._ledger_server.shadow_lock:
                    status_code, override_obj = evaluate_route_override_payload(
                        body,
                        self._ledger_server.override_store,
                    )
                self._send_json(status_code, override_obj.to_dict())
                return
            if parsed.path == "/v1/protected-shares":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                share = service.register_protected_share(body, auth_token=svc_token)
                self._send_json(201, share.to_dict())
                return
            if parsed.path == "/v1/capabilities/evidence":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                nested_proof = body.get("proof")
                raw_proof: dict[str, Any] = nested_proof if isinstance(nested_proof, dict) else body
                saved_proof = service.record_capability_evidence(raw_proof, auth_token=svc_token)
                self._send_json(201, saved_proof.to_dict())
                return
            if parsed.path == "/v1/capabilities/discover":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                discover_res = service.discover_release_change_payload(body, auth_token=svc_token)
                self._send_json(200, discover_res.to_dict())
                return
            if parsed.path == "/v1/capabilities/revert":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                revert_res = service.revert_candidate_version_payload(body, auth_token=svc_token)
                self._send_json(200, revert_res.to_dict())
                return
            if parsed.path == "/v1/readings":
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                source_kind = body.get("source_kind")
                if not isinstance(source_kind, str) or not source_kind.strip():
                    raise ContractError("Expected non-empty string for 'source_kind'")
                if "payload" not in body:
                    raise ContractError("Expected 'payload' in reading request")
                raw_pool_id = body.get("pool_id")
                if raw_pool_id is not None and not isinstance(raw_pool_id, str):
                    raise ContractError("Expected string or null for 'pool_id'")
                raw_obs = body.get("observed_at")
                if raw_obs is not None and not isinstance(raw_obs, str):
                    raise ContractError("Expected string or null for 'observed_at'")
                raw_source = body.get("source")
                if raw_source is not None and not isinstance(raw_source, str):
                    raise ContractError("Expected string or null for 'source'")
                raw_validity = body.get("validity_seconds")
                if raw_validity is not None and (isinstance(raw_validity, bool) or not isinstance(raw_validity, int)):
                    raise ContractError("Expected int or null for 'validity_seconds'")
                raw_conf = body.get("confidence", "high")
                if not isinstance(raw_conf, str):
                    raise ContractError("Expected string for 'confidence'")
                raw_actor = body.get("actor", "cli-adapter")
                if not isinstance(raw_actor, str):
                    raise ContractError("Expected string for 'actor'")
                ingested = service.ingest_reading(
                    source_kind=source_kind,
                    payload=body["payload"],
                    pool_id=raw_pool_id,
                    observed_at=raw_obs,
                    source=raw_source,
                    validity_seconds=raw_validity,
                    confidence=raw_conf,
                    actor=raw_actor,
                    auth_token=svc_token,
                )
                self._send_json(200, ingested.to_dict())
                return
            if parsed.path in {
                "/v1/cutover/mirror",
                "/v1/cutover/reconcile",
                "/v1/cutover/switch",
                "/v1/offline/allocate",
                "/v1/offline/replay",
            }:
                assert_write_schema_version(body)
                assert_no_sensitive_payload(body)
                if parsed.path == "/v1/cutover/mirror":
                    mirrored = service.mirror_open_obligations(
                        _req_non_empty_str(body, "pool_id"),
                        _req_dict_list(body, "obligations"),
                        actor=_req_str_default(body, "actor", "service"),
                        auth_token=svc_token,
                    )
                    self._send_json(200, mirrored.to_dict())
                    return
                if parsed.path == "/v1/cutover/reconcile":
                    raw_receipt = body.get("receipt")
                    if raw_receipt is not None and not isinstance(raw_receipt, dict):
                        raise ContractError("Expected object or null for 'receipt'")
                    reconciled_ob = service.reconcile_mirrored_obligation(
                        _req_non_empty_str(body, "pool_id"),
                        _req_non_empty_str(body, "obligation_id"),
                        receipt=raw_receipt,
                        confirmed_unused=_req_bool_default(body, "confirmed_unused", False),
                        reason=_req_str_default(body, "reason", ""),
                        actor=_req_str_default(body, "actor", "service"),
                        auth_token=svc_token,
                    )
                    self._send_json(200, reconciled_ob.to_dict())
                    return
                if parsed.path == "/v1/cutover/switch":
                    cutover_res = service.cutover_pool(
                        _req_non_empty_str(body, "pool_id"),
                        _req_non_empty_str(body, "target_authority"),
                        allow_budget_increase=_req_bool_default(body, "allow_budget_increase", False),
                        actor=_req_str_default(body, "actor", "service"),
                        auth_token=svc_token,
                    )
                    self._send_json(200, cutover_res.to_dict())
                    return
                if parsed.path == "/v1/offline/allocate":
                    raw_amount = body.get("amount")
                    raw_ttl = body.get("ttl_seconds")
                    if isinstance(raw_amount, bool) or not isinstance(raw_amount, (int, float)):
                        raise ContractError("Expected number for 'amount'")
                    if isinstance(raw_ttl, bool) or not isinstance(raw_ttl, int):
                        raise ContractError("Expected int for 'ttl_seconds'")
                    raw_idem = body.get("idempotency_key")
                    if raw_idem is not None and not isinstance(raw_idem, str):
                        raise ContractError("Expected string or null for 'idempotency_key'")
                    alloc_currency: str | None | _UnsetType = _UNSET
                    if "currency" in body:
                        raw_currency = body.get("currency")
                        if raw_currency is not None and not isinstance(raw_currency, str):
                            raise ContractError("Expected string or null for 'currency'")
                        alloc_currency = raw_currency
                    allocated = service.allocate_offline(
                        _req_non_empty_str(body, "pool_id"),
                        _req_non_empty_str(body, "worker_id"),
                        _req_non_empty_str(body, "project_id"),
                        float(raw_amount),
                        _req_non_empty_str(body, "unit"),
                        raw_ttl,
                        idempotency_key=raw_idem,
                        currency=alloc_currency,
                        actor=_req_str_default(body, "actor", "service"),
                        auth_token=svc_token,
                    )
                    self._note_client(service, svc_token, parsed.path, body)
                    self._send_json(201, allocated.to_dict())
                    return
                replayed = service.replay_offline_receipts(
                    _req_non_empty_str(body, "allocation_id"),
                    _req_dict_list(body, "receipts"),
                    release_unused=_req_bool_default(body, "release_unused", True),
                    actor=_req_str_default(body, "actor", "worker"),
                    auth_token=svc_token,
                )
                self._send_json(200, replayed.to_dict())
                return
        except UnauthorizedError as exc:
            self._send_json(401, {"error": "unauthorized", "message": str(exc)})
            return
        except IncompatibleSchemaError as exc:
            self._send_json(400, {"error": "incompatible_schema", "message": str(exc)})
            return
        except SensitiveDataError as exc:
            self._send_json(400, {"error": "sensitive_data_rejected", "message": str(exc)})
            return
        except StaleSnapshotRevisionError as exc:
            self._send_json(409, {"error": "stale_snapshot_revision", "message": str(exc)})
            return
        except IdempotencyConflictError as exc:
            self._send_json(409, {"error": "idempotency_conflict", "message": str(exc)})
            return
        except HoldNotFoundError as exc:
            self._send_json(404, {"error": "hold_not_found", "message": str(exc)})
            return
        except HoldStateError as exc:
            self._send_json(409, {"error": "hold_state_error", "message": str(exc)})
            return
        except ContractError as exc:
            self._send_json(400, {"error": "contract_error", "message": str(exc)})
            return


class LedgerHttpServer:
    def __init__(
        self,
        service: ResourceLedgerService,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        allow_remote: bool = False,
        auth_token: str | None = None,
        shadow_router: ShadowRouter | None = None,
        use_ledger_evidence: bool = True,
        override_store: OverrideStore | None = None,
    ) -> None:
        effective_token = auth_token if auth_token is not None else service.auth_token
        if effective_token is None or not effective_token.strip():
            raise ValueError("Bearer auth_token is required to bind LedgerHttpServer")
        if service.auth_token is not None and not hmac.compare_digest(effective_token, service.auth_token):
            raise ValueError("Server auth_token must match service auth_token")
        if not is_loopback_host(host) and not allow_remote:
            raise ValueError(f"Refusing non-loopback bind to {host!r} unless allow_remote=True")

        cleaned_host = host.strip()
        if cleaned_host.startswith("[") and cleaned_host.endswith("]"):
            cleaned_host = cleaned_host[1:-1]
        use_ipv6 = False
        try:
            use_ipv6 = ipaddress.ip_address(cleaned_host).version == 6
        except ValueError:
            use_ipv6 = False

        self._service = service
        if shadow_router is not None:
            effective_router = shadow_router
        else:
            from ai_routing.router.forecast import ForecastRouteSelector
            from ai_routing.router.shadow import ShadowRouter

            effective_router = ShadowRouter(ForecastRouteSelector())
        if override_store is not None:
            effective_overrides = override_store
        else:
            effective_overrides = service.override_store
        service.bind_routing_store(effective_router)
        service.bind_routing_store(effective_overrides)
        self._httpd = _ThreadingLedgerServer(
            (cleaned_host, port),
            _LedgerRequestHandler,
            service=service,
            auth_token=effective_token,
            shadow_router=effective_router,
            override_store=effective_overrides,
            use_ledger_evidence=use_ledger_evidence,
            use_ipv6=use_ipv6,
        )
        self._use_ipv6 = use_ipv6
        self._thread: threading.Thread | None = None

    @property
    def override_store(self) -> OverrideStore:
        return self._httpd.override_store

    @property
    def shadow_records(self) -> tuple[ShadowPredictionRecord, ...]:
        with self._httpd.shadow_lock:
            return self._httpd.shadow_router.records

    @property
    def host(self) -> str:
        return str(self._httpd.server_address[0])

    @property
    def port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def base_url(self) -> str:
        host = self.host
        if self._use_ipv6 or ":" in host:
            return f"http://[{host}]:{self.port}"
        return f"http://{host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.05},
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        if self._thread is not None:
            self._httpd.shutdown()
            self._thread.join(timeout=5.0)
            self._thread = None
        self._httpd.server_close()

    def __enter__(self) -> LedgerHttpServer:
        self.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
