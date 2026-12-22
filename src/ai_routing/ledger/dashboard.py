from __future__ import annotations

import mimetypes
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ai_routing.contracts.v1 import SnapshotV1
    from ai_routing.ledger.service import ResourceLedgerService

WEB_DIST = Path(__file__).resolve().parents[1] / "web_dist"


def _project_entry(
    snapshot: SnapshotV1, project_id: str, receipts: int, latest: str | None, activity: list[dict[str, Any]]
) -> dict[str, Any]:
    limit = snapshot.project_limits.get(project_id)
    holds = [hold for hold in snapshot.active_holds if hold.project_id == project_id]
    stamps = (
        [hold.queued_at for hold in holds]
        + ([latest] if latest else [])
        + [str(item["last_seen_at"]) for item in activity]
    )
    decisions = sum(int(item["request_count"]) for item in activity if item["endpoint"] == "/v1/route/decide")
    if holds:
        connection = "active"
    elif receipts:
        connection = "seen"
    elif activity:
        connection = "observing"
    else:
        connection = "never"
    return {
        "project_id": project_id,
        "connection": connection,
        "last_activity_at": max(stamps) if stamps else None,
        "active_holds": len(holds),
        "receipts": receipts,
        "route_decisions": decisions,
        "activity": list(activity),
        "pool_caps": dict(sorted(limit.pool_caps.items())) if limit else {},
        "max_cash_micros": limit.max_cash_micros if limit else None,
        "currency": limit.currency if limit else None,
        "allow_paid_fallback": limit.allow_paid_fallback if limit else False,
    }


def build_dashboard_data(service: ResourceLedgerService, token: str | None) -> dict[str, Any]:
    return service.get_dashboard_data(auth_token=token)


def render_dashboard(
    service: ResourceLedgerService, token: str | None, conn: sqlite3.Connection,
    snapshot: SnapshotV1, view: dict[str, Any],
) -> dict[str, Any]:
    receipts: dict[str, tuple[int, str | None]] = {
        str(row[0]): (int(row[1]), str(row[2]))
        for row in conn.execute("SELECT project_id, COUNT(*), MAX(observed_at) FROM receipts GROUP BY project_id")
    }
    activity: dict[str, list[dict[str, Any]]] = {}
    for row in conn.execute("SELECT project_id, endpoint, last_seen_at, request_count FROM client_activity ORDER BY endpoint"):
        activity.setdefault(row[0], []).append({"endpoint": row[1], "last_seen_at": row[2], "request_count": row[3]})
    projects = set(snapshot.project_limits) | set(receipts) | set(activity) | {h.project_id for h in snapshot.active_holds}
    pools: list[dict[str, Any]] = []
    for pool in snapshot.pools:
        candidates = sorted(c.candidate_id for c in snapshot.candidates if c.pool_id == pool.pool_id and c.enabled)
        if not candidates and not any(h.pool_id == pool.pool_id for h in snapshot.active_holds):
            continue
        capacity = service.evaluate_pool_capacity(pool.pool_id, auth_token=token).to_dict()
        authority = service.get_authority_status(pool.pool_id, auth_token=token).to_dict()
        pools.append(
            {
                "pool_id": pool.pool_id,
                "provider": pool.provider,
                "kind": pool.kind,
                "authority": pool.authority,
                "concurrency_limit": pool.concurrency_limit,
                "active_concurrency": pool.active_concurrency,
                "safety_margin": pool.safety_margin,
                "candidates": candidates,
                "capacity": capacity,
                "mirrored_open_count": authority.get("mirrored_open_count", 0),
                "open_shared_holds_count": authority.get("open_shared_holds_count", 0),
            }
        )
    project_entries = []
    for project_id in sorted(projects):
        count, latest = receipts.get(project_id, (0, None))
        project_entries.append(_project_entry(snapshot, project_id, count, latest, activity.get(project_id, [])))
    return {
        "schema_version": "dashboard-v1",
        "generated_at": view.get("generated_at"),
        "snapshot_revision": snapshot.revision,
        "policy_revision": snapshot.policy_revision,
        "pools": pools,
        "projects": project_entries,
        "usage": {
            "receipt_count": view.get("deduplicated_receipt_count", 0),
            "tokens": view.get("tokens"),
            "cost": view.get("cost"),
            "by_project": view.get("by_project"),
            "total_unexplained_delta": view.get("total_unexplained_delta"),
        },
    }


def resolve_static(request_path: str, root: Path = WEB_DIST) -> Path | None:
    relative = request_path.lstrip("/") or "index.html"
    base = root.resolve()
    target = (base / relative).resolve()
    if not target.is_relative_to(base):
        return None
    if target.is_file():
        return target
    if "." not in Path(relative).name:
        index = base / "index.html"
        return index if index.is_file() else None
    return None


def content_type(path: Path) -> str:
    guessed = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if guessed.startswith("text/") or guessed.endswith("javascript"):
        return f"{guessed}; charset=utf-8"
    return guessed
