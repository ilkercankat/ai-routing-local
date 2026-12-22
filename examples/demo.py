"""Run a synthetic routing decision on a fresh demo ledger."""

import argparse
from datetime import UTC, datetime, timedelta

from ai_routing.clock import format_utc
from ai_routing.contracts.v1 import TaskDescriptionV1, WindowReading
from ai_routing.ledger import LedgerClient
from ai_routing.runtime.cli import DEFAULT_PORT, runtime_home


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    token = (runtime_home() / "token").read_text(encoding="utf-8").strip()
    with LedgerClient.from_http(f"http://127.0.0.1:{args.port}", auth_token=token) as client:
        snapshot = client.get_snapshot()
        if (
            snapshot.policy_revision != "demo-v1"
            or set(snapshot.project_limits) != {"demo"}
            or {p.pool_id for p in snapshot.pools} != {"demo-a", "demo-b"}
            or {c.candidate_id for c in snapshot.candidates} != {"demo-lt", "demo-alt", "demo-hq"}
        ):
            raise SystemExit("Bu örnek yalnızca demo kataloğuyla çalışır.")
        now = datetime.now(UTC)
        for pool, used in (("demo-a", 10.0), ("demo-b", 40.0)):
            window = WindowReading(
                window_id="5h",
                remaining=100.0 - used,
                limit=100.0,
                used=used,
                unit="percent",
                resets_at=format_utc(now + timedelta(hours=5)),
                observed_at=format_utc(now),
                source="synthetic",
                freshness="fresh",
                confidence="high",
                validity_seconds=900,
            )
            client.ingest_reading(
                source_kind="windows", pool_id=pool, payload=[window.to_dict()],
                observed_at=window.observed_at, source="synthetic",
            )
        decision = client.decide_route(TaskDescriptionV1(
            project_id="demo", job_id="demo-job", work_unit_id="unit-1",
            role="implement", domain="backend", task_class="implement",
            risk="medium", complexity="medium", uncertainty="low",
        ))
        print(decision.outcome, decision.selected_candidate_id)


if __name__ == "__main__":
    main()
