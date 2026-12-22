from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest

from ai_routing.clock import FakeClock
from ai_routing.ledger import LedgerStore, ResourceLedgerService
from ai_routing.ledger.service import DEFAULT_FIXTURE_PATH
from ai_routing.runtime import cli
from ai_routing.runtime.feeds import read_claude_feed, read_codex_feed, store_claude_statusline


def test_feeds_are_explicit_and_independent(tmp_path: Path) -> None:
    args = cli.build_parser().parse_args(["serve"])
    assert cli.selected_feeds(args.feed, tmp_path) == []
    assert cli.selected_feeds(["codex"], tmp_path) == [cli.read_codex_live]
    assert cli.selected_feeds(["codex-sessions"], tmp_path) == [cli.read_codex_feed]
    with pytest.raises(SystemExit) as error:
        cli.build_parser().parse_args(["collect"])
    assert error.value.code == 2


def test_status_cache_persists_only_window_metadata(tmp_path: Path) -> None:
    stamp = "2026-12-14T00:00:00Z"
    marker = "excluded-data"
    payload = {
        "prompt": marker,
        "rate_limits": {"five_hour": {
            "used_percentage": 25.5,
            "window_minutes": {"prompt": marker},
            "resets_at": marker,
        }},
    }
    assert store_claude_statusline(tmp_path, payload, stamp)
    assert marker not in (tmp_path / "claude-statusline.json").read_text(encoding="utf-8")
    reading = read_claude_feed(tmp_path)
    assert reading is not None
    assert reading.payload == {"unifiedWindows": {"five_hour": {"used_percent": 25.5}}}


def test_session_feed_only_uses_token_counts(tmp_path: Path) -> None:
    event = {
        "timestamp": "2026-12-14T00:00:00Z",
        "payload": {"type": "token_count", "rate_limits": {"primary": {"used_percent": 20}}},
    }
    later = {
        "timestamp": "2026-12-14T00:00:10Z",
        "payload": {"type": "other", "rate_limits": {"primary": {"used_percent": 90}}},
    }
    (tmp_path / "fixture.jsonl").write_text(json.dumps(event) + "\n" + json.dumps(later), encoding="utf-8")
    reading = read_codex_feed(tmp_path)
    assert reading is not None
    assert reading.payload == {"rate_limits": {"primary": {"used_percent": 20}}}


def test_catalog_sync_preserves_live_pool_state(tmp_path: Path) -> None:
    with LedgerStore(tmp_path / "ledger.sqlite3") as store:
        service = ResourceLedgerService(store, clock=FakeClock())
        initial = service.load_fixture()
        active = replace(initial.pools[0], active_concurrency=1, unexplained_delta=3.0)
        service.seed_snapshot(replace(initial, pools=(active, *initial.pools[1:])))
        config = cli.catalog_from_fixture(DEFAULT_FIXTURE_PATH)
        assert all(pool["windows"] == [] for pool in config["pools"])
        service.update_catalog(pools=config["pools"])
        updated = store.get_catalog_state().pools[0]
        assert updated.windows == active.windows
        assert updated.active_concurrency == 1
        assert updated.unexplained_delta == 3.0
