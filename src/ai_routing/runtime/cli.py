from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import secrets
import signal
import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

from ai_routing.clock import SystemClock
from ai_routing.contracts.v1 import ContractError, SnapshotV1
from ai_routing.ledger.capabilities import diagnose_missing_capability_proofs
from ai_routing.ledger.server import LedgerHttpServer
from ai_routing.ledger.service import DEFAULT_FIXTURE_PATH, ResourceLedgerService
from ai_routing.ledger.store import LedgerStore
from ai_routing.router.replay import evaluate_expiring_replay_window
from ai_routing.runtime.feeds import (
    FeedReading,
    read_agy_feed,
    read_claude_feed,
    read_codex_feed,
    read_codex_live,
    store_claude_statusline,
)

DEFAULT_PORT = 8765
DEFAULT_COLLECT_SECONDS = 300
FEED_NAMES = ("codex", "codex-sessions", "agy", "claude-cache")


def runtime_home() -> Path:
    base = os.environ.get("AI_ROUTING_HOME")
    return Path(base) if base else Path.home() / ".ai-routing"


def ensure_token(home: Path) -> str:
    path = home / "token"
    if path.is_file():
        token = path.read_text(encoding="utf-8").strip()
        if token:
            return token
        raise ContractError("Token dosyası boş. Verileri ve yedeğinizi kontrol edin.")
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w", encoding="utf-8") as handle:
        handle.write(token)
    return token


def open_service(home: Path) -> tuple[LedgerStore, ResourceLedgerService, str]:
    token = ensure_token(home)
    store = LedgerStore(home / "ledger.sqlite3")
    return store, ResourceLedgerService(store, auth_token=token), token


def catalog_from_fixture(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ContractError("Catalog file must be a JSON object")
    raw["active_holds"] = []
    pools = raw.get("pools", [])
    if not isinstance(pools, list):
        raise ContractError("Katalogda pools bir liste olmalı")
    for pool in pools:
        if not isinstance(pool, dict):
            raise ContractError("Her havuz bir JSON nesnesi olmalı")
        pool["windows"] = []
        pool["active_concurrency"] = 0
        pool["unexplained_delta"] = 0.0
        pool["offline_allocations"] = []
    return raw


Feed = Callable[[], "FeedReading | list[FeedReading] | None"]


def _as_list(result: FeedReading | list[FeedReading] | None) -> list[FeedReading]:
    if result is None:
        return []
    return result if isinstance(result, list) else [result]


def selected_feeds(names: Sequence[str], home: Path) -> list[Feed]:
    feeds: dict[str, Feed] = {
        "codex": read_codex_live,
        "codex-sessions": read_codex_feed,
        "agy": read_agy_feed,
        "claude-cache": lambda: read_claude_feed(home),
    }
    return [feeds[name] for name in dict.fromkeys(names)]


def collect_once(
    service: ResourceLedgerService,
    token: str,
    feeds: Sequence[Feed],
) -> list[str]:
    lines: list[str] = []
    known = {pool.pool_id for pool in service.get_snapshot(auth_token=token).pools}
    for feed in feeds:
        try:
            readings = _as_list(feed())
        except (ContractError, OSError, ValueError) as exc:
            lines.append(f"kaynak hatası: {exc}")
            continue
        for reading in readings:
            if reading.pool_id not in known:
                lines.append(f"{reading.pool_id}: katalogda bu havuz yok, okuma atlandı")
                continue
            try:
                result = service.ingest_reading(
                    source_kind=reading.source_kind,
                    payload=reading.payload,
                    pool_id=reading.pool_id,
                    observed_at=reading.observed_at,
                    source=reading.source,
                    actor="ai-routing-collector",
                    auth_token=token,
                )
            except (ContractError, ValueError) as exc:
                lines.append(f"{reading.pool_id}: okuma reddedildi ({exc})")
                continue
            update = result.for_pool(reading.pool_id)
            if update is not None and update.status == "stale_out_of_order":
                lines.append(
                    f"{reading.pool_id}: eski sıralama dışı okuma yoksayıldı ({reading.source}, {reading.observed_at})"
                )
            else:
                lines.append(f"{reading.pool_id}: okuma alındı ({reading.source}, {reading.observed_at})")
    return lines


def _print_missing_proof_diagnostics(snapshot: SnapshotV1, *, flush: bool = False) -> None:
    gaps = diagnose_missing_capability_proofs(snapshot, now=SystemClock().now())
    if not gaps:
        return
    print(f"Uyarı: {len(gaps)} etkin adayda eksik kapasite kanıtı var:", flush=flush)
    for gap in gaps:
        missing = ", ".join(gap.missing_capabilities)
        print(f"  - {gap.candidate_id} ({gap.role}): eksik kanıt [{missing}]", flush=flush)


def _cmd_seed(args: argparse.Namespace) -> int:
    home = runtime_home()
    store, service, token = open_service(home)
    try:
        snapshot = service.get_snapshot(auth_token=token)
        if not args.force and (snapshot.revision or snapshot.pools or service.list_receipts(auth_token=token)):
            print("Katalog zaten yüklü; yeniden yüklemek defterdeki tüm verileri sıfırlar. Bilerek yapıyorsan --force kullan.")
            return 2
        snapshot = service.seed_snapshot(catalog_from_fixture(Path(args.catalog)), auth_token=token)
        print(f"Katalog yüklendi: {len(snapshot.candidates)} aday, {len(snapshot.pools)} havuz, revizyon {snapshot.revision}")
        _print_missing_proof_diagnostics(snapshot)
        return 0
    finally:
        store.close()


def _cmd_sync(args: argparse.Namespace) -> int:
    home = runtime_home()
    store, service, token = open_service(home)
    try:
        raw = catalog_from_fixture(Path(args.catalog))
        for key in ("pools", "candidates", "capabilities", "protected_shares"):
            if key in raw and not isinstance(raw[key], list):
                print(f"Katalogda {key} bir liste olmalı")
                return 2
        if "project_limits" in raw and not isinstance(raw["project_limits"], dict):
            print("Katalogda project_limits bir JSON nesnesi olmalı")
            return 2
        snapshot = service.update_catalog(
            pools=raw.get("pools", ()),
            candidates=raw.get("candidates", ()),
            capabilities=raw.get("capabilities", ()),
            protected_shares=raw.get("protected_shares", ()),
            project_limits=raw.get("project_limits"),
            policy_revision=raw.get("policy_revision"),
            auth_token=token,
        )
        print(
            f"Katalog güncellendi: {len(snapshot.candidates)} aday, "
            f"{len(snapshot.capabilities)} kapasite kanıtı, revizyon {snapshot.revision}"
        )
        for project_id, limit in sorted(snapshot.project_limits.items()):
            caps = ", ".join(f"{pool} %{cap:.0f}" for pool, cap in sorted(limit.pool_caps.items()))
            print(f"{project_id}: {caps}")
        _print_missing_proof_diagnostics(snapshot)
        return 0
    finally:
        store.close()


def _cmd_collect(args: argparse.Namespace) -> int:
    home = runtime_home()
    store, service, token = open_service(home)
    try:
        for line in collect_once(service, token, selected_feeds(args.feed, home)) or ["Hiç okuma alınamadı"]:
            print(line)
        return 0
    finally:
        store.close()


def _cmd_replay_check(args: argparse.Namespace) -> int:
    home = runtime_home()
    store, service, token = open_service(home)
    try:
        snapshot = service.get_snapshot(auth_token=token)
        decisions = evaluate_expiring_replay_window(
            snapshot,
            now=SystemClock().now(),
            system_idle=bool(args.idle),
            max_hours_to_reset=float(args.max_hours),
            min_surplus_percent=float(args.min_surplus),
        )
        for item in decisions:
            status = "uygun" if item.allowed else "kapalı"
            print(f"{item.pool_id}: {status} (fazla=%{item.surplus_percent:.1f}, neden={item.reason})")
        return 0
    finally:
        store.close()


def _cmd_claude_statusline(args: argparse.Namespace) -> int:
    try:
        data = json.loads(sys.stdin.read() or "{}")
    except json.JSONDecodeError:
        return 0
    if not isinstance(data, dict):
        return 0
    store_claude_statusline(runtime_home(), data, SystemClock().now_iso())
    limits = data.get("rate_limits")
    parts: list[str] = []
    if isinstance(limits, dict):
        for key, label in (("five_hour", "5 saatlik"), ("seven_day", "haftalık")):
            window = limits.get(key)
            used = window.get("used_percentage") if isinstance(window, dict) else None
            if isinstance(used, (int, float)) and not isinstance(used, bool):
                parts.append(f"{label} %{used:.0f}")
    model = data.get("model")
    name = model.get("display_name") if isinstance(model, dict) else None
    print(" · ".join([str(name)] * isinstance(name, str) + parts))
    return 0


@contextlib.contextmanager
def _redirect_logs(log_file: str | None) -> Iterator[None]:
    if not log_file:
        yield
        return
    path = Path(log_file)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        with contextlib.redirect_stdout(handle), contextlib.redirect_stderr(handle):
            yield


def _cmd_serve(args: argparse.Namespace) -> int:
    with _redirect_logs(args.log_file):
        home = runtime_home()
        store, service, token = open_service(home)
        feeds = selected_feeds(args.feed, home)
        stop = threading.Event()

        def _handle(signum: int, frame: object) -> None:
            stop.set()

        signal.signal(signal.SIGINT, _handle)
        signal.signal(signal.SIGTERM, _handle)
        try:
            server = LedgerHttpServer(service, host=args.host, port=args.port, allow_remote=False)
        except BaseException:
            store.close()
            raise
        try:
            server.start()
            print(f"ai-routing dinliyor: {server.base_url} (veri: {home})", flush=True)
            startup_snapshot = service.get_snapshot(auth_token=token)
            if startup_snapshot.candidates:
                _print_missing_proof_diagnostics(startup_snapshot, flush=True)
            while not stop.is_set():
                if feeds and args.collect_seconds > 0 and service.get_snapshot(auth_token=token).pools:
                    for line in collect_once(service, token, feeds):
                        print(line, flush=True)
                # Keep Ctrl+C responsive on Python 3.13 for Windows.
                deadline = time.monotonic() + (args.collect_seconds if feeds and args.collect_seconds > 0 else 3600)
                while (remaining := deadline - time.monotonic()) > 0 and not stop.wait(min(remaining, 0.5)):
                    pass
            return 0
        finally:
            server.close()
            store.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="ai_routing")
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=DEFAULT_PORT)
    serve.add_argument("--collect-seconds", type=int, default=DEFAULT_COLLECT_SECONDS)
    serve.add_argument("--log-file", default=None)
    serve.add_argument("--feed", choices=FEED_NAMES, action="append", default=[], help="İsteğe bağlı kaynak. Varsayılan kapalı.")
    serve.set_defaults(func=_cmd_serve)

    seed = sub.add_parser("seed")
    seed.add_argument("--catalog", default=str(DEFAULT_FIXTURE_PATH))
    seed.add_argument("--force", action="store_true")
    seed.set_defaults(func=_cmd_seed)

    sync = sub.add_parser("sync")
    sync.add_argument("--catalog", default=str(DEFAULT_FIXTURE_PATH))
    sync.set_defaults(func=_cmd_sync)

    collect = sub.add_parser("collect")
    collect.add_argument("--feed", required=True, choices=FEED_NAMES, action="append", help="Okunacak kaynak")
    collect.set_defaults(func=_cmd_collect)

    replay_check = sub.add_parser("replay-check")
    replay_check.add_argument("--idle", action="store_true")
    replay_check.add_argument("--max-hours", type=float, default=2.0)
    replay_check.add_argument("--min-surplus", type=float, default=10.0)
    replay_check.set_defaults(func=_cmd_replay_check)

    statusline = sub.add_parser("claude-statusline")
    statusline.set_defaults(func=_cmd_claude_statusline)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8")
    args = build_parser().parse_args(argv)
    func: Callable[[argparse.Namespace], int] = args.func
    try:
        return func(args)
    except (OSError, ContractError, ValueError) as exc:
        print(f"İşlem başarısız: {exc}", file=sys.stderr)
        return 2
