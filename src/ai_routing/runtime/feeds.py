from __future__ import annotations

import datetime
import json
import math
import os
import platform
import queue
import shutil
import subprocess
import threading
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ai_routing.clock import parse_utc

_PERCENT_KEYS = ("used_percent", "used_percentage", "usedPercent", "utilization")
_CLAUDE_WINDOWS = ("five_hour", "seven_day")
_AGY_BUCKET_KEYS = (
    "id",
    "window",
    "window_minutes",
    "windowDurationMins",
    "remaining_fraction",
    "reset_time",
    "utilization_scale",
)


def _is_finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True, slots=True)
class FeedReading:
    source_kind: str
    pool_id: str
    payload: dict[str, Any]
    observed_at: str
    source: str


def _window_only(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    out: dict[str, Any] = {}
    for key in _PERCENT_KEYS:
        value = raw.get(key)
        if _is_finite_number(value):
            out["utilization" if key == "utilization" else "used_percent"] = value
            break
    if not out:
        return None
    if "utilization" in out:
        scale = next(
            (raw[alias] for alias in ("utilization_scale", "utilizationScale") if raw.get(alias) is not None),
            None,
        )
        if isinstance(scale, str) and scale.strip().lower() in ("fraction", "percent"):
            out["utilization_scale"] = scale.strip().lower()
    for key, aliases in (("window_minutes", ("window_minutes", "windowDurationMins")), ("resets_at", ("resets_at", "resetsAt"))):
        value = next((raw[alias] for alias in aliases if raw.get(alias) is not None), None)
        if _is_finite_number(value):
            out[key] = value
        elif key == "resets_at" and isinstance(value, str):
            try:
                parse_utc(value)
            except ValueError:
                continue
            out[key] = value
    return out


def _utc_now() -> str:
    return datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _windows_from_limits(limits: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: win
        for key in ("primary", "secondary")
        if isinstance(limits.get(key), Mapping) and (win := _window_only(limits[key])) is not None
    }


def codex_sessions_dir() -> Path:
    base = os.environ.get("CODEX_HOME")
    return (Path(base) if base else Path.home() / ".codex") / "sessions"


def _newest_files(root: Path, limit: int) -> list[Path]:
    if not root.is_dir():
        return []
    files = [p for p in root.rglob("*.jsonl") if p.is_file()]
    files.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return files[:limit]


def _reverse_lines(path: Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        lines = handle.readlines()
    return reversed(lines)


def read_codex_feed(sessions_dir: Path | None = None, *, scan_files: int = 5) -> FeedReading | None:
    best: FeedReading | None = None
    best_dt: datetime.datetime | None = None
    for path in _newest_files(sessions_dir or codex_sessions_dir(), scan_files):
        for line in _reverse_lines(path):
            if '"rate_limits"' not in line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(event, Mapping):
                continue
            payload = event.get("payload")
            if not isinstance(payload, Mapping) or payload.get("type") != "token_count":
                continue
            limits = payload.get("rate_limits")
            stamp = event.get("timestamp")
            if not isinstance(limits, Mapping) or not isinstance(stamp, str):
                continue
            try:
                candidate_dt = parse_utc(stamp)
            except ValueError:
                continue
            windows = _windows_from_limits(limits)
            if not windows:
                continue
            candidate = FeedReading("codex", "codex", {"rate_limits": windows}, stamp, "codex-session-log")
            if best is None or best_dt is None or candidate_dt > best_dt:
                best = candidate
                best_dt = candidate_dt
            break
    return best


def claude_statusline_cache(home: Path) -> Path:
    return home / "claude-statusline.json"


def store_claude_statusline(home: Path, statusline_input: Mapping[str, Any], observed_at: str) -> bool:
    limits = statusline_input.get("rate_limits")
    if not isinstance(limits, Mapping):
        return False
    windows = {
        key: win
        for key in _CLAUDE_WINDOWS
        if isinstance(limits.get(key), Mapping) and (win := _window_only(limits[key])) is not None
    }
    if not windows:
        return False
    target = claude_statusline_cache(home)
    target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps({"observed_at": observed_at, "unifiedWindows": windows}), encoding="utf-8")
    os.replace(tmp, target)
    return True


def read_claude_feed(home: Path) -> FeedReading | None:
    path = claude_statusline_cache(home)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(raw, Mapping):
        return None
    stamp = raw.get("observed_at")
    windows = raw.get("unifiedWindows")
    if not isinstance(stamp, str) or not isinstance(windows, Mapping) or not windows:
        return None
    return FeedReading("claude", "claude", {"unifiedWindows": dict(windows)}, stamp, "claude-statusline")


def _jsonrpc_call(command: list[str], requests: list[dict[str, Any]], want_id: int, timeout: float) -> Any:
    proc = subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    lines: queue.Queue[str] = queue.Queue()

    def _pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.put(line)

    threading.Thread(target=_pump, daemon=True).start()
    try:
        assert proc.stdin is not None
        for request in requests:
            proc.stdin.write(json.dumps(request) + "\n")
            proc.stdin.flush()
        deadline = datetime.datetime.now() + datetime.timedelta(seconds=timeout)
        while (remaining := (deadline - datetime.datetime.now()).total_seconds()) > 0:
            try:
                line = lines.get(timeout=remaining)
            except queue.Empty:
                break
            try:
                message = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(message, Mapping) and message.get("id") == want_id:
                return message.get("result")
        return None
    finally:
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def _resolve_codex_executable(exe: str | None = None) -> str | None:
    resolved = exe if exe is not None else shutil.which("codex")
    if resolved is None:
        return None
    if os.name == "nt" and resolved.lower().endswith((".cmd", ".bat")):
        bin_dir = Path(resolved).resolve().parent
        x64_candidates = (
            Path("node_modules/@openai/codex/node_modules/@openai/codex-win32-x64/vendor/x86_64-pc-windows-msvc/bin/codex.exe"),
            Path("node_modules/@openai/codex/vendor/x86_64-pc-windows-msvc/bin/codex.exe"),
        )
        arm64_candidates = (
            Path("node_modules/@openai/codex/node_modules/@openai/codex-win32-arm64/vendor/aarch64-pc-windows-msvc/bin/codex.exe"),
            Path("node_modules/@openai/codex/vendor/aarch64-pc-windows-msvc/bin/codex.exe"),
        )
        preferred = (
            arm64_candidates if platform.machine().lower() in ("arm64", "aarch64") else x64_candidates
        )
        fallback = x64_candidates if preferred is arm64_candidates else arm64_candidates
        for rel in (preferred[0], fallback[0], preferred[1], fallback[1]):
            candidate = bin_dir / rel
            if candidate.is_file():
                return str(candidate)
    return resolved


def read_codex_live(timeout: float = 30.0) -> FeedReading | None:
    exe = _resolve_codex_executable()
    if exe is None:
        return None
    observed_at = _utc_now()
    # account/rateLimits/read is a zero-inference account query on the Codex app-server.
    result = _jsonrpc_call(
        [exe, "app-server"],
        [
            {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"clientInfo": {"name": "ai-routing", "version": "0.1"}}},
            {"jsonrpc": "2.0", "method": "initialized"},
            {"jsonrpc": "2.0", "id": 2, "method": "account/rateLimits/read"},
        ],
        2,
        timeout,
    )
    limits = result.get("rateLimits") if isinstance(result, Mapping) else None
    if not isinstance(limits, Mapping):
        return None
    windows = _windows_from_limits(limits)
    if not windows:
        return None
    if "secondary" in limits and limits["secondary"] is None:
        windows["secondary"] = None
    return FeedReading("codex", "codex", {"rate_limits": windows}, observed_at, "codex-app-server")


def read_codex_best() -> FeedReading | None:
    try:
        live = read_codex_live()
    except OSError:
        live = None
    return live if live is not None else read_codex_feed()


def parse_agy_usage(raw: Mapping[str, Any], observed_at: str) -> list[FeedReading]:
    command = raw.get("command")
    data = command.get("data") if isinstance(command, Mapping) else None
    groups = data.get("groups") if isinstance(data, Mapping) else None
    if not isinstance(groups, list):
        return []
    readings: list[FeedReading] = []
    for group in groups:
        if not isinstance(group, Mapping) or not isinstance(group.get("name"), str):
            continue
        name = group["name"].lower()
        pool_id = "agy-gemini" if "gemini" in name else "agy-claude-gpt" if ("claude" in name or "gpt" in name) else None
        buckets = group.get("buckets")
        if pool_id is None or not isinstance(buckets, list):
            continue
        clean = [
            {key: bucket[key] for key in _AGY_BUCKET_KEYS if bucket.get(key) is not None}
            for bucket in buckets
            if isinstance(bucket, Mapping) and _is_finite_number(bucket.get("remaining_fraction"))
        ]
        if clean:
            payload = {"groups": [{"name": group["name"], "buckets": clean}]}
            readings.append(FeedReading("agy", pool_id, payload, observed_at, "agy-usage"))
    return readings


def read_agy_feed(timeout: float = 60.0) -> list[FeedReading]:
    exe = shutil.which("agy")
    if exe is None:
        return []
    observed_at = _utc_now()
    try:
        done = subprocess.run(
            [exe, "usage", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if done.returncode != 0:
        return []
    try:
        raw = json.loads(done.stdout)
    except json.JSONDecodeError:
        return []
    return parse_agy_usage(raw, observed_at) if isinstance(raw, Mapping) else []
