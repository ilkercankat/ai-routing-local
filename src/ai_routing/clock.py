from __future__ import annotations

import datetime
from typing import Protocol


def format_utc(dt: datetime.datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=datetime.UTC)
    return dt.astimezone(datetime.UTC).isoformat().replace("+00:00", "Z")


def parse_utc(value: str) -> datetime.datetime:
    normalized = value.strip()
    if normalized.endswith("Z"):
        normalized = normalized[:-1] + "+00:00"
    parsed = datetime.datetime.fromisoformat(normalized)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=datetime.UTC)
    return parsed.astimezone(datetime.UTC)


class Clock(Protocol):
    def now(self) -> datetime.datetime: ...

    def now_iso(self) -> str: ...


class SystemClock:
    def now(self) -> datetime.datetime:
        return datetime.datetime.now(datetime.UTC)

    def now_iso(self) -> str:
        return format_utc(self.now())


class FakeClock:
    def __init__(self, initial: datetime.datetime | str = "2026-12-14T00:00:00Z") -> None:
        self._current = parse_utc(initial) if isinstance(initial, str) else initial.astimezone(datetime.UTC)

    def now(self) -> datetime.datetime:
        return self._current

    def now_iso(self) -> str:
        return format_utc(self._current)

    def set(self, moment: datetime.datetime | str) -> None:
        self._current = parse_utc(moment) if isinstance(moment, str) else moment.astimezone(datetime.UTC)

    def advance(self, *, seconds: float = 0.0, minutes: float = 0.0, hours: float = 0.0, days: float = 0.0) -> None:
        self._current += datetime.timedelta(seconds=seconds, minutes=minutes, hours=hours, days=days)
