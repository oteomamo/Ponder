"""What every data source looks like.

A source has two halves:

* ``fetch_raw(client, ctx)`` does the network work and returns the raw upstream payload
  (whatever JSON the feed returns; a dict of several payloads if it needs more than one request).
* ``parse(raw, ctx)`` turns that payload into the normalized ``value`` dict for the scorer.

Replay mode swaps ``fetch_raw`` for a fixture file holding exactly what ``fetch_raw`` would have
returned, so replay runs the same parser as live.

``Source.fetch`` wraps both and always returns a ``FetchResult``; it never raises. The fetched
result is ``{value, source_name, source_url, fetched_at, ok}`` (plus ``error``).
"""
from __future__ import annotations

import asyncio
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx

from .. import config
from ..grid import Grid


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime | None) -> str | None:
    """datetime -> 'YYYY-MM-DDTHH:MM:SSZ' (UTC)."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).replace(microsecond=0).strftime("%Y-%m-%dT%H:%M:%SZ")


_EPOCH_RE = re.compile(r"^-?\d{9,14}(\.\d+)?$")


def parse_time(v: Any, assume_tz: timezone = timezone.utc) -> datetime | None:
    """Tolerant time parser -> aware UTC datetime, or None.

    Accepts ISO-8601 (with Z, an offset, or naive = ``assume_tz``), epoch seconds and epoch
    milliseconds (int, float or digit string; ArcGIS dates are epoch ms).
    """
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        dt = v
    elif isinstance(v, (int, float)) or (isinstance(v, str) and _EPOCH_RE.match(v.strip())):
        x = float(v)
        if abs(x) > 1e11:
            x /= 1000.0
        try:
            dt = datetime.fromtimestamp(x, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    elif isinstance(v, str):
        s = v.strip()
        if s.endswith("Z") or s.endswith("z"):
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
    else:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=assume_tz)
    try:
        return dt.astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None


def iso_time(v: Any, assume_tz: timezone = timezone.utc) -> str | None:
    return iso(parse_time(v, assume_tz))


@dataclass
class FetchResult:
    value: dict | None
    source_name: str
    source_url: str
    fetched_at: str
    ok: bool
    error: str | None = None

    def to_dict(self, with_value: bool = True) -> dict:
        d = asdict(self)
        if not with_value:
            d.pop("value", None)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "FetchResult":
        return cls(value=d.get("value"), source_name=d["source_name"], source_url=d.get("source_url", ""),
                   fetched_at=d["fetched_at"], ok=bool(d.get("ok")), error=d.get("error"))


class SourceError(Exception):
    """A fetch or parse failure with a message fit for /health."""


@dataclass
class Context:
    """What a fetch or parse may depend on.

    ``now`` is the data clock: wall-clock time in live mode, the scenario's time in replay.
    Freshness is always judged on the wall clock (``FetchResult.fetched_at``), never on ``now``.
    """
    now: datetime
    grid: Grid
    mode: str = "live"
    scenario: str | None = None
    alert_statuses: frozenset = field(default_factory=lambda: frozenset({"Actual"}))

    @classmethod
    def live(cls, grid: Grid, now: datetime | None = None) -> "Context":
        return cls(now=now or utcnow(), grid=grid, mode="live")

    @classmethod
    def replay(cls, grid: Grid, scenario: str, now: datetime) -> "Context":
        return cls(now=now, grid=grid, mode="replay", scenario=scenario,
                   alert_statuses=frozenset({"Actual", "Exercise"}))


class Source:
    name: str = ""
    title: str = ""
    url: str = ""
    poll_seconds: int = 300
    primary_for: tuple[str, ...] = ()
    modifies: tuple[str, ...] = ()
    kind: str = "live"
    timeout_s: float = config.HTTP_TIMEOUT_S
    live_enabled: bool = True

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        raise NotImplementedError

    def parse(self, raw: Any, ctx: Context) -> dict:
        raise NotImplementedError

    @property
    def stale_after_s(self) -> int:
        return config.STALE_FACTOR * self.poll_seconds

    def describe(self) -> dict:
        return {"name": self.name, "title": self.title, "url": self.url, "kind": self.kind,
                "poll_seconds": self.poll_seconds, "stale_after_s": self.stale_after_s,
                "primary_for": list(self.primary_for), "modifies": list(self.modifies)}

    async def fetch(self, client: httpx.AsyncClient, ctx: Context) -> FetchResult:
        try:
            raw = await asyncio.wait_for(self.fetch_raw(client, ctx), timeout=self.timeout_s)
            return self._result(raw, ctx, self.url, iso(utcnow()))
        except Exception as e:  # noqa: BLE001
            return self.failed(e)

    def _result(self, raw: Any, ctx: Context, url: str, fetched_at: str) -> FetchResult:
        try:
            value = self.parse(raw, ctx)
            if not isinstance(value, dict):
                raise SourceError(f"parser returned {type(value).__name__}, expected dict")
        except Exception as e:  # noqa: BLE001
            return self.failed(e, prefix="parse: ", url=url)
        return FetchResult(value=value, source_name=self.name, source_url=url, fetched_at=fetched_at, ok=True)

    def failed(self, e: BaseException | str, prefix: str = "", url: str | None = None) -> FetchResult:
        if isinstance(e, str):
            msg = e
        elif isinstance(e, asyncio.TimeoutError):
            msg = f"timed out after {self.timeout_s:.0f} s"
        elif isinstance(e, httpx.HTTPStatusError):
            msg = f"HTTP {e.response.status_code} from {e.request.url.host}"
        elif isinstance(e, httpx.HTTPError):
            msg = f"{type(e).__name__}: {e}" if str(e) else type(e).__name__
        else:
            msg = f"{type(e).__name__}: {e}"
        return FetchResult(value=None, source_name=self.name, source_url=url or self.url,
                           fetched_at=iso(utcnow()), ok=False, error=(prefix + msg)[:300])


async def get_json(client: httpx.AsyncClient, url: str, params: dict | None = None,
                   headers: dict | None = None) -> Any:
    """GET -> parsed JSON; raises SourceError on a non-2xx status or a body that is not JSON."""
    r = await client.get(url, params=params, headers=headers)
    if r.status_code >= 400:
        raise SourceError(f"HTTP {r.status_code} from {r.request.url.host}")
    try:
        return r.json()
    except ValueError:
        head = r.text[:80].replace("\n", " ")
        raise SourceError(f"not JSON from {r.request.url.host}: {head!r}") from None


def make_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": config.USER_AGENT, "Accept": "application/json, application/geo+json, */*"},
        timeout=httpx.Timeout(config.HTTP_TIMEOUT_S, connect=10.0),
        follow_redirects=True,
    )


class StaticSource(Source):
    """A layer that changes rarely (flood zones, SVI). Fetched once, cached on disk.

    Order: the disk cache if it is younger than ``poll_seconds``; else the network (cache refreshed);
    else the cache at any age; else the seed copy shipped in ``fixtures/static``. ``fetched_at`` is
    the time the data was actually captured, so an old copy shows up as stale instead of as current.
    """
    kind = "static"
    poll_seconds = 30 * 24 * 3600

    def cache_path(self) -> Path:
        return config.DATA_DIR / "cache" / f"{self.name}.json"

    def seed_path(self) -> Path:
        return config.STATIC_DIR / f"{self.name}.json"

    def seed_captured_at(self) -> str | None:
        meta = config.STATIC_DIR / f"{self.name}.meta.json"
        try:
            return iso_time(json.loads(meta.read_text()).get("captured_at"))
        except (OSError, ValueError, AttributeError):
            return None

    def _read_cache(self) -> tuple[Any, str] | None:
        try:
            d = json.loads(self.cache_path().read_text())
            return d["raw"], d["fetched_at"]
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _write_cache(self, raw: Any, fetched_at: str) -> None:
        p = self.cache_path()
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps({"fetched_at": fetched_at, "raw": raw}))
        os.replace(tmp, p)

    async def fetch(self, client: httpx.AsyncClient, ctx: Context) -> FetchResult:
        cached = self._read_cache()
        if cached:
            raw, at = cached
            t = parse_time(at)
            if t and (utcnow() - t) < timedelta(seconds=self.poll_seconds):
                return self._result(raw, ctx, self.url, at)
        try:
            raw = await asyncio.wait_for(self.fetch_raw(client, ctx), timeout=self.timeout_s)
            at = iso(utcnow())
            res = self._result(raw, ctx, self.url, at)
            if res.ok:
                self._write_cache(raw, at)
                return res
            err = res.error
        except Exception as e:  # noqa: BLE001
            err = self.failed(e).error
        if cached:
            res = self._result(cached[0], ctx, self.url, cached[1])
        else:
            try:
                raw = json.loads(self.seed_path().read_text())
            except (OSError, ValueError):
                return self.failed(f"{err}; no cache and no seed copy")
            res = self._result(raw, ctx, self.url, self.seed_captured_at() or "1970-01-01T00:00:00Z")
        if res.ok:
            res.error = f"live fetch failed ({err}); using saved copy"
        return res


class ReplaySource(Source):
    """Wraps a real source; reads the scenario's fixture instead of the network.

    Fixture: fixtures/scenarios/<scenario>/<name>.json (exactly what ``fetch_raw`` returns live);
    static layers fall back to fixtures/static/<name>.json.
    """

    def __init__(self, inner: Source, scenario_dir: Path = config.SCENARIO_DIR,
                 static_dir: Path = config.STATIC_DIR):
        self.inner = inner
        self.scenario_dir, self.static_dir = scenario_dir, static_dir
        for a in ("name", "title", "poll_seconds", "primary_for", "modifies", "kind", "timeout_s"):
            setattr(self, a, getattr(inner, a))
        self.url = inner.url
        self.live_enabled = True

    def fixture_path(self, scenario: str) -> Path | None:
        p = self.scenario_dir / scenario / f"{self.name}.json"
        if p.exists():
            return p
        s = self.static_dir / f"{self.name}.json"
        if self.kind == "static" and s.exists():
            return s
        return None

    def parse(self, raw: Any, ctx: Context) -> dict:
        return self.inner.parse(raw, ctx)

    async def fetch(self, client: httpx.AsyncClient, ctx: Context) -> FetchResult:
        scenario = ctx.scenario or ""
        p = self.fixture_path(scenario)
        if p is None:
            return self.failed(f"no fixture for scenario {scenario!r}")
        rel = p.relative_to(config.FIXTURES).as_posix()
        static = self.kind == "static"
        if static:
            try:
                key = (str(p), p.stat().st_mtime_ns)
            except OSError:
                key = None
            cached = getattr(self, "_static_cache", None)
            if key is not None and cached is not None and cached[0] == key:
                return FetchResult(value=cached[1], source_name=self.name, source_url=f"/fixtures/{rel}",
                                   fetched_at=iso(utcnow()), ok=True)
        try:
            raw = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            return self.failed(e, prefix="fixture: ", url=f"/fixtures/{rel}")
        res = self._result(raw, ctx, f"/fixtures/{rel}", iso(utcnow()))
        if static and res.ok and key is not None:
            self._static_cache = (key, res.value)
        return res
