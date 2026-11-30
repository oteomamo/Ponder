"""Step 4: official cross-check against the danger-map snapshot (GET /cells). No external calls.

The danger map (``map/``, package ``danger_map``) scores every H3 cell of its 3 x 3 km box from
official feeds: NWS alerts, Open-Meteo, the city outage map, FL511, FEMA flood zones, NWPS gauges.
Zone A is that box, so Zone A posts can be checked and every other zone has no official data here.

    topic          sub-score   supported when                         contradicted when
    flood          flood       >= 5, or a flood warning in effect     <= 1 and no flood warning
    wind/tornado   wind        >= 5, or a wind/tornado warning        <= 1 and no wind warning
    outage         outage      >= 4 (see SUPPORT_MIN)                 <= 1
    road closure   roads       >= 5                                   <= 1
    evacuation     -           a county order for the zone            the county list is known and has
                               (meta.evacuation_orders), or an        no order for the zone, and no
                               alert with "Evacuation" in its name    "Evacuation" alert is in effect
    downed line, fire: not on the map -> no data

A watch (or a hurricane warning for a flood claim) never contradicts or supports: it says the
hazard may come, not that it is here. Contradicted also needs every zone cell's feeds (and the
alerts feed) to be fresh. Anything in between is inconclusive. DANGER needs a supported claim with
a sub-score >= 7 or a matching floor-rule alert; outage alone is never DANGER, because the map's
outage score measures how long the power has been out (4 / 6 / 8 for < 4 h / 4-24 h / > 24 h).
The zone value is the highest cell value in the zone; alerts are read from the cells' alert
detail and floor fields.

Snapshots come from one of:
  * ``HttpCells(url)``: a running danger map (``GET http://127.0.0.1:8000/cells``), cached 15 s;
  * ``ReplaySnapshots(dir)``: saved /cells payloads, one per scenario; a post is checked against
    the latest snapshot taken at or before its time, and gets no data when that is over 2 h old;
  * ``StaticCells(payload)``: one fixed payload (tests).
"""
from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Protocol
from zoneinfo import ZoneInfo

from .keywords import TOPIC_NOUN

SNAPSHOT_DIR = Path(__file__).resolve().parent / "snapshots"
DEFAULT_CELLS_URL = "http://127.0.0.1:8000/cells"
LOCAL_TZ = ZoneInfo("America/New_York")
MAP_NAME = "Tallahassee danger map"

COVERED_ZONES = {"A"}
TOPIC_SUBSCORE = {"flood": "flood", "wind": "wind", "outage": "outage", "road_closure": "roads",
                  "evacuation": "alerts"}
SUPPORT_MIN = {"flood": 5.0, "wind": 5.0, "outage": 4.0, "road_closure": 5.0, "evacuation": None}
DANGER_MIN = {"flood": 7.0, "wind": 7.0, "road_closure": 7.0, "evacuation": 7.0, "outage": None}
CONTRADICT_MAX = 1.0
PRIMARY_SOURCE = {"flood": "open_meteo", "wind": "open_meteo", "outage": "talgov_outages", "roads": "fl511",
                  "alerts": "nws_alerts"}
SUBSCORE_LABEL = {"flood": "flooding", "wind": "wind", "outage": "outage", "roads": "road closures",
                  "alerts": "alerts"}

SUPPORT_ALERTS = {
    "flood": ["Flash Flood Emergency", "Flash Flood Warning", "Flood Warning", "Storm Surge Warning",
              "Coastal Flood Warning", "Flood Advisory"],
    "wind": ["Tornado Warning", "Extreme Wind Warning", "Hurricane Warning", "Tropical Storm Warning",
             "High Wind Warning", "Severe Thunderstorm Warning"],
}
RELATED_ALERTS = {
    "flood": ["Flood Watch", "Flash Flood Watch", "Storm Surge Watch", "Coastal Flood Watch",
              "Hurricane Warning", "Hurricane Watch", "Tropical Storm Warning"],
    "wind": ["Tornado Watch", "Hurricane Watch", "Tropical Storm Watch", "High Wind Watch", "Wind Advisory",
             "Severe Thunderstorm Watch", "Extreme Wind Watch"],
    "evacuation": ["Hurricane Warning", "Storm Surge Warning", "Hurricane Watch", "Storm Surge Watch",
                   "Civil Emergency Message", "Shelter in Place Warning"],
}
FLOOR_FOR_TOPIC = {
    "flood": {"Flash Flood Emergency", "Storm Surge Warning"},
    "wind": {"Tornado Warning", "Extreme Wind Warning", "Hurricane Warning"},
    "evacuation": {"Storm Surge Warning", "Hurricane Warning"},
}
NOT_TRACKED = {"downed_line": "downed lines aren't on the official map",
               "fire": "fires aren't on the official map",
               "life_safety": "the official map can't see people in danger"}

MAX_SNAPSHOT_AGE_S = 2 * 3600
LIVE_STALE_MIN_S = 900

_DETAIL_EVENT_RX = re.compile(r"^(.+?) \((?:Extreme|Severe|Moderate|Minor|Unknown)\b")


def parse_time(v) -> datetime | None:
    if v is None or v == "":
        return None
    if isinstance(v, datetime):
        dt = v
    elif isinstance(v, (int, float)):
        x = float(v) / (1000.0 if abs(float(v)) > 1e11 else 1.0)
        try:
            dt = datetime.fromtimestamp(x, tz=timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    else:
        s = str(v).strip()
        if re.fullmatch(r"-?\d{9,14}(\.\d+)?", s):
            return parse_time(float(s))
        if s[-1:] in "Zz":
            s = s[:-1] + "+00:00"
        try:
            dt = datetime.fromisoformat(s)
        except ValueError:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def iso(dt: datetime | None) -> str | None:
    return None if dt is None else dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def local_clock(dt: datetime | None, ref: datetime | None = None) -> str:
    """'2:10 PM' in Tallahassee time; the date is added when it differs from ref's date."""
    if dt is None:
        return "an unknown time"
    t = dt.astimezone(LOCAL_TZ)
    s = t.strftime("%I:%M %p").lstrip("0")
    if ref is not None and ref.astimezone(LOCAL_TZ).date() != t.date():
        s = f"{t.strftime('%b')} {t.day}, {s}"
    return s


def fmt_score(v: float | None) -> str:
    if v is None:
        return "n/a"
    return f"{v:.0f}" if float(v).is_integer() else f"{v:.1f}"


@dataclass
class Agg:
    key: str
    value: float | None = None
    detail: str = ""
    cells: int = 0
    available: int = 0
    fresh: int = 0

    @property
    def all_fresh(self) -> bool:
        return self.cells > 0 and self.fresh == self.cells


@dataclass
class ZoneView:
    cells: list[dict]
    subs: dict[str, Agg] = field(default_factory=dict)
    events: dict[str, dict] = field(default_factory=dict)
    floors: dict[str, dict] = field(default_factory=dict)
    sources: dict[str, dict] = field(default_factory=dict)
    worst: dict | None = None

    def best_cell(self, key: str, floor: str | None = None) -> dict | None:
        if floor and floor in self.floors:
            return self.floors[floor]
        best, val = None, None
        for c in self.cells:
            s = (c.get("subscores") or {}).get(key) or {}
            v = s.get("value")
            if v is not None and (val is None or v > val):
                best, val = c, v
        return best or self.worst


def _cell_events(props: dict) -> set[str]:
    ev = set()
    for a in props.get("alerts") or []:
        name = a if isinstance(a, str) else (a or {}).get("event")
        if name:
            ev.add(str(name))
    det = ((props.get("subscores") or {}).get("alerts") or {}).get("detail") or ""
    m = _DETAIL_EVENT_RX.match(det)
    if m:
        ev.add(m.group(1))
    if props.get("floor_applied"):
        ev.add(str(props["floor_applied"]))
    return ev


class Snapshot:
    """One /cells payload plus a per-zone index, built once."""

    def __init__(self, payload: dict, origin: str):
        if not isinstance(payload, dict) or not isinstance(payload.get("features"), list):
            raise ValueError("not a /cells payload: expected a FeatureCollection with features")
        self.payload = payload
        self.origin = origin
        self.meta = payload.get("meta") or {}
        self.data_time = parse_time(self.meta.get("data_time")) or parse_time(self.meta.get("computed_at"))
        self.computed_at = parse_time(self.meta.get("computed_at"))
        self.scenario = self.meta.get("scenario")
        self.simulated = bool(self.meta.get("simulated"))
        self.recompute_s = int(self.meta.get("recompute_seconds") or 300)
        self._zones: dict[str, ZoneView] = {}

    def _in_zone(self, props: dict, zone: str) -> bool:
        if zone not in COVERED_ZONES:
            return False
        bbox = self.meta.get("bbox")
        c = props.get("centroid")
        if not bbox or not c or len(bbox) != 4:
            return True
        w, s, e, n = bbox
        return w <= c[0] <= e and s <= c[1] <= n

    def zone(self, zone: str) -> ZoneView:
        zv = self._zones.get(zone)
        if zv is not None:
            return zv
        cells = [f.get("properties") or {} for f in self.payload["features"]]
        cells = [p for p in cells if self._in_zone(p, zone)]
        zv = ZoneView(cells=cells)
        for p in cells:
            for k, s in (p.get("subscores") or {}).items():
                a = zv.subs.setdefault(k, Agg(k))
                a.cells += 1
                v = s.get("value")
                if s.get("available", v is not None) and v is not None:
                    a.available += 1
                    if s.get("fresh"):
                        a.fresh += 1
                    if a.value is None or v > a.value:
                        a.value, a.detail = float(v), str(s.get("detail") or "")
            for ev in _cell_events(p):
                zv.events.setdefault(ev, p)
            if p.get("floor_applied"):
                zv.floors.setdefault(str(p["floor_applied"]), p)
            for src in p.get("sources") or []:
                if isinstance(src, dict) and src.get("name"):
                    zv.sources.setdefault(src["name"], src)
            if p.get("score") is not None and (zv.worst is None or p["score"] > (zv.worst.get("score") or 0)):
                zv.worst = p
        self._zones[zone] = zv
        return zv

    def describe(self) -> dict:
        return {"origin": self.origin, "scenario": self.scenario, "title": self.meta.get("scenario_title"),
                "data_time": iso(self.data_time), "simulated": self.simulated, "cells": len(self.payload["features"]),
                "max_score": self.meta.get("max_score")}


class Provider(Protocol):
    def snapshot_for(self, ts: datetime) -> tuple[Snapshot | None, str | None]: ...
    def describe(self) -> dict: ...


class StaticCells:
    """One fixed payload; ignores the post time."""

    def __init__(self, payload: dict | str | Path, origin: str | None = None):
        if isinstance(payload, (str, Path)):
            origin = origin or str(payload)
            payload = json.loads(Path(payload).read_text())
        self.snap = Snapshot(payload, origin or "inline")

    def snapshot_for(self, ts: datetime):
        return self.snap, None

    def describe(self) -> dict:
        return {"provider": "static", "snapshots": [self.snap.describe()]}


class ReplaySnapshots:
    """Saved /cells payloads (one file per scenario); the post time picks the snapshot."""

    def __init__(self, directory: str | Path = SNAPSHOT_DIR, max_age_s: int = MAX_SNAPSHOT_AGE_S):
        self.directory = Path(directory)
        self.max_age_s = max_age_s
        self._snaps: list[Snapshot] | None = None
        self._lock = threading.Lock()

    def snaps(self) -> list[Snapshot]:
        with self._lock:
            if self._snaps is None:
                out = []
                for p in sorted(self.directory.glob("*.json")):
                    try:
                        s = Snapshot(json.loads(p.read_text()), f"detect/snapshots/{p.name}")
                    except (OSError, ValueError):
                        continue
                    if s.data_time is not None:
                        out.append(s)
                self._snaps = sorted(out, key=lambda s: s.data_time)
            return self._snaps

    def snapshot_for(self, ts: datetime):
        snaps = self.snaps()
        if not snaps:
            return None, f"no saved snapshots in {self.directory}"
        before = [s for s in snaps if s.data_time <= ts]
        if not before:
            return None, f"no official snapshot before {local_clock(ts)}"
        s = before[-1]
        age = (ts - s.data_time).total_seconds()
        if age > self.max_age_s:
            return None, f"the latest official snapshot is {age / 3600:.0f} h older than the post"
        return s, None

    def describe(self) -> dict:
        return {"provider": "replay", "directory": str(self.directory), "max_age_s": self.max_age_s,
                "snapshots": [s.describe() for s in self.snaps()]}


class HttpCells:
    """A running danger map. GET /cells, cached for ttl_s; a failure is cached for fail_ttl_s."""

    def __init__(self, url: str = DEFAULT_CELLS_URL, ttl_s: float = 15.0, timeout_s: float = 0.5,
                 fail_ttl_s: float = 10.0, client=None):
        self.url = url
        self.ttl_s, self.timeout_s, self.fail_ttl_s = ttl_s, timeout_s, fail_ttl_s
        self._client = client
        self._snap: Snapshot | None = None
        self._error: str | None = None
        self._at = 0.0
        self._lock = threading.Lock()

    def _fetch(self) -> None:
        import httpx
        try:
            if self._client is not None:
                r = self._client.get(self.url)
            else:
                r = httpx.get(self.url, timeout=self.timeout_s)
            if r.status_code == 503:
                self._snap, self._error = None, "the danger map is starting (first recompute not done)"
            else:
                r.raise_for_status()
                self._snap, self._error = Snapshot(r.json(), self.url), None
        except Exception as e:           # noqa: BLE001
            self._snap, self._error = None, f"danger map unreachable ({type(e).__name__})"
        self._at = time.monotonic()

    def snapshot_for(self, ts: datetime):
        with self._lock:
            age = time.monotonic() - self._at
            if (self._snap is not None and age > self.ttl_s) or (self._snap is None and age > self.fail_ttl_s) \
                    or self._at == 0.0:
                self._fetch()
            snap, err = self._snap, self._error
        if snap is None:
            return None, err
        if not snap.simulated and snap.computed_at is not None:
            stale_s = max(LIVE_STALE_MIN_S, 3 * snap.recompute_s)
            if (datetime.now(timezone.utc) - snap.computed_at).total_seconds() > stale_s:
                return None, "the danger map has not recomputed recently (stale)"
        return snap, None

    def describe(self) -> dict:
        snap, err = self.snapshot_for(datetime.now(timezone.utc))
        return {"provider": "http", "url": self.url, "error": err,
                "snapshots": [snap.describe()] if snap else []}


@dataclass
class OfficialResult:
    status: str
    topic: str | None
    zone: str | None
    key: str | None = None
    score: float | None = None
    detail: str = ""
    alert: str | None = None
    floor: str | None = None
    related: str | None = None
    danger: bool = False
    why: str = ""
    as_of: datetime | None = None
    source: dict | None = None
    next_step: str | None = None
    scenario: str | None = None
    simulated: bool = False

    @property
    def label(self) -> str:
        return SUBSCORE_LABEL.get(self.key or "", self.key or "")

    def as_dict(self) -> dict:
        return {"status": self.status, "key": self.key, "score": self.score, "alert": self.alert,
                "floor": self.floor, "related": self.related, "danger": self.danger, "why": self.why,
                "as_of": iso(self.as_of), "scenario": self.scenario, "simulated": self.simulated}


def _source(snap: Snapshot | None, zv: ZoneView | None, name: str | None) -> dict:
    sim = " (simulated)" if snap is not None and snap.simulated else ""
    entry = (zv.sources.get(name) if zv is not None and name else None) or {}
    if entry:
        url = str(entry.get("url") or "")
        if url.startswith("/") and snap is not None and snap.origin.startswith("http"):
            url = snap.origin.rsplit("/cells", 1)[0] + url
        verified = iso(snap.data_time) if snap.simulated else (entry.get("fetched_at") or iso(snap.data_time))
        return {"name": f"{entry.get('title') or name} via the {MAP_NAME}{sim}",
                "url": url or (snap.origin if snap else None), "verified_at": verified}
    return {"name": MAP_NAME + sim, "url": snap.origin if snap else DEFAULT_CELLS_URL,
            "verified_at": iso(snap.data_time) if snap else None}


def _evacuation(snap: Snapshot, zv: ZoneView, out: OfficialResult, zone: str, alerts_fresh: bool) -> OfficialResult:
    """Evacuation claims: the county order list (meta.evacuation_orders) plus "Evacuation" alerts."""
    evac_alert = next((e for e in zv.events if "evacuation" in e.lower()), None) if alerts_fresh else None
    eo = snap.meta.get("evacuation_orders")
    known = isinstance(eo, dict) and bool(eo.get("known"))
    orders = [o for o in (eo or {}).get("orders") or [] if isinstance(o, dict) and _order_applies(o, zone)] \
        if known else []
    if evac_alert or orders:
        out.status, out.danger = "supported", True
        if orders:
            o = orders[0]
            out.alert = f"{str(o.get('level') or '').strip() + ' ' if o.get('level') else ''}evacuation order"
            out.source = _evac_source(snap, eo)
        else:
            out.alert = evac_alert
            out.source = _source(snap, zv, "nws_alerts")
        out.floor = None
    elif known and alerts_fresh and (zv.subs.get("alerts") or Agg("alerts")).all_fresh:
        out.status = "contradicted"
        out.source = _evac_source(snap, eo)
    else:
        out.status = "inconclusive"
        out.why = "there is no fresh county evacuation list" if not known else "the alerts feed is stale"
        out.source = _evac_source(snap, eo) if isinstance(eo, dict) else _source(snap, zv, "nws_alerts")
    cell = zv.worst
    out.next_step = cell.get("next_step") if cell else None
    return out


def _order_applies(order: dict, zone: str) -> bool:
    z = str(order.get("zone") or "").strip().lower()
    return z in ("", "all", "*", zone.lower(), f"zone {zone.lower()}")


def _evac_source(snap: Snapshot, eo: dict | None) -> dict:
    eo = eo or {}
    sim = " (simulated)" if snap.simulated else ""
    url = str(eo.get("url") or "")
    if url.startswith("/") and snap.origin.startswith("http"):
        url = snap.origin.rsplit("/cells", 1)[0] + url
    verified = (eo.get("data_as_of") or iso(snap.data_time)) if snap.simulated else \
        (eo.get("verified_at") or iso(snap.data_time))
    name = str(eo.get("source") or "County evacuation orders").replace(" (SIMULATED EXERCISE)", "")
    return {"name": f"{name} via the {MAP_NAME}{sim}", "url": url or snap.origin, "verified_at": verified}


def check(provider: Provider, topic: str | None, zone: str | None, ts: datetime) -> OfficialResult:
    snap, why = provider.snapshot_for(ts)
    base = dict(topic=topic, zone=zone, as_of=snap.data_time if snap else None,
                scenario=snap.scenario if snap else None, simulated=snap.simulated if snap else False)
    if topic not in TOPIC_SUBSCORE:
        return OfficialResult("no_data", why=NOT_TRACKED.get(topic or "", "this topic isn't on the official map"),
                              source=_source(snap, None, None), **base)
    if zone not in COVERED_ZONES:
        return OfficialResult("no_data", why="the official danger map covers Zone A only",
                              source=_source(snap, None, None), **base)
    if snap is None:
        return OfficialResult("no_data", why=why or "no official data", source=_source(None, None, None), **base)
    zv = snap.zone(zone)
    if not zv.cells:
        return OfficialResult("no_data", why="the snapshot has no cells for this zone",
                              source=_source(snap, None, None), **base)

    key = TOPIC_SUBSCORE[topic]
    agg = zv.subs.get(key) or Agg(key)
    alerts = zv.subs.get("alerts") or Agg("alerts")
    alerts_fresh = alerts.fresh > 0 and not any(c.get("alerts", []) is None for c in zv.cells)
    support = next((e for e in SUPPORT_ALERTS.get(topic, []) if e in zv.events), None) if alerts_fresh else None
    related = next((e for e in RELATED_ALERTS.get(topic, []) if e in zv.events), None) if alerts_fresh else None
    floor = next((e for e in zv.floors if e in FLOOR_FOR_TOPIC.get(topic, set())), None) if alerts_fresh else None
    out = OfficialResult("inconclusive", key=key, score=agg.value if agg.fresh else None, detail=agg.detail,
                         alert=support, related=related, **base)
    if topic == "evacuation":
        return _evacuation(snap, zv, out, zone, alerts_fresh)

    if agg.fresh == 0 and support is None:
        out.status = "no_data"
        out.why = f"the official {SUBSCORE_LABEL[key]} feed is stale"
        out.source = _source(snap, zv, PRIMARY_SOURCE[key])
        return out

    bar = SUPPORT_MIN.get(topic)
    by_score = bar is not None and agg.fresh > 0 and agg.value is not None and agg.value >= bar
    if support or by_score:
        out.status = "supported"
        out.floor = floor
        bar_d = DANGER_MIN.get(topic)
        out.danger = bool((bar_d is not None and agg.fresh and agg.value is not None and agg.value >= bar_d)
                          or out.floor)
        use_alerts = key == "alerts" or (out.floor is not None) or not by_score
        out.source = _source(snap, zv, "nws_alerts" if use_alerts else PRIMARY_SOURCE[key])
        cell = zv.best_cell(key, out.floor)
        out.next_step = cell.get("next_step") if cell else None
        return out

    needs_alerts = topic in SUPPORT_ALERTS
    no_alert = not needs_alerts or (alerts_fresh and alerts.all_fresh and support is None)
    if agg.all_fresh and agg.value is not None and agg.value <= CONTRADICT_MAX and no_alert:
        out.status = "contradicted"
    else:
        out.status = "inconclusive"
        if related:
            out.why = f"a {related} is in effect, but officials haven't confirmed {TOPIC_NOUN.get(topic, topic)}"
        elif not agg.all_fresh:
            out.why = f"part of the official {SUBSCORE_LABEL[key]} feed is stale"
        else:
            out.why = f"{SUBSCORE_LABEL[key]} is {fmt_score(agg.value)}/10, not enough to confirm"
    out.source = _source(snap, zv, PRIMARY_SOURCE[key] if key != "alerts" else "nws_alerts")
    cell = zv.best_cell(key)
    out.next_step = cell.get("next_step") if cell else None
    return out
