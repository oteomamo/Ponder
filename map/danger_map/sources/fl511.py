"""FL511 traffic incidents and closures for Leon County (primary source for the roads sub-score).

Source: the public JSON behind the fl511.com website (no key, no cookie).

Why not the Florida ArcGIS org (services.arcgis.com/3wFbqsFPLeKqOlIK, Florida Division of
Emergency Management): it has no live incident feed. Its ``FL511_2026_feed`` layer is a snapshot that
one account publishes at irregular times (it can be most of a day old, no schedule), and it
has no closure flag, no lane field and no end time; the ``Road_Closures`` layers have not changed
since 2025-10-23. The live fl511.com detail for the same event is minutes old.

Requests per poll (each one a plain GET with the shared client):

* A  ``/List/GetData/traffic?query=<DataTables JSON, county = Leon>&lang=en-US``: the event list
  (no geometry). Pages hold at most 100 rows; a second page is requested only when
  ``recordsFiltered`` is larger. Rows are deduplicated by ``id`` (the list shifts between pages).
* B  ``/map/data/{layerName}/{id}`` for each listed event: geometry, ISO UTC times, event type.
  Details are cached in the instance by id + list ``lastUpdated`` (+ lane text and description), so
  an unchanged event is not fetched again. A 200 with an empty body means the event ended: it is
  stored as ``null`` and dropped by ``parse``.
* C  ``/map/mapIcons/WeatherIncidents`` and ``/map/mapIcons/RoadConditionIncident``: statewide pins
  (``location`` is [lat, lon]); usually ``{"item2": []}``. These two layers may carry flooding and
  road-condition events that the list does not, so B is also called for any pin within 500 m of the
  box that the list did not carry. A failure here is a warning, not a failed fetch.

Raw payload (what ``fetch_raw`` returns and what a replay fixture holds; ``parse`` needs nothing else):
    {"list": [DataTables page, ...], "details": {"<id>": detail | null}, "weather": pins | null,
     "road_conditions": pins | null, "errors": [str, ...]}

Normalized value:
    {"incidents": [{"id", "source_layer", "type", "description", "road", "direction", "lanes",
                    "severity", "is_closure", "is_crash", "flood_related", "planned", "start",
                    "updated", "end", "geometry", ...}], "ended": int, "warnings": [...], ...}

Classification: crash = ``eventType`` says crash; closure = full
closure flag, "All lanes blocked/closed", or "road / bridge closed" text (never a Bridge Up or a
ramp-only impact), and also any flood-related event whose text says closed or blocked; flood =
keywords in the type, description, comment or lane text; planned = roadwork / scheduled /
construction types, special events, or a start in the future (emergency work is never planned).
"""
from __future__ import annotations

import asyncio
import html
import json
import math
import re
import time
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from shapely.geometry import Point

from .base import Context, Source, SourceError, get_json, iso, parse_time
from ..grid import geojson_to_shape

BASE = "https://fl511.com"
LIST_URL = f"{BASE}/List/GetData/traffic"
DETAIL_URL = BASE + "/map/data/{layer}/{id}"
ICONS_URL = BASE + "/map/mapIcons/{layer}"
COUNTY = "Leon"
PAGE = 100
MAX_PAGES = 10
PIN_LAYERS = {"weather": "WeatherIncidents", "road_conditions": "RoadConditionIncident"}
AREA_MARGIN_M = 500.0
MAX_DETAIL_FETCHES = 60
DETAIL_CONCURRENCY = 4
DETAIL_MAX_AGE_S = 1800.0
FUTURE_GRACE_S = 600.0
EASTERN = ZoneInfo("America/New_York")

_SAFE_LAYER = re.compile(r"^[A-Za-z]{1,40}$")
_SAFE_ID = re.compile(r"^\d{1,12}$")


def list_query(start: int = 0, county: str | None = COUNTY) -> dict:
    """The DataTables query the fl511.com list page sends."""
    county_col: dict = {"name": "county", "s": True}
    if county:
        county_col["search"] = {"value": county}
    return {"columns": [{"data": None, "name": ""}, {"name": "region", "s": True}, county_col,
                        {"name": "roadwayName", "s": True}, {"name": "direction"}, {"name": "type"},
                        {"name": "severity"}, {"name": "description"}, {"name": "startDate"},
                        {"name": "lastUpdated"}],
            "order": [{"column": 9, "dir": "desc"}], "start": start, "length": PAGE,
            "search": {"value": ""}}


_TAG = re.compile(r"<[^>]+>")


def strip_html(s: Any) -> str:
    """HTML fragment -> plain text with single spaces ('<i><b>Comments:</b></i> x' -> 'Comments: x')."""
    if s is None:
        return ""
    t = html.unescape(_TAG.sub(" ", str(s)))
    return re.sub(r"\s+", " ", t).strip()


def list_time(v: Any) -> str | None:
    """List time 'M/D/YY, h:mm AM/PM' (US Eastern local, even for Central-time counties) -> UTC ISO."""
    if not v or not isinstance(v, str):
        return None
    try:
        dt = datetime.strptime(v.strip(), "%m/%d/%y, %I:%M %p")
    except ValueError:
        return iso(parse_time(v))
    return iso(dt.replace(tzinfo=EASTERN))


_TYPE_DIVAS = re.compile(r"^\s*(.+?)\s+in\s+[^.]*?\bCounty\b", re.I)
_TYPE_ERS = re.compile(r"^\s*(.+?)\s+on\s", re.I)


def type_from_list(desc: str) -> str:
    """'Crash in Escambia County on I-10 East ...' -> 'Crash'; 'Scheduled Road Work on SR-50 ...' -> ..."""
    m = _TYPE_DIVAS.match(desc or "") or _TYPE_ERS.match(desc or "")
    return m.group(1).strip() if m else ""


_DIRECTIONS = {"n": "N", "s": "S", "e": "E", "w": "W", "both": "Both",
               "northbound": "N", "southbound": "S", "eastbound": "E", "westbound": "W",
               "both directions": "Both"}


def norm_direction(v: Any) -> str | None:
    if not v:
        return None
    s = str(v).strip()
    return _DIRECTIONS.get(s.lower(), s)


def norm_severity(v: Any) -> str | None:
    s = str(v or "").strip()
    if not s or s.upper() == "N/A":
        return None
    return s[0].upper() + s[1:].lower()


CRASH = re.compile(r"\bcrash", re.I)
ALL_LANES = re.compile(r"^\s*all lanes (blocked|closed)", re.I)
ROAD_CLOSED = re.compile(r"\b(road|roadway|bridge) (is )?closed\b|closed in both directions", re.I)
RAMP = re.compile(r"ramp", re.I)
BRIDGE_UP = re.compile(r"^\s*bridge up\b", re.I)
FLOOD = re.compile(
    r"\bflood"
    r"|\bhigh[- ]water\b|\bstanding water\b|\bponding\b"
    r"|\bwater (on|over|across|in|covering) (the )?(road|roadway|street|(travel )?lanes?)\b"
    r"|\bwash(ed)?[- ]?outs?\b|\bunder ?water\b|\binundat"
    r"|\bstorm surge\b|\broad(way)? (collapse|undermined)", re.I)
CLOSED_OR_BLOCKED = re.compile(r"\b(closed|blocked|closures?)\b", re.I)
_SENTENCE_END = re.compile(r"[.;!?](?:\s|$)")
_WORD = re.compile(r"[a-z]+")
_TRAVEL_WAY = ("lane", "road", "street", "bridge", "all", "both", "direction", "highway", "full")


def says_closed(text: str) -> bool:
    """Does the text say a travel lane or the road is closed / blocked?

    DIVAS text nearly always carries a lane-impact sentence, so a bare "closed or blocked" test
    would turn "Right shoulder blocked" into a flooded-road closure. Skipped: shoulder-only and
    ramp-only phrases ("Both shoulders blocked", "Off ramp closed") and negated ones ("No lanes
    blocked", "no longer blocked"). Kept: "Road closed", "All lanes blocked", "Right lane blocked",
    "Right lane and shoulder blocked", "full closure".
    """
    text = text or ""
    for m in CLOSED_OR_BLOCKED.finditer(text):
        before = _SENTENCE_END.split(text[:m.start()])[-1].lower()
        words = _WORD.findall(before)[-5:]
        if {"no", "not", "longer"} & set(words):
            continue
        side_only = any(w.startswith(("shoulder", "ramp")) for w in words)
        if side_only and not any(w.startswith(_TRAVEL_WAY) for w in words if not w.startswith("both")) \
                and not any(w.startswith(("lane", "road", "street")) for w in words):
            continue
        return True
    return False
PLANNED_TYPE = re.compile(r"planned construction|scheduled road ?work|road ?work|bridge work", re.I)
PLANNED_SUBTYPES = {"95", "PlannedConstruction", "ScheduledRoadWork", "BridgeWork"}
EMERGENCY = re.compile(r"emergency", re.I)
BRIDGE_UP_SUBTYPE = "58"


def is_crash(event_type: str) -> bool:
    return bool(CRASH.search(event_type or ""))


def is_flood_related(text: str) -> bool:
    return bool(FLOOD.search(text or ""))


def is_closure(event_type: str, subtype: str, description: str, lanes: str, full: bool,
               flood: bool, text: str) -> bool:
    if BRIDGE_UP.search(event_type or "") or BRIDGE_UP.search(description or "") or subtype == BRIDGE_UP_SUBTYPE:
        return False
    if full:
        return True
    if flood and CLOSED_OR_BLOCKED.search(text or ""):
        return True
    if lanes and RAMP.search(lanes):
        return False
    if ALL_LANES.search(lanes or ""):
        return True
    return bool(ROAD_CLOSED.search(description or ""))


def not_started(start: datetime | None, now: datetime) -> bool:
    return start is not None and (start - now).total_seconds() > FUTURE_GRACE_S


def is_planned(event_type: str, subtype: str, atis_type: str, layer: str,
               start: datetime | None, now: datetime) -> bool:
    if not_started(start, now):
        return True
    if EMERGENCY.search(event_type or ""):
        return False
    return (atis_type.lower() == "roadwork" or bool(PLANNED_TYPE.search(event_type or ""))
            or subtype in PLANNED_SUBTYPES or layer == "SpecialEvents")


def decode_polyline(s: str, precision: int = 5) -> list[tuple[float, float]]:
    """Google encoded polyline ((lat, lon) order) -> [(lon, lat), ...] in GeoJSON order."""
    pts, i, lat, lon, n = [], 0, 0, 0, len(s)
    f = 10 ** precision
    while i < n:
        vals = []
        for _ in range(2):
            shift = res = 0
            while True:
                if i >= n:
                    raise ValueError("truncated polyline")
                b = ord(s[i]) - 63
                i += 1
                if b < 0:
                    raise ValueError("bad polyline character")
                res |= (b & 0x1F) << shift
                shift += 5
                if b < 0x20:
                    break
            vals.append(~(res >> 1) if res & 1 else res >> 1)
        lat += vals[0]
        lon += vals[1]
        pts.append((round(lon / f, 6), round(lat / f, 6)))
    return pts


def _span_m(pts: list[tuple[float, float]]) -> float:
    """Diagonal of the points' bounding box in metres (equirectangular at their mean latitude)."""
    lons, lats = [p[0] for p in pts], [p[1] for p in pts]
    phi = math.radians(sum(lats) / len(lats))
    dx = (max(lons) - min(lons)) * 111320.0 * math.cos(phi)
    dy = (max(lats) - min(lats)) * 110574.0
    return math.hypot(dx, dy)


def _coord(lat: Any, lon: Any) -> tuple[float, float] | None:
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(la) and math.isfinite(lo)) or (la == 0 and lo == 0):
        return None
    if not (-90 <= la <= 90 and -180 <= lo <= 180):
        return None
    return round(lo, 6), round(la, 6)


def geometry_of(detail: dict) -> dict | None:
    """Detail -> GeoJSON Point or LineString."""
    primary = _coord(detail.get("latitude"), detail.get("longitude"))
    pl = detail.get("polyline")
    if isinstance(pl, str) and pl:
        try:
            pts = decode_polyline(pl)
        except ValueError:
            pts = []
        line = []
        for p in pts:
            if not line or p != line[-1]:
                line.append(p)
        if len(set(line)) >= 2 and _span_m(line) >= 20.0:
            return {"type": "LineString", "coordinates": [list(p) for p in line]}
        if primary is None and line:
            primary = line[0]
    else:
        second = _coord(detail.get("secondaryLatitude"), detail.get("secondaryLongitude"))
        if primary and second and second != primary:
            return {"type": "LineString", "coordinates": [list(primary), list(second)]}
    return {"type": "Point", "coordinates": list(primary)} if primary else None


def _pick(detail: dict, row: dict, dkey: str, rkey: str | None = None) -> Any:
    v = detail.get(dkey)
    if v is None or v == "":
        v = row.get(rkey or dkey)
    return v


def build_incident(detail: dict | None, row: dict | None, layer: str | None, ctx: Context) -> dict:
    """One event (detail preferred, list row as fallback) -> a normalized incident."""
    d, r = detail or {}, row or {}
    eid = d.get("id", r.get("id"))
    layer = str(layer or r.get("layerName") or "")
    if d.get("description"):
        desc = strip_html(d.get("description"))
        comment = strip_html(d.get("comment"))
    else:
        desc = strip_html(r.get("description"))
        comment = strip_html(r.get("comment"))
    if comment and comment not in desc:
        desc = f"{desc} {comment}".strip()
    etype = str(d.get("eventType") or "").strip() or type_from_list(desc) or layer
    subtype = str(_pick(d, r, "eventSubType") or "")
    atis = str(d.get("atisType") or "")
    lanes = strip_html(_pick(d, r, "laneDescription"))
    full = _pick(d, r, "isFullClosure") is True
    text = " ".join(x for x in (etype, desc, lanes) if x)

    if detail:
        start = parse_time(d.get("startDate")) or parse_time(list_time(r.get("startDate")))
        updated = parse_time(d.get("lastUpdated")) or parse_time(list_time(r.get("lastUpdated")))
        end = parse_time(d.get("endDate")) or parse_time(list_time(r.get("endDate")))
        geometry = geometry_of(d)
    else:
        start, updated, end = (parse_time(list_time(r.get(k))) for k in ("startDate", "lastUpdated", "endDate"))
        geometry = None

    crash = is_crash(etype)
    flood = is_flood_related(text)
    closure = is_closure(etype, subtype, desc, lanes, full, flood, text)
    planned = is_planned(etype, subtype, atis, layer, start, ctx.now)
    area = d.get("area") if isinstance(d.get("area"), dict) else {}
    county = ((area.get("areaName") or {}).get("text") if isinstance(area.get("areaName"), dict) else None) \
        or r.get("county")
    return {
        "id": f"fl511:{eid}",
        "source_layer": layer or None,
        "type": etype or None,
        "description": desc or None,
        "road": _pick(d, r, "roadway", "roadwayName") or None,
        "direction": norm_direction(_pick(d, r, "direction")),
        "lanes": lanes or None,
        "severity": norm_severity(_pick(d, r, "severity")),
        "is_closure": closure,
        "is_crash": crash,
        "flood_related": flood,
        "planned": planned,
        "start": iso(start),
        "updated": iso(updated),
        "end": iso(end),
        "geometry": geometry,
        "event_subtype": subtype or None,
        "atis_type": atis or None,
        "county": county,
        "upstream": _pick(d, r, "source") or None,
        "not_started": not_started(start, ctx.now),
        "is_incident": (not planned) and atis == "accidentsAndIncidents",
        "in_area": _in_area(ctx, geometry),
        "detail": "ok" if detail else "missing",
    }


def _in_area(ctx: Context, geometry: dict | None) -> bool:
    g = geojson_to_shape(geometry)
    if g is None:
        return False
    grid = ctx.grid
    return grid.proj.to_local(grid.box_shape(0.0)).distance(grid.proj.to_local(g)) <= AREA_MARGIN_M


def pins_of(body: Any) -> list[tuple[str, list[tuple[float, float]]]]:
    """mapIcons body -> [(itemId, [(lon, lat), ...])]; location / secondarylocation are [lat, lon]."""
    if not isinstance(body, dict) or not isinstance(body.get("item2"), list):
        return []
    out = []
    for p in body["item2"]:
        if not isinstance(p, dict) or p.get("itemId") in (None, ""):
            continue
        pts = []
        for k in ("location", "secondarylocation"):
            loc = p.get(k)
            if isinstance(loc, (list, tuple)) and len(loc) == 2:
                c = _coord(loc[0], loc[1])
                if c:
                    pts.append(c)
        out.append((str(p["itemId"]), pts))
    return out


def _fingerprint(row: dict) -> str:
    """What makes a list row 'changed' (lastUpdated has no seconds, so lane text and wording count too)."""
    return json.dumps([row.get("lastUpdated"), row.get("layerName"), row.get("laneDescription"),
                       row.get("isFullClosure"), row.get("description")], default=str)


def _err(e: BaseException) -> str:
    if isinstance(e, httpx.HTTPStatusError):
        return f"HTTP {e.response.status_code}"
    return str(e) or type(e).__name__


class Fl511(Source):
    name = "fl511"
    title = "FL511 traffic incidents and closures"
    url = "https://fl511.com/list/events/traffic"
    poll_seconds = 300
    primary_for = ("roads",)
    modifies = ()
    kind = "live"
    timeout_s = 45.0
    retry_delay_s = 0.5

    def __init__(self) -> None:
        self._details: dict[str, tuple[str | None, float, dict | None]] = {}

    async def _list(self, client: httpx.AsyncClient) -> tuple[list[dict], dict[str, dict]]:
        pages: list[dict] = []
        rows: dict[str, dict] = {}
        start = 0
        for _ in range(MAX_PAGES):
            page = await get_json(client, LIST_URL, params={"query": json.dumps(list_query(start)), "lang": "en-US"})
            if not isinstance(page, dict):
                raise SourceError("FL511 list: expected a JSON object")
            if page.get("error"):
                raise SourceError(f"FL511 list error: {str(page['error'])[:120]}")
            data = page.get("data")
            if not isinstance(data, list):
                raise SourceError("FL511 list: no 'data' array")
            pages.append(page)
            for r in data:
                if isinstance(r, dict) and r.get("id") not in (None, ""):
                    rows.setdefault(str(r["id"]), r)
            start += PAGE
            total = page.get("recordsFiltered")
            if not data or not isinstance(total, int) or start >= total:
                break
        return pages, rows

    async def _pins(self, client: httpx.AsyncClient, layer: str, errors: list[str]) -> dict | None:
        try:
            body = await get_json(client, ICONS_URL.format(layer=layer))
        except (httpx.HTTPError, SourceError) as e:
            errors.append(f"{layer} pins: {_err(e)}")
            return None
        if not isinstance(body, dict) or "error" in body or not isinstance(body.get("item2", []), list):
            errors.append(f"{layer} pins: unexpected body")
            return None
        return body

    async def _detail_once(self, client: httpx.AsyncClient, layer: str, eid: str) -> dict | None:
        r = await client.get(DETAIL_URL.format(layer=layer, id=eid))
        if r.status_code >= 400:
            raise SourceError(f"HTTP {r.status_code}")
        if not r.content.strip():
            return None
        try:
            d = r.json()
        except ValueError:
            raise SourceError(f"not JSON: {r.text[:60]!r}") from None
        if not isinstance(d, dict) or "error" in d or d.get("id") is None:
            raise SourceError("unexpected detail body")
        return d

    async def _detail(self, client, sem, layer: str, eid: str):
        """-> detail dict, None (ended), or the exception (HTTP / transport / body), after one retry."""
        if not (_SAFE_LAYER.match(layer) and _SAFE_ID.match(eid)):
            return SourceError(f"unusable layer/id {layer!r}/{eid!r}")
        async with sem:
            for attempt in range(2):
                try:
                    return await self._detail_once(client, layer, eid)
                except (httpx.RequestError, SourceError) as e:
                    retry = isinstance(e, httpx.TransportError) or str(e).startswith("HTTP 5")
                    if attempt or not retry:
                        return e
                await asyncio.sleep(self.retry_delay_s)
        return SourceError("unreachable")     # pragma: no cover

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        errors: list[str] = []
        pages, rows = await self._list(client)
        pins = {key: await self._pins(client, layer, errors) for key, layer in PIN_LAYERS.items()}

        wanted: list[tuple[str, str, str | None, bool]] = [
            (eid, str(row.get("layerName") or ""), _fingerprint(row), True) for eid, row in rows.items()]
        area = ctx.grid.box_shape(AREA_MARGIN_M)
        seen = set(rows)
        for key, layer in PIN_LAYERS.items():
            for eid, pts in pins_of(pins[key]):
                if eid not in seen and any(area.covers(Point(lo, la)) for lo, la in pts):
                    seen.add(eid)
                    wanted.append((eid, layer, None, False))

        now_m = time.monotonic()
        details: dict[str, dict | None] = {}
        to_fetch = []
        for w in wanted:
            eid, _, fp, _ = w
            hit = self._details.get(eid)
            if fp is not None and hit and hit[0] == fp and now_m - hit[1] < DETAIL_MAX_AGE_S:
                details[eid] = hit[2]
            else:
                to_fetch.append(w)
        if len(to_fetch) > MAX_DETAIL_FETCHES:
            later = to_fetch[MAX_DETAIL_FETCHES:]
            to_fetch = to_fetch[:MAX_DETAIL_FETCHES]
            errors.append(f"{len(later)} FL511 details deferred to the next poll")
            for eid, *_ in later:
                hit = self._details.get(eid)
                if hit and hit[2] is not None:
                    details[eid] = hit[2]

        sem = asyncio.Semaphore(DETAIL_CONCURRENCY)
        results = await asyncio.gather(*(self._detail(client, sem, layer, eid) for eid, layer, _, _ in to_fetch))
        listed_tried = listed_failed = 0
        first_err = None
        for (eid, layer, fp, listed), res in zip(to_fetch, results):
            listed_tried += listed
            if isinstance(res, BaseException):
                msg = f"detail {layer}/{eid}: {_err(res)}"
                errors.append(msg)
                first_err = first_err or msg
                hit = self._details.get(eid)
                if hit and hit[2] is not None:
                    details[eid] = hit[2]
                elif listed:
                    listed_failed += 1
                continue
            details[eid] = res
            self._details[eid] = (fp, now_m, res)
        if listed_failed and listed_failed * 2 > listed_tried:
            raise SourceError(f"{listed_failed} of {listed_tried} FL511 detail requests failed ({first_err})")
        for k in [k for k in self._details if k not in seen]:
            del self._details[k]
        return {"list": pages, "details": details, "weather": pins["weather"],
                "road_conditions": pins["road_conditions"], "errors": errors}

    def parse(self, raw: Any, ctx: Context) -> dict:
        if isinstance(raw, dict) and "data" in raw and "list" not in raw:
            raw = {"list": [raw]}
        if not isinstance(raw, dict) or not isinstance(raw.get("list"), list):
            raise SourceError("expected {'list': [FL511 list pages], 'details': {...}}")
        rows: dict[str, dict] = {}
        for page in raw["list"]:
            if not isinstance(page, dict):
                raise SourceError("FL511 list page is not an object")
            if page.get("error"):
                raise SourceError(f"FL511 list error: {str(page['error'])[:120]}")
            if not isinstance(page.get("data"), list):
                raise SourceError("FL511 list page has no 'data' array")
            for r in page["data"]:
                if isinstance(r, dict) and r.get("id") not in (None, ""):
                    rows.setdefault(str(r["id"]), r)
        details = raw.get("details")
        if details is None:
            details = {}
        if not isinstance(details, dict):
            raise SourceError("FL511 'details' is not an object")
        for k, d in details.items():
            if d is not None and not isinstance(d, dict):
                raise SourceError(f"FL511 detail {k} is not an object")

        incidents, ended = [], 0
        for eid, row in rows.items():
            if eid in details and details[eid] is None:
                ended += 1
                continue
            incidents.append(build_incident(details.get(eid), row, row.get("layerName"), ctx))
        seen = set(rows)
        for key, layer in PIN_LAYERS.items():
            for eid, _ in pins_of(raw.get(key)):
                if eid in seen or not isinstance(details.get(eid), dict):
                    continue
                seen.add(eid)
                incidents.append(build_incident(details[eid], None, layer, ctx))

        scored = [i for i in incidents if not i["planned"] and i["geometry"]
                  and (i["is_closure"] or i["is_crash"] or i["flood_related"])]
        return {
            "incidents": incidents,
            "count": len(incidents),
            "in_area": sum(1 for i in incidents if i["in_area"]),
            "scored": len(scored),
            "ended": ended,
            "without_location": sum(1 for i in incidents if not i["geometry"]),
            "county": COUNTY,
            "warnings": [str(e) for e in (raw.get("errors") or [])][:20],
        }


def make() -> Source:
    return Fl511()
