"""City of Tallahassee Utilities electric outages (the outage map at outagemap.talgov.com).

The map's data comes from an Esri MapServer:

* layer 0 ``Outages``: one point per active OMS outage event (restored outages drop out),
  queried by the box envelope widened by 1 km, ``outSR=4326``, ``f=json``, paged when the
  server sets ``exceededTransferLimit``;
* layer 3 ``UPDATE_PROPERTIES``: ``TIMESTAMP`` of the last 5-minute rebuild (true UTC epoch ms);
* layer 4 ``config``: ``{Key, Value}`` rows, ``MODE`` = ``normal`` / ``storm``.

Raw payload: ``{"outages": <layer 0 body, pages merged>, "update": <layer 3 body>,
"config": <layer 4 body, or null when that optional table could not be read>}``.

Quirks the parser handles:

* Location comes from the feature geometry (lon/lat because of ``outSR=4326``). The ``lat`` and
  ``lon`` ATTRIBUTES are misnamed and swapped Florida North state-plane feet (EPSG:2883 easting /
  northing) and are never read.
* ``off`` (start) and ``etr`` (estimated restoration) are epoch ms holding the America/New_York
  wall clock written as if it were UTC; layer 3 ``TIMESTAMP`` is true UTC. The conversion uses zoneinfo, so EDT/EST are both right.
  Sanity check: if the Eastern reading of a start is more than 30 min after the data clock, the
  encoding must have changed; that record is read as true UTC instead and says so in
  ``time_basis`` (``"utc_fallback"`` instead of ``"eastern_local"``). A start more than a year
  before the data clock is a placeholder date (epoch 0, 1899-12-30), not a real start: it becomes
  null (the scorer's unknown-start rule) with ``time_basis`` ``"implausible_start"``.
* Rows are dropped only when repeated exactly (same ticket, start and place: page overlap). A
  ticket seen at a second place keeps its row, with the place appended to its id.
* A stale feed looks exactly like a quiet one (an old "no outages"), so ``parse`` raises when the
  layer 3 ``TIMESTAMP`` is more than 20 min older than the data clock; the engine then marks the
  source stale instead of showing "no outages" as current.
* Errors arrive as HTTP 200 ``{"error": {...}}``.
"""
from __future__ import annotations

import hashlib
import math
from datetime import datetime, timedelta, timezone
from typing import Any
from zoneinfo import ZoneInfo

import httpx
from shapely.geometry import Point

from .base import Context, Source, SourceError, get_json, iso, parse_time

BASE = "https://tallahassee-ags.esriemcs.com/arcgis/rest/services/TallahasseeOutageMap/MapServer"
OUTAGES_URL = f"{BASE}/0/query"
UPDATE_URL = f"{BASE}/3/query"
CONFIG_URL = f"{BASE}/4/query"

ET = ZoneInfo("America/New_York")
MARGIN_M = 1000.0
PAGE = 2000
MAX_PAGES = 25
UPSTREAM_STALE_S = 20 * 60
FUTURE_START_S = 30 * 60
MAX_START_AGE = timedelta(days=365)
WGS84 = {4326}

_EPOCH = datetime(1970, 1, 1)


def _ms(v: Any) -> float | None:
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def local_ms_to_utc(ms: Any) -> datetime | None:
    """Epoch ms holding the America/New_York wall clock written as UTC -> aware UTC datetime.

    The digits are read as a naive wall clock, Eastern time is attached (zoneinfo picks EDT or
    EST; in the repeated autumn hour the first, EDT, reading is used), then converted to UTC.
    """
    x = _ms(ms)
    if x is None:
        return None
    try:
        naive = _EPOCH + timedelta(milliseconds=x)
        return naive.replace(tzinfo=ET).astimezone(timezone.utc)
    except (OverflowError, ValueError):
        return None


def utc_ms_to_utc(ms: Any) -> datetime | None:
    """Epoch ms that really are UTC (layer 3 TIMESTAMP; the fallback reading of off/etr)."""
    x = _ms(ms)
    if x is None:
        return None
    try:
        return datetime.fromtimestamp(x / 1000.0, tz=timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None


def outage_query(ctx: Context, offset: int = 0) -> dict:
    w, s, e, n = ctx.grid.bbox_with_margin(MARGIN_M)
    return {
        "where": "1=1",
        "geometry": f"{w:.6f},{s:.6f},{e:.6f},{n:.6f}",
        "geometryType": "esriGeometryEnvelope", "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "*", "returnGeometry": "true", "outSR": "4326", "f": "json",
        "orderByFields": "OBJECTID", "resultOffset": str(offset), "resultRecordCount": str(PAGE),
    }


TABLE_QUERY = {"where": "1=1", "outFields": "*", "returnGeometry": "false", "f": "json"}


def _check_body(d: Any, what: str) -> dict:
    if not isinstance(d, dict):
        raise SourceError(f"{what}: expected a JSON object, got {type(d).__name__}")
    if "error" in d:
        err = d["error"]
        msg = err.get("message") if isinstance(err, dict) else err
        code = err.get("code") if isinstance(err, dict) else None
        raise SourceError(f"{what}: ArcGIS error{f' {code}' if code else ''}: {str(msg)[:120]}")
    return d


def _text(v: Any) -> str | None:
    if v is None:
        return None
    s = str(v).strip()
    return s or None


def _int(v: Any) -> int | None:
    x = _ms(v)
    if x is None or x != int(x):
        return None
    return int(x)


def _lonlat(f: dict) -> tuple[float, float] | None:
    """(lon, lat) from the FEATURE GEOMETRY of an f=json or f=geojson feature; never attributes."""
    g = f.get("geometry")
    if not isinstance(g, dict):
        return None
    if "x" in g or "y" in g:
        x, y = _ms(g.get("x")), _ms(g.get("y"))
    elif g.get("type") == "Point" and isinstance(g.get("coordinates"), (list, tuple)) \
            and len(g["coordinates"]) >= 2:
        x, y = _ms(g["coordinates"][0]), _ms(g["coordinates"][1])
    else:
        return None
    if x is None or y is None:
        return None
    return x, y


def _is_lonlat(x: float, y: float) -> bool:
    return -180.0 <= x <= 180.0 and -90.0 <= y <= 90.0


def _loc(xy: tuple[float, float] | None) -> str:
    return f"{xy[0]:.5f},{xy[1]:.5f}" if xy else "none"


def _outage_id(a: dict, xy: tuple[float, float] | None) -> str:
    ticket = _int(a.get("ticket"))
    if ticket is not None:
        return f"talgov:{ticket}"
    off = _int(a.get("off"))
    return "talgov:h" + hashlib.sha1(f"{off}|{_loc(xy)}".encode()).hexdigest()[:12]


def _mode(config: Any) -> str | None:
    if not isinstance(config, dict) or "error" in config:
        return None
    for f in config.get("features") or []:
        a = (f or {}).get("attributes") or (f or {}).get("properties") or {}
        if str(a.get("Key") or "").strip().upper() == "MODE":
            return _text(a.get("Value"))
    return None


def _updated_at(update: Any) -> tuple[datetime, int | None]:
    update = _check_body(update, "update table (layer 3)")
    feats = update.get("features")
    if not isinstance(feats, list):
        raise SourceError("update table (layer 3): no 'features' list")
    best, interval = None, None
    for f in feats:
        a = (f or {}).get("attributes") or (f or {}).get("properties") or {}
        t = utc_ms_to_utc(a.get("TIMESTAMP"))
        if t is not None and (best is None or t > best):
            best, interval = t, _int(a.get("TIMESTAMPINTERVAL"))
    if best is None:
        raise SourceError("update table (layer 3) has no TIMESTAMP; cannot tell whether the feed is current")
    return best, interval


class TalgovOutages(Source):
    name = "talgov_outages"
    title = "City of Tallahassee electric outages"
    url = "https://outagemap.talgov.com/"
    poll_seconds = 300
    primary_for = ("outage",)
    kind = "live"

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        first: dict | None = None
        feats: list = []
        offset = 0
        for _ in range(MAX_PAGES):
            d = _check_body(await get_json(client, OUTAGES_URL, params=outage_query(ctx, offset)),
                            "outages (layer 0)")
            page = d.get("features")
            if not isinstance(page, list):
                raise SourceError("outages (layer 0): no 'features' list")
            if first is None:
                first = d
            feats += page
            if not d.get("exceededTransferLimit") or not page:
                break
            offset += len(page)
        else:
            raise SourceError(f"outages (layer 0): more than {MAX_PAGES} pages of {PAGE}")
        outages = {k: v for k, v in first.items() if k not in ("features", "exceededTransferLimit")}
        outages["features"] = feats

        update = _check_body(await get_json(client, UPDATE_URL, params=TABLE_QUERY), "update table (layer 3)")
        try:
            config = _check_body(await get_json(client, CONFIG_URL, params=TABLE_QUERY), "config table (layer 4)")
        except (SourceError, httpx.HTTPError):
            config = None
        return {"outages": outages, "update": update, "config": config}

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict) or "outages" not in raw or "update" not in raw:
            raise SourceError("expected {'outages': <layer 0>, 'update': <layer 3>, 'config': <layer 4>}")
        body = _check_body(raw["outages"], "outages (layer 0)")
        feats = body.get("features")
        if not isinstance(feats, list):
            raise SourceError("outages (layer 0): no 'features' list")
        sr = body.get("spatialReference") or {}
        wkid = _int(sr.get("latestWkid") or sr.get("wkid")) if isinstance(sr, dict) else None
        if wkid is not None and wkid not in WGS84:
            raise SourceError(f"outages (layer 0) not in lon/lat (wkid {wkid}); the query needs outSR=4326")

        updated, interval = _updated_at(raw["update"])
        age = (ctx.now - updated).total_seconds()
        if age > UPSTREAM_STALE_S:
            raise SourceError(f"outage feed not updated since {iso(updated)} "
                              f"({int(age // 60)} min before {iso(ctx.now)})")

        box = ctx.grid.box_shape()
        outages, seen, ids = [], set(), set()
        located = bad_xy = 0
        for f in feats:
            if not isinstance(f, dict):
                continue
            a = f.get("attributes")
            if a is None:
                a = f.get("properties")
            if not isinstance(a, dict):
                continue
            xy = _lonlat(f)
            if xy is not None:
                located += 1
                if not _is_lonlat(*xy):
                    bad_xy += 1
                    xy = None
            key = (_int(a.get("ticket")), _int(a.get("off")), _loc(xy))
            if key in seen:
                continue
            seen.add(key)
            oid = _outage_id(a, xy)
            if oid in ids:
                oid = f"{oid}@{_loc(xy)}"
            ids.add(oid)

            start, basis = local_ms_to_utc(a.get("off")), "eastern_local"
            if start is not None and (start - ctx.now).total_seconds() > FUTURE_START_S:
                start, basis = utc_ms_to_utc(a.get("off")), "utc_fallback"
            etr = (utc_ms_to_utc if basis == "utc_fallback" else local_ms_to_utc)(a.get("etr"))
            if start is not None and ctx.now - start > MAX_START_AGE:
                start, basis = None, "implausible_start"
            n = _int(a.get("customers"))
            outages.append({
                "id": oid,
                "start": iso(start),
                "estimated_restore": iso(etr),
                "customers_out": n if n is not None and n >= 0 else None,
                "cause": _text(a.get("cause")),
                "status": _text(a.get("status")),
                "type": _text(a.get("outagetype")),
                "region": _int(a.get("region")),
                "ticket": _int(a.get("ticket")),
                "geometry": {"type": "Point", "coordinates": [xy[0], xy[1]]} if xy else None,
                "in_box": bool(xy) and box.covers(Point(xy[0], xy[1])),
                "time_basis": basis if start is not None or etr is not None
                or basis == "implausible_start" else None,
            })
        if located and bad_xy == located:
            raise SourceError("outage coordinates are not lon/lat; the query needs outSR=4326")

        total = sum(o["customers_out"] or 0 for o in outages)
        in_box = [o for o in outages if o["in_box"]]
        return {
            "outages": outages,
            "customers_served": None,
            "customers_out_total": total,
            "customers_out_in_box": sum(o["customers_out"] or 0 for o in in_box),
            "outage_count": len(outages),
            "outages_in_box": len(in_box),
            "without_location": sum(1 for o in outages if o["geometry"] is None),
            "query_area": f"box + {MARGIN_M / 1000:g} km",
            "upstream_updated_at": iso(updated),
            "update_interval_min": interval,
            "mode": _mode(raw.get("config")),
        }


def make() -> Source:
    return TalgovOutages()
