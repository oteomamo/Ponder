"""USGS stream gauges: latest gauge height (parameter 00065, ft) near the box. Context only.

Uses the USGS Water Data OGC API::

    GET https://api.waterdata.usgs.gov/ogcapi/v1/collections/latest-continuous/items
        ?f=json&bbox=<box widened by 20 km>&parameter_code=00065&time=P1D&limit=100

``time=P1D`` is required in practice: there is no site-status filter, and without it readings
from discontinued sites (years old) come back looking current. Pages are followed through
``links[rel=next]`` (an opaque cursor). The response has no site names; they come from
``/collections/monitoring-locations/items/USGS-<site>`` once per site and are cached in the instance.

The legacy WaterServices API (waterservices.usgs.gov/nwis/iv) is being decommissioned: USGS
says service degradation begins in November 2026, with planned outages in January 2027, and it
shuts down on 2027-02-22. This module does not use it.

Why context only: no active USGS gauge-height site lies within 15 km of the box (the urban
drainage sites were discontinued 1981-1996); the nearest is 02329000, Ochlockonee River near
Havana, in another basin. Gauge height is stage above the site's own datum (not a depth, not
comparable across sites), and USGS publishes no flood thresholds. Local flood stage comes from
``nwps_stages``.

Raw payload (live and fixtures alike)::

    {"latest": <latest-continuous FeatureCollection, pages merged>,
     "locations": {"USGS-<site>": <monitoring-locations Feature>},
     "location_errors": {"USGS-<site>": message}}      # only when a name lookup failed

Normalized value: ``{"gauges": [{"site_no", "name", "lat", "lon", "gauge_height_ft", "time",
"parameter": "00065", "provisional", "distance_km", ...}]}``.
"""
from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime
from typing import Any, Callable

import httpx

from .. import config
from .base import Context, Source, SourceError, get_json, iso, parse_time, utcnow

BASE = "https://api.waterdata.usgs.gov/ogcapi/v1"
LATEST_URL = f"{BASE}/collections/latest-continuous/items"
LOCATION_URL = f"{BASE}/collections/monitoring-locations/items"
MARGIN_M = 20000.0
PARAMETER = "00065"
PAGE_LIMIT = 100
MAX_PAGES = 10
MAX_LOOKUPS = 10
LOOKUP_TIMEOUT_S = 10.0
NAME_TTL_S = 7 * 24 * 3600
MAX_AGE_S = 24 * 3600
CURRENT_S = 3 * 3600
NO_DATA = -999999.0
_ID_RE = re.compile(r"^USGS-\d{8,15}$")


def _dict(v: Any) -> dict:
    """A nested block, or {} when it is missing or not an object (one bad feature must not fail the poll)."""
    return v if isinstance(v, dict) else {}


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x) or x <= NO_DATA:
        return None
    return x


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def _error_body(d: Any) -> str | None:
    """OGC API error ({"code": ..., "description": ...}) -> its text."""
    if isinstance(d, dict) and "features" not in d and ("code" in d or "description" in d):
        return str(d.get("description") or d.get("code"))[:160]
    return None


def check_collection(d: Any) -> dict:
    msg = _error_body(d)
    if msg is not None:
        raise SourceError(f"USGS OGC API error: {msg}")
    if not isinstance(d, dict) or not isinstance(d.get("features"), list):
        raise SourceError("expected a GeoJSON FeatureCollection from latest-continuous")
    return d


def next_link(page: dict) -> str | None:
    """The rel=next href, only when it points back at the same API."""
    for link in page.get("links") or []:
        if isinstance(link, dict) and link.get("rel") == "next":
            href = str(link.get("href") or "")
            if href.startswith(BASE + "/"):
                return href
    return None


def _error_text(e: BaseException) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return f"timed out after {LOOKUP_TIMEOUT_S:.0f} s"
    return str(e)[:160] or type(e).__name__


class UsgsGauges(Source):
    name = "usgs_gauges"
    title = "USGS stream gauges (gauge height)"
    url = LATEST_URL
    poll_seconds = 900
    kind = "context"
    timeout_s = 40.0

    def __init__(self, clock: Callable[[], datetime] = utcnow):
        self.clock = clock
        self._locations: dict[str, tuple[datetime, dict]] = {}

    def params(self, ctx: Context) -> dict:
        w, s, e, n = ctx.grid.bbox_with_margin(MARGIN_M)
        return {"f": "json", "bbox": f"{w:.4f},{s:.4f},{e:.4f},{n:.4f}", "parameter_code": PARAMETER,
                "time": "P1D", "limit": str(PAGE_LIMIT)}

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        first = page = check_collection(await get_json(client, LATEST_URL, params=self.params(ctx)))
        feats = list(page["features"])
        pages = 1
        while page["features"] and (href := next_link(page)):
            if pages >= MAX_PAGES:
                raise SourceError(f"USGS latest-continuous: more than {MAX_PAGES} pages")
            page = check_collection(await get_json(client, href))
            feats += page["features"]
            pages += 1
        latest = {**first, "features": feats, "numberReturned": len(feats),
                  "links": [x for x in first.get("links") or [] if not (isinstance(x, dict) and x.get("rel") == "next")]}

        ids = sorted({str(_dict(f.get("properties")).get("monitoring_location_id") or "")
                      for f in feats if isinstance(f, dict)})
        ids = [i for i in ids if _ID_RE.match(i)]
        now = self.clock()
        locations: dict[str, dict] = {}
        todo = []
        for i in ids:
            hit = self._locations.get(i)
            if hit and (now - hit[0]).total_seconds() < NAME_TTL_S:
                locations[i] = hit[1]
            else:
                todo.append(i)
        todo = todo[:MAX_LOOKUPS]
        errors: dict[str, str] = {}
        for i, (body, err) in zip(todo, await asyncio.gather(*(self._location(client, i) for i in todo))):
            if body is not None:
                self._locations[i] = (now, body)
                locations[i] = body
            else:
                errors[i] = err or "no location"
                if i in self._locations:
                    locations[i] = self._locations[i][1]
        raw: dict[str, Any] = {"latest": latest, "locations": locations}
        if errors:
            raw["location_errors"] = errors
        return raw

    async def _location(self, client: httpx.AsyncClient, loc_id: str) -> tuple[dict | None, str | None]:
        """Site metadata (name, datum). A failed lookup only costs the name, never the poll."""
        try:
            d = await asyncio.wait_for(get_json(client, f"{LOCATION_URL}/{loc_id}", params={"f": "json"}),
                                       timeout=LOOKUP_TIMEOUT_S)
        except (SourceError, httpx.HTTPError, asyncio.TimeoutError) as e:
            return None, _error_text(e)
        if not isinstance(d, dict) or not isinstance(d.get("properties"), dict):
            return None, _error_body(d) or "monitoring location without properties"
        return d, None

    def parse(self, raw: Any, ctx: Context) -> dict:
        if isinstance(raw, str):
            raise SourceError(f"expected JSON, got text: {raw[:60]!r}")
        if not isinstance(raw, dict):
            raise SourceError(f"expected a dict, got {type(raw).__name__}")
        if "latest" in raw:
            fc, locs = raw["latest"], raw.get("locations") or {}
        elif "features" in raw or _error_body(raw) is not None:
            fc, locs = raw, {}
        else:
            raise SourceError("expected {'latest': FeatureCollection, 'locations': {...}}")
        fc = check_collection(fc)
        if not isinstance(locs, dict):
            raise SourceError("'locations' must map monitoring_location_id -> Feature")

        now = ctx.now
        clat, clon = config.CENTER
        best: dict[str, dict] = {}
        dropped_old = skipped = 0
        for f in fc["features"]:
            p = f.get("properties") if isinstance(f, dict) else None
            if not isinstance(p, dict):
                skipped += 1
                continue
            loc_id = str(p.get("monitoring_location_id") or "")
            site = loc_id.removeprefix("USGS-")
            if not site or str(p.get("parameter_code") or PARAMETER) != PARAMETER:
                skipped += 1
                continue
            coords = _dict(f.get("geometry")).get("coordinates")
            loc = _dict(locs.get(loc_id))
            if not isinstance(coords, list) or len(coords) < 2:
                coords = _dict(loc.get("geometry")).get("coordinates")
            ok = isinstance(coords, list) and len(coords) >= 2
            lon, lat = (_num(coords[0]), _num(coords[1])) if ok else (None, None)
            if lat is None or lon is None:
                skipped += 1
                continue
            t = parse_time(p.get("time"))
            age = None if t is None else (now - t).total_seconds()
            if age is not None and age > MAX_AGE_S:
                dropped_old += 1
                continue
            unit = str(p.get("unit_of_measure") or "ft").lower()
            height = _num(p.get("value")) if unit == "ft" else None
            lp = _dict(loc.get("properties"))
            status = p.get("approval_status")
            g = {
                "site_no": site,
                "monitoring_location_id": loc_id,
                "name": lp.get("monitoring_location_name") or site,
                "lat": lat,
                "lon": lon,
                "gauge_height_ft": height,
                "time": iso(t),
                "age_min": None if age is None else int(age // 60),
                "current": age is not None and age <= CURRENT_S,
                "parameter": PARAMETER,
                "provisional": str(status or "").lower() == "provisional",
                "approval_status": status,
                "qualifier": p.get("qualifier"),
                "datum": lp.get("vertical_datum"),
                "site_type": lp.get("site_type"),
                "distance_km": round(haversine_km(clat, clon, lat, lon), 2),
                "relevant_to_box": False,
            }
            old = best.get(site)
            if old is None or (g["time"] or "") > (old["time"] or ""):
                best[site] = g
        gauges = sorted(best.values(), key=lambda x: (x["distance_km"], x["site_no"]))
        value: dict[str, Any] = {"gauges": gauges, "context_only": True}
        if dropped_old:
            value["dropped_old"] = dropped_old
        if skipped:
            value["skipped"] = skipped
        errs = raw.get("location_errors")
        if isinstance(errs, dict) and errs:
            value["location_errors"] = {str(k): str(v)[:160] for k, v in errs.items()}
        if isinstance(raw.get("note"), str):
            value["note"] = raw["note"]
        return value


def make() -> Source:
    return UsgsGauges()
