"""NWS Local Storm Reports via the Iowa Environmental Mesonet (context layer: shown, never scored).

``GET https://mesonet.agron.iastate.edu/geojson/lsr.geojson?wfos=TAE&sts=..&ets=..`` returns a
GeoJSON FeatureCollection of point reports (spotters, 911 centres, mesonets, storm surveys) issued
by NWS Tallahassee.

Quirks handled:
* ``hours=`` without ``ets`` silently drops the office filter and returns the whole country, so
  the request always sends ``sts`` and ``ets`` (UTC ``YYYY-MM-DDTHH:MMZ``) and the parser keeps
  ``wfo == "TAE"`` again on our side.
* the feature ``id`` is a position in this response and ``product_id`` changes when a report is
  re-listed in a later summary product; the id here is a content hash, and repeats are dropped.
* ``magnitude`` is text (``""`` when none); ``magf`` is the number. ``unit`` case varies
  (``MPH``/``mph``, ``Inch``/``inch``, ``M`` = statute miles of visibility).
* tropical-cyclone reports (type ``0``) carry no magnitude: gusts are only in the remark.
* a bad request is HTTP 422 with a text/plain Python repr body, not JSON.
* positions are rounded to 0.01 degree (about 1 km).

Raw payload: the FeatureCollection as served. Normalized value:
    {"reports": [{"id" (content hash), "time", "issued_at", "type_code", "type_text", "hazard",
                  "magnitude", "unit", "qualifier", "city", "county", "state", "remark", "source",
                  "lat", "lon", "flags", ...extras}],
     "count", "in_box", "received", "other_wfo", "duplicates", "outside_radius", "radius_km"}
newest first; only reports within RADIUS_KM of the box centre.
"""
from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any

import h3
import httpx

from .. import config
from .base import Context, Source, SourceError, iso, parse_time

URL = "https://mesonet.agron.iastate.edu/geojson/lsr.geojson"
WFO = "TAE"
WINDOW_H = 24
RADIUS_KM = 30.0
PRECISION_KM = 1.0
EARTH_RADIUS_KM = 6371.0088
KT_TO_MPH = 1.150779

UNITS = {"MPH": "mph", "INCH": "in", "INCHES": "in", "M": "mi", "MI": "mi", "FT": "ft", "KT": "kt",
         "KTS": "kt", "F": "F"}

HAZARD = {
    **{c: "wind" for c in ("T", "D", "O", "G", "N", "A", "B", "0", "Q")},
    **{c: "flood" for c in ("F", "E", "1", "R", "v")},
    **{c: "roads" for c in ("x", "5", "J")},
}

_FLAG_RES = {
    "power_lines": re.compile(r"power ?lines?|lines? down|powerline|utility (pole|line)|poles? (down|snapped)"),
    "road_blocked": re.compile(r"\bblock(ed|ing|age)\b|impassable|road(way)? (is |was )?closed"
                               r"|across (the )?(road|hwy|highway|lane|street)"
                               r"|\b(road|roadway|street|st|avenue|ave|boulevard|blvd|drive|dr|hwy|highway|bridge|lanes?)s?"
                               r"\.? (is |was |are |were |remains? |remained |now |to be )?closed"
                               r"|\bclosed (due to|because of|by) (the )?(flood|water|debris|trees?|downed)"
                               r"|\bclosed (the |a |both |all )?(lanes?|road|roadway|street|highway|hwy|bridge)\b"),
    "road_water": re.compile(r"(road|street|lane|hwy|highway|intersection)s?[^.]{0,40}"
                             r"(water|flood|covered|submerged)|water (over|across|covering)"),
    "injury": re.compile(r"injur|fatal|killed|trapped|rescue"),
    "county_wide": re.compile(r"\b(throughout|across) (the )?([a-z.']+ ){0,2}(and [a-z.']+ )?count(y|ies)\b"
                              r"|\bthroughout (the )?([a-z.']+ ){0,2}(area|region|city|town)\b"),
}
_NEGATED_INJURY = re.compile(r"\b(no|not|nobody|none|neither|without|zero)\s+(\w+\s+){0,2}"
                             r"(injur|fatal|killed|trapped|rescue)\w*")
_GUST_RE = re.compile(r"(\d{2,3}(?:\.\d+)?)\s*(mph|kt|kts|knots?)\b")
_PRODUCT_TIME_RE = re.compile(r"^(\d{12})")
_MARINE_ZONE_RE = re.compile(r"^[A-Z]MZ\d{3}$")
_CORRECTION_RE = re.compile(r"^\s*(simulated exercise:\s*)?correct(s|ed|ion|ing)?\b")


def great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def window(now: datetime, hours: int = WINDOW_H) -> tuple[str, str]:
    """(sts, ets) as IEM wants them: UTC 'YYYY-MM-DDTHH:MMZ'."""
    end = now.astimezone(timezone.utc) if now.tzinfo else now.replace(tzinfo=timezone.utc)
    fmt = "%Y-%m-%dT%H:%MZ"
    return (end - timedelta(hours=hours)).strftime(fmt), end.strftime(fmt)


def request_params(ctx: Context) -> dict:
    sts, ets = window(ctx.now)
    return {"wfos": WFO, "sts": sts, "ets": ets}


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None or v == "":
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def norm_unit(u: Any) -> str | None:
    if u is None or str(u).strip() == "":
        return None
    s = str(u).strip()
    return UNITS.get(s.upper(), s.lower())


def hazard_of(code: str, type_text: str) -> str:
    if code == "W":
        return "wind" if "LANDSPOUT" in type_text.upper() else "other"
    return HAZARD.get(code, "other")


def flags_of(remark: str, code: str, county: str) -> list[str]:
    r = remark.lower()
    out = [k for k, rx in _FLAG_RES.items() if k != "injury" and rx.search(r)]
    if _FLAG_RES["injury"].search(_NEGATED_INJURY.sub(" ", r)):
        out.append("injury")
    if code == "M" or _MARINE_ZONE_RE.match(county or ""):
        out.append("marine")
    if _CORRECTION_RE.match(r):
        out.append("correction")
    order = ["power_lines", "road_blocked", "road_water", "injury", "county_wide", "marine", "correction"]
    return sorted(set(out), key=order.index)


def remark_gust_mph(remark: str) -> float | None:
    """Largest gust written in a remark ('83 mph wind gust', 'gusted to 86 knots'), in mph.

    Only meaningful for wind reports (``normalize`` calls it for hazard 'wind' only): a flood
    report's 'speed limit 45 mph signs under water' is not a gust."""
    best = None
    for m in _GUST_RE.finditer(remark.lower()):
        v = float(m.group(1))
        if m.group(2).startswith("k"):
            v = float(round(v * KT_TO_MPH))
        best = v if best is None else max(best, v)
    return best


def issued_at(product_id: Any) -> str | None:
    """'202405110845-KTAE-NWUS52-LSRTAE' -> '2024-05-11T08:45:00Z' (the leading digits are UTC)."""
    m = _PRODUCT_TIME_RE.match(str(product_id or ""))
    if not m:
        return None
    try:
        return iso(datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=timezone.utc))
    except ValueError:
        return None


def content_key(p: dict) -> str:
    return "|".join(str(p.get(k)) for k in ("wfo", "valid", "type", "lat", "lon", "magnitude", "city", "remark"))


def report_id(p: dict) -> str:
    return hashlib.sha1(content_key(p).encode("utf-8")).hexdigest()[:16]


def _latlon(f: dict, p: dict) -> tuple[float | None, float | None]:
    lat, lon = _num(p.get("lat")), _num(p.get("lon"))
    if lat is None or lon is None:
        g = f.get("geometry") or {}
        c = g.get("coordinates") if isinstance(g, dict) else None
        if isinstance(c, (list, tuple)) and len(c) >= 2:
            lon, lat = _num(c[0]), _num(c[1])
    if lat is None or lon is None or not (-90 <= lat <= 90 and -180 <= lon <= 180):
        return None, None
    return lat, lon


def normalize(p: dict, lat: float, lon: float, ctx: Context) -> dict:
    code = str(p.get("type") or "")
    type_text = str(p.get("typetext") or "")
    remark = p.get("remark") or ""
    county = p.get("county") or ""
    clat, clon = config.CENTER
    g = ctx.grid
    w, s, e, n = g.bbox
    t = parse_time(p.get("valid"))
    cell = h3.latlng_to_cell(lat, lon, g.res)
    mag = _num(p.get("magf")) if "magf" in p else _num(p.get("magnitude"))
    hazard = hazard_of(code, type_text)
    return {
        "id": report_id(p),
        "time": iso(t),
        "issued_at": issued_at(p.get("product_id")),
        "type_code": code,
        "type_text": type_text,
        "hazard": hazard,
        "magnitude": mag,
        "unit": norm_unit(p.get("unit")),
        "qualifier": p.get("qualifier") or None,
        "city": p.get("city"),
        "county": p.get("county"),
        "state": p.get("state") or p.get("st"),
        "remark": remark,
        "source": p.get("source"),
        "reported_by": p.get("source"),
        "lat": lat,
        "lon": lon,
        "flags": flags_of(remark, code, county),
        "wfo": p.get("wfo"),
        "product_id": p.get("product_id"),
        "remark_gust_mph": remark_gust_mph(remark) if hazard == "wind" else None,
        "distance_km": round(great_circle_km(clat, clon, lat, lon), 2),
        "in_box": bool(w <= lon <= e and s <= lat <= n),
        "h3": cell if cell in g.by_id else None,
        "precision_km": PRECISION_KM,
        "age_h": None if t is None else round((ctx.now - t).total_seconds() / 3600, 2),
    }


class IemLsr(Source):
    name = "iem_lsr"
    title = "IEM local storm reports (NWS)"
    url = URL
    poll_seconds = 300
    primary_for = ()
    modifies = ()
    kind = "context"

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        r = await client.get(URL, params=request_params(ctx))
        host = r.request.url.host
        if r.status_code >= 400:
            m = re.search(r"'msg': \"([^\"]{1,160})\"|'msg': '([^']{1,160})'", r.text or "")
            detail = (m.group(1) or m.group(2)) if m else (r.text or "")[:120].replace("\n", " ")
            raise SourceError(f"HTTP {r.status_code} from {host}" + (f": {detail}" if detail else ""))
        try:
            return r.json()
        except ValueError:
            head = (r.text or "")[:80].replace("\n", " ")
            raise SourceError(f"not JSON from {host}: {head!r}") from None

    def parse(self, raw: Any, ctx: Context) -> dict:
        if isinstance(raw, str):
            raise SourceError(f"expected GeoJSON, got text: {raw[:80]!r}")
        if not isinstance(raw, dict):
            raise SourceError(f"expected a GeoJSON FeatureCollection, got {type(raw).__name__}")
        if "error" in raw or "detail" in raw:
            raise SourceError(f"IEM error: {str(raw.get('error') or raw.get('detail'))[:120]}")
        feats = raw.get("features")
        if raw.get("type") != "FeatureCollection" or not isinstance(feats, list):
            raise SourceError("expected a GeoJSON FeatureCollection with a features list")
        reports, seen = [], set()
        other_wfo = dupes = far = 0
        for f in feats:
            if not isinstance(f, dict) or not isinstance(f.get("properties"), dict):
                continue
            p = f["properties"]
            if str(p.get("wfo") or "").upper() != WFO:
                other_wfo += 1
                continue
            key = content_key(p)
            if key in seen:
                dupes += 1
                continue
            seen.add(key)
            lat, lon = _latlon(f, p)
            if lat is None:
                continue
            rep = normalize(p, lat, lon, ctx)
            if rep["distance_km"] > RADIUS_KM:
                far += 1
                continue
            reports.append(rep)
        reports.sort(key=lambda r: (r["time"] or "", r["id"]), reverse=True)
        return {"reports": reports, "count": len(reports), "in_box": sum(r["in_box"] for r in reports),
                "received": len(feats), "other_wfo": other_wfo, "duplicates": dupes,
                "outside_radius": far, "radius_km": RADIUS_KM, "window_h": WINDOW_H,
                "window": dict(zip(("sts", "ets"), window(ctx.now)))}


def make() -> Source:
    return IemLsr()
