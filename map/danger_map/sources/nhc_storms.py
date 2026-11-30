"""NHC active tropical cyclones (context layer: shown on the map, never scored).

One static file, ``https://www.nhc.noaa.gov/CurrentStorms.json``, rewritten every few minutes while
storms are active and ``{"activeStorms": []}`` when none are.

Quirks handled (the live and archived files differ from NHC's 2019 PDF):
* ``intensity`` (kt) and ``pressure`` (mb) are strings; numbers are accepted too.
* ``movementSpeed`` is mph, not kt; ``movementDir`` is the direction the storm moves toward.
* coordinates are ``latitudeNumeric`` / ``longitudeNumeric`` (west negative); the PDF's
  ``latitude_numeric`` / ``longitude_numeric`` and the text form ``"29.9N"`` / ``"83.9W"`` are fallbacks.
* ``lastUpdate`` is ISO UTC with milliseconds (``2024-09-27T03:00:00.000Z``).
* the file is basin-wide: Atlantic storms (id ``al..``) are kept; eastern / central Pacific ones
  only within 1500 km of the box centre.

Raw payload: the file as served. Normalized value:
    {"storms": [{"id", "name", "classification", "intensity_kt", "pressure_mb", "lat", "lon",
                 "movement_dir", "movement_speed_mph", "movement_speed_kt", "last_update",
                 "advisory_url", "distance_km", ...extras}], "count", "nearest_km"}
sorted nearest first.
"""
from __future__ import annotations

import math
import re
from typing import Any

import httpx

from .. import config
from .base import Context, Source, SourceError, get_json, iso_time

URL = "https://www.nhc.noaa.gov/CurrentStorms.json"
MPH_TO_KT = 0.868976
KT_TO_MPH = 1.150779
PACIFIC_MAX_KM = 1500.0
EARTH_RADIUS_KM = 6371.0088

CLASSIFICATIONS = {
    "TD": "Tropical Depression",
    "STD": "Subtropical Depression",
    "TS": "Tropical Storm",
    "STS": "Subtropical Storm",
    "HU": "Hurricane",
    "PTC": "Post-Tropical Cyclone",
    "PC": "Potential Tropical Cyclone",
    "TY": "Typhoon",
}
BASINS = {"al": "atlantic", "ep": "eastern_pacific", "cp": "central_pacific"}
_COMPASS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
            "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
_HEMI_RE = re.compile(r"^\s*(-?\d+(?:\.\d+)?)\s*([NSEWnsew])?\s*$")


def great_circle_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(a)))


def bearing_deg(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Initial bearing from point 1 to point 2, degrees from true north."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dl = math.radians(lon2 - lon1)
    x = math.sin(dl) * math.cos(p2)
    y = math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl)
    return (math.degrees(math.atan2(x, y)) + 360.0) % 360.0


def compass(deg: float | None) -> str | None:
    if deg is None:
        return None
    return _COMPASS[int((deg % 360) / 22.5 + 0.5) % 16]


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(str(v).strip()) if isinstance(v, str) else float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def _int(v: Any) -> int | None:
    x = _num(v)
    return None if x is None else int(round(x))


def kt_to_mph_nhc(kt: int | None) -> int | None:
    """Knots -> mph the way NHC writes it in the public advisory: nearest 5 mph.

    Helene advisory 16: JSON intensity "60" kt, TCPAT4 "MAXIMUM
    SUSTAINED WINDS...70 MPH" (60 kt is 69.05 mph). 120 kt -> 140 mph, 100 kt -> 115 mph."""
    if kt is None:
        return None
    return int(math.floor(kt * KT_TO_MPH / 5.0 + 0.5) * 5)


def parse_coord(numeric: Any, text: Any) -> float | None:
    """Decimal degrees from the numeric field, else from text like '29.9N' / '83.9W' (S, W negative)."""
    x = _num(numeric)
    if x is not None:
        return x
    if not isinstance(text, str):
        return _num(text)
    m = _HEMI_RE.match(text)
    if not m:
        return None
    val = float(m.group(1))
    hemi = (m.group(2) or "").upper()
    return -abs(val) if hemi in ("S", "W") else val


def _link(s: dict, key: str, field: str) -> str | None:
    obj = s.get(key)
    return obj.get(field) if isinstance(obj, dict) and isinstance(obj.get(field), str) else None


def normalize_storm(s: dict) -> dict:
    sid = str(s.get("id") or "").strip()
    lat = parse_coord(s.get("latitudeNumeric", s.get("latitude_numeric")), s.get("latitude"))
    lon = parse_coord(s.get("longitudeNumeric", s.get("longitude_numeric")), s.get("longitude"))
    if lat is not None and not -90 <= lat <= 90:
        lat = None
    if lon is not None and not -180 <= lon <= 180:
        lon = None
    clat, clon = config.CENTER
    dist = brg = None
    if lat is not None and lon is not None:
        dist = round(great_circle_km(clat, clon, lat, lon), 1)
        brg = bearing_deg(clat, clon, lat, lon)
    kt = _int(s.get("intensity"))
    mph = _num(s.get("movementSpeed"))
    cls = str(s.get("classification") or "").strip().upper() or None
    return {
        "id": sid or None,
        "name": s.get("name"),
        "classification": cls,
        "classification_text": CLASSIFICATIONS.get(cls or ""),
        "intensity_kt": kt,
        "intensity_mph": kt_to_mph_nhc(kt),
        "pressure_mb": _int(s.get("pressure")),
        "lat": lat,
        "lon": lon,
        "movement_dir": _int(s.get("movementDir")),
        "movement_dir_text": compass(_num(s.get("movementDir"))),
        "movement_speed_mph": None if mph is None else (int(mph) if mph == int(mph) else mph),
        "movement_speed_kt": None if mph is None else round(mph * MPH_TO_KT, 1),
        "last_update": iso_time(s.get("lastUpdate")),
        "advisory_url": _link(s, "publicAdvisory", "url"),
        "adv_num": _link(s, "publicAdvisory", "advNum"),
        "bin_number": s.get("binNumber"),
        "basin": BASINS.get(sid[:2].lower()),
        "cone_kmz": _link(s, "trackCone", "kmzFile"),
        "watches_warnings_kmz": _link(s, "windWatchesWarnings", "kmzFile"),
        "surge_kml": _link(s, "stormSurgeWatchWarningGIS", "kmlFile"),
        "distance_km": dist,
        "direction_from_center": compass(brg),
    }


def keep(storm: dict) -> bool:
    """Atlantic storms always; any other basin (or no id) only within PACIFIC_MAX_KM."""
    if storm["basin"] == "atlantic":
        return True
    d = storm["distance_km"]
    return d is not None and d <= PACIFIC_MAX_KM


class NhcStorms(Source):
    name = "nhc_storms"
    title = "NHC active tropical cyclones"
    url = URL
    poll_seconds = 300
    primary_for = ()
    modifies = ()
    kind = "context"

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        return await get_json(client, URL)

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict):
            raise SourceError(f"expected a JSON object with activeStorms, got {type(raw).__name__}")
        if "error" in raw:
            raise SourceError(f"NHC error: {str(raw['error'])[:120]}")
        storms = raw.get("activeStorms")
        if not isinstance(storms, list):
            raise SourceError("expected {'activeStorms': [...]}")
        out = [st for st in (normalize_storm(s) for s in storms if isinstance(s, dict)) if keep(st)]
        out.sort(key=lambda st: (st["distance_km"] is None, st["distance_km"] or 0.0, st["id"] or ""))
        dists = [st["distance_km"] for st in out if st["distance_km"] is not None]
        return {"storms": out, "count": len(out), "nearest_km": min(dists) if dists else None,
                "received": len(storms)}


def make() -> Source:
    return NhcStorms()
