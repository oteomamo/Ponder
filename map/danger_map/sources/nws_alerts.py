"""NWS active alerts for Florida (api.weather.gov): the primary source for the alerts sub-score.

Request: ``GET https://api.weather.gov/alerts/active?area=FL&status=actual``
with ``Accept: application/geo+json``; the User-Agent NWS requires comes from ``make_client()``. One call,
no pagination, about 50 KB.

Raw payload: the GeoJSON FeatureCollection exactly as sent (replay fixtures store the same envelope).

Normalized value::

    {"alerts": [{"id", "event", "status", "message_type", "severity", "urgency", "certainty",
                 "sent", "effective", "onset", "expires", "ends", "in_effect_until", "headline",
                 "nws_headline", "area_desc", "sender_name", "response", "geometry", "geometry_invalid",
                 "same", "ugc", "vtec", "vtec_actions", "ended", "emergency", "damage_threat", "url"}],
     "updated": ISO UTC or null, "skipped": int}

Every feature is kept (Test, Exercise, Cancel and ended messages included): the scorer decides which
ones count. Quirks handled here:

* NWS writes times with the issuing office's local offset (``-04:00`` in a Florida September); they are
  converted to UTC ``YYYY-MM-DDTHH:MM:SSZ``. A time without an offset (never seen) is read as
  America/New_York, Leon County's zone.
* ``ended`` is true when every VTEC action is CAN, EXP or UPG: "this warning will expire / has been
  cancelled / was upgraded" messages stay in /alerts/active until their end time. No VTEC: false.
* ``emergency`` (Flash Flood / Tornado Emergency, which NWS issues as an ordinary warning event): a
  ``CATASTROPHIC`` tornadoDamageThreat or flashFloodDamageThreat tag, or
  ``/\\b(TORNADO|FLASH\\s+FLOOD)\\s+EMERGENCY\\b/i`` in NWSheadline + headline + description. It is
  only judged on messages not ended by VTEC.
* ``geometry`` is the alert polygon or null. A self-intersecting polygon is repaired with
  ``make_valid`` (``geometry_repaired`` = true) so no part of the warned area is lost. A geometry with no
  polygon area left (unreadable, a point or line, zero area) is dropped (``geometry_invalid`` = true), so
  the alert falls back to zone matching on SAME/UGC: for an alert naming Leon that over-warns the box
  rather than silently covering no cell.

Fetching retries a transient failure (connection error, timeout, HTTP 429 / 5xx) twice, 1 s and 3 s
apart: the engine marks a source stale as soon as one fetch fails and tries again only on the next
tick, so a single CDN hiccup would otherwise drop every alert floor (Hurricane / Tornado Warning) for
a whole recompute interval.
"""
from __future__ import annotations

import asyncio
import json
import re
from datetime import timedelta, timezone
from typing import Any

import httpx
import shapely
from shapely.geometry import shape
from shapely.ops import unary_union
from shapely.validation import make_valid

from .base import Context, Source, SourceError, get_json, iso_time

try:
    from zoneinfo import ZoneInfo
    LOCAL_TZ = ZoneInfo("America/New_York")
except Exception:  # noqa: BLE001
    LOCAL_TZ = timezone(timedelta(hours=-5))

URL = "https://api.weather.gov/alerts/active"
PARAMS = {"area": "FL", "status": "actual"}
HEADERS = {"Accept": "application/geo+json"}
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})
RETRY_DELAYS_S = (1.0, 3.0)
ATTEMPT_TIMEOUT_S = 10.0

VTEC_RE = re.compile(r"([OTEX])\.(NEW|CON|EXT|EXA|EXB|UPG|CAN|EXP|COR|ROU)\.(\w{4})\.(\w\w)\.(\w)\.(\d{4})\."
                     r"(\d{6}T\d{4}Z)-(\d{6}T\d{4}Z)")
ENDING_ACTIONS = frozenset({"CAN", "EXP", "UPG"})
EMERGENCY_RE = re.compile(r"\b(TORNADO|FLASH\s+FLOOD)\s+EMERGENCY\b", re.IGNORECASE)
EMERGENCY_TAGS = ("tornadoDamageThreat", "flashFloodDamageThreat")
THREAT_TAGS = ("tornadoDamageThreat", "flashFloodDamageThreat", "thunderstormDamageThreat")
THREAT_LEVELS = ("CONSIDERABLE", "DESTRUCTIVE", "CATASTROPHIC")
TIME_FIELDS = ("sent", "effective", "onset", "expires", "ends")


def _strs(v: Any) -> list[str]:
    """A parameters / geocode value (a list of strings in the API) -> list[str]."""
    if v is None:
        return []
    if isinstance(v, str):
        return [v]
    if isinstance(v, (list, tuple)):
        return [str(x) for x in v if x is not None]
    return [str(v)]


def _text(v: Any) -> str | None:
    return v if isinstance(v, str) and v.strip() else None


def utc(v: Any) -> str | None:
    """NWS time (local offset) -> 'YYYY-MM-DDTHH:MM:SSZ', or None."""
    return iso_time(v, LOCAL_TZ)


def vtec_actions(vtec: list[str]) -> list[str]:
    """The action code (NEW, CON, EXP, CAN, UPG, ...) of each P-VTEC string that parses."""
    out = []
    for s in vtec:
        m = VTEC_RE.search(s)
        if m:
            out.append(m.group(2))
    return out


def is_ended(actions: list[str]) -> bool:
    """True when every VTEC action ends the event (CAN, EXP, UPG); False with no VTEC."""
    return bool(actions) and all(a in ENDING_ACTIONS for a in actions)


def is_emergency(props: dict, prm: dict) -> bool:
    """Flash Flood / Tornado Emergency: a CATASTROPHIC damage tag, or the words in the headlines/text."""
    tags = {s.strip().upper() for k in EMERGENCY_TAGS for s in _strs(prm.get(k))}
    if "CATASTROPHIC" in tags:
        return True
    text = "\n".join(_strs(prm.get("NWSheadline")) + [str(props.get("headline") or ""),
                                                      str(props.get("description") or "")])
    return bool(EMERGENCY_RE.search(text))


def damage_threat(prm: dict) -> str | None:
    """The strongest IBW damage-threat tag (CONSIDERABLE < DESTRUCTIVE < CATASTROPHIC), or None."""
    best = -1
    for k in THREAT_TAGS:
        for s in _strs(prm.get(k)):
            u = s.strip().upper()
            if u in THREAT_LEVELS:
                best = max(best, THREAT_LEVELS.index(u))
    return THREAT_LEVELS[best] if best >= 0 else None


def _polygons(s) -> list:
    """The polygon parts (positive area) of a shapely geometry, collections flattened."""
    if s is None or s.is_empty:
        return []
    if s.geom_type == "Polygon":
        return [s] if s.area > 0 else []
    if s.geom_type in ("MultiPolygon", "GeometryCollection"):
        return [p for part in s.geoms for p in _polygons(part)]
    return []


def _geometry(g: Any) -> tuple[dict | None, bool, bool]:
    """(Polygon/MultiPolygon dict or None, unusable: present but no polygon area, repaired).

    A valid Polygon/MultiPolygon is passed through untouched. An invalid one (self-intersecting ring)
    is repaired with make_valid, which keeps every lobe; the scorer's own buffer(0) repair can drop
    half of a bow-tie. Points, lines and zero-area rings are unusable: the alert then falls back to
    zone matching instead of covering no cell.
    """
    if g is None:
        return None, False, False
    if not isinstance(g, dict):
        return None, True, False
    try:
        s = shape(g)
    except Exception:  # noqa: BLE001
        return None, True, False
    if g.get("type") in ("Polygon", "MultiPolygon") and s.is_valid and not s.is_empty and s.area > 0:
        return g, False, False
    polys = _polygons(s if s.is_valid else make_valid(s))
    if not polys:
        return None, True, False
    return json.loads(shapely.to_geojson(unary_union(polys))), False, True


def normalize(feature: Any) -> dict | None:
    """One GeoJSON alert feature -> the normalized alert dict (None when it has no properties)."""
    if not isinstance(feature, dict):
        return None
    p = feature.get("properties")
    if not isinstance(p, dict):
        return None
    prm = p.get("parameters") if isinstance(p.get("parameters"), dict) else {}
    geocode = p.get("geocode") if isinstance(p.get("geocode"), dict) else {}
    vtec = _strs(prm.get("VTEC"))
    actions = vtec_actions(vtec)
    ended = is_ended(actions)
    nws_headline = next((s for s in _strs(prm.get("NWSheadline")) if s.strip()), None)
    times = {k: utc(p.get(k)) for k in TIME_FIELDS}
    geometry, geometry_invalid, geometry_repaired = _geometry(feature.get("geometry"))
    url = p.get("@id") or feature.get("id")
    return {
        "id": p.get("id") or url,
        "event": p.get("event"),
        "status": p.get("status"),
        "message_type": p.get("messageType"),
        "severity": p.get("severity"),
        "urgency": p.get("urgency"),
        "certainty": p.get("certainty"),
        **times,
        "in_effect_until": times["ends"] or times["expires"],
        "headline": _text(p.get("headline")) or nws_headline or p.get("event"),
        "nws_headline": nws_headline,
        "area_desc": p.get("areaDesc"),
        "sender_name": p.get("senderName"),
        "response": p.get("response"),
        "geometry": geometry,
        "geometry_invalid": geometry_invalid,
        "geometry_repaired": geometry_repaired,
        "same": _strs(geocode.get("SAME")),
        "ugc": _strs(geocode.get("UGC")),
        "vtec": vtec,
        "vtec_actions": actions,
        "ended": ended,
        "emergency": (not ended) and is_emergency(p, prm),
        "damage_threat": damage_threat(prm),
        "url": url,
    }


class NwsAlerts(Source):
    name = "nws_alerts"
    title = "NWS active alerts"
    url = "https://api.weather.gov/alerts/active?area=FL&status=actual"
    poll_seconds = 300
    primary_for = ("alerts",)
    modifies = ()
    kind = "live"

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        return await get_json(client, URL, params=dict(PARAMS), headers=dict(HEADERS))

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict):
            raise SourceError(f"expected a GeoJSON FeatureCollection, got {type(raw).__name__}")
        if "features" not in raw:
            if any(k in raw for k in ("status", "title", "detail")):
                raise SourceError(f"NWS error body: {raw.get('status')} {raw.get('title')}: "
                                  f"{str(raw.get('detail'))[:120]}")
            raise SourceError("expected a GeoJSON FeatureCollection: no 'features' key")
        feats = raw["features"]
        if not isinstance(feats, list):
            raise SourceError(f"'features' is {type(feats).__name__}, expected a list")
        alerts, skipped = [], 0
        for f in feats:
            a = normalize(f)
            if a is None:
                skipped += 1
            else:
                alerts.append(a)
        return {"alerts": alerts, "updated": utc(raw.get("updated")), "skipped": skipped}


def make() -> Source:
    return NwsAlerts()
