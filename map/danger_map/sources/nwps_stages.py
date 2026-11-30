"""NOAA National Water Prediction Service (NWPS): gauge stage and flood category (flood modifier).

Two kinds of request:

* every poll, ``GET /nwps/v1/gauges?bbox.xmin=..&bbox.ymin=..&bbox.xmax=..&bbox.ymax=..&srid=EPSG_4326``
  for the box widened by 5 km. One unpaged list that carries each gauge's latest observed stage,
  time and flood category, but no thresholds. Keep the box small: large boxes time out at 30 s.
* ``GET /nwps/v1/gauges/{lid}`` for the gauges within 3 km of the box (LEPF1, LNTF1, ORAF1 and
  MNRF1 today). The detail gives the flood-stage thresholds, ``usgsId`` and the ``inService`` flag.
  Details are cached in the instance for 24 h (thresholds rarely change) and refreshed early when a
  cached detail says "out of service" but the list shows the gauge reporting again.

Raw payload (live and fixtures alike)::

    {"list": <the /gauges body>, "details": {lid: <the /gauges/{lid} body>},
     "detail_errors": {lid: message}}          # only when a detail request failed; a detail kept
                                               # for such a lid is an old cached copy (thresholds only)

Normalized value: ``{"gauges": [...]}``. Quirks handled here: ``-999`` means
a missing stage or flow and ``-9999`` an undefined threshold; ``"0001-01-01T00:00:00Z"`` means no
observation; ``primaryUnit`` is ``kcfs`` at flow-primary gauges (the stage is then in
``secondary``) and ``""`` when nothing is reported; times are already UTC. Stages are elevations
(NAVD88 at most Tallahassee gauges), not depths: compare a stage only with its own gauge's thresholds.

The scorer floors flood for minor / moderate / major gauges that are in service and observed no
more than 3 h before the data clock (config.GAUGE_*). ``flood_category`` is already ``unknown`` here
when the gauge is out of service or its observation is not current at parse time; the scorer
checks ``in_service`` and ``observed_time`` again at its own clock.
"""
from __future__ import annotations

import asyncio
import math
import re
from datetime import datetime
from typing import Any, Callable

import httpx
from shapely.geometry import Point

from .. import config
from ..grid import Grid
from .base import Context, Source, SourceError, get_json, iso, parse_time, utcnow

BASE = "https://api.water.noaa.gov/nwps/v1"
LIST_URL = f"{BASE}/gauges"
LIST_MARGIN_M = 5000.0
NEAR_KM = 3.0
DETAIL_TTL_S = 24 * 3600
DETAIL_TIMEOUT_S = 10.0
MAX_DETAILS = 12
OBS_MAX_AGE_S = config.GAUGE_MAX_OBS_AGE_S

THRESHOLD_KEYS = ("action", "minor", "moderate", "major")
PASS_THROUGH = {"action", "minor", "moderate", "major"}
RANK = {"no_flooding": 0, "action": 1, "minor": 2, "moderate": 3, "major": 4}
_LID_RE = re.compile(r"^[A-Z0-9]{3,8}$")


def _dict(v: Any) -> dict:
    """A nested block, or {} when it is missing or not an object (one bad entry must not fail the poll)."""
    return v if isinstance(v, dict) else {}


def _num(v: Any) -> float | None:
    """Number or None; NWPS sentinels (-999 missing, -9999 undefined) are None."""
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x) or x <= -999:
        return None
    return x


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(a)))


def box_distance_km(grid: Grid, lat: float, lon: float) -> float:
    """Distance from a point to the box (0 inside), in km, in the grid's local metres."""
    box = grid.proj.to_local(grid.box_shape())
    return box.distance(Point(*grid.proj.xy(lon, lat))) / 1000.0


def relevance(grid: Grid, lat: float, lon: float) -> str:
    d = box_distance_km(grid, lat, lon)
    return "in_box" if d <= 0.0 else "near" if d < NEAR_KM else "context"


def observed_stage(obs: dict) -> float | None:
    """The observed stage in feet: `primary` when it is in ft, else `secondary` (flow-primary gauges)."""
    if str(obs.get("primaryUnit") or "").lower() == "ft":
        return _num(obs.get("primary"))
    if str(obs.get("secondaryUnit") or "").lower() == "ft":
        return _num(obs.get("secondary"))
    return None


def observed_time(obs: dict) -> datetime | None:
    t = parse_time(obs.get("validTime"))
    return None if t is None or t.year < 1900 else t


def thresholds(detail: dict | None) -> dict[str, float | None]:
    """Flood-stage thresholds in ft from a gauge detail; undefined (-9999) or unknown -> None."""
    out: dict[str, float | None] = {k: None for k in THRESHOLD_KEYS}
    flood = (detail or {}).get("flood")
    if not isinstance(flood, dict):
        return out
    if str(flood.get("stageUnits") or "ft").lower() != "ft":
        return out
    cats = flood.get("categories") or {}
    if not isinstance(cats, dict):
        return out
    for k in THRESHOLD_KEYS:
        c = cats.get(k)
        out[k] = _num(c.get("stage")) if isinstance(c, dict) else None
    return out


def category_from_stage(stage: float | None, thr: dict[str, float | None]) -> str | None:
    """Highest defined threshold the stage reaches (stage >= threshold), 'no_flooding' below all
    of them, or None when there is no stage or no threshold."""
    if stage is None or all(v is None for v in thr.values()):
        return None
    cat = "no_flooding"
    for k in THRESHOLD_KEYS:
        if thr[k] is not None and stage >= thr[k]:
            cat = k
    return cat


def is_in_service(raw_category: str, detail: dict | None) -> bool:
    if raw_category == "out_of_service":
        return False
    svc = (detail or {}).get("inService")
    return not (isinstance(svc, dict) and svc.get("enabled") is False)


def classify(raw_category: str, stage: float | None, thr: dict[str, float | None],
             obs: datetime | None, in_service: bool, now: datetime) -> tuple[str, str | None]:
    """(flood_category, note). Out of service, no current observation or a stale one give unknown;
    otherwise the feed's category, replaced by the stage's own when that is higher or the feed's is not_defined."""
    raw = (raw_category or "").strip().lower()
    if not in_service:
        return "unknown", "out of service"
    if raw == "obs_not_current" or obs is None:
        return "unknown", "no current observation"
    if (now - obs).total_seconds() > OBS_MAX_AGE_S:
        return "unknown", f"observation more than {OBS_MAX_AGE_S // 3600} h old"
    if raw in PASS_THROUGH:
        cat = raw
    elif raw in ("no_flooding", "low_threshold"):
        cat = "no_flooding"
    elif raw == "not_defined":
        cat = "not_defined"
    else:
        return "unknown", f"unrecognized category {raw_category!r}" if raw else "no category"
    computed = category_from_stage(stage, thr)
    if computed is not None and computed != cat:
        if cat == "not_defined" or RANK[computed] > RANK.get(cat, -1):
            why = (f"stage {stage:g} ft is below every flood threshold" if computed == "no_flooding"
                   else f"stage {stage:g} ft reaches the {computed} threshold")
            return computed, f"{why}; feed said {raw}"
    return cat, None


def _error_body(d: Any) -> str | None:
    """gRPC-gateway style error body ({"code": 5, "message": "..."}) -> its message."""
    if isinstance(d, dict) and "code" in d and "message" in d and "gauges" not in d and "lid" not in d:
        return str(d.get("message"))[:160]
    return None


def check_list(lst: Any) -> dict:
    msg = _error_body(lst)
    if msg is not None:
        raise SourceError(f"NWPS error: {msg}")
    if not isinstance(lst, dict) or not isinstance(lst.get("gauges"), list):
        raise SourceError("expected the NWPS gauge list {'gauges': [...]}")
    return lst


def near_gauges(lst: dict, grid: Grid) -> list[tuple[str, str]]:
    """(lid, raw observed category) for gauges within NEAR_KM of the box, nearest first."""
    out = []
    for g in lst.get("gauges") or []:
        if not isinstance(g, dict):
            continue
        lid = str(g.get("lid") or "")
        la, lo = _num(g.get("latitude")), _num(g.get("longitude"))
        if not _LID_RE.match(lid) or la is None or lo is None:
            continue
        d = box_distance_km(grid, la, lo)
        if d < NEAR_KM:
            cat = str(_dict(_dict(g.get("status")).get("observed")).get("floodCategory") or "")
            out.append((d, lid, cat))
    out.sort()
    return [(lid, cat) for _, lid, cat in out[:MAX_DETAILS]]


def _reporting_again(detail: dict, list_category: str) -> bool:
    """A cached detail says out of service, but the list now shows the gauge reporting."""
    svc = detail.get("inService")
    out = isinstance(svc, dict) and svc.get("enabled") is False
    return out and list_category.lower() not in ("out_of_service", "")


def _error_text(e: BaseException) -> str:
    if isinstance(e, asyncio.TimeoutError):
        return f"timed out after {DETAIL_TIMEOUT_S:.0f} s"
    if isinstance(e, httpx.HTTPError) and not str(e):
        return type(e).__name__
    return str(e)[:160] or type(e).__name__


class NwpsStages(Source):
    name = "nwps_stages"
    title = "NOAA NWPS gauge flood stages"
    url = LIST_URL
    poll_seconds = 900
    modifies = ("flood",)
    kind = "live"
    timeout_s = 35.0

    def __init__(self, clock: Callable[[], datetime] = utcnow):
        self.clock = clock
        self._details: dict[str, tuple[datetime, dict]] = {}

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        w, s, e, n = ctx.grid.bbox_with_margin(LIST_MARGIN_M)
        params = {"bbox.xmin": f"{w:.4f}", "bbox.ymin": f"{s:.4f}", "bbox.xmax": f"{e:.4f}",
                  "bbox.ymax": f"{n:.4f}", "srid": "EPSG_4326"}
        lst = check_list(await get_json(client, LIST_URL, params=params))

        now = self.clock()
        details: dict[str, dict] = {}
        todo: list[str] = []
        for lid, cat in near_gauges(lst, ctx.grid):
            hit = self._details.get(lid)
            if hit and (now - hit[0]).total_seconds() < DETAIL_TTL_S and not _reporting_again(hit[1], cat):
                details[lid] = hit[1]
            else:
                todo.append(lid)
        errors: dict[str, str] = {}
        results = await asyncio.gather(*(self._detail(client, lid) for lid in todo))
        for lid, (body, err) in zip(todo, results):
            if body is not None:
                self._details[lid] = (now, body)
                details[lid] = body
            else:
                errors[lid] = err or "no detail"
                if lid in self._details:
                    details[lid] = self._details[lid][1]
        raw: dict[str, Any] = {"list": lst, "details": details}
        if errors:
            raw["detail_errors"] = errors
        return raw

    async def _detail(self, client: httpx.AsyncClient, lid: str) -> tuple[dict | None, str | None]:
        """One gauge detail -> (body, None) or (None, error). A failed detail never fails the poll."""
        try:
            d = await asyncio.wait_for(get_json(client, f"{LIST_URL}/{lid}"), timeout=DETAIL_TIMEOUT_S)
        except (SourceError, httpx.HTTPError, asyncio.TimeoutError) as e:
            return None, _error_text(e)
        msg = _error_body(d)
        if msg is not None:
            return None, f"NWPS error: {msg}"
        if not isinstance(d, dict) or not isinstance(d.get("flood"), dict):
            return None, "detail without a 'flood' section"
        return d, None

    def parse(self, raw: Any, ctx: Context) -> dict:
        if isinstance(raw, str):
            raise SourceError(f"expected JSON, got text: {raw[:60]!r}")
        if not isinstance(raw, dict):
            raise SourceError(f"expected a dict, got {type(raw).__name__}")
        if "list" in raw:
            lst, details = raw["list"], raw.get("details") or {}
        elif "gauges" in raw or _error_body(raw) is not None:
            lst, details = raw, {}
        else:
            raise SourceError("expected {'list': {'gauges': [...]}, 'details': {...}}")
        lst = check_list(lst)
        if not isinstance(details, dict):
            raise SourceError("'details' must map lid -> gauge detail")

        now, grid = ctx.now, ctx.grid
        clat, clon = config.CENTER
        errs = raw.get("detail_errors")
        errs = errs if isinstance(errs, dict) else {}
        gauges, skipped = [], 0
        for g in lst["gauges"]:
            if not isinstance(g, dict):
                skipped += 1
                continue
            lid = str(g.get("lid") or "").strip()
            la, lo = _num(g.get("latitude")), _num(g.get("longitude"))
            if not lid or la is None or lo is None:
                skipped += 1
                continue
            obs = _dict(_dict(g.get("status")).get("observed"))
            raw_cat = str(obs.get("floodCategory") or "")
            d = details.get(lid)
            d = d if isinstance(d, dict) and _error_body(d) is None else None
            stale = d is not None and lid in errs
            thr = thresholds(d)
            in_service = is_in_service(raw_cat.lower(), None if stale else d)
            stage = observed_stage(obs) if in_service else None
            t = observed_time(obs)
            cat, note = classify(raw_cat, stage, thr, t, in_service, now)
            svc = d.get("inService") if d and not stale else None
            gauges.append({
                "lid": lid,
                "usgs_id": str(d["usgsId"]) if d and d.get("usgsId") else None,
                "name": g.get("name") or lid,
                "lat": la,
                "lon": lo,
                "in_service": in_service,
                "service_message": (svc.get("message") or None) if isinstance(svc, dict) else None,
                "observed_stage_ft": stage,
                "observed_time": iso(t),
                "age_min": None if t is None else int((now - t).total_seconds() // 60),
                "flood_category": cat,
                "flood_category_raw": raw_cat or None,
                "category_note": note,
                "thresholds_ft": thr,
                "thresholds_known": d is not None,
                "detail_stale": stale,
                "shef": _dict(g.get("pedts")).get("observed") or None,
                "distance_km": round(haversine_km(clat, clon, la, lo), 2),
                "box_distance_km": round(box_distance_km(grid, la, lo), 2),
                "relevance": relevance(grid, la, lo),
            })
        gauges.sort(key=lambda x: (x["distance_km"], x["lid"]))
        value: dict[str, Any] = {
            "gauges": gauges,
            "in_flood": [x["lid"] for x in gauges if x["flood_category"] in ("minor", "moderate", "major")],
            "near_flood": [x["lid"] for x in gauges if x["flood_category"] == "action"],
        }
        if skipped:
            value["skipped"] = skipped
        if errs:
            value["detail_errors"] = {str(k): str(v)[:160] for k, v in errs.items()}
        if isinstance(raw.get("note"), str):
            value["note"] = raw["note"]
        return value


def make() -> Source:
    return NwpsStages()
