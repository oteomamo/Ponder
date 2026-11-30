"""Open-Meteo forecast: wind gusts and rain at the 9 sample points (primary for wind and flood).

One GET to api.open-meteo.com/v1/forecast with the points of ``grid.sample_points`` as comma lists
(same order), current + hourly ``wind_gusts_10m,precipitation`` in mph and inch, UTC times,
``forecast_hours=8``. No model is pinned (``best_match``; HRRR is being replaced by RRFS).

Raw payload: the response body as it arrives. With 2 or more points it is a JSON array with one
object per point in request order (``location_id`` is missing on element 0, so match by index);
with one point it is a bare object; a bad request is ``{"error": true, "reason": ...}``.

The 6-hour window:
    now = current.time ("YYYY-MM-DDTHH:MM", UTC, no Z). Each hourly value is the maximum gust /
    total rain of the hour ENDING at its stamp T, so the hours that overlap [now, now + 6 h] are
    exactly the stamps with now < T < now + 7 h.
    max_gust_mph   = max(current gust, kept hourly gusts)
    max_rain_in_hr = max(kept hourly precipitation)      (hourly totals are already in/hr)
    current.precipitation is a 15-minute total, not a rate: it is kept for popups (and as
    current_rain_in_hr = 4 x that), never compared with the hourly values.
Nulls are skipped; a point left with nothing gets null and the scorer marks its cells unavailable.
When no point has any value at all, parse raises (the feed delivered nothing; /health shows it).
Units are read from current_units / hourly_units: mph and inch as requested, the API's other
unit strings (km/h, m/s, kn, mm) are converted, an unknown one is a SourceError.

Normalized value:
    {"points": [{"lat", "lon" (requested = grid.sample_points[i]), "grid_lat", "grid_lon" (model
      cell centre the API used), "elevation_m", "current_time", "window_start", "window_end",
      "current_gust_mph", "current_precip_in" (15-min total), "current_rain_in_hr",
      "hourly": [{"time", "gust_mph", "precip_in"}] (kept window only),
      "max_gust_mph"*, "max_rain_in_hr"*}, ...],
     "model_time", "distinct_cells", "attribution"}
"""
from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import urlencode

import httpx

from .. import config
from ..grid import Grid, default_grid
from .base import Context, Source, SourceError, iso

URL = "https://api.open-meteo.com/v1/forecast"
VARIABLES = "wind_gusts_10m,precipitation"
HOUR = timedelta(hours=1)
HORIZON = timedelta(hours=config.FORECAST_HOURS)
WINDOW = HORIZON + HOUR
FORECAST_STEPS = config.FORECAST_HOURS + 2
ATTRIBUTION = "Weather data by Open-Meteo.com (CC BY 4.0)"
TO_MPH = {"mp/h": 1.0, "km/h": 1000.0 / 1609.344, "m/s": 3600.0 / 1609.344, "kn": 1852.0 / 1609.344}
TO_INCH = {"inch": 1.0, "mm": 1.0 / 25.4}


def request_params(grid: Grid) -> dict:
    pts = grid.sample_points
    return {
        "latitude": ",".join(f"{la:.5f}" for la, _ in pts),
        "longitude": ",".join(f"{lo:.5f}" for _, lo in pts),
        "current": VARIABLES,
        "hourly": VARIABLES,
        "timezone": "GMT",
        "wind_speed_unit": "mph",
        "precipitation_unit": "inch",
        "forecast_hours": str(FORECAST_STEPS),
    }


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    x = float(v)
    return None if math.isnan(x) or math.isinf(x) else x


def _time(v: Any, offset_s: int = 0) -> datetime | None:
    """'YYYY-MM-DDTHH:MM' (local to utc_offset_seconds, i.e. UTC with timezone=GMT) -> aware UTC."""
    if not isinstance(v, str) or not v.strip():
        return None
    s = v.strip()
    if s[-1] in "Zz":
        s = s[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone(timedelta(seconds=offset_s)))
        return dt.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None


def _factors(units: Any, where: str) -> tuple[float, float]:
    """A current_units / hourly_units block -> (gust factor to mph, precipitation factor to inch).

    A missing block or key means the units we asked for (mph, inch)."""
    if not isinstance(units, dict):
        return 1.0, 1.0
    out = []
    for key, table, asked in (("wind_gusts_10m", TO_MPH, "mp/h"), ("precipitation", TO_INCH, "inch")):
        u = units.get(key)
        f = 1.0 if u is None else table.get(str(u).strip())
        if f is None:
            raise SourceError(f"{where}{key} in unknown unit {str(u)[:20]!r} (asked for {asked})")
        out.append(f)
    return out[0], out[1]


def _scaled(v: Any, f: float, nd: int) -> float | None:
    """A number converted by factor f, rounded to the API's own precision when converted."""
    x = _num(v)
    return x if x is None or f == 1.0 else round(x * f, nd)


def floor_15(dt: datetime) -> datetime:
    dt = (dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt).astimezone(timezone.utc)
    return dt.replace(minute=dt.minute - dt.minute % 15, second=0, microsecond=0)


def _items(raw: Any) -> list[dict]:
    if isinstance(raw, dict):
        _check_error(raw, "")
        return [raw]
    if not isinstance(raw, list):
        raise SourceError(f"expected a JSON array of locations, got {type(raw).__name__}")
    for i, e in enumerate(raw):
        if not isinstance(e, dict):
            raise SourceError(f"location {i}: expected an object, got {type(e).__name__}")
        _check_error(e, f"location {i}: ")
    return raw


def _check_error(d: dict, where: str) -> None:
    if "error" in d and d["error"] is not False:
        reason = str(d.get("reason") or "no reason given")
        raise SourceError(f"{where}Open-Meteo error: {reason[:160]}")


def _point(i: int, e: dict, lat: float, lon: float, ctx: Context) -> dict:
    off = e.get("utc_offset_seconds")
    off = int(off) if isinstance(off, (int, float)) and not isinstance(off, bool) and abs(off) < 86400 else 0
    hr = e.get("hourly")
    if not isinstance(hr, dict) or not isinstance(hr.get("time"), list):
        raise SourceError(f"location {i}: no hourly block")
    times = hr["time"]
    cols = []
    for key in ("wind_gusts_10m", "precipitation"):
        col = hr.get(key)
        if not isinstance(col, list):
            raise SourceError(f"location {i}: hourly has no {key!r} array")
        if len(col) != len(times):
            raise SourceError(f"location {i}: hourly {key!r} has {len(col)} values for {len(times)} times")
        cols.append(col)
    hw, hp = _factors(e.get("hourly_units"), f"location {i}: hourly ")

    cur = e.get("current") if isinstance(e.get("current"), dict) else None
    cur_time = _time(cur.get("time"), off) if cur else None
    now = cur_time or floor_15(ctx.now)
    end = now + WINDOW
    hourly = []
    for ts, g, p in zip(times, *cols):
        t = _time(ts, off)
        if t is not None and now < t < end:
            hourly.append({"time": iso(t), "gust_mph": _scaled(g, hw, 1), "precip_in": _scaled(p, hp, 3)})

    cw, cp = _factors(e.get("current_units"), f"location {i}: current ") if cur else (1.0, 1.0)
    cur_gust = _scaled(cur.get("wind_gusts_10m"), cw, 1) if cur else None
    cur_precip = _scaled(cur.get("precipitation"), cp, 3) if cur else None
    gusts = [h["gust_mph"] for h in hourly if h["gust_mph"] is not None]
    if cur_gust is not None:
        gusts.append(cur_gust)
    rains = [h["precip_in"] for h in hourly if h["precip_in"] is not None]
    return {
        "lat": lat, "lon": lon,
        "grid_lat": _num(e.get("latitude")), "grid_lon": _num(e.get("longitude")),
        "elevation_m": _num(e.get("elevation")),
        "current_time": iso(cur_time),
        "window_start": iso(now), "window_end": iso(now + HORIZON),
        "current_gust_mph": cur_gust,
        "current_precip_in": cur_precip,
        "current_rain_in_hr": None if cur_precip is None else round(4 * cur_precip, 3),
        "hourly": hourly,
        "max_gust_mph": max(gusts, default=None),
        "max_rain_in_hr": max(rains, default=None),
    }


class OpenMeteo(Source):
    name = "open_meteo"
    title = "Open-Meteo forecast (gusts, rain)"
    url = URL
    poll_seconds = 900
    primary_for = ("wind", "flood")
    kind = "live"

    def __init__(self, grid: Grid | None = None):
        self.url = f"{URL}?{urlencode(request_params(grid or default_grid()))}"

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        r = await client.get(URL, params=request_params(ctx.grid))
        host = r.request.url.host
        if r.status_code >= 400:
            reason = None
            try:
                body = r.json()
                reason = body.get("reason") if isinstance(body, dict) else None
            except ValueError:
                pass
            raise SourceError(f"HTTP {r.status_code} from {host}" + (f": {str(reason)[:160]}" if reason else ""))
        try:
            return r.json()
        except ValueError:
            head = r.text[:80].replace("\n", " ")
            raise SourceError(f"not JSON from {host}: {head!r}") from None

    def parse(self, raw: Any, ctx: Context) -> dict:
        items = _items(raw)
        pts = ctx.grid.sample_points
        if len(items) != len(pts):
            raise SourceError(f"expected {len(pts)} locations, got {len(items)}")
        points = [_point(i, e, la, lo, ctx) for i, (e, (la, lo)) in enumerate(zip(items, pts))]
        if all(p["max_gust_mph"] is None and p["max_rain_in_hr"] is None for p in points):
            raise SourceError(f"no gust or rain value in the 6-h window at any of the {len(points)} points")
        model_times = [p["current_time"] for p in points if p["current_time"]]
        cells = {(p["grid_lat"], p["grid_lon"]) for p in points
                 if p["grid_lat"] is not None and p["grid_lon"] is not None}
        return {"points": points, "model_time": max(model_times, default=None),
                "distinct_cells": len(cells), "attribution": ATTRIBUTION}


def make() -> Source:
    return OpenMeteo()
