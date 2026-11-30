"""Per-cell danger score from the normalized source values.

Everything here is a pure function of (grid, data clock, fresh source values). The engine passes
only FRESH values: a source that is stale is simply absent, so a stale value can never be used
as current. Each sub-score is 0-10 or None (no fresh data for it in this cell).

    hazard = 0.6 * max(sub-scores) + 0.4 * weighted_mean(sub-scores)     (over available sub-scores,
                                                                          weights renormalized)
    score  = clamp(round_half_up(hazard * vulnerability), 1, 10)
    score >= 9 when a fresh Tornado / Hurricane / Storm Surge / Extreme Wind Warning or a
    Flash Flood Emergency covers the cell.
    confidence = share of the total weight whose required (primary) source is fresh.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from shapely.geometry import Point
from shapely.ops import unary_union
from shapely.prepared import prep

from . import config
from .advice import band_of, next_step
from .grid import Grid, geojson_to_shape
from .sources.base import parse_time

PRIMARY = {
    "alerts": ("nws_alerts",),
    "wind": ("open_meteo",),
    "flood": ("open_meteo",),
    "outage": ("talgov_outages",),
    "roads": ("fl511",),
}
MODIFIERS = {
    "alerts": (),
    "wind": (),
    "flood": ("fema_flood", "nwps_stages"),
    "outage": ("smart_meter",),
    "roads": (),
}
VULNERABILITY_SOURCE = "svi"


def lin(x: float, breaks: list[tuple[float, float]]) -> float:
    """Piecewise-linear interpolation, clamped to the first and last breakpoint."""
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return float("nan")
    if x <= breaks[0][0]:
        return breaks[0][1]
    for (x0, y0), (x1, y1) in zip(breaks, breaks[1:]):
        if x <= x1:
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0)
    return breaks[-1][1]


def wind_score(gust_mph: float) -> float:
    return lin(gust_mph, config.WIND_BREAKS)


def rain_score(in_per_hr: float) -> float:
    return lin(in_per_hr, config.RAIN_BREAKS)


def round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5 + 1e-9))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def _fmt(x: float, nd: int = 1) -> str:
    s = f"{x:.{nd}f}"
    return s.rstrip("0").rstrip(".") if "." in s else s


def alert_points(alert: dict) -> float:
    pts = config.SEVERITY_POINTS.get(str(alert.get("severity") or ""), 0.0)
    if str(alert.get("urgency") or "") == "Future":
        pts -= config.FUTURE_PENALTY
    return max(0.0, pts)


def floor_event(alert: dict) -> str | None:
    """The floor-rule event name this alert carries, or None."""
    ev = str(alert.get("event") or "")
    if ev in config.FLOOR_EVENTS:
        return ev
    if ev == "Flash Flood Warning" and alert.get("emergency"):
        return "Flash Flood Emergency"
    return None


def alert_is_live(alert: dict, now: datetime, statuses: frozenset) -> bool:
    if str(alert.get("status") or "Actual") not in statuses:
        return False
    if str(alert.get("message_type") or "").lower() == "cancel" or alert.get("ended"):
        return False
    end = parse_time(alert.get("ends"))
    return not (end is not None and end <= now)


def applies_to_county(alert: dict) -> bool:
    same = {str(s) for s in alert.get("same") or []}
    ugc = {str(u) for u in alert.get("ugc") or []}
    return bool(same & config.LEON_SAME or ugc & config.LEON_UGC)


@dataclass
class AlertHit:
    points: float
    event: str
    severity: str
    urgency: str
    headline: str
    floor: str | None
    ends: str | None


def alert_hits(grid: Grid, alerts: list[dict], now: datetime, statuses: frozenset) -> dict[str, list[AlertHit]]:
    hits: dict[str, list[AlertHit]] = {c.h3: [] for c in grid.cells}
    for a in alerts:
        if not alert_is_live(a, now, statuses):
            continue
        g = geojson_to_shape(a.get("geometry"))
        if g is not None:
            cells = grid.cells_containing_centroid(g)
        elif applies_to_county(a):
            cells = list(hits)
        else:
            continue
        hit = AlertHit(alert_points(a), str(a.get("event") or "Alert"), str(a.get("severity") or "Unknown"),
                       str(a.get("urgency") or "Unknown"), str(a.get("headline") or ""), floor_event(a),
                       a.get("ends") or a.get("expires"))
        for c in cells:
            hits[c].append(hit)
    return hits


class _Cache:
    def __init__(self):
        self._store: dict[str, tuple[int, Any]] = {}

    def get(self, key: str, value: Any, build):
        hit = self._store.get(key)
        if hit is not None and hit[0] == id(value):
            return hit[1]
        out = build()
        self._store[key] = (id(value), out)
        return out


@dataclass
class FloodZone:
    in_sfha: bool
    fraction: float
    zone: str | None


def flood_zone_index(grid: Grid, zones: list[dict]) -> dict[str, FloodZone]:
    """Per cell: is it in a FEMA Special Flood Hazard Area (centroid inside, or >= 30 % of its area)?"""
    sfha_ll, labelled = [], []
    for z in zones:
        g = geojson_to_shape(z.get("geometry"))
        if g is None or g.geom_type not in ("Polygon", "MultiPolygon"):
            continue
        if z.get("sfha"):
            sfha_ll.append(g)
            labelled.append((prep(g), str(z.get("fld_zone") or "SFHA"), g))
    out = {}
    if not sfha_ll:
        return {c.h3: FloodZone(False, 0.0, None) for c in grid.cells}
    union_xy = grid.proj.to_local(unary_union(sfha_ll))
    for c in grid.cells:
        pt = grid.centroids_ll[c.h3]
        zone = next((lab for pg, lab, _ in labelled if pg.covers(pt)), None)
        centroid_in = zone is not None
        hx = grid.hexes_xy[c.h3]
        frac = hx.intersection(union_xy).area / hx.area if hx.area else 0.0
        if zone is None and frac > 0:
            hx_ll = grid.hexes_ll[c.h3]
            zone = max(labelled, key=lambda t: t[2].intersection(hx_ll).area)[1]
        out[c.h3] = FloodZone(centroid_in or frac >= config.SFHA_MIN_FRACTION, round(frac, 3), zone)
    return out


def vulnerability_index(grid: Grid, tracts: list[dict]) -> dict[str, tuple[float, str | None, float | None]]:
    """Per cell: (vulnerability multiplier, tract fips, SVI percentile)."""
    shapes = []
    for t in tracts:
        g = geojson_to_shape(t.get("geometry"))
        r = _num(t.get("rpl_themes"))
        if g is not None and r is not None and 0.0 <= r <= 1.0:
            shapes.append((prep(g), str(t.get("fips") or ""), r))
    out = {}
    for c in grid.cells:
        pt = grid.centroids_ll[c.h3]
        hit = next(((f, r) for pg, f, r in shapes if pg.covers(pt)), None)
        out[c.h3] = (1.0 + config.VULN_EXTRA * hit[1], hit[0], hit[1]) if hit else (1.0, None, None)
    return out


@dataclass
class Sub:
    value: float | None = None
    primary: bool = False
    detail: str = ""


def _points_by_cell(grid: Grid, points: list[dict]) -> dict[str, dict]:
    """Open-Meteo points -> cell. Points are in grid.sample_points order; fall back to nearest."""
    if not points:
        return {}
    if len(points) == len(grid.sample_points):
        return {c: points[i] for c, i in grid.nearest_sample.items()}
    out = {}
    for c in grid.cells:
        def d(p):
            la, lo = _num(p.get("lat")), _num(p.get("lon"))
            return float("inf") if la is None or lo is None else (la - c.lat) ** 2 + (lo - c.lon) ** 2
        out[c.h3] = min(points, key=d)
    return out


def outage_points(age_s: float | None) -> float:
    if age_s is None:
        return config.OUTAGE_UNKNOWN_START_POINTS
    for limit, pts in config.OUTAGE_AGE_POINTS:
        if age_s < limit:
            return pts
    return config.OUTAGE_OLD_POINTS


def _age_text(age_s: float) -> str:
    h = age_s / 3600
    return f"{int(age_s // 60)} min" if h < 1 else f"{_fmt(h)} h"


@dataclass
class CellResult:
    h3: str
    score: int | None
    hazard: float | None
    subs: dict[str, Sub]
    vulnerability: float
    floor: str | None
    confidence: float
    top: str | None
    flood_zone: FloodZone | None
    tract: str | None
    svi: float | None
    extra: dict = field(default_factory=dict)


class Scorer:
    def __init__(self, grid: Grid):
        self.grid = grid
        self._cache = _Cache()

    def flood_zones(self, fema: dict | None) -> dict[str, FloodZone] | None:
        if not fema:
            return None
        return self._cache.get("fema", fema, lambda: flood_zone_index(self.grid, fema.get("zones") or []))

    def vulnerability(self, svi: dict | None):
        if not svi:
            return None
        return self._cache.get("svi", svi, lambda: vulnerability_index(self.grid, svi.get("tracts") or []))

    def _alerts(self, values, now, statuses):
        v = values.get("nws_alerts")
        if v is None:
            return None
        return alert_hits(self.grid, v.get("alerts") or [], now, statuses)

    def _wind_flood(self, values):
        v = values.get("open_meteo")
        return _points_by_cell(self.grid, v.get("points") or []) if v is not None else None

    def _gauge_floors(self, values, zones, now):
        v = values.get("nwps_stages")
        out: dict[str, tuple[float, str]] = {}
        if v is None:
            return out
        for g in v.get("gauges") or []:
            cat = str(g.get("flood_category") or "").lower()
            floor = config.GAUGE_FLOORS.get(cat)
            la, lo = _num(g.get("lat")), _num(g.get("lon"))
            if floor is None or la is None or lo is None or g.get("in_service") is False:
                continue
            obs = parse_time(g.get("observed_time"))
            if obs is None or (now - obs).total_seconds() > config.GAUGE_MAX_OBS_AGE_S:
                continue
            pt = Point(lo, la)
            near = set(self.grid.cells_within(pt, config.GAUGE_NEAR_M))
            if zones is not None:
                near |= {c for c in self.grid.cells_within(pt, config.GAUGE_SFHA_RADIUS_M) if zones[c].in_sfha}
            name = g.get("name") or g.get("lid") or "gauge"
            for c in near:
                if floor > out.get(c, (0.0, ""))[0]:
                    out[c] = (floor, f"{name} at {cat} flood stage")
        return out

    def _outages(self, values, now):
        out: dict[str, tuple[float, str]] = {}
        for src in ("talgov_outages",):
            v = values.get(src)
            if v is None:
                continue
            for o in v.get("outages") or []:
                g = geojson_to_shape(o.get("geometry"))
                if g is None:
                    continue
                start = parse_time(o.get("start"))
                age = (now - start).total_seconds() if start else None
                if age is not None and age < 0:
                    age = 0.0
                pts = outage_points(age)
                n = o.get("customers_out")
                txt = (f"outage for {_age_text(age)}" if age is not None else "outage (start time unknown)")
                if isinstance(n, (int, float)) and n > 0:
                    txt += f", {int(n)} customers"
                for c in self.grid.cells_intersecting(g):
                    if pts > out.get(c, (0.0, ""))[0]:
                        out[c] = (pts, txt[0].upper() + txt[1:])
        return out

    def _meters(self, values):
        v = values.get("smart_meter")
        if v is None:
            return {}
        out = {}
        for c, frac in (v.get("cells") or {}).items():
            f = _num(frac)
            if f is not None and f < config.METER_MIN_RESPONDING:
                out[c] = f
        return out

    def _roads(self, values):
        v = values.get("fl511")
        if v is None:
            return None
        out: dict[str, tuple[float, str]] = {c.h3: (0.0, "") for c in self.grid.cells}
        for inc in v.get("incidents") or []:
            if inc.get("planned"):
                continue
            closure, crash, flood = bool(inc.get("is_closure")), bool(inc.get("is_crash")), bool(inc.get("flood_related"))
            if not (closure or crash or flood):
                continue
            g = geojson_to_shape(inc.get("geometry"))
            if g is None:
                continue
            pts = config.ROAD_FLOOD_POINTS if (flood and closure) else config.ROAD_POINTS
            what = ("flooded road closed" if flood and closure else "flooding on road" if flood
                    else "road closed" if closure else "crash")
            road = inc.get("road") or ""
            for c, d in self.grid.cells_within(g, config.ROAD_RADIUS_M).items():
                if pts > out[c][0]:
                    out[c] = (pts, f"{what[0].upper() + what[1:]} {int(round(d))} m away" + (f" ({road})" if road else ""))
        return out

    def score(self, values: dict[str, dict], now: datetime,
              statuses: frozenset = frozenset({"Actual"}),
              excluded: frozenset = frozenset()) -> list[CellResult]:
        """``values``: fresh sources only. ``excluded``: sources the viewer unchecked; they are left
        out of ``values`` by the caller and only change the wording ("not used" instead of "stale")."""
        grid = self.grid

        def gone(src: str, what: str) -> str:
            return "Not used (source unchecked)" if src in excluded else f"{what} stale"
        zones = self.flood_zones(values.get("fema_flood"))
        vuln = self.vulnerability(values.get(VULNERABILITY_SOURCE))
        alerts = self._alerts(values, now, statuses)
        om = self._wind_flood(values)
        gauges = self._gauge_floors(values, zones, now)
        outages = self._outages(values, now)
        meters = self._meters(values)
        roads = self._roads(values)
        has = {k: values.get(k) is not None for k in
               ("nws_alerts", "open_meteo", "talgov_outages", "fl511")}

        results = []
        for cell in grid.cells:
            c = cell.h3
            subs: dict[str, Sub] = {}
            floor_ev = None
            cell_alerts = []

            if alerts is not None:
                hs = alerts[c]
                cell_alerts = [{"event": h.event, "severity": h.severity, "urgency": h.urgency, "ends": h.ends,
                                "floor": h.floor} for h in sorted(hs, key=lambda h: -h.points)]
                if hs:
                    best = max(hs, key=lambda h: (h.points, h.floor is not None))
                    subs["alerts"] = Sub(best.points, True, f"{best.event} ({best.severity}, {best.urgency})"
                                         + (f"; {len(hs) - 1} more" if len(hs) > 1 else ""))
                    floors = [h.floor for h in hs if h.floor]
                    if floors:
                        order = ["Tornado Warning", "Extreme Wind Warning", "Flash Flood Emergency",
                                 "Storm Surge Warning", "Hurricane Warning"]
                        floor_ev = min(floors, key=lambda e: order.index(e) if e in order else 99)
                else:
                    subs["alerts"] = Sub(0.0, True, "No alerts in effect")
            else:
                subs["alerts"] = Sub(None, False, gone("nws_alerts", "Alerts feed"))

            p = om.get(c) if om else None
            gust = _num(p.get("max_gust_mph")) if p else None
            rain = _num(p.get("max_rain_in_hr")) if p else None
            if gust is not None:
                subs["wind"] = Sub(wind_score(gust), True, f"Gusts to {_fmt(gust, 0)} mph within {config.FORECAST_HOURS} h")
            else:
                subs["wind"] = Sub(None, False, gone("open_meteo", "Wind forecast") if om is None else "No wind value for this cell")

            fz = zones.get(c) if zones else None
            flood_val, flood_primary, parts = None, False, []
            if rain is not None:
                rs = rain_score(rain)
                flood_val, flood_primary = rs, True
                parts.append(f"Rain up to {_fmt(rain, 2)} in/hr")
                if fz and fz.in_sfha and rs >= config.SFHA_MIN_RAIN_SCORE:
                    flood_val = min(10.0, rs + config.SFHA_BONUS)
                    parts.append(f"FEMA flood zone {fz.zone or ''}".strip())
            g = gauges.get(c)
            if g and (flood_val is None or g[0] > flood_val):
                flood_val = g[0]
                parts.append(g[1])
            elif g:
                parts.append(g[1])
            if flood_val is None:
                subs["flood"] = Sub(None, False, gone("open_meteo", "Rain forecast") if om is None else "No rain value for this cell")
            else:
                subs["flood"] = Sub(flood_val, flood_primary, "; ".join(parts))

            o, m = outages.get(c), meters.get(c)
            if has["talgov_outages"] or o or m is not None:
                val, parts = 0.0, []
                if o:
                    val = o[0]
                    parts.append(o[1])
                if m is not None:
                    parts.append(f"{round(m * 100)}% of meters responding")
                    val = max(val, config.METER_FLOOR)
                subs["outage"] = Sub(val, has["talgov_outages"], "; ".join(parts) or "No outages reported")
            else:
                subs["outage"] = Sub(None, False, gone("talgov_outages", "Outage feed"))

            if roads is not None:
                r = roads[c]
                subs["roads"] = Sub(r[0], True, r[1] or "No closures or crashes within 500 m")
            else:
                subs["roads"] = Sub(None, False, gone("fl511", "Road feed"))

            v, tract, svi = vuln[c] if vuln else (1.0, None, None)
            hazard, score, top = composite({k: s.value for k, s in subs.items()}, v, floor_ev)
            conf = sum(config.WEIGHTS[k] for k, s in subs.items() if s.primary and s.value is not None) \
                / sum(config.WEIGHTS.values())
            results.append(CellResult(c, score, hazard, subs, v, floor_ev, round(conf, 3), top, fz, tract, svi,
                                      {"alerts": cell_alerts if alerts is not None else None}))
        return results


def composite(values: dict[str, float | None], vulnerability: float = 1.0,
              floor: str | None = None) -> tuple[float | None, int | None, str | None]:
    """Sub-score values -> (hazard, score, top factor), the formula in the module docstring.

    Only available (non-None) values count. A key with no entry in config.WEIGHTS (the resident
    "reports" sub-score of the live map) has weight 0: it counts in the max but not in the mean.
    """
    avail = {k: x for k, x in values.items() if x is not None}
    if not avail:
        return None, None, None
    w = {k: config.WEIGHTS.get(k, 0.0) for k in avail}
    wsum = sum(w[k] for k in avail)
    mean = sum(w[k] * x for k, x in avail.items()) / wsum if wsum > 0 else 0.0
    hazard = config.MAX_SHARE * max(avail.values()) + config.MEAN_SHARE * mean
    score = int(clamp(round_half_up(hazard * vulnerability), 1, 10))
    if floor:
        score = max(score, config.FLOOR_SCORE)
    order = config.SUBSCORE_ORDER

    def rank(k):
        return -order.index(k) if k in order else -len(order)
    top = max(avail, key=lambda k: (avail[k], w[k], rank(k)))
    if avail[top] <= 0:
        top = None
    return hazard, score, top


def confidence_label(x: float) -> str:
    return "High" if x >= config.CONF_HIGH else "Medium" if x >= config.CONF_MEDIUM else "Low"


def cell_feature(grid: Grid, r: CellResult, sources: list[dict]) -> dict:
    """CellResult -> GeoJSON Feature for /cells."""
    cell = grid.by_id[r.h3]
    top = None
    if r.top:
        s = r.subs[r.top]
        top = {"key": r.top, "label": config.SUBSCORE_LABELS[r.top], "value": round(s.value, 1), "detail": s.detail}
    if r.floor:
        top = {**(top or {}), "floor": r.floor}
        if not r.top:
            top.update({"key": "alerts", "label": config.SUBSCORE_LABELS["alerts"]})
    subs = {}
    for k in config.SUBSCORE_ORDER:
        s = r.subs[k]
        subs[k] = {"value": None if s.value is None else round(s.value, 1), "fresh": s.value is not None and s.primary,
                   "available": s.value is not None, "weight": config.WEIGHTS[k],
                   "label": config.SUBSCORE_LABELS[k], "detail": s.detail}
    band = band_of(r.score)
    return {
        "type": "Feature",
        "id": r.h3,
        "geometry": cell.geojson,
        "properties": {
            "h3": r.h3,
            "score": r.score,
            "band": band,
            "hazard": None if r.hazard is None else round(r.hazard, 2),
            "subscores": subs,
            "top_factor": top,
            "floor_applied": r.floor,
            "alerts": r.extra.get("alerts"),
            "confidence": {"value": r.confidence, "label": confidence_label(r.confidence)},
            "vulnerability": round(r.vulnerability, 3),
            "svi_percentile": r.svi,
            "tract": r.tract,
            "flood_zone": None if r.flood_zone is None else {
                "in_sfha": r.flood_zone.in_sfha, "fraction": r.flood_zone.fraction, "zone": r.flood_zone.zone},
            "centroid": [round(cell.lon, 6), round(cell.lat, 6)],
            "sources": sources,
            "next_step": next_step(r.score, r.top, r.floor),
        },
    }
