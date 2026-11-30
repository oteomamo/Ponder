"""Rule-based evidence for one post: the selected resources' fresh official values -> a few facts.

No model runs here. For each resource that ``resources.select(topics)`` picks, ``gather`` reads that
source's normalized value near the post's cell or zone at the data clock and
writes facts. Each fact carries a rule stance (supports | contradicts | silent | unavailable), a
strength (strong | weak) for supports / contradicts, the scope it speaks for (cell | box | county |
region) and, when it is about a place, its distance from the post's cell. ``summarize`` folds the
facts into the flags the final-tag rules use and the evidence lines the judge reads:

    "<source title>, fetched <HH:MM> <TZ>: <fact>."      at most 8 lines, each <= 200 characters

Lines state facts only; they never say whether a fact supports the post.

Two clocks: ``now`` is the DATA clock (``engine.data_now()``: the scenario time in
replay) and drives alert liveness, outage age and gauge currency. Freshness comes only from
``status`` (the engine judges it on the wall clock); "fetched HH:MM" is the status ``fetched_at``.
A source that is stale, missing, excluded or not read in this mode gives one ``unavailable`` fact,
never "nothing happening".

Rules: each topic has one measuring source that can contradict it
(talgov_outages and smart_meter for outage, talgov_outages for downed_line, fl511 for road_closure,
open_meteo for flood and wind, evacuation_orders for evacuation); absence on NWS, storm reports or
gauges is silent. Except declared events: a wind post that says a hurricane / tropical storm or a
tornado is happening or coming (``named_events``) is contradicted by NWS when no matching watch or
warning is in effect, and a hurricane claim by NHC when no cyclone is within 1,000 km. A downed
line with no outage anywhere in the map area is contradicted, strongly when there is no storm
either (``_Run.no_storm``). Forecasts never give strong support. Watches are silent.

Pure: ``gather`` and ``summarize`` do no I/O and do not change their inputs. ``from_engine`` and
``gather_from_engine`` read an Engine through its public API (source_status, states, data_now).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from functools import cached_property
from typing import Any, Iterable
from zoneinfo import ZoneInfo

from shapely.geometry import Point
from shapely.ops import unary_union

from .. import config
from ..grid import Grid, default_grid, geojson_to_shape
from ..scoring import alert_is_live, applies_to_county
from ..sources.base import iso, parse_time, utcnow
from .resources import RESOURCES, TOPIC_RESOURCES, Resource, effective_topics, select

LOCAL_TZ = ZoneInfo("America/New_York")
MAX_LINES = 8
MAX_LINE_CHARS = 200

STANCES = ("supports", "contradicts", "silent", "unavailable")
STRENGTHS = ("strong", "weak")
SCOPES = ("cell", "box", "county", "region")
SUMMARY_STANCES = ("supports", "contradicts", "mixed", "silent", "unavailable")

OUTAGE_NEAR_M = 400.0
ROAD_NEAR_M = config.ROAD_RADIUS_M
LSR_NEAR_M = 1000.0
LSR_AREA_M = 3000.0
LSR_FRESH_H = 6.0
LSR_MAX_AGE_H = 24.0
GAUGE_NEAR_M = config.GAUGE_NEAR_M
GAUGE_SFHA_RADIUS_M = config.GAUGE_SFHA_RADIUS_M
GAUGE_MAX_OBS_AGE_S = config.GAUGE_MAX_OBS_AGE_S
GAUGE_RELEVANT = ("in_box", "near")
GAUGE_FLOOD = ("minor", "moderate", "major")
GAUGE_BELOW = ("no_flooding", "action")
GUST_CALM_MPH = 20.0
GUST_WINDY_MPH = 39.0
RAIN_ZERO_IN_HR = 0.01
RAIN_LIGHT_IN_HR = 0.25
RAIN_HEAVY_IN_HR = 0.5
METER_LOW = config.METER_MIN_RESPONDING
METER_NORMAL = 0.90
USGS_MAX_KM = 20.0

FLOOD_WARNINGS = {"flood warning", "flash flood warning", "storm surge warning"}
FLOOD_ADVISORIES = {"flood advisory", "hydrologic advisory"}
FLOOD_WATCHES = {"flood watch", "flash flood watch", "storm surge watch"}
WIND_WARNINGS = {"high wind warning", "tornado warning", "hurricane warning", "tropical storm warning",
                 "extreme wind warning", "severe thunderstorm warning"}
WIND_ADVISORIES = {"wind advisory"}
WIND_WATCHES = {"high wind watch", "tornado watch", "hurricane watch", "tropical storm watch",
                "severe thunderstorm watch"}

ALERT_NOUN = {"flood": "flood", "wind": "wind or storm", "downed_line": "wind or storm",
              "outage": "wind or storm", "evacuation": "evacuation"}
LSR_NOUN = {"flood": "flooding", "wind": "wind damage or gusts", "downed_line": "downed power lines",
            "road_closure": "blocked or flooded roads"}
LSR_SHORT = {"flood": "flooding", "wind": "wind", "downed_line": "downed lines", "road_closure": "blocked roads"}
LSR_TYPES = {
    "T": "tornado", "D": "thunderstorm wind damage", "O": "wind damage", "G": "thunderstorm wind gust",
    "N": "wind gust", "A": "high wind", "B": "downburst", "0": "tropical cyclone report",
    "Q": "tropical storm report", "F": "flash flood", "E": "flood", "1": "storm surge", "R": "heavy rain",
    "v": "coastal flood", "x": "landslide or debris flow", "5": "ice on roads", "J": "fog",
}
LSR_FLAGS = {"power_lines": "power lines down", "road_blocked": "road blocked", "road_water": "water on road",
             "injury": "injury reported"}
STORM_CLASS = {"HU": "Hurricane", "TS": "Tropical Storm", "TD": "Tropical Depression", "STS": "Subtropical Storm",
               "SD": "Subtropical Depression", "PTC": "Potential Tropical Cyclone", "PC": "Post-tropical Cyclone"}

LINE_CAUSE_RX = re.compile(r"\b(?:lines?|wires?|poles?|downed|conductor)\b", re.I)

TROPICAL_RX = re.compile(r"\b(?:hurricanes?|tropical (?:storms?|depressions?|cyclones?)|typhoons?|cyclones?)\b"
                         r"(?! (?:season|shutters?|kits?|prep\w*|supplies|plans?|straps?|glass|party|drinks?|lamps?)\b)",
                         re.I)
TORNADO_RX = re.compile(r"\b(?:tornado(?:es)?|twisters?|funnel clouds?)\b", re.I)
PAST_EVENT_RX = re.compile(r"\b(?:after|since|before|from)\s+(?:the\s+|last\s+night'?s\s+|yesterday'?s\s+)?"
                           r"(?:hurricane|tropical storm|storm|tornado|cyclone)\b|\byesterday\b"
                           r"|\blast (?:night|week|month|year)\b|\b(?:remember|anniversary)\b", re.I)
EVENT_NEGATORS = {"no", "not", "isn't", "isnt", "wasn't", "wasnt", "never", "without", "zero", "nothing"}
TROPICAL_EVENTS = {"hurricane warning", "hurricane watch", "tropical storm warning", "tropical storm watch",
                   "storm surge warning", "storm surge watch", "extreme wind warning"}
TORNADO_EVENTS = {"tornado warning", "tornado watch", "severe thunderstorm warning", "severe thunderstorm watch",
                  "extreme wind warning"}
NHC_FAR_KM = 1000.0
NHC_NEAR_KM = 300.0


def _named(rx: re.Pattern, text: str) -> bool:
    for m in rx.finditer(text):
        before = re.findall(r"[\w']+", text[max(0, m.start() - 40):m.start()].lower())[-3:]
        if not any(w in EVENT_NEGATORS for w in before):
            return True
    return False


def named_events(text: str | None) -> set[str]:
    """{'tropical', 'tornado'}: the declared events a post says are happening or coming. Empty for a
    post about one that has passed, a denial ("no hurricane") or hurricane season / shutters / kits."""
    t = text or ""
    if not t or PAST_EVENT_RX.search(t):
        return set()
    return {k for k, rx in (("tropical", TROPICAL_RX), ("tornado", TORNADO_RX)) if _named(rx, t)}

COVERAGE = {
    "nws_alerts": ({"cell", "box", "county"}, "Leon County"),
    "open_meteo": ({"cell", "box"}, "the map area"),
    "talgov_outages": ({"cell", "box", "county"}, "the map area and 1 km around it"),
    "fl511": ({"cell", "box", "county"}, "Leon County"),
    "fema_flood": ({"cell", "box"}, "the map area"),
    "nwps_stages": ({"cell", "box", "county"}, "gauges in and near the map area"),
    "smart_meter": ({"cell", "box"}, "the map area"),
    "usgs_gauges": ({"cell", "box", "county"}, "gauges within 20 km"),
    "nhc_storms": ({"cell", "box", "county"}, "storms near Tallahassee"),
    "iem_lsr": ({"cell", "box", "county"}, "30 km around the map area"),
    "evacuation_orders": ({"cell", "box", "county"}, "Leon County"),
    "svi": (set(), "the map area"),
    "empower": (set(), "the map area"),
}
NOT_READ = {
    "smart_meter": "not read in this mode (simulated meter data is off in live mode)",
    "evacuation_orders": "not read in this mode (no machine-readable county order list)",
}

_RANK = {("supports", "strong"): 0, ("contradicts", "strong"): 0,
         ("supports", "weak"): 1, ("contradicts", "weak"): 1}
_SCOPE_RANK = {"cell": 0, "box": 1, "county": 2, "region": 3, None: 4}


@dataclass
class Fact:
    text: str
    stance: str
    strength: str | None = None
    scope: str | None = None
    distance_m: float | None = None
    topic: str | None = None
    whole_area: bool = False

    def __post_init__(self):
        if self.stance not in STANCES:
            raise ValueError(f"bad stance {self.stance!r}")
        if self.stance in ("supports", "contradicts"):
            if self.strength not in STRENGTHS:
                raise ValueError(f"{self.stance} needs a strength")
        else:
            self.strength = None
        if self.scope not in _SCOPE_RANK:
            raise ValueError(f"bad scope {self.scope!r}")

    @property
    def rank(self) -> int:
        return _RANK.get((self.stance, self.strength), 2 if self.stance == "silent" else 3)

    def to_dict(self) -> dict:
        return {"text": self.text, "stance": self.stance, "strength": self.strength, "scope": self.scope,
                "distance_m": None if self.distance_m is None else int(round(self.distance_m)),
                "topic": self.topic}


@dataclass
class Evidence:
    resource: str
    title: str
    url: str
    fetched_at: str | None
    fresh: bool
    facts: list[Fact] = field(default_factory=list)
    stance: str = "unavailable"
    strength: str | None = None

    def to_dict(self) -> dict:
        """The validation record's resource entry: {name, title, url, fetched_at, stance, strength, facts}."""
        return {"name": self.resource, "title": self.title, "url": self.url, "fetched_at": self.fetched_at,
                "fresh": self.fresh, "stance": self.stance, "strength": self.strength,
                "facts": [f.to_dict() for f in self.facts]}

    def lines(self) -> list[str]:
        return [evidence_line(self.title, self.fetched_at, f.text) for f in self.facts
                if f.stance != "unavailable" or self.fetched_at]


def _num(v: Any) -> float | None:
    if isinstance(v, bool) or v is None:
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def _as_dt(t: Any) -> datetime | None:
    return parse_time(t)


_SAFE = re.compile(r"[^A-Za-z0-9 .,'&/()#+\-]")


def _label(s: Any, n: int = 48) -> str:
    """An upstream name (road, gauge, storm, zone) made safe for a prompt line: plain characters only."""
    s = _SAFE.sub("", " ".join(str(s or "").split()))
    s = re.sub(r"(?i)^simulated exercise:?\s*", "", s)
    return s[:n].strip(" ,.")


def _dist(d: float | None) -> str:
    if d is None:
        return "?"
    return f"{int(round(d / 10.0) * 10)} m" if d < 950 else f"{d / 1000:.1f} km"


def _local(t: datetime) -> datetime:
    return t.astimezone(LOCAL_TZ)


def _hhmm(t: datetime) -> str:
    return _local(t).strftime("%H:%M")


def _tz(t: datetime) -> str:
    return _local(t).strftime("%Z")


def _age(t: datetime, now: datetime) -> str:
    s = max(0.0, (now - t).total_seconds())
    return f"{int(s // 60)} min" if s < 3600 else f"{int(round(s / 3600))} h"


def _same_day(t: datetime, now: datetime) -> bool:
    return _local(t).date() == _local(now).date() and t <= now + timedelta(minutes=30)


def _since(t: datetime | None, now: datetime) -> str:
    """'since 13:20' today (local), else 'started 51 h ago'."""
    if t is None:
        return "start time unknown"
    return f"since {_hhmm(t)}" if _same_day(t, now) else f"started {_age(t, now)} ago"


def _at(t: datetime | None, now: datetime) -> str:
    """'at 10:20' today (local), else '51 h ago'."""
    if t is None:
        return "time unknown"
    return f"at {_hhmm(t)}" if _same_day(t, now) else f"{_age(t, now)} ago"


def _until(t: datetime | None, now: datetime) -> str:
    if t is None:
        return ""
    if _local(t).date() == _local(now).date():
        return f", until {_hhmm(t)}"
    lt = _local(t)
    return f", until {lt.strftime('%b')} {lt.day} {lt.strftime('%H:%M')}"


def _plural(n: int, one: str, many: str | None = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def evidence_line(title: str, fetched_at: Any, text: str) -> str:
    """'<title>, fetched <HH:MM> <TZ>: <fact>.' in at most MAX_LINE_CHARS characters, one line."""
    t = parse_time(fetched_at)
    title = " ".join(str(title or "").split())
    head = f"{title}, fetched {_hhmm(t)} {_tz(t)}: " if t else f"{title}, fetch time unknown: "
    body = " ".join(str(text or "").split()).rstrip(" .")
    room = MAX_LINE_CHARS - len(head) - 1
    if len(body) > room:
        cut = body[:max(0, room - 2)]
        sp = cut.rfind(" ")
        if sp > room // 2:
            cut = cut[:sp]
        body = cut.rstrip(" ,;:.") + ".."
    return (head + body + ".")[:MAX_LINE_CHARS]


def _road_core(road: str) -> str | None:
    """'W Gaines St' -> 'gaines', 'Lake Bradford Rd' -> 'lake bradford' (for matching the post's text)."""
    words = re.findall(r"[a-z0-9\-]+", str(road or "").lower())
    drop_first = {"n", "s", "e", "w", "ne", "nw", "se", "sw", "north", "south", "east", "west", "old"}
    drop_last = {"st", "street", "rd", "road", "ave", "avenue", "dr", "drive", "blvd", "boulevard", "pkwy",
                 "parkway", "hwy", "highway", "way", "ln", "lane", "ct", "court", "pl", "place", "cir", "trl",
                 "north", "south", "east", "west"}
    while words and words[0] in drop_first:
        words = words[1:]
    while words and words[-1] in drop_last:
        words = words[:-1]
    core = " ".join(words)
    return core if len(core) >= 4 else None


_STREET = r"(?:st|street|rd|road|ave|avenue|dr|drive|blvd|boulevard|pkwy|parkway|hwy|highway|way|ln|lane|ct|pl|cir)"


def _road_rx(core: str) -> str:
    """A multi-word name matches alone ('lake bradford'); a one-word name needs its street word
    ('gaines st'), so 'park' in "can't park" never matches E Park Ave."""
    esc = re.escape(core).replace(r"\ ", r"\s+")
    return rf"\b{esc}\b" if " " in core else rf"\b{esc}\.?\s+{_STREET}\b"


@dataclass(frozen=True)
class Where:
    area: str
    cell: str | None
    zone: str | None


def locate(cell: Any, zone: Any, grid: Grid, specificity: int | None = None) -> Where:
    """The post's place. A zone outside the box (B, TLH, FL, OUT) wins over the poster's cell: the
    claim is about that place. Except a generic name (``specificity`` 1 = detect's TextResult.location
    for "Tallahassee", "Leon County", "Florida"): the box lies inside those, so with a cell the cell
    is kept. ``specificity`` None (unknown) lets the zone win. A cell id not on the grid is no cell."""
    z = str(zone or "").strip().upper()
    z = re.sub(r"^ZONE\s+", "", z) or None
    if z not in ("A", "B", "TLH", "FL", "OUT"):
        z = None
    c = str(cell).strip() if cell else None
    if z in ("TLH", "FL") and specificity == 1 and c and c in grid.by_id:
        return Where("cell", c, "A")
    if z in ("FL", "OUT"):
        return Where("outside", None, z)
    if z in ("B", "TLH"):
        return Where("county", None, z)
    if c and c in grid.by_id:
        return Where("cell", c, z or "A")
    return Where("box", None, z or "A")


@dataclass
class _Alert:
    a: dict
    event: str
    scope: str
    zone_based: bool
    distance_m: float | None


class _Run:
    def __init__(self, values: dict, status: dict, now: datetime, where: Where, grid: Grid,
                 text: str | None, alert_statuses: frozenset):
        self.values, self.status, self.now, self.where, self.grid = values or {}, status or {}, now, where, grid
        self.text = text or ""
        self.alert_statuses = frozenset(alert_statuses)

    def available(self, name: str) -> bool:
        st = self.status.get(name)
        if st is not None and (st.get("fresh") is False or st.get("excluded")):
            return False
        return isinstance(self.values.get(name), dict)

    def v(self, name: str) -> dict:
        return self.values[name]

    def unavailable_text(self, name: str) -> str:
        st = self.status.get(name)
        if st is None and name not in self.values:
            return NOT_READ.get(name, "not read in this mode")
        st = st or {}
        if st.get("excluded"):
            return "not used (source unchecked)"
        if not st.get("fetched_at") and not st.get("fresh"):
            return "no data yet (not fetched since the map started)"
        if st.get("killed"):
            return "no current data (feed down for the resilience demo)"
        if st.get("fresh") and name in self.values:
            return "no current data (the feed returned nothing readable)"
        if st.get("ok") is False or (st.get("error") and not st.get("fresh")):
            return "no current data (the last fetch failed)"
        sa = _num(st.get("stale_after_s"))
        if sa:
            return f"no current data (nothing newer than {int(sa // 60)} min)"
        return "no current data (the feed is stale)"

    @cached_property
    def box(self):
        return self.grid.box_shape()

    def dist(self, geom) -> float | None:
        if self.where.area != "cell" or geom is None:
            return None
        return self.grid.distance_m(self.where.cell, geom)

    def dist_pt(self, lat: Any, lon: Any) -> float | None:
        la, lo = _num(lat), _num(lon)
        if la is None or lo is None:
            return None
        return self.dist(Point(lo, la))

    def in_box_pt(self, lat: Any, lon: Any) -> bool:
        la, lo = _num(lat), _num(lon)
        if la is None or lo is None:
            return False
        w, s, e, n = self.grid.bbox
        return w <= lo <= e and s <= la <= n

    @cached_property
    def alerts(self) -> list[_Alert] | None:
        if not self.available("nws_alerts"):
            return None
        out = []
        area = self.where.area
        for a in self.v("nws_alerts").get("alerts") or []:
            if not isinstance(a, dict) or not alert_is_live(a, self.now, self.alert_statuses):
                continue
            ev = str(a.get("event") or "Alert")
            g = geojson_to_shape(a.get("geometry"))
            if g is not None:
                if area == "cell":
                    if g.covers(self.grid.centroids_ll[self.where.cell]):
                        out.append(_Alert(a, ev, "cell", False, 0.0))
                    elif g.intersects(self.box):
                        out.append(_Alert(a, ev, "box", False, self.dist(g)))
                elif area == "box":
                    if g.intersects(self.box):
                        out.append(_Alert(a, ev, "box", False, None))
                elif area == "county":
                    if applies_to_county(a) or g.intersects(self.box):
                        out.append(_Alert(a, ev, "county", False, None))
            elif area != "outside" and applies_to_county(a):
                out.append(_Alert(a, ev, "county", True, None))
        return out

    def _any_alert(self, topic: str) -> bool | None:
        if self.alerts is None:
            return None
        return any(alert_level(x.event, topic) for x in self.alerts)

    @cached_property
    def flood_alert(self) -> bool | None:
        return self._any_alert("flood")

    @cached_property
    def wind_alert(self) -> bool | None:
        return self._any_alert("wind")

    @cached_property
    def sfha(self) -> tuple[list, Any] | None:
        if not self.available("fema_flood"):
            return None
        polys = []
        for z in self.v("fema_flood").get("zones") or []:
            if not isinstance(z, dict) or not z.get("sfha"):
                continue
            g = geojson_to_shape(z.get("geometry"))
            if g is not None and g.geom_type in ("Polygon", "MultiPolygon"):
                polys.append((g, _label(z.get("fld_zone") or "SFHA", 8)))
        union_xy = self.grid.proj.to_local(unary_union([g for g, _ in polys])) if polys else None
        return polys, union_xy

    @cached_property
    def cell_zone(self) -> tuple[bool, str | None, float | None] | None:
        if self.where.area != "cell" or self.sfha is None:
            return None
        polys, union_xy = self.sfha
        if not polys:
            return False, None, None
        c = self.where.cell
        pt = self.grid.centroids_ll[c]
        label = next((lab for g, lab in polys if g.covers(pt)), None)
        hx = self.grid.hexes_xy[c]
        frac = hx.intersection(union_xy).area / hx.area if hx.area else 0.0
        inside = label is not None or frac >= config.SFHA_MIN_FRACTION
        if label is None and frac > 0:
            hx_ll = self.grid.hexes_ll[c]
            label = max(polys, key=lambda t: t[0].intersection(hx_ll).area)[1]
        d = 0.0 if inside else self.grid.centroids_xy[c].distance(union_xy)
        return inside, label, d

    @cached_property
    def gauges(self) -> list[dict] | None:
        if not self.available("nwps_stages"):
            return None
        out = []
        for g in self.v("nwps_stages").get("gauges") or []:
            if not isinstance(g, dict):
                continue
            rel = g.get("relevance")
            km = _num(g.get("distance_km"))
            if rel is not None and rel not in GAUGE_RELEVANT:
                continue
            if rel is None and (km is None or km > 5.0):
                continue
            la, lo = _num(g.get("lat")), _num(g.get("lon"))
            obs = parse_time(g.get("observed_time"))
            if la is None or lo is None or g.get("in_service") is False or obs is None:
                continue
            age = (self.now - obs).total_seconds()
            if age > GAUGE_MAX_OBS_AGE_S or age < -1800:
                continue
            out.append({**g, "_obs": obs, "_d": self.dist_pt(la, lo), "_in_box": self.in_box_pt(la, lo),
                        "_cat": str(g.get("flood_category") or "").lower()})
        return out

    @cached_property
    def gauge_flood(self) -> bool | None:
        """True: a current gauge is at flood stage; False: current gauges read below it; None: unknown
        (feed unavailable, or no current reading with a flood category, e.g. LEPF1 out of service)."""
        if self.gauges is None:
            return None
        if any(g["_cat"] in GAUGE_FLOOD for g in self.gauges):
            return True
        return False if any(g["_cat"] in GAUGE_BELOW for g in self.gauges) else None

    @cached_property
    def reports(self) -> list[dict] | None:
        if not self.available("iem_lsr"):
            return None
        out = []
        for r in self.v("iem_lsr").get("reports") or []:
            if not isinstance(r, dict):
                continue
            t = parse_time(r.get("time"))
            if t is None:
                continue
            age_h = (self.now - t).total_seconds() / 3600
            if age_h > LSR_MAX_AGE_H or age_h < -1:
                continue
            la, lo = _num(r.get("lat")), _num(r.get("lon"))
            if la is None or lo is None:
                continue
            inb = r.get("in_box")
            out.append({**r, "_t": t, "_age_h": max(0.0, age_h), "_d": self.dist_pt(la, lo),
                        "_in_box": bool(inb) if inb is not None else self.in_box_pt(la, lo),
                        "_flags": set(r.get("flags") or [])})
        return out

    def near_reports(self, topic: str) -> bool | None:
        """A matching storm report within 3 km of the post (in the box when there is no cell)."""
        if self.reports is None:
            return None
        for r in self.reports:
            if lsr_matches(r, topic) and (r["_d"] <= LSR_AREA_M if r["_d"] is not None else r["_in_box"]):
                return True
        return False

    @cached_property
    def events(self) -> set[str]:
        return named_events(self.text)

    @cached_property
    def forecast(self) -> tuple[float | None, float | None]:
        """(max gust mph, max rain in/hr) at the post's forecast point, or (None, None) when unavailable."""
        if not self.available("open_meteo"):
            return None, None
        gust, rain, _ = _forecast_point(self)
        return gust, rain

    @cached_property
    def no_storm(self) -> bool:
        """Every feed needed is fresh and shows no storm: no wind alert, no storm report of wind damage
        or downed lines within 3 km, forecast gusts under tropical-storm force (39 mph)."""
        gust = self.forecast[0]
        return (self.wind_alert is False and self.near_reports("wind") is False
                and self.near_reports("downed_line") is False and gust is not None and gust < GUST_WINDY_MPH)


def alert_level(event: str, topic: str) -> str | None:
    """'warning' (strong), 'advisory' (weak), 'watch' (silent) or None: how an event bears on a topic."""
    ev = str(event or "").strip().lower()
    if topic == "evacuation":
        return "warning" if "evacuat" in ev else None
    if topic == "flood":
        return ("warning" if ev in FLOOD_WARNINGS else "advisory" if ev in FLOOD_ADVISORIES
                else "watch" if ev in FLOOD_WATCHES else None)
    if topic in ("wind", "downed_line"):
        return ("warning" if ev in WIND_WARNINGS else "advisory" if ev in WIND_ADVISORIES
                else "watch" if ev in WIND_WATCHES else None)
    if topic == "outage":
        return ("advisory" if ev in WIND_WARNINGS or ev in WIND_ADVISORIES
                else "watch" if ev in WIND_WATCHES else None)
    return None


def lsr_matches(r: dict, topic: str) -> bool:
    hz = r.get("hazard")
    flags = r.get("_flags") if "_flags" in r else set(r.get("flags") or [])
    if topic == "flood":
        return hz == "flood" or "road_water" in flags
    if topic == "wind":
        return hz == "wind"
    if topic == "downed_line":
        return "power_lines" in flags
    if topic == "road_closure":
        return hz == "roads" or "road_blocked" in flags or "road_water" in flags
    return False


def _declared(run: _Run, alerts: list[_Alert], t: str) -> list[Fact]:
    """A wind post that says a hurricane / tropical storm or a tornado is happening or coming: no
    matching watch or warning in effect contradicts it. Strongly for a hurricane (NWS issues tropical
    watches days ahead); for a tornado strongly only when the weather is also calm (no storm, rain
    under 0.25 in/hr), since a tornado can come before its warning."""
    if t != "wind" or not run.events:
        return []
    events = {x.event.strip().lower() for x in alerts}
    out = []
    if "tropical" in run.events and not events & TROPICAL_EVENTS:
        out.append(Fact("no hurricane or tropical storm watches or warnings in effect for Leon County",
                        "contradicts", "strong", "county", topic=t))
    if "tornado" in run.events and not events & TORNADO_EVENTS:
        rain = run.forecast[1]
        calm = run.no_storm and rain is not None and rain < RAIN_LIGHT_IN_HR
        out.append(Fact("no tornado or severe thunderstorm watches or warnings in effect for Leon County",
                        "contradicts", "strong" if calm else "weak", "county", topic=t))
    return out


def _nws(run: _Run, topics: list[str]) -> list[Fact]:
    alerts = run.alerts or []
    facts = []
    for t in topics:
        declared = _declared(run, alerts, t)
        hits = [(x, alert_level(x.event, t)) for x in alerts]
        hits = [(x, lv) for x, lv in hits if lv]
        if not hits:
            if declared:
                facts.extend(declared)
                continue
            others = []
            for x in alerts:
                if x.event not in others:
                    others.append(x.event)
            txt = f"no {ALERT_NOUN.get(t, t)} alerts in effect for Leon County"
            if others:
                txt += "; in effect: " + ", ".join(_label(e, 40) for e in others[:2])
            facts.append(Fact(txt, "silent", topic=t, scope="county"))
            continue
        facts.extend(declared)
        order = {"warning": 0, "advisory": 1, "watch": 2}
        hits.sort(key=lambda h: (order[h[1]], not (h[1] == "warning" and (h[0].scope == "cell" or h[0].zone_based)),
                                 _SCOPE_RANK[h[0].scope]))
        for x, lv in hits[:3]:
            text = _alert_text(run, x)
            if lv == "watch":
                facts.append(Fact(text, "silent", scope=x.scope, distance_m=x.distance_m, topic=t))
                continue
            strong = lv == "warning" and (x.scope == "cell" or x.zone_based)
            facts.append(Fact(text, "supports", "strong" if strong else "weak", x.scope, x.distance_m, t))
    return facts


def _alert_text(run: _Run, x: _Alert) -> str:
    a = x.a
    ev = _label(x.event, 40)
    if str(a.get("event") or "").lower() == "flash flood warning" and a.get("emergency"):
        ev += " (flash flood emergency)"
    until = _until(parse_time(a.get("ends")), run.now)
    if x.zone_based:
        sev, urg = _label(a.get("severity") or "", 12), _label(a.get("urgency") or "", 12)
        tag = f" ({sev}, {urg})" if sev and urg else ""
        return f"{ev} in effect for Leon County{tag}{until}"
    if x.scope == "cell":
        return f"{ev} polygon covers the post's location{until}"
    if x.scope == "box" and x.distance_m is not None:
        return f"{ev} polygon covers part of the map area, {_dist(x.distance_m)} from the post's location{until}"
    if x.scope == "box":
        return f"{ev} polygon covers part of the map area{until}"
    return f"{ev} polygon covers part of Leon County{until}"


def _talgov(run: _Run, topics: list[str]) -> list[Fact]:
    v = run.v("talgov_outages")
    outs = []
    for o in v.get("outages") or []:
        if not isinstance(o, dict):
            continue
        g = geojson_to_shape(o.get("geometry"))
        if g is None:
            continue
        inb = o.get("in_box")
        inb = bool(inb) if inb is not None else bool(run.box.intersects(g))
        outs.append((run.dist(g), inb, o))
    area = run.where.area
    in_box = [x for x in outs if x[1]]
    updated = parse_time(v.get("upstream_updated_at"))
    upd = f" (outage map updated {_at(updated, run.now)})" if updated else ""

    def cust(o):
        n = _num(o.get("customers_out"))
        return f", {_plural(int(n), 'customer')}" if n is not None and n > 0 else ""

    if area == "county":
        ring = [x for x in outs if not x[1]]
        if ring:
            n = sum(int(_num(o.get("customers_out")) or 0) for _, _, o in ring)
            return [Fact(f"{_plural(len(ring), 'active outage')} within 1 km outside the map area, "
                         f"{_plural(n, 'customer')} out", "supports", "weak", "county", topic=t) for t in topics]
        return [Fact(f"no active outages within 1 km outside the map area{upd}", "silent", topic=t)
                for t in topics]

    near = sorted((x for x in outs if x[0] is not None and x[0] <= OUTAGE_NEAR_M), key=lambda x: x[0])
    elsewhere = sorted((x for x in in_box if x not in near), key=lambda x: (x[0] is None, x[0] or 0))

    def near_text(xs, extra=""):
        d, _, o = xs[0]
        since = _since(parse_time(o.get("start")), run.now)
        if len(xs) == 1:
            return f"1 active outage {_dist(d)} from the post's location{cust(o)}, {since}{extra}"
        return (f"{len(xs)} active outages within 400 m of the post's location; nearest {_dist(d)} away"
                f"{cust(o)}, {since}{extra}")

    if area == "cell":
        if elsewhere:
            e_txt = (f"no active outage within 400 m of the post's location; "
                     f"{len(elsewhere)} elsewhere in the map area, nearest {_dist(elsewhere[0][0])} away")
        else:
            e_txt = None
    else:
        n = sum(int(_num(o.get("customers_out")) or 0) for _, _, o in in_box)
        e_txt = f"{_plural(len(in_box), 'active outage')} in the map area, {_plural(n, 'customer')} out" if in_box else None
    none_txt = f"no active outages in the map area{upd}"

    facts = []
    for t in topics:
        if t == "outage":
            if near:
                facts.append(Fact(near_text(near), "supports", "strong", "cell", near[0][0], t))
            elif e_txt:
                d0 = elsewhere[0][0] if (area == "cell" and elsewhere) else None
                facts.append(Fact(e_txt, "supports", "weak", "box", d0, t))
            else:
                facts.append(Fact(none_txt, "contradicts", "weak", "box", topic=t, whole_area=run.no_storm))
        elif t == "downed_line":
            lined = [x for x in near if LINE_CAUSE_RX.search(str(x[2].get("cause") or ""))]
            if lined:
                facts.append(Fact(near_text(lined, "; cause given as a line or pole problem"), "supports", "strong",
                                  "cell", lined[0][0], t))
            elif near:
                facts.append(Fact(near_text(near), "supports", "weak", "cell", near[0][0], t))
            elif e_txt:
                facts.append(Fact(e_txt, "silent", scope="box", topic=t))
            else:
                facts.append(Fact(none_txt, "contradicts", "strong" if run.no_storm else "weak", "box", topic=t,
                                  whole_area=run.no_storm))
    return facts


def _meters(run: _Run, topics: list[str]) -> list[Fact]:
    cells = run.v("smart_meter").get("cells") or {}
    facts = []
    for t in topics:
        if run.where.area == "cell":
            f = _num(cells.get(run.where.cell))
            if f is None:
                facts.append(Fact("no meter data for the post's cell", "silent", scope="cell", topic=t))
                continue
            off = int(round((1 - max(0.0, min(1.0, f))) * 100))
            txt = f"{off}% of meters in the post's cell are not responding"
            if f < METER_LOW:
                facts.append(Fact(txt, "supports", "strong", "cell", 0.0, t))
            elif f < METER_NORMAL:
                facts.append(Fact(txt, "supports", "weak", "cell", 0.0, t))
            else:
                facts.append(Fact(txt, "contradicts", "weak", "cell", 0.0, t))
        else:
            fs = [x for x in (_num(c) for c in cells.values()) if x is not None]
            if not fs:
                facts.append(Fact("no meter data for the map area", "silent", scope="box", topic=t))
                continue
            low = [x for x in fs if x < METER_LOW]
            if low:
                facts.append(Fact(f"in {len(low)} of {len(fs)} map cells fewer than half the meters respond",
                                  "supports", "weak", "box", topic=t))
            elif min(fs) >= METER_NORMAL:
                facts.append(Fact(f"at least 90% of meters respond in every map cell ({len(fs)} cells)",
                                  "contradicts", "weak", "box", topic=t))
            else:
                facts.append(Fact(f"between {int(round(min(fs) * 100))}% and {int(round(max(fs) * 100))}% of meters "
                                  f"respond in each map cell", "silent", scope="box", topic=t))
    return facts


def _forecast_point(run: _Run) -> tuple[float | None, float | None, str]:
    pts = [p for p in run.v("open_meteo").get("points") or [] if isinstance(p, dict)]
    if not pts:
        return None, None, ""
    if run.where.area == "cell":
        c = run.where.cell
        if len(pts) == len(run.grid.sample_points):
            p = pts[run.grid.nearest_sample[c]]
        else:
            cell = run.grid.by_id[c]

            def d(p):
                la, lo = _num(p.get("lat")), _num(p.get("lon"))
                return float("inf") if la is None or lo is None else (la - cell.lat) ** 2 + (lo - cell.lon) ** 2
            p = min(pts, key=d)
        return _num(p.get("max_gust_mph")), _num(p.get("max_rain_in_hr")), "at the nearest forecast point"
    gusts = [x for x in (_num(p.get("max_gust_mph")) for p in pts) if x is not None]
    rains = [x for x in (_num(p.get("max_rain_in_hr")) for p in pts) if x is not None]
    return (max(gusts) if gusts else None), (max(rains) if rains else None), "in the map area"


def _open_meteo(run: _Run, topics: list[str]) -> list[Fact]:
    gust, rain, where = _forecast_point(run)
    hrs = config.FORECAST_HOURS
    facts = []
    for t in topics:
        if t == "wind":
            if gust is None:
                facts.append(Fact(f"no gust forecast {where}", "silent", scope="box", topic=t))
                continue
            txt = f"forecast gusts up to {gust:.0f} mph {where}, now to +{hrs} h"
            if gust >= GUST_WINDY_MPH:
                facts.append(Fact(txt, "supports", "weak", "box", topic=t))
            elif gust >= GUST_CALM_MPH:
                facts.append(Fact(txt, "silent", scope="box", topic=t))
            else:
                strong = run.wind_alert is False and run.near_reports("wind") is False
                facts.append(Fact(txt, "contradicts", "strong" if strong else "weak", "box", topic=t))
        elif t == "downed_line":
            if gust is None:
                facts.append(Fact(f"no gust forecast {where}", "silent", scope="box", topic=t))
                continue
            txt = f"forecast gusts up to {gust:.0f} mph {where}, now to +{hrs} h"
            if gust >= GUST_WINDY_MPH:
                facts.append(Fact(txt, "supports", "weak", "box", topic=t))
            else:
                facts.append(Fact(txt, "silent", scope="box", topic=t))
        elif t == "flood":
            if rain is None:
                facts.append(Fact(f"no rain forecast {where}", "silent", scope="box", topic=t))
                continue
            txt = f"forecast rain up to {rain:.2f} in/hr {where}, now to +{hrs} h"
            signs = (run.flood_alert, run.gauge_flood, run.near_reports("flood"))
            if rain >= RAIN_HEAVY_IN_HR:
                facts.append(Fact(txt, "supports", "weak", "box", topic=t))
            elif rain >= RAIN_LIGHT_IN_HR or any(s is True for s in signs):
                facts.append(Fact(txt, "silent", scope="box", topic=t))
            elif rain < RAIN_ZERO_IN_HR:
                strong = all(s is False for s in signs)
                facts.append(Fact(txt, "contradicts", "strong" if strong else "weak", "box", topic=t))
            else:
                facts.append(Fact(txt, "contradicts", "weak", "box", topic=t))
    return facts


def _fl511(run: _Run, topics: list[str]) -> list[Fact]:
    area = run.where.area
    text = run.text.lower()
    active, planned = [], []
    for inc in run.v("fl511").get("incidents") or []:
        if not isinstance(inc, dict):
            continue
        g = geojson_to_shape(inc.get("geometry"))
        if g is None:
            continue
        closure, crash, flood = bool(inc.get("is_closure")), bool(inc.get("is_crash")), bool(inc.get("flood_related"))
        row = {"inc": inc, "d": run.dist(g), "in_box": bool(run.box.intersects(g)),
               "core": _road_core(inc.get("road") or "")}
        row["named"] = bool(row["core"] and text and re.search(_road_rx(row["core"]), text))
        if inc.get("planned"):
            planned.append(row)
        elif closure or crash or flood:
            active.append(row)

    def what(inc):
        closure, crash, flood = bool(inc.get("is_closure")), bool(inc.get("is_crash")), bool(inc.get("flood_related"))
        w = ("closed, flooding" if flood and closure else "flooding on the road" if flood
             else "closed" if closure else "crash")
        road = _label(inc.get("road") or "", 40) or "a road"
        return f"{road} {w}"

    def since(inc):
        return _since(parse_time(inc.get("start")), run.now)

    facts = []
    for t in topics:
        if area == "cell":
            near = sorted((r for r in active if r["d"] is not None and r["d"] <= ROAD_NEAR_M), key=lambda r: r["d"])
            named = sorted((r for r in active if r["named"] and r not in near), key=lambda r: r["d"])
            if near:
                r = near[0]
                more = f"; {len(near) - 1} more within 500 m" if len(near) > 1 else ""
                facts.append(Fact(f"{what(r['inc'])}, {_dist(r['d'])} from the post's location, {since(r['inc'])}{more}",
                                  "supports", "strong", "cell", r["d"], t))
            for r in named[:1]:
                facts.append(Fact(f"{what(r['inc'])}, {_dist(r['d'])} from the post's location, {since(r['inc'])}",
                                  "supports", "weak", "box", r["d"], t))
            if not near:
                others = sum(1 for r in active if r["in_box"])
                tail = f"; {others} elsewhere in the map area" if others else ""
                pl = sorted((r for r in planned if r["d"] is not None and r["d"] <= ROAD_NEAR_M), key=lambda r: r["d"])
                facts.append(Fact(f"no closures, crashes or flooded roads within 500 m of the post's location{tail}",
                                  "contradicts", "weak", "cell", topic=t))
                if pl:
                    road = _label(pl[0]["inc"].get("road") or "", 40) or "a road"
                    facts.append(Fact(f"planned roadwork on {road}, {_dist(pl[0]['d'])} from the post's location",
                                      "silent", scope="cell", distance_m=pl[0]["d"], topic=t))
        elif area == "box":
            inb = [r for r in active if r["in_box"]]
            if inb:
                named = [r for r in inb if r["named"]]
                lead = named[0] if named else inb[0]
                facts.append(Fact(f"{_plural(len(inb), 'closure or crash', 'closures or crashes')} in the map area, "
                                  f"including {what(lead['inc'])}", "supports", "weak", "box", topic=t))
            else:
                facts.append(Fact("no closures, crashes or flooded roads in the map area", "contradicts", "weak",
                                  "box", topic=t))
        else:
            out = [r for r in active if not r["in_box"]]
            named = [r for r in out if r["named"]]
            if named:
                facts.append(Fact(f"{what(named[0]['inc'])} in Leon County outside the map area, {since(named[0]['inc'])}",
                                  "supports", "weak", "county", topic=t))
            else:
                n_out = _plural(len(out), "closure or crash", "closures or crashes") if out else "no closures or crashes"
                facts.append(Fact(f"{n_out} in Leon County outside the map area", "silent", scope="county", topic=t))
    return facts


def _fema(run: _Run, topics: list[str]) -> list[Fact]:
    polys, union_xy = run.sfha
    facts = []
    for t in topics:
        if run.where.area == "cell":
            inside, label, d = run.cell_zone
            if inside:
                txt = f"the post's location is in a FEMA Special Flood Hazard Area (zone {label})"
                facts.append(Fact(txt, "silent", scope="cell", distance_m=0.0, topic=t))
            elif label is None and d is None:
                facts.append(Fact("no FEMA Special Flood Hazard Area in or near the map area", "silent", scope="box",
                                  topic=t))
            else:
                facts.append(Fact(f"the post's location is outside FEMA Special Flood Hazard Areas; the nearest is "
                                  f"{_dist(d)} away", "silent", scope="cell", distance_m=d, topic=t))
        else:
            if union_xy is None:
                facts.append(Fact("no FEMA Special Flood Hazard Area in or near the map area", "silent", scope="box",
                                  topic=t))
                continue
            box_xy = run.grid.proj.to_local(run.box)
            pct = 100.0 * box_xy.intersection(union_xy).area / box_xy.area
            facts.append(Fact(f"{pct:.0f}% of the map area is in FEMA Special Flood Hazard Areas", "silent",
                              scope="box", topic=t))
    return facts


_ABBR = [(r"\bRoad\b", "Rd"), (r"\bAvenue\b", "Ave"), (r"\bStreet\b", "St"), (r"\bDrive\b", "Dr"),
         (r"\bBoulevard\b", "Blvd")]


def _gauge_name(g: dict) -> str:
    name = re.sub(r"\s*\(in NAVD88\)\s*$", "", str(g.get("name") or ""), flags=re.I)
    for rx, ab in _ABBR:
        name = re.sub(rx, ab, name)
    lid = _label(g.get("lid") or "", 8)
    return f"{lid} {_label(name, 48)}".strip()


def _nwps(run: _Run, topics: list[str]) -> list[Fact]:
    gs = run.gauges or []
    area = run.where.area
    facts = []
    for t in topics:
        flooding = [g for g in gs if g["_cat"] in GAUGE_FLOOD]
        if flooding:
            flooding.sort(key=lambda g: (g["_d"] if g["_d"] is not None else (0 if g["_in_box"] else 1e9)))
            for g in flooding[:2]:
                stage = _num(g.get("observed_stage_ft"))
                minor = _num((g.get("thresholds_ft") or {}).get("minor"))
                st_txt = f"{stage:.1f} ft {_at(g['_obs'], run.now)}" if stage is not None else _at(g["_obs"], run.now)
                fs_txt = f" (flood stage {minor:.1f} ft)" if minor is not None else ""
                if area == "cell":
                    d = g["_d"]
                    sfha = bool(run.cell_zone and run.cell_zone[0])
                    strong = d is not None and (d <= GAUGE_NEAR_M or (sfha and d <= GAUGE_SFHA_RADIUS_M))
                    where = f"{_dist(d)} from the post's location"
                    scope = "cell" if strong else "box"
                elif area == "box":
                    strong, d = g["_in_box"], None
                    where = "in the map area" if g["_in_box"] else "near the map area"
                    scope = "box"
                else:
                    strong, d, where, scope = False, None, "near the map area", "county"
                facts.append(Fact(f"{_gauge_name(g)}, {where}: {st_txt}, {g['_cat']} flood stage{fs_txt}",
                                  "supports", "strong" if strong else "weak", scope, d, t))
        elif any(g["_cat"] in GAUGE_BELOW for g in gs):
            gs = [g for g in gs if g["_cat"] in GAUGE_BELOW]
            gs2 = sorted(gs, key=lambda g: (g["_d"] if g["_d"] is not None else (0 if g["_in_box"] else 1e9)))
            g = gs2[0]
            stage = _num(g.get("observed_stage_ft"))
            minor = _num((g.get("thresholds_ft") or {}).get("minor"))
            st_txt = f"{stage:.1f} ft {_at(g['_obs'], run.now)}" if stage is not None else _at(g["_obs"], run.now)
            fs_txt = f" ({minor:.1f} ft)" if minor is not None else ""
            where = f", {_dist(g['_d'])} away" if g["_d"] is not None else ""
            more = f"; {len(gs) - 1} more nearby also below" if len(gs) > 1 else ""
            facts.append(Fact(f"{_gauge_name(g)}{where}: {st_txt}, below flood stage{fs_txt}{more}",
                              "silent", scope="box", distance_m=g["_d"], topic=t))
        else:
            facts.append(Fact("no current flood-stage readings from gauges in or near the map area", "silent",
                              scope="box", topic=t))
    return facts


def _usgs(run: _Run, topics: list[str]) -> list[Fact]:
    gs = []
    for g in run.v("usgs_gauges").get("gauges") or []:
        km = _num(g.get("distance_km")) if isinstance(g, dict) else None
        if km is not None and km <= USGS_MAX_KM and _num(g.get("gauge_height_ft")) is not None:
            gs.append((km, g))
    facts = []
    for t in topics:
        if not gs:
            facts.append(Fact(f"no current USGS gauge readings within {USGS_MAX_KM:.0f} km", "silent",
                              scope="region", topic=t))
            continue
        km, g = min(gs, key=lambda x: x[0])
        name = _label(str(g.get("name") or "").title(), 50)
        site = _label(g.get("site_no") or "", 12)
        when = _at(parse_time(g.get("time")), run.now)
        facts.append(Fact(f"USGS {site} {name}, {km:.0f} km away: gauge height "
                          f"{_num(g.get('gauge_height_ft')):.1f} ft {when}; no flood stage published",
                          "silent", scope="region", distance_m=km * 1000, topic=t))
    return facts


def _nhc(run: _Run, topics: list[str]) -> list[Fact]:
    storms = [s for s in run.v("nhc_storms").get("storms") or []
              if isinstance(s, dict) and _num(s.get("distance_km")) is not None]
    facts = []
    tropical = "tropical" in run.events
    for t in topics:
        checks = tropical and t == "wind"
        if not storms:
            facts.append(Fact("no active tropical cyclones", "contradicts" if checks else "silent",
                              "strong" if checks else None, scope="region", topic=t))
            continue
        s = min(storms, key=lambda x: _num(x["distance_km"]))
        km = _num(s["distance_km"])
        cls = STORM_CLASS.get(str(s.get("classification") or "").upper(), "Tropical cyclone")
        name = _label(s.get("name") or "", 24)
        kt = _num(s.get("intensity_kt"))
        head = f"{cls} {name}".strip() + (f" ({kt:.0f} kt)" if kt is not None else "")
        if km <= 50:
            txt = f"{head} is {km:.0f} km from the map centre, over or near the map area"
        else:
            dirn = _label(s.get("direction_from_center") or "", 4)
            mv = _label(s.get("movement_dir_text") or "", 4)
            mph = _num(s.get("movement_speed_mph"))
            txt = f"{head} is {km:.0f} km {dirn + ' ' if dirn else ''}of the map area"
            if mph and mph > 0:
                txt += f", moving {mv + ' ' if mv else ''}at {mph:.0f} mph"
                if _heading_here(s, run.grid):
                    txt += f" (about {km / (mph * 1.609344):.0f} h away at that speed)"
        if checks and km > NHC_FAR_KM:
            facts.append(Fact(txt, "contradicts", "strong", "region", km * 1000, t))
        elif checks and km <= NHC_NEAR_KM:
            facts.append(Fact(txt, "supports", "weak", "region", km * 1000, t))
        else:
            facts.append(Fact(txt, "silent", scope="region", distance_m=km * 1000, topic=t))
    return facts


def _heading_here(s: dict, grid: Grid) -> bool:
    """Is the storm moving toward the map area (within 45 degrees of the bearing to the box centre)?"""
    la, lo, mv = _num(s.get("lat")), _num(s.get("lon")), _num(s.get("movement_dir"))
    if la is None or lo is None or mv is None:
        return False
    clat, clon = grid.center
    p1, p2, dl = math.radians(la), math.radians(clat), math.radians(clon - lo)
    brg = math.degrees(math.atan2(math.sin(dl) * math.cos(p2),
                                  math.cos(p1) * math.sin(p2) - math.sin(p1) * math.cos(p2) * math.cos(dl))) % 360
    return abs((mv - brg + 180) % 360 - 180) <= 45


def _lsr_desc(r: dict) -> str:
    code = str(r.get("type_code") or "")
    desc = LSR_TYPES.get(code) or _label(str(r.get("type_text") or "storm report").lower(), 30)
    mag, unit = _num(r.get("magnitude")), str(r.get("unit") or "")
    if mag is not None and unit in ("mph", "kt"):
        desc += f" {mag:.0f} {unit}"
    elif mag is not None and unit == "in":
        desc += f" {mag:.2f} in"
    elif mag is None and _num(r.get("remark_gust_mph")) is not None:
        desc += f" {_num(r.get('remark_gust_mph')):.0f} mph"
    flags = [LSR_FLAGS[f] for f in ("power_lines", "road_blocked", "road_water", "injury") if f in r["_flags"]]
    if flags:
        desc += " (" + ", ".join(flags) + ")"
    return desc


def _lsr(run: _Run, topics: list[str]) -> list[Fact]:
    reps = run.reports or []
    area = run.where.area
    facts = []
    for t in topics:
        noun = LSR_NOUN.get(t, t)
        rows = []
        for r in reps:
            if not lsr_matches(r, t):
                continue
            rain_only = r.get("type_code") == "R"
            if area == "cell":
                d = r["_d"]
                if d is None or (d > LSR_AREA_M and not r["_in_box"]):
                    continue
                cls = "strong" if d <= LSR_NEAR_M and r["_age_h"] <= LSR_FRESH_H and not rain_only else "weak"
            elif area == "box":
                if not r["_in_box"]:
                    continue
                cls = "strong" if r["_age_h"] <= LSR_FRESH_H and not rain_only else "weak"
            else:
                cls = "weak"
            rows.append((cls, r))
        if not rows:
            span = "within 3 km" if area == "cell" else "in the map area" if area == "box" else "within 30 km"
            facts.append(Fact(f"no local storm reports of {noun} {span} in the last 24 h", "silent",
                              scope="box" if area != "county" else "county", topic=t))
            continue
        rows.sort(key=lambda x: (x[0] != "strong", x[1]["_d"] if x[1]["_d"] is not None else 0, x[1]["_age_h"]))
        cls, r = rows[0]
        if area == "cell":
            where = f"{_dist(r['_d'])} from the post's location"
            scope = "cell" if cls == "strong" else "box"
            span = "within 3 km"
        elif area == "box":
            where, scope, span = "in the map area", "box", "in the map area"
        else:
            where, scope, span = f"{_num(r.get('distance_km')) or 0:.0f} km from the map centre", "county", "within 30 km"
        n = len(rows)
        if n > 1:
            txt = f"{n} reports of {LSR_SHORT.get(t, noun)} {span} in 24 h; nearest {where} {_at(r['_t'], run.now)}: {_lsr_desc(r)}"
        else:
            txt = f"{_lsr_desc(r)} {where} {_at(r['_t'], run.now)}"
        facts.append(Fact(txt, "supports", cls, scope, r["_d"], t))
    return facts


def _evac(run: _Run, topics: list[str]) -> list[Fact]:
    v = run.v("evacuation_orders")
    asof = parse_time(v.get("updated_at"))
    zone = (run.where.zone or "A").upper()
    active = []
    for o in v.get("orders") or []:
        if not isinstance(o, dict):
            continue
        exp, iss = parse_time(o.get("expires_at")), parse_time(o.get("issued_at"))
        if (exp is not None and exp <= run.now) or (iss is not None and iss > run.now + timedelta(minutes=5)):
            continue
        active.append(o)

    def covers(o):
        z = str(o.get("zone") or "").strip().upper()
        return z in ("", "ALL", "ALL ZONES", "COUNTY", zone, f"ZONE {zone}")

    def desc(o):
        level = _label(o.get("level") or "", 12).lower()
        z = _label(o.get("zone") or "", 12)
        what = f"{level} evacuation order" if level else "evacuation order"
        where = "all of Leon County" if str(o.get("zone") or "").strip().upper() in ("", "ALL", "ALL ZONES", "COUNTY") \
            else f"zone {z}"
        iss = parse_time(o.get("issued_at"))
        return f"{what} in effect for {where}" + (f", issued {_at(iss, run.now)}" if iss else "")

    mine = [o for o in active if covers(o)]
    facts = []
    for t in topics:
        if mine:
            facts.append(Fact(desc(mine[0]) + (f"; {len(mine) - 1} more" if len(mine) > 1 else ""),
                              "supports", "strong", "county", topic=t))
        elif active:
            zs = ", ".join(sorted({_label(o.get("zone") or "?", 12) for o in active}))
            facts.append(Fact(f"{_plural(len(active), 'evacuation order')} in effect in Leon County, for zone {zs} "
                              f"only", "supports", "weak", "county", topic=t))
        else:
            tail = f" (order list updated {_at(asof, run.now)})" if asof else ""
            facts.append(Fact(f"no evacuation orders in effect in Leon County{tail}", "contradicts", "strong",
                              "county", topic=t))
    return facts


HANDLERS = {
    "nws_alerts": _nws, "open_meteo": _open_meteo, "talgov_outages": _talgov, "fl511": _fl511,
    "fema_flood": _fema, "nwps_stages": _nwps, "smart_meter": _meters, "usgs_gauges": _usgs,
    "nhc_storms": _nhc, "iem_lsr": _lsr, "evacuation_orders": _evac,
}


def _dedupe(facts: list[Fact]) -> list[Fact]:
    """Same text written for two topics -> keep the more decisive one, in first-seen order."""
    best: dict[str, Fact] = {}
    order: list[str] = []
    for f in facts:
        k = f.text
        if k not in best:
            best[k] = f
            order.append(k)
        elif f.rank < best[k].rank:
            best[k] = f
    return [best[k] for k in order]


def combine(facts: Iterable[Fact]) -> tuple[str, str | None]:
    """Facts -> (stance, strength). Strong evidence on one side outweighs weak evidence on the other;
    strong on both sides, or weak on both, is 'mixed'."""
    facts = list(facts)
    sup = [f for f in facts if f.stance == "supports"]
    con = [f for f in facts if f.stance == "contradicts"]
    if sup or con:
        ss = ("strong" if any(f.strength == "strong" for f in sup) else "weak") if sup else None
        cs = ("strong" if any(f.strength == "strong" for f in con) else "weak") if con else None
        if sup and con:
            if ss == "strong" and cs == "weak":
                return "supports", "strong"
            if cs == "strong" and ss == "weak":
                return "contradicts", "strong"
            return "mixed", ss
        return ("supports", ss) if sup else ("contradicts", cs)
    if any(f.stance == "silent" for f in facts):
        return "silent", None
    return "unavailable", None


def _evidence(res: Resource, st: dict, fresh: bool, facts: list[Fact]) -> Evidence:
    facts = _dedupe(facts)
    stance, strength = combine(facts)
    return Evidence(resource=res.name, title=res.title, url=st.get("source_url") or res.url,
                    fetched_at=st.get("fetched_at"), fresh=fresh, facts=facts, stance=stance, strength=strength)


def gather(values: dict, status: dict, topics: Iterable[str] | str | None, cell: str | None = None,
           zone: str | None = None, now: datetime | str | None = None, grid: Grid | None = None, *,
           text: str | None = None, alert_statuses: Iterable[str] = frozenset({"Actual"}),
           specificity: int | None = None) -> list[Evidence]:
    """The selected resources' facts for one post, one Evidence per resource in selection order.

    values: {source name: normalized value} of FRESH sources only (from_engine builds it).
    status: {source name: {fresh, fetched_at, source_url, title, ...}} (Engine.source_status() rows).
    topics: detect's topics (heaviest first); cell: the map cell the claim is about (h3) or None;
    zone: the claimed zone (A | B | TLH | FL | OUT) or None; now: the DATA clock (engine.data_now()).
    specificity: detect's TextResult.location for the place that set the zone (0 none, 1 a city /
    county / state name, 2 a specific place); with 1, "Tallahassee" or "Florida" keeps the cell.
    text: the post (only for 'trapped' near water and for matching road names).
    alert_statuses: NWS statuses that count, as engine.context().alert_statuses (live {"Actual"};
    replay {"Actual", "Exercise"}: every fixture alert is an Exercise).
    """
    grid = grid or default_grid()
    now_dt = _as_dt(now) or utcnow()
    where = locate(cell, zone, grid, specificity)
    run = _Run(values or {}, status or {}, now_dt, where, grid, text, frozenset(alert_statuses))
    eff = effective_topics(topics, text)
    out: list[Evidence] = []
    for res in select(topics, text):
        st = (status or {}).get(res.name) or {}
        ts = [t for t in eff if res.name in TOPIC_RESOURCES.get(t, ())]
        if not run.available(res.name):
            out.append(_evidence(res, st, False, [Fact(run.unavailable_text(res.name), "unavailable", topic=ts[0] if ts else None)]))
            continue
        areas, covers = COVERAGE.get(res.name, (set(), "the map area"))
        if where.area not in areas:
            out.append(_evidence(res, st, True, [Fact(f"read only for {covers}; the post is about a place outside it",
                                                      "unavailable", topic=ts[0] if ts else None)]))
            continue
        try:
            facts = HANDLERS[res.name](run, ts)
        except Exception as e:  # noqa: BLE001
            facts = [Fact(f"no readable data ({type(e).__name__})", "unavailable", topic=ts[0] if ts else None)]
        if not facts:
            facts = [Fact("nothing in this feed about the post's topic", "silent", topic=ts[0] if ts else None)]
        out.append(_evidence(res, st, True, facts))
    return out


def ranked_lines(evidence: list[Evidence], limit: int = MAX_LINES) -> list[str]:
    """Evidence lines, most relevant first: strong supports / contradicts, then weak, then silent
    context, then unavailable (only when a fetch time exists); finer scope and nearer first."""
    cands = []
    for ri, e in enumerate(evidence):
        context = RESOURCES[e.resource].context_only if e.resource in RESOURCES else False
        for fi, f in enumerate(e.facts):
            if f.stance == "unavailable" and not e.fetched_at:
                continue
            rank = f.rank * 2 + (1 if f.stance == "silent" and context else 0)
            d = f.distance_m if f.distance_m is not None else float("inf")
            cands.append(((rank, _SCOPE_RANK.get(f.scope, 4), fi, ri, d), e, f))
    cands.sort(key=lambda x: x[0])
    out: list[str] = []
    for _, e, f in cands:
        line = evidence_line(e.title, e.fetched_at, f.text)
        if line not in out:
            out.append(line)
        if len(out) >= limit:
            break
    return out


def summarize(evidence: list[Evidence], now: datetime | str | None = None) -> dict:
    """Fold the evidence into the flags the final-tag rules read and the judge's lines.

    stance: supports | contradicts | mixed | silent | unavailable (no evidence at all is unavailable,
    e.g. fire or medical posts); strength: strong | weak | None.
    cell_support: a supporting fact at cell scope. strong_support / strong_contradiction: such a fact
    exists. weak_only_contradiction: contradicting facts exist and none is strong.
    clear_confirmation: strong support and no contradicting fact (weak support and silent context
    allowed). all_strong_support: the literal reading, every supporting / contradicting fact is
    supports + strong (and there is one).
    has_evidence: some fact is not 'unavailable'. covered: some resource was selected.
    map_wide_absence: the City outage map, fresh, shows no active outage anywhere in the map area and
    contradicts the post (outage or downed line), and there is no storm (_Run.no_storm): a measurement of
    the whole area, not "nothing nearby" (check.py does not let the model's "insufficient" stop a
    MISLEADING then). In a storm the map lags more, so the model may still.
    unavailable: names of resources with no usable data. lines: <= 8 lines, most relevant first.
    resources: [Evidence.to_dict()] for the post's validation record.
    """
    facts = [f for e in evidence for f in e.facts]
    stance, strength = combine(facts)
    sup = [f for f in facts if f.stance == "supports"]
    con = [f for f in facts if f.stance == "contradicts"]
    strong_sup = any(f.strength == "strong" for f in sup)
    strong_con = any(f.strength == "strong" for f in con)
    counts = {s: sum(1 for f in facts if f.stance == s) for s in STANCES}
    map_wide = any(e.resource == "talgov_outages" and f.stance == "contradicts" and f.whole_area
                   for e in evidence for f in e.facts)
    now_dt = _as_dt(now)
    return {
        "stance": stance,
        "strength": strength,
        "cell_support": any(f.scope == "cell" for f in sup),
        "strong_support": strong_sup,
        "strong_contradiction": strong_con,
        "weak_only_contradiction": bool(con) and not strong_con,
        "clear_confirmation": strong_sup and not con,
        "all_strong_support": bool(sup) and not con and all(f.strength == "strong" for f in sup),
        "has_evidence": any(f.stance != "unavailable" for f in facts),
        "map_wide_absence": map_wide,
        "covered": bool(evidence),
        "counts": counts,
        "unavailable": [e.resource for e in evidence if e.stance == "unavailable"],
        "lines": ranked_lines(evidence),
        "resources": [e.to_dict() for e in evidence],
        "at": iso(now_dt) if now_dt else None,
    }


def from_engine(engine, now: datetime | None = None, exclude: Iterable[str] = ()) -> tuple[dict, dict]:
    """(values, status) for gather from a running Engine: values of FRESH registry sources only
    (``engine.states[n].last.value``, ``SourceState.fresh``), status from ``Engine.source_status()``.
    Sources outside the registry (a 'reports' pseudo-source, for one) are never read: no circular
    evidence. ``exclude``: sources to leave out (each then gives "not used (source unchecked)")."""
    now = now or utcnow()
    exclude = set(exclude or ())
    full = engine.source_status(now)
    status = {}
    for n, s in full.items():
        if n not in RESOURCES:
            continue
        status[n] = {k: s.get(k) for k in ("fresh", "ok", "fetched_at", "source_url", "title", "error", "killed",
                                            "kind", "stale_after_s", "age_s")}
        if n in exclude:
            status[n]["excluded"] = True
    values = {}
    for n, st in engine.states.items():
        if n in exclude:
            continue
        if n in RESOURCES and st.fresh(now) and st.last is not None and isinstance(st.last.value, dict):
            values[n] = st.last.value
    return values, status


def gather_from_engine(engine, topics: Iterable[str] | str | None, cell: str | None = None,
                       zone: str | None = None, *, text: str | None = None, specificity: int | None = None,
                       exclude: Iterable[str] = ()) -> list[Evidence]:
    """gather() on an Engine's fresh official values, at its data clock, with its alert statuses."""
    values, status = from_engine(engine, exclude=exclude)
    return gather(values, status, topics, cell, zone, engine.data_now(), engine.grid, text=text,
                  alert_statuses=engine.context().alert_statuses, specificity=specificity)
