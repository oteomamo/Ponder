"""The resources registry: which official source can check which kind of post.

This is the "middle ground" between a post and the official websites. The keyword filter
(detect.keywords.analyze) names the post's topics; ``select(topics)`` picks the resources that can
check them, in a fixed order; ``danger_map.validate.evidence.gather`` then reads each selected
resource's fresh normalized value and writes a few facts.

One entry per data source the engine knows (danger_map/sources/SOURCE_MODULES). ``title``, ``url``,
``cadence_s`` and ``kind`` mirror the source classes. ``confirms`` and
``contradicts`` list the topics whose posts the resource can confirm or contradict; a
``context_only`` resource confirms and contradicts nothing (its facts are always ``silent``).

Topics are the keyword filter's: outage, downed_line, flood, wind, road_closure, evacuation, fire,
plus the life kinds trapped and medical. Fire and medical have no official source. Trapped borrows
the flood resources when the post is about water, and has none otherwise.

Pure data plus three small functions; imports nothing heavy (no torch, no shapely, no engine).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

STALE_FACTOR = 3
SCOPES = ("cell", "box", "county", "region")
TOPICS = ("outage", "downed_line", "flood", "wind", "road_closure", "evacuation", "fire", "medical", "trapped")


@dataclass(frozen=True)
class Resource:
    name: str
    title: str
    url: str
    provides: str
    fields: tuple[str, ...]
    confirms: tuple[str, ...]
    contradicts: tuple[str, ...]
    scope: str
    cadence_s: int
    notes: str
    kind: str = "live"
    context_only: bool = False
    page: str | None = None
    radius_m: float | None = None
    live: bool = True

    @property
    def stale_after_s(self) -> int:
        return STALE_FACTOR * self.cadence_s

    def to_dict(self) -> dict:
        return {"name": self.name, "title": self.title, "url": self.url, "page": self.page,
                "provides": self.provides, "fields": list(self.fields), "confirms": list(self.confirms),
                "contradicts": list(self.contradicts), "scope": self.scope, "radius_m": self.radius_m,
                "cadence_s": self.cadence_s, "stale_after_s": self.stale_after_s, "kind": self.kind,
                "context_only": self.context_only, "live": self.live, "notes": self.notes}


_DAY = 24 * 3600

_LIST = [
    Resource(
        name="nws_alerts",
        title="NWS active alerts",
        url="https://api.weather.gov/alerts/active?area=FL&status=actual",
        page="https://www.weather.gov/tae/",
        provides="Watches, warnings and advisories the National Weather Service has in effect for Florida, "
                 "each with its event, severity, urgency, end time and area (a county or zone list, or a "
                 "storm-based polygon).",
        fields=("alerts[].event", "status", "message_type", "severity", "urgency", "ends", "headline",
                "geometry (polygon or null)", "same / ugc (area codes)", "ended", "emergency", "damage_threat"),
        confirms=("flood", "wind", "downed_line", "outage", "evacuation"),
        contradicts=("wind",),
        scope="county",
        cadence_s=300,
        notes="An alert counts when it is live (alert_is_live) and covers the post: a polygon covering the "
              "post's cell (cell scope, strong), a polygon over another part of the map area (weak), or a "
              "zone-based alert naming Leon County, SAME 012073 / FLC073 / FLZ017 (county scope, strong). "
              "Strong for flood: Flood / Flash Flood / Storm Surge Warning; for wind and downed_line: High "
              "Wind / Tornado / Hurricane / Tropical Storm / Extreme Wind / Severe Thunderstorm Warning (weak "
              "for outage); for evacuation: any event naming an evacuation. Advisories are weak, watches "
              "are silent. A missing alert never contradicts a post (it only lets a flood or wind "
              "forecast contradict strongly), except a declared event: a wind post that says a hurricane or "
              "tropical storm is happening or coming is contradicted strongly when no hurricane, tropical "
              "storm or storm surge watch or warning is in effect; a tornado claim when no tornado or severe "
              "thunderstorm watch or warning is, strongly only in calm weather. Replay alerts carry status "
              "Exercise.",
    ),
    Resource(
        name="open_meteo",
        title="Open-Meteo forecast (gusts, rain)",
        url="https://api.open-meteo.com/v1/forecast",
        page="https://open-meteo.com/",
        provides="Forecast wind gusts (mph) and hourly rain (in/hr) from now to +6 h at 9 points over the "
                 "map area (about one point per square kilometre).",
        fields=("points[].max_gust_mph", "max_rain_in_hr", "current_gust_mph", "current_rain_in_hr",
                "hourly[] (time, gust_mph, precip_in)", "model_time"),
        confirms=("wind", "flood", "downed_line"),
        contradicts=("wind", "flood"),
        scope="box",
        cadence_s=900,
        notes="A forecast, not an observation, so its support is always weak (gusts >= 39 mph, rain >= "
              "0.5 in/hr). Gusts under 20 mph contradict wind damage: strong only when no wind alert is "
              "live and no local storm report of wind damage is near, else weak. Rain under 0.01 in/hr "
              "contradicts flooding: strong only when no flood alert is live, no nearby gauge is at "
              "flood stage and no storm report of flooding is near; silent when there is one (river flooding "
              "outlasts the rain). Light rain under 0.25 in/hr contradicts weakly. For a downed-line post, "
              "gusts of 39 mph or more support weakly; lower gusts are context.",
    ),
    Resource(
        name="talgov_outages",
        title="City of Tallahassee electric outages",
        url="https://outagemap.talgov.com/",
        provides="Active electric outages from the City of Tallahassee Utilities outage map: location, "
                 "start time, customers out, cause and crew status (restored outages drop out).",
        fields=("outages[].geometry (point)", "start", "estimated_restore", "customers_out", "cause",
                "status", "in_box", "customers_out_in_box", "upstream_updated_at", "mode"),
        confirms=("outage", "downed_line"),
        contradicts=("outage", "downed_line"),
        scope="cell",
        radius_m=400.0,
        cadence_s=300,
        notes="An outage within 400 m of the post's cell supports strongly (cell scope); one elsewhere in "
              "the map area supports weakly. No outage in the map area while the feed is fresh contradicts "
              "weakly, because outage maps lag. A downed-line post: an outage near the post supports it (strongly "
              "when its cause is a line or pole); no outage anywhere in the map area contradicts it, because a "
              "live line on the ground trips its circuit: strongly when there is no storm either (no wind "
              "alert, no storm report of wind damage or downed lines within 3 km, forecast gusts under 39 "
              "mph), else weakly. Read for the map area plus 1 km.",
    ),
    Resource(
        name="fl511",
        title="FL511 traffic incidents and closures",
        url="https://fl511.com/list/events/traffic",
        provides="Road closures, crashes and flooded roads in Leon County from FL511, with the road name, "
                 "type, start time and a point or line on the road.",
        fields=("incidents[].road", "type", "is_closure", "is_crash", "flood_related", "planned", "start",
                "end", "geometry (point or line)"),
        confirms=("road_closure",),
        contradicts=("road_closure",),
        scope="cell",
        radius_m=500.0,
        cadence_s=300,
        notes="A closure, crash or flooded road within 500 m of the post's cell supports strongly; one on a "
              "road the post names, farther away, supports weakly. None within 500 m contradicts weakly "
              "(FL511 lags). Planned construction never confirms a post.",
    ),
    Resource(
        name="fema_flood",
        title="FEMA flood hazard zones (NFHL)",
        url="https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28",
        page="https://msc.fema.gov/portal/home",
        provides="FEMA flood hazard zones: whether a place is in a Special Flood Hazard Area (the 1% annual "
                 "chance floodplain, zones A and AE).",
        fields=("zones[].fld_zone", "zone_subty", "sfha", "geometry (polygon)"),
        confirms=(),
        contradicts=(),
        scope="cell",
        cadence_s=30 * _DAY,
        kind="static",
        context_only=True,
        notes="Context for flood posts: says whether the post's cell is in a flood zone. A map of risk, not "
              "of current water, so it never supports or contradicts.",
    ),
    Resource(
        name="nwps_stages",
        title="NOAA NWPS gauge flood stages",
        url="https://api.water.noaa.gov/nwps/v1/gauges",
        page="https://water.noaa.gov/",
        provides="Observed water level at the drainage-ditch and creek gauges in and near the map area, "
                 "with each gauge's flood stages (action, minor, moderate, major).",
        fields=("gauges[].lid", "name", "lat / lon", "in_service", "observed_stage_ft", "observed_time",
                "flood_category", "thresholds_ft", "distance_km", "relevance"),
        confirms=("flood",),
        contradicts=(),
        scope="cell",
        radius_m=500.0,
        cadence_s=900,
        notes="An in-service gauge observed within 3 h at minor, moderate or major flood stage supports "
              "strongly within 500 m of it (1.5 km for cells in a FEMA flood zone, the scorer's rule), "
              "weakly elsewhere. Gauges below flood stage are silent here; they let the rain forecast "
              "contradict strongly.",
    ),
    Resource(
        name="smart_meter",
        title="Smart-meter pings (simulated)",
        url="simulated://smart-meter-pings",
        provides="SIMULATED: the share of smart meters in each map cell that answered the last poll.",
        fields=("cells{h3: fraction responding 0..1}", "meters_total", "simulated"),
        confirms=("outage",),
        contradicts=("outage",),
        scope="cell",
        cadence_s=300,
        kind="simulated",
        live=False,
        notes="Simulated data (no public meter feed). Under 50% responding in the post's cell supports "
              "strongly, 50-90% weakly; 90% or more contradicts weakly. Not polled in live mode unless "
              "SIMULATE_METERS=1; while it is off it gives an unavailable fact.",
    ),
    Resource(
        name="svi",
        title="CDC/ATSDR Social Vulnerability Index 2022 (tracts)",
        url="https://services3.arcgis.com/ZvidGQkLaDJxRSJ2/arcgis/rest/services/"
            "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/FeatureServer/2",
        page="https://www.atsdr.cdc.gov/place-health/php/svi/",
        provides="How socially vulnerable each census tract is (CDC percentile rank).",
        fields=("tracts[].fips", "rpl_themes", "e_totpop", "geometry"),
        confirms=(),
        contradicts=(),
        scope="cell",
        cadence_s=30 * _DAY,
        kind="static",
        context_only=True,
        notes="Not used to check posts: it says who is vulnerable, not what is happening. The scorer "
              "reads it as the vulnerability multiplier.",
    ),
    Resource(
        name="usgs_gauges",
        title="USGS stream gauges (gauge height)",
        url="https://api.waterdata.usgs.gov/ogcapi/v1/collections/latest-continuous/items",
        page="https://waterdata.usgs.gov/",
        provides="Latest gauge height at USGS stream gauges within about 20 km of the map area.",
        fields=("gauges[].site_no", "name", "gauge_height_ft", "time", "distance_km"),
        confirms=(),
        contradicts=(),
        scope="region",
        cadence_s=900,
        kind="context",
        context_only=True,
        notes="Context for flood posts only: USGS publishes no flood stages, and the nearest active site "
              "(Ochlockonee River near Havana, about 15 km) is in another basin. Flood stage comes from "
              "nwps_stages.",
    ),
    Resource(
        name="nhc_storms",
        title="NHC active tropical cyclones",
        url="https://www.nhc.noaa.gov/CurrentStorms.json",
        page="https://www.nhc.noaa.gov/",
        provides="Active tropical cyclones: position, strength, movement and distance from the map area.",
        fields=("storms[].name", "classification", "intensity_kt", "lat / lon", "movement_dir",
                "movement_speed_mph", "distance_km", "last_update"),
        confirms=("wind",),
        contradicts=("wind",),
        scope="region",
        cadence_s=300,
        kind="context",
        notes="Context for wind posts: where the nearest storm is and roughly when it could arrive at its "
              "current speed. A storm far away neither confirms nor rules out local damage. A wind post that "
              "says a hurricane or tropical storm is happening or coming (not one that has passed) is "
              "checked: no active cyclone, or the nearest more than 1,000 km away, contradicts it strongly; "
              "one within 300 km supports it weakly.",
    ),
    Resource(
        name="iem_lsr",
        title="IEM local storm reports (NWS)",
        url="https://mesonet.agron.iastate.edu/geojson/lsr.geojson",
        page="https://mesonet.agron.iastate.edu/lsr/",
        provides="NWS Tallahassee local storm reports from the last 24 h (spotters, 911 centres, mesonets): "
                 "trees and power lines down, wind gusts, flooding, blocked roads, within 30 km.",
        fields=("reports[].time", "type_code", "type_text", "hazard (wind / flood / roads / other)",
                "magnitude", "unit", "lat / lon (rounded to 0.01 deg)", "flags (power_lines, road_blocked, "
                "road_water, injury)", "distance_km", "in_box"),
        confirms=("flood", "wind", "downed_line", "road_closure"),
        contradicts=(),
        scope="cell",
        radius_m=1000.0,
        cadence_s=300,
        kind="context",
        notes="A matching report within 1 km of the post's cell in the last 6 h supports strongly; within "
              "3 km or older (up to 24 h) weakly. Positions are rounded to about 1 km. Reports are sparse, "
              "so none nearby is silent.",
    ),
    Resource(
        name="empower",
        title="HHS emPOWER electricity-dependent Medicare beneficiaries (ZIP)",
        url="https://services2.arcgis.com/ZQ4jTQn6k7VPXEwO/arcgis/rest/services/"
            "HHS_emPOWER_REST_Service_Public/FeatureServer/1",
        page="https://empowerprogram.hhs.gov/",
        provides="How many Medicare beneficiaries in each ZIP code rely on electricity-dependent equipment.",
        fields=("zips[].zip", "electricity_dependent (11 = 1-11)", "medicare_beneficiaries", "as_of", "geometry"),
        confirms=(),
        contradicts=(),
        scope="region",
        cadence_s=30 * _DAY,
        kind="static",
        context_only=True,
        notes="Not used to check posts: de-identified counts per ZIP code, never a person's location.",
    ),
    Resource(
        name="evacuation_orders",
        title="Evacuation orders (county emergency management)",
        url="https://www.leoncountyfl.gov/ei/",
        provides="Evacuation orders in effect from Leon County Emergency Management: zone, level "
                 "(mandatory or voluntary), issue and expiry time.",
        fields=("orders[].zone", "level", "area_desc", "issued_at", "expires_at", "updated_at", "source"),
        confirms=("evacuation",),
        contradicts=("evacuation",),
        scope="county",
        cadence_s=300,
        kind="context",
        live=False,
        notes="A known list with no order in effect contradicts an evacuation post strongly; an order for "
              "the post's zone (or all zones) supports strongly, one for another zone weakly. Replay only: "
              "Leon County has no machine-readable feed, so in live mode the list is unavailable and an "
              "empty list is never assumed.",
    ),
]

RESOURCES: dict[str, Resource] = {r.name: r for r in _LIST}

TOPIC_RESOURCES: dict[str, tuple[str, ...]] = {
    "outage": ("talgov_outages", "smart_meter", "nws_alerts"),
    "downed_line": ("talgov_outages", "nws_alerts", "iem_lsr", "open_meteo"),
    "flood": ("nws_alerts", "nwps_stages", "usgs_gauges", "open_meteo", "fema_flood", "iem_lsr"),
    "road_closure": ("fl511", "iem_lsr"),
    "wind": ("nws_alerts", "open_meteo", "iem_lsr", "nhc_storms"),
    "evacuation": ("evacuation_orders", "nws_alerts"),
    "fire": (),
    "medical": (),
    "trapped": (),
}

UNCOVERED: dict[str, str] = {
    "fire": "No official feed here reports fires, so no official source can check this post: it can only be "
            "UNVERIFIED (or MISLEADING by the detect rules).",
    "medical": "No official feed reports medical needs, so no official source can check this post: it can "
               "only be UNVERIFIED (or MISLEADING by the detect rules).",
    "trapped": "A person trapped is checked against the flood resources when the post is about water "
               "(flooding, rising water, a car in water); otherwise no official source can check it.",
}

TRAPPED_RULE = ("the flood resources when the post's topics include flood or its text is about water, "
                "otherwise none")

WATER_RX = re.compile(
    r"\b(?:water|waters|flood\w*|under ?water|submerged|drown\w*|swept (?:away|off|downstream)|"
    r"wading|waist[- ]deep|knee[- ]deep|chest[- ]deep|neck[- ]deep|"
    r"(?:in|into|from) the (?:creek|river|ditch|canal|lake|pond|current)|"
    r"(?:creek|river|ditch|canal|lake) (?:is |has )?(?:over|overflow\w*|rising|risen|out of its banks)|"
    r"by boat|need(?:s|ed)? a boat|(?:swift|strong|fast) current)\b",
    re.I)

EVIDENCE_LINE_FORMAT = ('"<source title>, fetched <HH:MM> <TZ>: <fact>." One plain sentence per line, facts '
                        "only (never whether they support the post), at most 8 lines of at most 200 characters, "
                        "times in America/New_York")


def norm_topics(topics: Iterable | str | None) -> list[str]:
    """Lower-case, strip and de-duplicate, keeping order. A bare string is one topic."""
    if topics is None:
        return []
    if isinstance(topics, str):
        topics = [topics]
    out: list[str] = []
    for t in topics:
        if t is None:
            continue
        s = str(t).strip().lower()
        if s and s not in out:
            out.append(s)
    return out


def is_water(topics: Iterable | str | None, text: str | None = None) -> bool:
    """Is the post about water? (flood among its topics, or water words in its text)."""
    return "flood" in norm_topics(topics) or bool(text and WATER_RX.search(str(text)))


def effective_topics(topics: Iterable | str | None, text: str | None = None) -> list[str]:
    """The topics the resources check: ``trapped`` becomes ``flood`` when the post is about water and
    is dropped otherwise; ``medical``, ``fire`` and unknown topics stay (they select nothing)."""
    ts = norm_topics(topics)
    out: list[str] = []
    for t in ts:
        if t == "trapped":
            t = "flood" if is_water(ts, text) else None
        if t and t not in out:
            out.append(t)
    return out


def topic_resources(topic: str, text: str | None = None, topics: Iterable | str | None = None) -> tuple[str, ...]:
    """Resource names for one topic (``trapped`` needs the text or the other topics to decide)."""
    t = str(topic or "").strip().lower()
    if t == "trapped":
        return TOPIC_RESOURCES["flood"] if is_water(list(norm_topics(topics)) + [t], text) else ()
    return TOPIC_RESOURCES.get(t, ())


def select(topics: Iterable | str | None, text: str | None = None) -> list[Resource]:
    """Topics (detect's ``topics``, heaviest first) -> ordered unique list of Resource.

    Unknown topics (``life_safety``, ``injured``, ...) select nothing. ``text`` (the post) only matters
    for ``trapped``: water words in it select the flood resources."""
    names: list[str] = []
    for t in effective_topics(topics, text):
        for n in TOPIC_RESOURCES.get(t, ()):
            if n not in names:
                names.append(n)
    return [RESOURCES[n] for n in names]


def uncovered(topics: Iterable | str | None, text: str | None = None) -> list[str]:
    """The post's topics that no resource can check (fire, medical, trapped away from water, unknown)."""
    ts = norm_topics(topics)
    return [t for t in ts if not topic_resources(t, text, ts)]


def registry_json() -> dict:
    """The registry for GET /resources (JSON-ready)."""
    return {
        "resources": [r.to_dict() for r in _LIST],
        "topics": {t: list(v) for t, v in TOPIC_RESOURCES.items()},
        "uncovered": dict(UNCOVERED),
        "trapped_rule": TRAPPED_RULE,
        "context_only": [r.name for r in _LIST if r.context_only],
        "scopes": list(SCOPES),
        "evidence_line_format": EVIDENCE_LINE_FORMAT,
        "count": len(_LIST),
    }
