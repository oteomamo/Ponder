"""The official picture for a zone or cell, built from the heatmap's fresh sources.

This is what a post's claim is compared against (detect reads it; the resident card is worded
from it). Only fresh sources count; a stale or missing source is reported as unknown, never as
"nothing happening".
"""
from __future__ import annotations

import math
from datetime import datetime
from zoneinfo import ZoneInfo

from ..scoring import alert_hits
from ..sources.base import iso, parse_time, utcnow

LOCAL_TZ = ZoneInfo("America/New_York")
SUBS = ("alerts", "wind", "flood", "outage", "roads")


def local_time(t: str | datetime | None, with_date: bool = False) -> str | None:
    dt = parse_time(t)
    if dt is None:
        return None
    lt = dt.astimezone(LOCAL_TZ)
    s = lt.strftime("%I:%M %p").lstrip("0")
    return f"{s} {lt.strftime('%Z')}, {lt.strftime('%b')} {lt.day}" if with_date else s


def _fresh_value(engine, name: str):
    st = engine.states.get(name)
    if st is None or not st.fresh(utcnow()):
        return None
    return st.last.value


def official_picture(engine, zones, zone: str | None = None, cell: str | None = None) -> dict:
    if engine.cells is None:
        return {"ready": False}
    if zone:
        cells = list(zones.zones[zone]["cells"])
    elif cell:
        cells = [cell]
        zone = zones.zone_of_cell(cell)
    else:
        cells = [c.h3 for c in engine.grid.cells]
    feats = {f["properties"]["h3"]: f["properties"] for f in engine.cells["features"]}
    meta = engine.cells["meta"]
    per_cell = {}
    for c in cells:
        p = feats.get(c)
        if p is None:
            continue
        per_cell[c] = {"score": p["score"], "confidence": p["confidence"]["label"],
                       **{k: p["subscores"][k]["value"] for k in SUBS},
                       "details": {k: p["subscores"][k]["detail"] for k in SUBS},
                       "in_flood_zone": bool(p["flood_zone"] and p["flood_zone"]["in_sfha"])}

    def zmax(k):
        vals = [v[k] for v in per_cell.values() if v[k] is not None]
        return max(vals) if vals else None

    status = engine.source_status()
    data_now = engine.data_now()

    alerts_v = _fresh_value(engine, "nws_alerts")
    alerts = None
    if alerts_v is not None:
        hits = alert_hits(engine.grid, alerts_v.get("alerts") or [], data_now, engine.context().alert_statuses)
        seen = {}
        for c in cells:
            for h in hits.get(c, []):
                seen.setdefault(h.event, {"event": h.event, "severity": h.severity, "urgency": h.urgency,
                                          "headline": h.headline, "ends": h.ends, "floor": h.floor})
        alerts = list(seen.values())

    ev_v = _fresh_value(engine, "evacuation_orders")
    evac = {"known": ev_v is not None or alerts is not None, "county_list_known": ev_v is not None,
            "orders": [], "nws_evacuation_alerts": [], "verified_at": None, "source": None}
    if ev_v is not None:
        evac["orders"] = [o for o in ev_v.get("orders") or [] if not zone or o.get("zone") in (zone, "all", None)]
        evac["verified_at"] = status["evacuation_orders"]["fetched_at"]
        evac["data_as_of"] = ev_v.get("updated_at")
        evac["source"] = ev_v.get("source")
    if alerts is not None:
        evac["nws_evacuation_alerts"] = [a for a in alerts if "evacuation" in a["event"].lower()]
    evac["in_effect"] = bool(evac["orders"] or evac["nws_evacuation_alerts"])

    out_v = _fresh_value(engine, "talgov_outages")
    outages = None
    if out_v is not None:
        from ..grid import geojson_to_shape
        outages = []
        cellset = set(cells)
        for o in out_v.get("outages") or []:
            g = geojson_to_shape(o.get("geometry"))
            if g is None:
                continue
            hit = [c for c in engine.grid.cells_intersecting(g) if c in cellset]
            if hit:
                start = parse_time(o.get("start"))
                outages.append({"id": o.get("id"), "cell": hit[0], "start": o.get("start"),
                                "age_h": None if start is None else round((data_now - start).total_seconds() / 3600, 1),
                                "customers_out": o.get("customers_out"), "cause": o.get("cause")})

    storm = None
    nhc_v = _fresh_value(engine, "nhc_storms")
    if nhc_v is not None:
        storms = [s for s in nhc_v.get("storms") or [] if s.get("distance_km") is not None]
        if storms:
            s = min(storms, key=lambda x: x["distance_km"])
            kt = s.get("movement_speed_kt")
            mph = s.get("movement_speed_mph")
            kmh = (kt * 1.852) if isinstance(kt, (int, float)) and kt > 0 else (
                mph * 1.609344 if isinstance(mph, (int, float)) and mph > 0 else None)
            eta = s["distance_km"] / kmh if kmh else None
            storm = {"name": s.get("name"), "classification": s.get("classification"),
                     "intensity_kt": s.get("intensity_kt"), "distance_km": round(s["distance_km"]),
                     "eta_hours": None if eta is None else round(eta, 1),
                     "eta_text": None if eta is None else f"about {max(1, int(math.floor(eta + 0.5)))} hours"}
        else:
            storm = {"name": None, "none_active": True}

    srcs = ["nws_alerts", "open_meteo", "talgov_outages", "fl511", "nwps_stages", "fema_flood", "evacuation_orders", "nhc_storms"]
    return {
        "ready": True,
        "zone": zone, "cells": cells,
        "data_time": iso(data_now), "data_time_local": local_time(data_now, with_date=True),
        "mode": engine.mode, "scenario": engine.scenario, "simulated": engine.mode == "replay",
        "max": {k: zmax(k) for k in ("score",) + SUBS},
        "per_cell": per_cell,
        "alerts": alerts,
        "evacuation": evac,
        "outages": outages,
        "storm": storm,
        "sources": {n: {"title": status[n]["title"], "url": status[n]["source_url"], "fetched_at": status[n]["fetched_at"],
                        "fresh": status[n]["fresh"]} for n in srcs if n in status},
        "computed_at": meta["computed_at"],
    }
