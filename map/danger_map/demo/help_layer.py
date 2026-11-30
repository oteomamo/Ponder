"""Help-needed layer: checked posts -> service pins per cell. Never touches the danger score.

    service from topic: outage / downed line -> power crew; medical -> EMS;
                        flood / trapped -> rescue; tree / road closure -> road crew
    base  = 0.4 * cell danger score + 0.3 * post importance
          + 2 if medical or trapped keywords
          + 1 per extra independent local report (max +2)
    trust = DANGER 1.0, VERIFIED 1.0, LIKELY 0.7, UNVERIFIED 0.3, MISLEADING 0
    help  = clamp(round(base * trust), 0, 10); 0 adds nothing to the map

Per (cell, service) the pin shows the best post's help score. "Independent local reports" are
distinct local authors with trust > 0 whose post is not part of a copy-paste cluster.
"""
from __future__ import annotations

import re
from collections import defaultdict

from ..scoring import clamp, round_half_up

SERVICES = {
    "power_crew": {"label": "Power crew", "icon": "⚡"},
    "ems": {"label": "EMS", "icon": "✚"},
    "rescue": {"label": "Rescue", "icon": "🛟"},
    "road_crew": {"label": "Road crew", "icon": "🚧"},
}
TRUST = {"DANGER": 1.0, "VERIFIED": 1.0, "LIKELY": 0.7, "UNVERIFIED": 0.3, "MISLEADING": 0.0}

_KW = {
    "outage": r"power (?:is |went )?(?:out|off)|no power|lost power|outage|no electricity|lights (?:are |went )?out|"
              r"(?:street|block|house|neighborhood) is dark|whole (?:street|block) (?:is )?dark|blackout",
    "downed_line": r"power ?lines?|downed line|line(?:s)? down|wires? down|live wire|sparks?|transformer|utility pole|\bpole\b",
    "medical": r"oxygen|medical|insulin|dialysis|cpap|ventilator|injur|hurt|bleeding|chest pain|can'?t breathe|"
               r"unconscious|ambulance|heart attack|seizure|stroke|wheelchair|life support",
    "trapped": r"trapped|stuck (?:in|inside|on)|can'?t get out|on (?:the|our) roof|need(?:s)? rescue|rescue us",
    "flood": r"flood|water (?:is )?rising|under water|underwater|water in (?:the|our) house|swept",
    "tree": r"tree(?:s)? (?:is |are )?(?:down|fell|fallen|came down|across)|fallen tree|tree on",
    "road_closure": r"road (?:is )?(?:closed|blocked)|street (?:is )?(?:closed|blocked)|can'?t get through|debris (?:on|across|blocking)",
}
_RX = {k: re.compile(v, re.I) for k, v in _KW.items()}
_TOPIC_ALIASES = {
    "power": "outage", "power_outage": "outage", "outage": "outage", "electric": "outage",
    "downed_line": "downed_line", "downed_power_line": "downed_line", "power_line": "downed_line", "line_down": "downed_line",
    "medical": "medical", "health": "medical", "ems": "medical",
    "trapped": "trapped", "rescue": "trapped",
    "flood": "flood", "flooding": "flood", "water": "flood",
    "tree": "tree", "tree_down": "tree", "road": "road_closure", "road_closure": "road_closure", "roads": "road_closure",
}


def topics_of(post: dict) -> set[str]:
    """Topics from detect's output when it gives them, plus keyword topics from the text."""
    out = set()
    for t in post.get("topics") or []:
        k = _TOPIC_ALIASES.get(str(t).strip().lower().replace(" ", "_").replace("-", "_"))
        if k:
            out.add(k)
    text = str(post.get("text") or "")
    out |= {k for k, rx in _RX.items() if rx.search(text)}
    return out


def services_for(topics: set[str]) -> set[str]:
    s = set()
    if topics & {"outage", "downed_line"}:
        s.add("power_crew")
    if "medical" in topics:
        s.add("ems")
    if topics & {"flood", "trapped"}:
        s.add("rescue")
    if topics & {"tree", "road_closure"} and not ("tree" in topics and topics & {"outage", "downed_line"}
                                                  and "road_closure" not in topics):
        s.add("road_crew")
    return s


def urgent(topics: set[str]) -> bool:
    return bool(topics & {"medical", "trapped"})


def trust_of(tag: str | None) -> float:
    return TRUST.get(str(tag or "").upper(), 0.0)


def is_copy_paste(post: dict) -> bool:
    return any("COPY" in str(r).upper() for r in post.get("reasons") or [])


def importance_of(post: dict) -> float:
    try:
        x = float(post.get("importance"))
    except (TypeError, ValueError):
        return 5.0
    return clamp(x * 10 if 0 < x <= 1 and isinstance(post.get("importance"), float) else x, 0, 10)


def compute(posts: list[dict], danger: dict[str, int | None]) -> list[dict]:
    """posts: checked posts with location.cell, tag, reasons, topics, importance, text.
    danger: cell -> official danger score (read only)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in posts:
        cell = (p.get("location") or {}).get("cell")
        if not cell or trust_of(p.get("tag")) <= 0:
            continue
        tps = topics_of(p)
        for svc in services_for(tps):
            groups[(cell, svc)].append({"post": p, "topics": tps})

    pins = []
    for (cell, svc), items in groups.items():
        local_authors = {it["post"].get("poster") or it["post"].get("author") for it in items
                         if (it["post"].get("location") or {}).get("local") and not is_copy_paste(it["post"])}
        extra = min(2, max(0, len(local_authors) - 1))
        d = danger.get(cell) or 0
        best = None
        for it in items:
            p = it["post"]
            base = 0.4 * d + 0.3 * importance_of(p) + (2 if urgent(it["topics"]) else 0) + extra
            t = trust_of(p.get("tag"))
            h = int(clamp(round_half_up(base * t), 0, 10))
            cand = (h, t, p, base)
            if best is None or cand[:2] > best[:2]:
                best = cand
        h, t, lead, base = best
        if h <= 0:
            continue
        tag = str(lead.get("tag") or "").upper()
        pins.append({
            "cell": cell, "service": svc, **SERVICES[svc], "help": h,
            "pending": tag == "UNVERIFIED", "tag": tag, "trust": t,
            "danger": d, "base": round(base, 2), "extra_reports": extra,
            "reports": len(local_authors), "posts": [it["post"].get("id") for it in items],
            "lead_post": lead.get("id"),
        })
    pins.sort(key=lambda x: (-x["help"], x["cell"], x["service"]))
    return pins


def pin_features(pins: list[dict], grid) -> list[dict]:
    """Pins as GeoJSON points, nudged apart when one cell has several services."""
    by_cell = defaultdict(list)
    for p in pins:
        by_cell[p["cell"]].append(p)
    feats = []
    for cell, ps in by_cell.items():
        c = grid.by_id.get(cell)
        if c is None:
            continue
        n = len(ps)
        for i, p in enumerate(sorted(ps, key=lambda x: list(SERVICES).index(x["service"]))):
            dx = (i - (n - 1) / 2) * 0.00045
            feats.append({"type": "Feature", "geometry": {"type": "Point", "coordinates": [round(c.lon + dx, 6), round(c.lat, 6)]},
                          "properties": p})
    return feats
