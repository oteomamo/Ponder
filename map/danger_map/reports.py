"""Resident reports: checked live posts that raise one sub-score of their cell.

A checked post is an ACTIVE report while all of these hold (the store decides; see live_posts.py):
its location code resolves to a map cell (1xx) and the post is about that place, its final tag is
not MISLEADING and not null, it is not a question, the admin has not marked it false or resolved,
and it is at most REPORT_TTL_SECONDS old.

Each post reports ONE topic, its leading topic, mapped to one sub-score:

    outage, downed_line            -> outage
    flood; trapped near water      -> flood
    road_closure; a tree on a road -> roads
    wind                           -> wind
    fire, evacuation, medical, trapped (no water), help -> "reports" (weight 0: counts in the max only)

Points per (cell, sub-score), for each report:
    points = clamp(round_half_up(REPORT_POINTS[topic] * trust + extra), 0, REPORT_MAX)
    trust  = DANGER 1.0, VERIFIED 1.0, LIKELY 0.7, UNVERIFIED 0.3; capped at 0.7 when no supporting
             evidence was found at cell scope (detect's support was zone-wide only)
    extra  = +1 per extra independent poster with an active report in the same cell and sub-score,
             at most +2. Posters are counted greedily in post order; a report counts as a new poster
             only when both its session hash and its IP hash differ from every poster counted so far.
The sub-score becomes max(official, the best report's points) and the cell's score is recomputed
with scoring.composite (official floors only; confidence unchanged).

overlay() builds the public payload from the official one without touching it.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from zoneinfo import ZoneInfo

from . import config
from .advice import band_of, next_step
from .scoring import clamp, composite, round_half_up
from .sources.base import iso

LOCAL_TZ = ZoneInfo("America/New_York")
KEY = config.REPORTS_KEY
TOPIC_SUBSCORE = {"outage": "outage", "downed_line": "outage", "flood": "flood", "road_closure": "roads",
                  "wind": "wind"}
SUBSCORE_LABELS = {**config.SUBSCORE_LABELS, KEY: config.REPORTS_LABEL}
USED_FOR = sorted({*TOPIC_SUBSCORE.values(), KEY})
NO_REPORTS = "No active resident reports"
_TREE = re.compile(r"\btrees?\b|\blimbs?\b|\bbranch(?:es)?\b", re.I)
_TREE_ON_ROAD = re.compile(
    r"\b(?:trees?|limbs?|branch(?:es)?)\b[^.!?]{0,40}?\b(?:on|across|blocking|blocks|blocked|in|over|down on)\s+"
    r"(?:the |our |my |a |both )?(?:road|street|st|ave|avenue|rd|drive|dr|lane|lanes|way|blvd|highway|hwy)\b", re.I)
_WATER = re.compile(
    r"\b(?:water|waters|flood\w*|under ?water|submerged|drown\w*|swept (?:away|off|downstream)|wading|"
    r"waist[- ]deep|knee[- ]deep|chest[- ]deep|neck[- ]deep|(?:in|into|from) the (?:creek|river|ditch|canal|lake|pond)|"
    r"by boat|need(?:s|ed)? a boat|(?:swift|strong|fast) current)\b", re.I)


def local_hhmm(t: datetime | None) -> str | None:
    return t.astimezone(LOCAL_TZ).strftime("%H:%M") if t is not None else None


def report_topic(topics, text: str | None = None) -> tuple[str | None, str | None]:
    """A post's (topic, sub-score) from detect's topics (heaviest first, then trapped / medical) and
    its text, or (None, None) when it names nothing reportable."""
    ts = [str(t).strip().lower() for t in (topics or []) if t]
    if not ts:
        return None, None
    t = ts[0]
    if t in ("life_safety", "injured"):
        t = "medical" if t == "injured" else "help"
    text = text or ""
    if t == "trapped":
        return ("trapped", "flood") if ("flood" in ts or _WATER.search(text)) else ("trapped", KEY)
    if t == "wind" and _TREE.search(text) and ("road_closure" in ts or _TREE_ON_ROAD.search(text)):
        return "road_closure", "roads"
    if t in TOPIC_SUBSCORE:
        return t, TOPIC_SUBSCORE[t]
    if t in config.REPORT_POINTS:
        return t, KEY
    return None, None


def trust_for(tag: str | None, cell_support: bool) -> float:
    """Trust of a final tag; full trust needs supporting evidence at cell scope."""
    t = config.REPORT_TRUST.get(str(tag or "").upper(), 0.0)
    return min(t, config.REPORT_ZONE_TRUST_CAP) if not cell_support else t


def base_points(topic: str, trust: float) -> float:
    return config.REPORT_POINTS.get(topic, 0) * trust


@dataclass
class Report:
    id: str
    n: int
    cell: str
    topic: str
    subscore: str
    tag: str
    trust: float
    session: str
    ip: str
    posted_at: datetime
    until: datetime
    text: str | None = None


@dataclass
class Group:
    cell: str
    subscore: str
    reports: list[Report] = field(default_factory=list)
    posters: int = 0
    extra: int = 0
    points: int = 0
    by_post: dict[str, int] = field(default_factory=dict)
    until: datetime | None = None

    @property
    def posts(self) -> list[str]:
        return [r.id for r in self.reports]


def distinct_posters(reports: list[Report]) -> int:
    """Greedy, in post order: a report is a new poster when both its session and its IP hash differ
    from every poster counted so far (like detect's independent-source count)."""
    sessions, ips, n = set(), set(), 0
    for r in sorted(reports, key=lambda r: (r.posted_at, r.n)):
        if r.session in sessions or r.ip in ips:
            continue
        sessions.add(r.session)
        ips.add(r.ip)
        n += 1
    return n


def points_of(topic: str, trust: float, extra: int) -> int:
    return int(clamp(round_half_up(base_points(topic, trust) + extra), 0, config.REPORT_MAX))


def group_reports(reports: list[Report]) -> dict[tuple[str, str], Group]:
    """Active reports -> {(cell, sub-score): Group} with each report's points (extra included)."""
    groups: dict[tuple[str, str], Group] = {}
    for r in sorted(reports, key=lambda r: (r.posted_at, r.n)):
        groups.setdefault((r.cell, r.subscore), Group(r.cell, r.subscore)).reports.append(r)
    for g in groups.values():
        g.posters = distinct_posters(g.reports)
        g.extra = min(config.REPORT_EXTRA_MAX, max(0, g.posters - 1))
        g.by_post = {r.id: points_of(r.topic, r.trust, g.extra) for r in g.reports}
        g.points = max(g.by_post.values())
        g.until = max(r.until for r in g.reports)
    return groups


def reports_source(excluded: bool) -> dict:
    """The pseudo-source listed in meta.sources (the Sources panel's "Resident reports" box)."""
    return {"name": KEY, "title": config.REPORTS_LABEL, "kind": "reports", "fresh": True,
            "used_for": list(USED_FOR), "scored": True, "excluded": bool(excluded)}


def _plural(n: int) -> str:
    return f"{n} resident report{'s' if n != 1 else ''}"


def _blank_reports_sub() -> dict:
    return {"value": None, "fresh": False, "available": False, "weight": 0.0, "label": config.REPORTS_LABEL,
            "detail": NO_REPORTS}


def _top_factor(top: str | None, subs: dict, values: dict, floor: str | None) -> dict | None:
    out = None
    if top:
        out = {"key": top, "label": SUBSCORE_LABELS.get(top, top), "value": round(values[top], 1),
               "detail": subs[top]["detail"]}
    if floor:
        out = {**(out or {}), "floor": floor}
        if not top:
            out.update({"key": "alerts", "label": config.SUBSCORE_LABELS["alerts"]})
    return out


def overlay(base: dict, raw: dict | None, groups: dict[tuple[str, str], Group], excluded: bool,
            info: dict | None = None) -> dict:
    """The public payload: ``base`` (an official payload, never modified) plus the resident reports.

    excluded=True (the viewer unticked "Resident reports"): the official payload with the pseudo-source
    listed as unchecked. raw: {h3: CellResult} behind ``base`` (exact sub-score values), or None
    (a payload restored from the snapshot: the rounded feature values are used)."""
    meta = dict(base.get("meta") or {})
    meta["sources"] = [s for s in meta.get("sources") or [] if s.get("name") != KEY] + [reports_source(excluded)]
    info = dict(info or {})
    if excluded:
        meta["excluded"] = sorted(set(meta.get("excluded") or []) | {KEY})
        meta["excluded_scored"] = sorted(set(meta.get("excluded_scored") or []) | {KEY})
        meta["reports"] = {"excluded": True, "ttl_s": info.get("ttl_s"), "max_points": config.REPORT_MAX}
        return {**base, "meta": meta}

    by_cell: dict[str, dict[str, Group]] = {}
    for (cell, sub), g in groups.items():
        by_cell.setdefault(cell, {})[sub] = g
    features, scores, raised_cells = [], [], 0
    for f in base.get("features") or []:
        p = f.get("properties") or {}
        cell = p.get("h3")
        newp = dict(p)
        newp["official_score"] = p.get("score")
        subs = dict(p.get("subscores") or {})
        cell_groups = by_cell.get(cell) or {}
        listed: list[dict] = []
        if cell_groups:
            r = (raw or {}).get(cell)
            vals = {k: (r.subs[k].value if r is not None and k in r.subs else (subs.get(k) or {}).get("value"))
                    for k in config.SUBSCORE_ORDER}
            raised_any = False
            for sub, g in sorted(cell_groups.items()):
                off = vals.get(sub) if sub != KEY else None
                raised = off is None or g.points > off
                until_txt = local_hhmm(g.until)
                sd = dict(subs.get(sub) or _blank_reports_sub())
                if raised:
                    raised_any = True
                    vals[sub] = float(g.points)
                    sd["value"] = round(float(g.points), 1)
                    sd["available"] = True
                    note = f"includes {_plural(len(g.reports))}, until {until_txt}"
                    sd["detail"] = note[0].upper() + note[1:] if sub == KEY or sd.get("detail") in (None, "", NO_REPORTS) \
                        else f"{sd['detail']}; {note}"
                sd["reports"] = {"points": g.points, "posts": g.posts, "until": iso(g.until), "raised": raised}
                subs[sub] = sd
                for rep in g.reports:
                    item = {"id": rep.id, "topic": rep.topic, "subscore": sub, "tag": rep.tag,
                            "points": g.by_post[rep.id], "until": iso(rep.until), "status": "active",
                            "raises": g.by_post[rep.id] > (off if off is not None else 0)}
                    if rep.text is not None:
                        item["text"] = rep.text
                    listed.append(item)
            if KEY not in subs:
                subs[KEY] = _blank_reports_sub()
            if raised_any:
                raised_cells += 1
                vals[KEY] = cell_groups[KEY].points if KEY in cell_groups else None
                vuln = r.vulnerability if r is not None else (p.get("vulnerability") or 1.0)
                floor = p.get("floor_applied")
                hazard, score, top = composite(vals, vuln, floor)
                newp.update(score=score, band=band_of(score), hazard=None if hazard is None else round(hazard, 2),
                            top_factor=_top_factor(top, subs, vals, floor), next_step=next_step(score, top, floor))
        else:
            subs[KEY] = _blank_reports_sub()
        newp["subscores"] = subs
        newp["reports"] = sorted(listed, key=lambda x: (-x["points"], x["until"] or "", x["id"]))
        if newp.get("score") is not None:
            scores.append(newp["score"])
        features.append({**f, "properties": newp})
    meta["max_score"] = max(scores) if scores else None
    meta["reports"] = {"excluded": False, "active": sum(len(g.reports) for g in groups.values()),
                       "cells": len(by_cell), "raised_cells": raised_cells, "ttl_s": info.get("ttl_s"),
                       "max_points": config.REPORT_MAX, "version": info.get("version")}
    return {**base, "meta": meta, "features": features}


class ReportsLayer:
    """What the engine calls (engine.reports): the store's version and the overlay of its active reports."""

    def __init__(self, store):
        self.store = store

    @property
    def version(self) -> int:
        return self.store.version

    def overlay(self, base: dict, raw: dict | None, excluded: bool) -> dict:
        groups = {} if excluded else group_reports(self.store.active_reports())
        return overlay(base, raw, groups, excluded, {"ttl_s": self.store.ttl_s, "version": self.store.version})
