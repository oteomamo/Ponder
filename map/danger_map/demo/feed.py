"""A feed of checked posts and what it adds up to: clusters, help pins, zone flags, counters.

One code path for every post, whether it comes from a demo scene or a visitor's test post:
``await Feed.submit(post)`` resolves the author's location code, runs the post through the real
detect pipeline (DetectBridge), and updates the copy-paste clusters, the help-needed pins and the
"target of false claim" zone flags. Tags are never written here; they come only from detect.
The feed reads the official cell scores, never writes them.

Two hooks are used by the live app only; the demo leaves both None:
  validator   async (post, detect result, location) -> result: the validation step after detect,
              whose final tag, reasons, note and ``validation`` record the feed then uses; the
              post's ``ms`` is then the whole check (detect + validation, the model included)
  pin_filter  (checked post) -> bool: which posts may raise help pins (active posts only)
A post's ``poster`` (when present) is its author identity for clusters and help pins.
"""
from __future__ import annotations

import re
import time
from collections import Counter

from ..sources.base import parse_time
from . import help_layer

ZONE_RX = re.compile(r"\bzone\s+([A-Z])\b", re.I)
CAMPAIGN_MIN = 5
FLAG_MIN = 3
HELP_NOTE = "Help-needed layer from checked posts. It never changes the danger score."


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", s.lower()))


def _similar(a: str, b: str) -> bool:
    ta, tb = _tokens(a), _tokens(b)
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.6


def claimed_zone(text: str) -> str | None:
    m = ZONE_RX.search(text or "")
    return m.group(1).upper() if m else None


def empty_counters() -> dict:
    return {"posts_checked": 0, "help_routed": 0, "posts_limited": 0, "avg_check_ms": None}


class Feed:
    def __init__(self, engine, zones, bridge):
        self.engine, self.zones, self.bridge = engine, zones, bridge
        self.validator = None
        self.pin_filter = None
        self.clear(counters=True)

    def clear(self, counters: bool = False) -> None:
        """Drop the posts, clusters, pins and flags. counters=True also restarts the counters
        (a demo scene load keeps them; a demo reset or a test-feed reset does not)."""
        self.feed: list[dict] = []
        self.clusters: list[dict] = []
        self.pins: list[dict] = []
        self.flags: list[dict] = []
        if counters:
            self.counters = empty_counters()
            self._ms: list[float] = []
            self._routed: set = set()

    def reset_window(self) -> None:
        """Forget detect's 30-minute corroboration window."""
        self.bridge.reset()

    def _danger(self) -> dict:
        return {f["properties"]["h3"]: f["properties"]["score"] for f in (self.engine.cells or {}).get("features", [])}

    async def submit(self, post: dict, default_zone: str | None = None, scope=0) -> dict:
        """Check one post and fold it into the feed. -> the checked post.
        default_zone: the zone a post is about when neither its text nor its author's code names one.
        scope: what a routed help request is counted per (the demo's scene id)."""
        loc = self.zones.resolve(post.get("location_code"))
        about = claimed_zone(post.get("text", "")) or loc.zone or default_zone
        t0 = time.perf_counter()
        res = await self.bridge.check(post)
        if self.validator is not None:
            res = await self.validator(post, res, loc)
            if res.get("error") is None:
                res = {**res, "ms": round((time.perf_counter() - t0) * 1000.0, 1)}
        return self.fold(post, res, loc, about, scope)

    def fold(self, post: dict, res: dict, loc, about, scope=0) -> dict:
        """Fold one checked post into the feed (no awaits: atomic on the event loop). -> the checked post."""
        checked = {**post, "location": loc.to_dict(), "claimed_zone": about,
                   "tag": res.get("tag"), "reasons": res.get("reasons") or [], "note": res.get("note") or "",
                   "next_step": res.get("next_step") or "", "topics": res.get("topics") or [],
                   "importance": res.get("importance"), "cluster": res.get("cluster"), "rule": res.get("rule"),
                   "ms": res.get("ms") or 0.0, "error": res.get("error"), "official_source": res.get("official_source"),
                   "limited": res.get("tag") == "MISLEADING", "checked": res.get("error") is None,
                   "index": len(self.feed)}
        if "validation" in res:
            checked["validation"] = res["validation"]
        checked["services"] = sorted(help_layer.services_for(help_layer.topics_of(checked))) if checked["checked"] else []
        self.feed.append(checked)
        self._count(checked)
        self._cluster(checked)
        self.refresh_pins(scope)
        self._flags()
        return checked

    def _count(self, checked: dict) -> None:
        if checked["checked"]:
            self.counters["posts_checked"] += 1
            self._ms.append(float(checked.get("ms") or 0))
            self.counters["avg_check_ms"] = round(sum(self._ms) / len(self._ms), 1)
        if checked["limited"]:
            self.counters["posts_limited"] += 1

    def refresh_pins(self, scope=0) -> None:
        """Recompute the help pins from the checked posts (those pin_filter allows, when set)."""
        before = {(p["cell"], p["service"]): p["help"] for p in self.pins}
        ok = self.pin_filter
        self.pins = help_layer.compute([p for p in self.feed if p["checked"] and (ok is None or ok(p))], self._danger())
        for p in self.pins:
            p["previous"] = before.get((p["cell"], p["service"]))
            key = (scope, p["cell"], p["service"])
            if key not in self._routed:
                self._routed.add(key)
        self.counters["help_routed"] = len(self._routed)

    def rebuild(self, posts: list[dict], routed=()) -> None:
        """Rebuild clusters, pins, flags and counters from already checked posts (a reload, a prune)."""
        self.clear(counters=True)
        self._routed = {tuple(k) for k in routed}
        for p in posts:
            p["cluster_key"] = None
        for i, p in enumerate(posts):
            p["index"] = i
            self.feed.append(p)
            self._count(p)
            self._cluster(p)
        self.refresh_pins()
        self._flags()

    def _cluster(self, p: dict):
        key = p.get("cluster")
        copy = help_layer.is_copy_paste(p)
        target = None
        for c in self.clusters:
            if key is not None and c["key"] == key:
                target = c
                break
            if key is None and c["copy_paste"] and _similar(c["text"], p.get("text", "")):
                target = c
                break
        if target is None:
            if key is None and not copy:
                return
            target = {"key": key if key is not None else f"copy-{p['id']}", "copy_paste": copy, "text": p.get("text", ""),
                      "post_ids": [], "locals": set(), "times": [], "tags": Counter(), "reasons": []}
            self.clusters.append(target)
            for q in self.feed[:-1]:
                if q.get("cluster_key") is None and q.get("checked") and _similar(target["text"], q.get("text", "")):
                    self._add_to(target, q)
        self._add_to(target, p)
        target["copy_paste"] = target["copy_paste"] or copy

    def _add_to(self, target: dict, p: dict):
        target["post_ids"].append(p["id"])
        if p["location"]["local"]:
            target["locals"].add(p.get("poster") or p.get("author"))
        t = parse_time(p.get("posted_at"))
        if t:
            target["times"].append(t)
        if p.get("tag"):
            target["tags"][p["tag"]] += 1
        for r in p.get("reasons") or []:
            if r not in target["reasons"]:
                target["reasons"].append(r)
        p["cluster_key"] = target["key"]

    def cluster_view(self, c: dict) -> dict:
        times = sorted(c["times"])
        burst = 0
        for i, t in enumerate(times):
            burst = max(burst, sum(1 for u in times[i:] if (u - t).total_seconds() < 60))
        tag = c["tags"].most_common(1)[0][0] if c["tags"] else None
        n = len(c["post_ids"])
        return {"key": c["key"], "count": n, "patterns": 1, "local_sources": len(c["locals"]),
                "text": c["text"], "post_ids": list(c["post_ids"]), "tag": tag, "reasons": list(c["reasons"]),
                "burst_per_min": burst, "span_s": round((times[-1] - times[0]).total_seconds()) if len(times) > 1 else 0,
                "campaign": n >= CAMPAIGN_MIN and len(c["locals"]) == 0 and tag == "MISLEADING",
                "summary": f"{n} posts, 1 pattern, {len(c['locals'])} local source{'s' if len(c['locals']) != 1 else ''}"}

    def cluster_views(self) -> list[dict]:
        return [self.cluster_view(c) for c in self.clusters]

    def _flags(self):
        self.flags = []
        for c in self.clusters:
            v = self.cluster_view(c)
            if v["tag"] != "MISLEADING" or v["count"] < FLAG_MIN:
                continue
            z = claimed_zone(v["text"])
            if z and z in self.zones.zones:
                label = ("target of false evacuation claim" if re.search(r"evacuat", v["text"], re.I)
                         else "target of false claim")
                self.flags.append(self.zones.feature(z, label=label, cluster=v["key"], kind="false_claim_target"))

    def help_geojson(self, **meta) -> dict:
        """The help-needed layer as GET /help returns it. meta: extra keys put first in `meta`."""
        return {"type": "FeatureCollection", "features": help_layer.pin_features(self.pins, self.engine.grid),
                "flags": self.flags, "services": help_layer.SERVICES,
                "meta": {**meta, "pins": len(self.pins), "note": HELP_NOTE}}
