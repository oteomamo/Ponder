"""The live app's GLOBAL post store (used instead of the per-session store for
create_app(reports=True)). Same routes and state shape as danger_map/test_posts.py:

    POST /posts/test         multipart: text (1-500 chars), location_code (100-999 or empty), image (optional)
                             -> {post: <my checked post>, state: <my state>}
    GET  /posts/test         -> my state
    POST /posts/test/reset   -> hides my posts from my feed (their impact stays; only the admin ends it)

One Feed, one detect window, one help layer for every visitor, so reports from different visitors
corroborate each other like real reports. ``test_n`` is one global counter (display name and post
id); detect's author is the stable poster identity "p_" + sha256(session)[:10].

After detect the live validator runs (validate/check.py) and its final tag is what the feed, the help
pins and the score impact use. A post can raise one sub-score of its cell (reports.py) while it is an
ACTIVE report: checked, final tag not MISLEADING and not null, not a question, its location code
resolves to a map cell and the post is about that place (evidence.locate gives area "cell"), not
marked false or resolved by the admin, and at most REPORT_TTL_SECONDS old.

Privacy: a viewer's state holds only their own posts' text and ids. Clusters keep counts plus the
viewer's own ids and text; pins and the help layer keep counts, never another session's ids; cluster
keys are hashed. The session id itself is never stored (only its sha256).

Persistence: DATA_DIR/posts.json (atomic write, mode 0600, at most once a second), reloaded at
startup; it keeps 24 h or 2,000 posts. The test_n counter is saved as its own field (next_n), so
pruning old posts never rewinds it.

Limits: 12 posts a minute per session, 20 per client IP (CF-Connecting-IP, else the peer), 240 in all
(429 with Retry-After); 100 visible posts per session (409; reset hides them).
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import secrets
import time
from datetime import timedelta
from pathlib import Path

from fastapi import HTTPException, Request

from . import config
from .admin import client_ip
from .demo import help_layer
from .demo.detect_bridge import DetectBridge, _detect_on_path
from .demo.feed import HELP_NOTE, Feed
from .reports import Report, SUBSCORE_LABELS, group_reports, local_hhmm, report_topic, trust_for
from .sources.base import iso, parse_time, utcnow
from .test_posts import (GLOBAL_PER_MINUTE, IMAGE_MAX_BYTES, PER_MINUTE, POSTS_MAX, TEXT_MAX, RateLimiter,
                         _full, _session_id, _too_many, read_post_form)

PER_MINUTE_IP = 20
CORROBORATION_WINDOW_S = 1800
POSTS_FILE = "posts.json"
SAVE_DELAY_S = 1.0
TRACKED_MAX = 20_000
STATUSES = ("active", "false", "resolved", "expired", "none")
MARK_LABEL = {"false": "Marked false by admin", "resolved": "Resolved"}
LIVE_NOTE = ("Checked posts can raise a hexagon's score for {ttl} (at most {max}) unless an admin marks them "
             "false or resolved. Untick 'Resident reports' in Sources for official data only.")


def ttl_text(ttl_s: int) -> str:
    """1800 -> "30 minutes", 60 -> "1 minute", 90 -> "90 seconds"."""
    ttl_s = int(ttl_s)
    if ttl_s % 60 == 0:
        m = ttl_s // 60
        return f"{m} minute{'s' if m != 1 else ''}"
    return f"{ttl_s} second{'s' if ttl_s != 1 else ''}"

log = logging.getLogger("danger_map.live_posts")


def session_hash(sid: str) -> str:
    return hashlib.sha256(sid.encode("utf-8")).hexdigest()


def _hkey(key) -> str:
    return "c" + hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:10]


class LivePosts:
    """clock: monotonic seconds (rate limits); wall: UTC datetimes (posted_at, report expiry)."""

    __test__ = False

    def __init__(self, engine, zones, official=None, validator=None, data_dir: Path | str | None = None, *,
                 clock=time.monotonic, wall=utcnow, ttl_s: int | None = None, posts_max: int = POSTS_MAX,
                 per_minute: int = PER_MINUTE, per_minute_ip: int = PER_MINUTE_IP,
                 global_per_minute: int = GLOBAL_PER_MINUTE, keep_s: int = config.POSTS_KEEP_SECONDS,
                 keep_max: int = config.POSTS_KEEP_MAX, save_delay_s: float = SAVE_DELAY_S):
        self.engine, self.zones = engine, zones
        self.clock, self.wall = clock, wall
        self.ttl_s = int(config.REPORT_TTL_SECONDS if ttl_s is None else ttl_s)
        self.posts_max, self.per_minute, self.per_minute_ip = posts_max, per_minute, per_minute_ip
        self.global_rate = RateLimiter(global_per_minute)
        self.keep_s, self.keep_max = keep_s, keep_max
        self.save_delay_s = save_delay_s
        self.path = Path(data_dir if data_dir is not None else config.DATA_DIR) / POSTS_FILE
        self.feed = Feed(engine, zones, DetectBridge(engine=engine, official=official))
        self.feed.validator = validator
        self.feed.pin_filter = self._pin_ok
        self.detect_label = self.feed.bridge.available()
        self.priv: dict[str, dict] = {}
        self.next_n = 1
        self.version = 0
        self.salt = secrets.token_hex(16)
        self._sessions: dict[str, RateLimiter] = {}
        self._ips: dict[str, RateLimiter] = {}
        self._active: frozenset = frozenset()
        self._next_expiry = None
        self._save_task: asyncio.Task | None = None
        self._dirty = False
        self.loaded_from_disk = 0

    def ip_hash(self, ip: str) -> str:
        return hashlib.sha256(f"{self.salt}|{ip}".encode("utf-8")).hexdigest()[:16]

    def _rate(self, table: dict, key: str, limit: int) -> RateLimiter:
        lim = table.get(key)
        if lim is None:
            if len(table) >= TRACKED_MAX:
                now = self.clock()
                for k in [k for k, v in table.items() if v.retry_after(now) is None and not v.times]:
                    del table[k]
            lim = table[key] = RateLimiter(limit)
        return lim

    def take(self, sid: str, ip: str) -> None:
        """Count one post attempt or raise 429 (site, IP, session) / 409 (100 visible posts)."""
        now = self.clock()
        site = self.global_rate.retry_after(now)
        if site is not None:
            raise _too_many(site, "The site is getting a lot of test posts right now.")
        ipl = self._rate(self._ips, self.ip_hash(ip), self.per_minute_ip)
        wait = ipl.retry_after(now)
        if wait is not None:
            raise _too_many(wait, f"Too many test posts from your network: at most {self.per_minute_ip} a minute.")
        sh = session_hash(sid)
        sl = self._rate(self._sessions, sh, self.per_minute)
        wait = sl.retry_after(now)
        if wait is not None:
            raise _too_many(wait, f"Too many test posts: at most {self.per_minute} a minute.")
        if len(self.mine(sh)) >= self.posts_max:
            raise _full(self.posts_max)
        self.global_rate.add(now)
        ipl.add(now)
        sl.add(now)

    def mine(self, sh: str, hidden: bool = False) -> list[dict]:
        """A session's posts (oldest first); hidden ones only with hidden=True."""
        return sorted((p for p in self.feed.feed
                       if (pr := self.priv.get(p["id"])) and pr["session"] == sh and (hidden or not pr["hidden"])),
                      key=lambda p: self.priv[p["id"]]["n"])

    async def add(self, sid: str, ip: str, text: str, code: int | None, image: dict | None) -> dict:
        """Number, check, validate and keep one post. -> the checked post."""
        sh = session_hash(sid)
        if len(self.mine(sh)) >= self.posts_max:
            raise _full(self.posts_max)
        n = self.next_n
        self.next_n += 1
        pid = f"test_{n}"
        loc = self.zones.resolve(code)
        post = {"id": pid, "author": pid, "poster": "p_" + sh[:10], "location_code": code, "text": text,
                "posted_at": iso(self.wall()), "image": image, "test": True, "location_label": self.zones.label(loc)}
        self.priv[pid] = {"session": sh, "ip": self.ip_hash(ip), "hidden": False, "mark": None, "marked_at": None,
                          "n": n, "report": None}
        checked = await self.feed.submit(post)
        self.priv[pid]["report"] = self._report_info(checked)
        retagged = self._corroborate(checked)
        if self.priv[pid]["report"]["eligible"] or any(self.priv[i]["report"]["eligible"] for i in retagged):
            self._changed()
        self._prune()
        self._save_soon()
        return checked

    def _corroborate(self, checked: dict) -> list[str]:
        """Earlier posts about the same topic and zone, from other visitors, in the last 30 minutes, that
        are MISLEADING only because official data does not show their claim: once this post makes 2+
        independent local reports, they are UNVERIFIED too (check.retag_corroborated), so the first
        neighbour to report an outage the map does not show yet is not left marked as misinformation.
        -> the ids re-tagged."""
        from .validate.check import CORROBORATED_MIN, retag_corroborated
        v = checked.get("validation") or {}
        try:
            n = int(v.get("corroboration") or 0)
        except (TypeError, ValueError):
            n = 0
        if checked.get("tag") in (None, "MISLEADING") or n < CORROBORATED_MIN:
            return []
        topic = (checked.get("topics") or [None])[0]
        zone = checked.get("claimed_zone")
        t_new = parse_time(checked.get("posted_at"))
        me = (self.priv.get(checked["id"]) or {}).get("session")
        out = []
        for p in self.feed.feed:
            if p is checked or p.get("tag") != "MISLEADING" or not p.get("checked"):
                continue
            pr = self.priv.get(p["id"])
            if pr is None or pr["session"] == me or pr.get("mark"):
                continue
            t = parse_time(p.get("posted_at"))
            if t is None or t_new is None or not 0 <= (t_new - t).total_seconds() <= CORROBORATION_WINDOW_S:
                continue
            if (p.get("topics") or [None])[0] != topic or p.get("claimed_zone") != zone:
                continue
            new = retag_corroborated(p)
            if new is None:
                continue
            p.update(new)
            self.feed.counters["posts_limited"] = max(0, int(self.feed.counters.get("posts_limited") or 0) - 1)
            pr["report"] = self._report_info(p)
            out.append(p["id"])
        return out

    def _report_info(self, p: dict) -> dict:
        """Whether this post can raise a sub-score, and with what (fixed at check time)."""
        v = p.get("validation") or {}
        loc = p.get("location") or {}
        tag = p.get("tag")
        question = bool(v.get("question"))
        where = (v.get("where") or {}).get("area")
        topic, sub = report_topic(p.get("topics"), p.get("text"))
        cell_support = bool((v.get("summary") or {}).get("cell_support"))
        why = None
        if not p.get("checked"):
            why = "not checked"
        elif not tag:
            why = "no emergency claim to check"
        elif tag == "MISLEADING":
            why = "reach limited (MISLEADING)"
        elif question:
            why = "a question, not a report"
        elif not loc.get("cell") or not loc.get("local"):
            why = "no map cell (the location code is outside the map area)"
        elif where != "cell":
            why = "the post is about a place outside the map area"
        elif topic is None:
            why = "no topic that raises a sub-score"
        return {"eligible": why is None, "why": why, "cell": loc.get("cell") if why is None else None,
                "topic": topic, "subscore": sub, "trust": trust_for(tag, cell_support) if tag else 0.0,
                "cell_support": cell_support, "question": question}

    def _until(self, p: dict):
        t = parse_time(p.get("posted_at"))
        return t + timedelta(seconds=self.ttl_s) if t is not None else None

    def status_of(self, p: dict, now=None) -> str:
        pr = self.priv.get(p["id"]) or {}
        if pr.get("mark"):
            return pr["mark"]
        rep = pr.get("report") or {}
        if not rep.get("eligible"):
            return "none"
        until = self._until(p)
        return "active" if until is not None and (now or self.wall()) < until else "expired"

    def active_reports(self, now=None, with_text: bool = False) -> list[Report]:
        now = now or self.wall()
        out = []
        for p in self.feed.feed:
            pr = self.priv.get(p["id"])
            if pr is None or self.status_of(p, now) != "active":
                continue
            rep = pr["report"]
            out.append(Report(id=p["id"], n=pr["n"], cell=rep["cell"], topic=rep["topic"], subscore=rep["subscore"],
                              tag=p["tag"], trust=rep["trust"], session=pr["session"], ip=pr["ip"],
                              posted_at=parse_time(p["posted_at"]), until=self._until(p),
                              text=p.get("text") if with_text else None))
        return out

    def _changed(self) -> None:
        """The set of active reports changed: new version, rebuild the public payload and the pins."""
        self.version += 1
        now = self.wall()
        act = self.active_reports(now)
        self._active = frozenset(r.id for r in act)
        self._next_expiry = min((r.until for r in act), default=None)
        self.feed.refresh_pins()
        self.engine.recompute()

    def expire_tick(self) -> bool:
        """Called every REPORT_EXPIRY_CHECK_SECONDS (and before /cells): recompute when a report has
        expired since the last change. -> True when something changed."""
        now = self.wall()
        if self._next_expiry is None or now < self._next_expiry:
            return False
        self._changed()
        return True

    def periodic(self) -> None:
        """The 30-second job: expire reports, drop posts past 24 h, refresh the help pins."""
        self.expire_tick()
        self._prune()
        self.feed.refresh_pins()

    def impact(self, p: dict, now, groups, cells: dict | None) -> dict:
        """What this post does to the map now (the feed card's impact line and the admin list)."""
        pr = self.priv.get(p["id"]) or {}
        rep = pr.get("report") or {}
        status = self.status_of(p, now)
        loc = p.get("location") or {}
        cell = rep.get("cell")
        sub = rep.get("subscore")
        until = self._until(p) if rep.get("eligible") else None
        out = {"active": status == "active", "status": status, "cell": cell, "cells": [cell] if cell else [],
               "location_code": p.get("location_code"),
               "cell_code": self.zones.code_of(cell) if cell else None,
               "topic": rep.get("topic"), "subscore": sub if rep.get("eligible") else None,
               "label": SUBSCORE_LABELS.get(sub) if rep.get("eligible") else None,
               "trust": rep.get("trust"), "points": None, "raises": False, "subscore_value": None,
               "official_value": None, "until": iso(until) if until else None, "until_local": local_hhmm(until),
               "reason": None}
        if status == "active":
            g = groups.get((cell, sub))
            out["points"] = g.by_post.get(p["id"]) if g else None
            props = (cells or {}).get(cell) or {}
            sd = (props.get("subscores") or {}).get(sub) or {}
            out["subscore_value"] = sd.get("value")
            off = props.get("official_subscores", {}).get(sub) if props else None
            out["official_value"] = off
            out["raises"] = bool(out["points"] is not None and (off is None or out["points"] > off))
        elif status in ("false", "resolved"):
            out["reason"] = "marked false by admin" if status == "false" else "resolved by admin"
        elif status == "expired":
            out["reason"] = "expired"
        else:
            out["reason"] = rep.get("why") or "no effect on the score"
        return out

    def _views(self, now):
        """(groups, {h3: public properties + official_subscores}) for impact lines."""
        groups = group_reports(self.active_reports(now))
        pub = self.engine.public_cells() if self.engine.reports is not None else None
        off = {f["properties"]["h3"]: f["properties"] for f in (self.engine.cells or {}).get("features", [])}
        cells = {}
        for f in (pub or {}).get("features", []):
            pp = f["properties"]
            o = off.get(pp["h3"]) or {}
            cells[pp["h3"]] = {**pp, "official_subscores": {k: (v or {}).get("value")
                                                            for k, v in (o.get("subscores") or {}).items()}}
        return groups, cells

    def post_view(self, p: dict, now=None, views=None, admin: bool = False) -> dict:
        now = now or self.wall()
        groups, cells = views or self._views(now)
        pr = self.priv.get(p["id"]) or {}
        d = dict(p)
        if not admin:
            d.pop("cluster_key", None)
        d["status"] = self.status_of(p, now)
        d["marked"] = pr.get("mark")
        d["marked_at"] = pr.get("marked_at")
        d["marked_label"] = MARK_LABEL.get(pr.get("mark"))
        d["impact"] = self.impact(p, now, groups, cells)
        if admin:
            d["session"] = "p_" + str(pr.get("session", ""))[:10]
            d["hidden"] = bool(pr.get("hidden"))
            d["n"] = pr.get("n")
        return d

    def limits(self) -> dict:
        return {"text_max": TEXT_MAX, "image_max_bytes": IMAGE_MAX_BYTES, "posts_max": self.posts_max,
                "per_minute": self.per_minute, "per_minute_ip": self.per_minute_ip,
                "global_per_minute": self.global_rate.limit, "report_ttl_s": self.ttl_s,
                "report_max_points": config.REPORT_MAX}

    def _clusters_for(self, my_ids: set[str], texts: dict[str, str]) -> list[dict]:
        out = []
        for c in self.feed.clusters:
            ids = [i for i in c["post_ids"] if i in my_ids]
            if not ids:
                continue
            v = self.feed.cluster_view(c)
            v.update(key=_hkey(v["key"]), post_ids=ids, text=texts.get(ids[0]))
            out.append(v)
        return out

    def _pins_for(self, my_ids: set[str]) -> list[dict]:
        out = []
        for p in self.feed.pins:
            q = dict(p)
            q["posts_count"] = len(p.get("posts") or [])
            q["posts"] = [i for i in p.get("posts") or [] if i in my_ids]
            q["lead_post"] = p.get("lead_post") if p.get("lead_post") in my_ids else None
            out.append(q)
        return out

    def _flags(self) -> list[dict]:
        out = []
        for f in self.feed.flags:
            props = dict(f.get("properties") or {})
            if props.get("cluster") is not None:
                props["cluster"] = _hkey(props["cluster"])
            out.append({**f, "properties": props})
        return out

    def help_geojson(self, my_ids: set[str] | None = None) -> dict:
        pins = self._pins_for(my_ids or set())
        return {"type": "FeatureCollection", "features": help_layer.pin_features(pins, self.engine.grid),
                "flags": self._flags(), "services": help_layer.SERVICES,
                "meta": {"live": True, "pins": len(pins), "note": HELP_NOTE + " Pins come from every visitor's "
                         "active checked posts (the last 30 minutes, not marked false or resolved)."}}

    def reports_info(self, now=None) -> dict:
        act = self.active_reports(now)
        return {"enabled": True, "active": len(act), "ttl_s": self.ttl_s, "max_points": config.REPORT_MAX,
                "version": self.version, "note": LIVE_NOTE.format(ttl=ttl_text(self.ttl_s), max=config.REPORT_MAX)}

    def state(self, sid: str | None) -> dict:
        now = self.wall()
        sh = session_hash(sid) if sid else None
        mine = self.mine(sh) if sh else []
        my_ids = {p["id"] for p in mine}
        views = self._views(now)
        texts = {p["id"]: p.get("text") for p in mine}
        pins = self._pins_for(my_ids)
        return {"feed": [self.post_view(p, now, views) for p in mine],
                "clusters": self._clusters_for(my_ids, texts),
                "pins": pins, "flags": self._flags(), "counters": dict(self.feed.counters),
                "help": self.help_geojson(my_ids), "limits": self.limits(), "detect": self.detect_label,
                "next_n": self.next_n, "reports": self.reports_info(now)}

    async def reset(self, sid: str) -> dict:
        """Hide my posts from my feed. Their impact stays; only the admin ends it."""
        sh = session_hash(sid)
        hid = 0
        for p in self.mine(sh):
            self.priv[p["id"]]["hidden"] = True
            hid += 1
        if hid:
            self._save_soon()
        return self.state(sid)

    def admin_posts(self) -> dict:
        now = self.wall()
        views = self._views(now)
        posts = sorted(self.feed.feed, key=lambda p: -(self.priv.get(p["id"]) or {}).get("n", 0))
        items = [self.post_view(p, now, views, admin=True) for p in posts]
        counts = {s: 0 for s in STATUSES}
        for it in items:
            counts[it["status"]] = counts.get(it["status"], 0) + 1
        return {"posts": items, "counts": {"total": len(items), **counts}, "ttl_s": self.ttl_s, "now": iso(now),
                "reports": self.reports_info(now)}

    def mark(self, pid: str, action: str) -> dict:
        p = next((q for q in self.feed.feed if q["id"] == pid), None)
        if p is None or pid not in self.priv:
            raise HTTPException(404, f"No post {pid!r} (posts are kept 24 h).")
        pr = self.priv[pid]
        now = self.wall()
        if action in ("false", "resolved"):
            pr["mark"], pr["marked_at"] = action, iso(now)
        elif action == "restore":
            until = self._until(p)
            if pr.get("mark") and (until is None or now >= until):
                raise HTTPException(409, f"{pid} is past its {ttl_text(self.ttl_s)} window, so it cannot be "
                                         "made active again.")
            pr["mark"], pr["marked_at"] = None, None
        else:
            raise HTTPException(404, f"Unknown action {action!r}.")
        self._window_sync(p)
        self._changed()
        self._save_soon()
        return self.post_view(p, admin=True)

    def _pin_ok(self, p: dict) -> bool:
        """Help pins come from active posts only: not marked, not a question, within the TTL."""
        pr = self.priv.get(p.get("id")) or {}
        if pr.get("mark") or (p.get("validation") or {}).get("question"):
            return False
        t = parse_time(p.get("posted_at"))
        return t is not None and (self.wall() - t).total_seconds() <= self.ttl_s

    def _prune(self) -> None:
        feed = self.feed.feed
        if not feed:
            return
        now = self.wall()
        oldest = parse_time(feed[0].get("posted_at"))
        old = oldest is not None and (now - oldest).total_seconds() > self.keep_s + 600
        if len(feed) <= self.keep_max and not old:
            return
        keep = [p for p in feed if (t := parse_time(p.get("posted_at"))) is not None
                and (now - t).total_seconds() <= self.keep_s]
        keep.sort(key=lambda p: self.priv.get(p["id"], {}).get("n", 0))
        if len(keep) > self.keep_max:
            keep = keep[-max(1, int(self.keep_max * 0.95)):]
        kept = {p["id"] for p in keep}
        for pid in {p["id"] for p in feed} - kept:
            self.priv.pop(pid, None)
        counters = dict(self.feed.counters)
        self.feed.rebuild(keep, self.feed._routed)
        self.feed.counters.update(counters)
        self._changed()

    def _doc(self) -> str:
        posts = [{"post": p, "private": self.priv[p["id"]]} for p in self.feed.feed if p["id"] in self.priv]
        return json.dumps({"version": 1, "saved_at": iso(self.wall()), "next_n": self.next_n, "salt": self.salt,
                           "routed": [list(k) for k in self.feed._routed], "counters": self.feed.counters,
                           "posts": posts}, separators=(",", ":"), default=str)

    def _write(self, text: str) -> None:
        p = self.path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(text)
        os.replace(tmp, p)

    def save(self) -> None:
        """Write posts.json now (atomic)."""
        self._dirty = False
        try:
            self._write(self._doc())
        except OSError as e:
            log.warning("could not save %s: %s", self.path, type(e).__name__)

    def _save_soon(self) -> None:
        self._dirty = True
        if self._save_task is not None and not self._save_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self.save()
            return
        self._save_task = loop.create_task(self._save_later())

    async def _save_later(self) -> None:
        await asyncio.sleep(self.save_delay_s)
        if self._dirty:
            self._dirty = False
            text = self._doc()
            try:
                await asyncio.to_thread(self._write, text)
            except OSError as e:
                log.warning("could not save %s: %s", self.path, type(e).__name__)

    def flush(self) -> None:
        if self._save_task is not None and not self._save_task.done():
            self._save_task.cancel()
        if self._dirty:
            self.save()

    def load(self) -> int:
        """Reload posts.json (startup). -> the number of posts kept. A missing or broken file is empty."""
        try:
            doc = json.loads(self.path.read_text())
        except FileNotFoundError:
            return 0
        except (OSError, ValueError) as e:
            log.warning("ignoring unreadable %s (%s)", self.path, type(e).__name__)
            return 0
        now = self.wall()
        rows = []
        for r in doc.get("posts") or []:
            p, pr = r.get("post"), r.get("private")
            if not isinstance(p, dict) or not isinstance(pr, dict) or not p.get("id"):
                continue
            t = parse_time(p.get("posted_at"))
            if t is None or (now - t).total_seconds() > self.keep_s:
                continue
            rows.append((int(pr.get("n") or 0), p, pr))
        rows.sort(key=lambda x: x[0])
        rows = rows[-self.keep_max:]
        self.salt = str(doc.get("salt") or self.salt)
        self.next_n = max(int(doc.get("next_n") or 1), max((n for n, _, _ in rows), default=0) + 1, self.next_n)
        self.priv = {p["id"]: pr for _, p, pr in rows}
        self.feed.rebuild([p for _, p, _ in rows], doc.get("routed") or ())
        if isinstance(doc.get("counters"), dict):
            self.feed.counters.update({k: v for k, v in doc["counters"].items() if k in self.feed.counters})
        self._restore_window([p for _, p, _ in rows], now)
        self.loaded_from_disk = len(rows)
        self._changed()
        return len(rows)

    def _window_entry(self, p: dict, now):
        """detect's window entry for one checked post still inside the 30 minutes, else None."""
        try:
            _detect_on_path()
            from detect import keywords, source_check
        except Exception:  # noqa: BLE001
            return None
        t = parse_time(p.get("posted_at"))
        if t is None or (now - t).total_seconds() > source_check.WINDOW_S or not p.get("checked"):
            return None
        ip = str(p.get("location_code") or "").strip()[:8]
        ip_zone = keywords.zone_of_ip(ip)
        tr = keywords.analyze(p.get("text") or "", ip_zone)
        if tr.scam or tr.importance < 4:
            return None
        return source_check.Entry(
            id=str(p["id"]), author=str(p.get("poster") or p.get("author") or "unknown").strip().lower()[:200],
            ip=ip, ip_zone=ip_zone, topic=tr.topic or "", zone=tr.zone or "", ts=t.timestamp(),
            text=source_check.normalize(p.get("text") or ""))

    def _window_sync(self, p: dict) -> None:
        """A post the admin marked false or resolved corroborates nothing: drop it from detect's window;
        a restored post goes back in (while it is inside the 30 minutes)."""
        det = self.feed.bridge.detector
        if det is None:
            return
        if (self.priv.get(p["id"]) or {}).get("mark"):
            det.window.discard(p["id"])
            return
        e = self._window_entry(p, self.wall())
        if e is not None:
            det.window.add(e)

    def _restore_window(self, posts: list[dict], now) -> None:
        """Put the last 30 minutes of posts back into detect's corroboration window (not marked ones)."""
        det = self.feed.bridge.detector
        if det is None:
            return
        for p in posts:
            if (self.priv.get(p["id"]) or {}).get("mark"):
                continue
            e = self._window_entry(p, now)
            if e is not None:
                det.window.add(e)


def install(app, engine, store: LivePosts) -> LivePosts:
    app.state.test_posts = store

    @app.post("/posts/test")
    async def post_test(request: Request):
        """Check one test post (multipart: text, location_code, image) in the shared live feed."""
        st: LivePosts = app.state.test_posts
        sid = _session_id(request)
        st.take(sid, client_ip(request))
        if engine.cells is None:
            raise HTTPException(503, "The map has not computed yet; try again in a few seconds.",
                                headers={"Retry-After": "5"})
        text, code, image = await read_post_form(request)
        post = await st.add(sid, client_ip(request), text, code, image)
        return {"post": st.post_view(post), "state": st.state(sid)}

    @app.get("/posts/test")
    async def get_test(request: Request):
        """My posts (full text) in the shared live feed, plus the global help layer and counters."""
        st: LivePosts = app.state.test_posts
        return st.state(_session_id(request))

    @app.post("/posts/test/reset")
    async def reset_test(request: Request):
        """Hide my posts from my feed. Their effect on the map stays until it expires or the admin ends it."""
        st: LivePosts = app.state.test_posts
        return await st.reset(_session_id(request))

    return store
