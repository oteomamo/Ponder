"""Run a post through the real detect pipeline (detect/, built separately).

Ways to reach it, in order:
  1. DETECT_URL env var: POST <DETECT_URL> (a separately running `python -m detect.pipeline serve`).
  2. In process: detect.pipeline.Detector, with an official-data provider that reads this app's
     current /cells payload directly (no HTTP, no external calls). Its POST /detect route is also
     added to this app, so POST /detect works on the demo server as documented by detect.
If neither is available the post is shown as "not checked" with the reason. Tags are never invented.

detect's input:  {id, author, ip_code, text, image_meta | null, ts}
detect's output: {post_id, tag, reasons[], note, official_source{name,url,verified_at}, next_step,
                  latency_ms, detail{text{importance, topic, life_safety, ...}, ...} (debug)}
"""
from __future__ import annotations

import asyncio
import os
import threading
import time
from typing import Any

import httpx

TAGS = {"DANGER", "VERIFIED", "LIKELY", "UNVERIFIED", "MISLEADING"}


def _detect_on_path() -> None:
    """detect/ sits next to map/ in the repo; make it importable when the server runs from map/."""
    import importlib.util
    import sys

    from .. import config
    if importlib.util.find_spec("detect") is None:
        repo = config.ROOT.parent
        if (repo / "detect" / "pipeline.py").exists() and str(repo) not in sys.path:
            sys.path.append(str(repo))


class EngineCells:
    """detect official-data provider backed by the live engine (same payload as GET /cells).

    One instance per engine can be shared by many Detectors (the demo and every test-post
    session): the snapshot is built once per /cells payload. detect calls it from worker threads."""

    def __init__(self, engine):
        self.engine = engine
        self._cells = None
        self._snap = None
        self._lock = threading.Lock()

    def snapshot_for(self, ts):
        from detect.official_check import Snapshot
        cells = self.engine.cells
        if cells is None:
            return None, "the danger map has not computed yet"
        with self._lock:
            if self._cells is not cells:
                self._snap = Snapshot(cells, "danger map (same server, GET /cells)")
                self._cells = cells
            return self._snap, None

    def describe(self) -> dict:
        return {"provider": "in-process danger map",
                "snapshots": [self._snap.describe()] if self._snap is not None else []}


def to_detect_post(post: dict) -> dict:
    """detect's input. ``poster`` (the live app's stable poster identity, "p_" + sha256(session)[:10])
    is detect's author when present; the display name (test_n) changes with every post."""
    img = post.get("image") or {}
    return {"id": post.get("id"), "author": post.get("poster") or post.get("author"),
            "ip_code": str(post.get("location_code") or ""),
            "text": post.get("text") or "", "image_meta": img.get("meta") if img else None,
            "ts": post.get("posted_at")}


def normalize(raw: Any) -> dict:
    if not isinstance(raw, dict):
        raise ValueError(f"detect returned {type(raw).__name__}")
    tag = raw.get("tag")
    tag = str(tag).upper() if tag else None
    reasons = raw.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    text = ((raw.get("detail") or {}).get("text") or {})
    topics = [str(t) for t in (text.get("topics") or [text.get("topic")]) if t]
    for k in text.get("life_kinds") or []:
        if k in ("medical", "trapped", "injured") and k not in topics:
            topics.append("medical" if k == "injured" else k)
    return {
        "tag": tag, "reasons": [str(r) for r in reasons],
        "note": raw.get("note") or "", "next_step": raw.get("next_step") or "",
        "official_source": raw.get("official_source"),
        "topics": topics, "importance": text.get("importance"), "life_safety": bool(text.get("life_safety")),
        "rule": (raw.get("detail") or {}).get("rule"),
        "ms": raw.get("latency_ms"),
        "detail": raw.get("detail") if isinstance(raw.get("detail"), dict) else None,
    }


class DetectBridge:
    """official: a shared EngineCells for this engine (one snapshot per /cells payload for every
    bridge that uses it). Each bridge still has its own Detector, so its own 30-min window.
    app: add detect's POST /detect to that app (the demo bridge only; test-post sessions pass None).
    With DETECT_URL set, every bridge calls the same remote detect (one shared window there)."""

    def __init__(self, engine=None, app=None, url: str | None = None, timeout_s: float = 10.0, official=None):
        self.engine, self.app = engine, app
        self.url = url if url is not None else (os.environ.get("DETECT_URL", "").strip() or None)
        self.timeout_s = timeout_s
        self.detector = None
        self.load_error = None
        self.official = official if official is not None else (EngineCells(engine) if engine is not None else None)
        if self.url is None and engine is not None:
            _detect_on_path()
            try:
                from detect.pipeline import Detector
                self.detector = Detector(official=self.official)
            except Exception as e:  # noqa: BLE001
                self.load_error = f"{type(e).__name__}: {e}"[:200]
        if self.detector is not None and app is not None:
            self._mount(app)

    def _mount(self, app) -> None:
        """Add detect's POST /detect (bound to our detector) to this app."""
        if any(getattr(r, "path", None) == "/detect" for r in app.routes):
            return
        try:
            from detect.pipeline import create_app as detect_app
            sub = detect_app(self.detector)
        except Exception as e:  # noqa: BLE001
            self.load_error = f"mount: {type(e).__name__}: {e}"[:200]
            return
        for r in sub.routes:
            if getattr(r, "path", None) == "/detect":
                app.router.routes.insert(0, r)

    def available(self) -> str | None:
        if self.url:
            return f"http {self.url}"
        if self.detector is not None:
            return "in-process detect.pipeline.Detector (reads this server's /cells)"
        return None

    def reset(self) -> None:
        if self.detector is not None:
            self.detector.reset()

    async def check(self, post: dict) -> dict:
        t0 = time.perf_counter()
        how = self.available()
        if how is None:
            why = self.load_error or "not installed"
            return {"tag": None, "reasons": [], "note": f"Not checked: the detect pipeline is not available ({why}).",
                    "next_step": "", "topics": [], "importance": None, "ms": 0.0, "error": "detect unavailable",
                    "official_source": None}
        body = to_detect_post(post)
        try:
            if self.url:
                async with httpx.AsyncClient(timeout=self.timeout_s) as c:
                    r = await c.post(self.url, params={"debug": 1}, json=body)
                if r.status_code >= 400:
                    raise ValueError(f"HTTP {r.status_code}: {r.text[:160]}")
                raw = r.json()
            else:
                raw = await asyncio.to_thread(self.detector.detect, body, True)
            out = normalize(raw)
            if out["ms"] is None:
                out["ms"] = round((time.perf_counter() - t0) * 1000, 2)
            out["error"] = None
            return out
        except Exception as e:  # noqa: BLE001
            return {"tag": None, "reasons": [], "note": f"Not checked: detect failed ({type(e).__name__}: {str(e)[:120]}).",
                    "next_step": "", "topics": [], "importance": None, "official_source": None,
                    "ms": round((time.perf_counter() - t0) * 1000, 2), "error": str(e)[:200]}
