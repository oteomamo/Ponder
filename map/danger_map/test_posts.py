"""Test posts: a visitor types a post (text, an optional image, an optional location code) and it
is checked exactly like a received post, in a feed of its own.

This is the PER-SESSION store, kept for apps built with create_app(reports=False) (the demo
app and local runs). The live app (reports=True) uses the global store in danger_map/live_posts.py,
which shares the routes, the form parsing and the limits helpers below.

    POST /posts/test         multipart/form-data: text (1-500 chars), location_code (100-999 or empty), image (optional)
                             -> {post: <checked post>, state: <session state>}
    GET  /posts/test         -> the session state (a new session gets an empty one)
    POST /posts/test/reset   -> clears the session's feed, detect window, clusters, pins, counters; n restarts at 1

Every request names its session in the X-Ponder-Session header (16-64 of [A-Za-z0-9_-]; the page
makes one with crypto.getRandomValues). Each session has its own Feed, its own Detector (its own
30-minute corroboration window) and its own n, so test posts only ever corroborate posts from the
same session. All sessions share one official-data provider (EngineCells), so the snapshot of
/cells is built once per recompute, not once per visitor.

The server assigns author = id = "test_<n>" and posted_at = now. An image is opened with Pillow
(415 if it cannot be), its metadata read by detect.ai_marker in a worker thread, and the bytes are
dropped. The post then goes through Feed.submit, the same code path as a demo scene post, so the
tag comes only from detect. Test posts never change /cells.

Limits: 500 sessions (least recently used dropped first), idle sessions dropped after 12 h,
100 posts per session (409), 12 posts a minute per session and 240 a minute in all (429).
"""
from __future__ import annotations

import asyncio
import io
import math
import re
import time
from collections import OrderedDict, deque

from fastapi import HTTPException, Request
from starlette.datastructures import UploadFile

from .demo.detect_bridge import DetectBridge, _detect_on_path
from .demo.feed import Feed, empty_counters
from .sources.base import iso, utcnow

SESSION_HEADER = "X-Ponder-Session"
SESSION_RX = re.compile(r"[A-Za-z0-9_-]{16,64}")
CODE_RX = re.compile(r"\d{1,4}")
TEXT_MAX = 500
IMAGE_MAX_BYTES = 10 * 1024 * 1024
FORM_SLACK_BYTES = 64 * 1024
POSTS_MAX = 100
PER_MINUTE = 12
GLOBAL_PER_MINUTE = 240
SESSIONS_MAX = 500
IDLE_S = 12 * 3600
CODE_MIN, CODE_MAX = 100, 999
NAME_MAX = 120
META_KEYS = ("c2pa_generator", "iptc_source_type", "software")
HELP_TEST_NOTE = "Help-needed pins from your test posts only. They never change the danger score."


class RateLimiter:
    """At most `limit` events in any `window_s` seconds (sliding window)."""

    def __init__(self, limit: int, window_s: float = 60.0):
        self.limit, self.window_s = limit, window_s
        self.times: deque[float] = deque()

    def retry_after(self, now: float) -> float | None:
        """None when one more event is allowed now, else the seconds until it is."""
        while self.times and self.times[0] <= now - self.window_s:
            self.times.popleft()
        if len(self.times) < self.limit:
            return None
        return max(0.0, self.times[0] + self.window_s - now)

    def add(self, now: float) -> None:
        self.times.append(now)


class Session:
    def __init__(self, sid: str, feed: Feed, now: float, per_minute: int):
        self.id = sid
        self.feed = feed
        self.next_n = 1
        self.last_used = now
        self.lock = asyncio.Lock()
        self.rate = RateLimiter(per_minute)


def inspect_image(data: bytes) -> dict | None:
    """Image bytes -> {meta, marker, c2pa_reader}, or None when Pillow cannot open them as an image.
    Runs in a worker thread. Nothing is kept: the caller drops the bytes."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
    except Exception:  # noqa: BLE001
        return None
    try:
        _detect_on_path()
        from detect import ai_marker
    except Exception:  # noqa: BLE001
        return {"meta": None, "marker": None, "c2pa_reader": False}
    raw = ai_marker.read_image_meta(data)
    meta = {k: raw.get(k) for k in META_KEYS}
    if raw.get("c2pa_source_type"):
        meta["c2pa_source_type"] = raw["c2pa_source_type"]
    return {"meta": meta, "marker": ai_marker.check(meta).as_dict(), "c2pa_reader": bool(ai_marker.c2pa_available())}


def _name(filename) -> str | None:
    if not filename:
        return None
    base = str(filename).replace("\\", "/").rsplit("/", 1)[-1].strip()
    return base[:NAME_MAX] or None


class TestPosts:
    """The per-viewer test feeds. clock: monotonic seconds (rate limits, idle); wall: posted_at."""

    __test__ = False

    def __init__(self, engine, zones, official=None, clock=time.monotonic, wall=utcnow,
                 max_sessions: int = SESSIONS_MAX, idle_s: float = IDLE_S, posts_max: int = POSTS_MAX,
                 per_minute: int = PER_MINUTE, global_per_minute: int = GLOBAL_PER_MINUTE):
        self.engine, self.zones, self.official = engine, zones, official
        self.clock, self.wall = clock, wall
        self.max_sessions, self.idle_s, self.posts_max = max_sessions, idle_s, posts_max
        self.per_minute = per_minute
        self.global_rate = RateLimiter(global_per_minute)
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self._empty = self._feed()
        self.detect_label = self._empty.bridge.available()

    def _feed(self) -> Feed:
        return Feed(self.engine, self.zones, DetectBridge(engine=self.engine, official=self.official))

    def _prune(self, now: float) -> None:
        while self.sessions:
            sid, s = next(iter(self.sessions.items()))
            if s.last_used >= now - self.idle_s:
                break
            del self.sessions[sid]

    def session(self, sid: str, create: bool = False) -> Session | None:
        now = self.clock()
        self._prune(now)
        s = self.sessions.get(sid)
        if s is None and create:
            while len(self.sessions) >= self.max_sessions:
                self.sessions.popitem(last=False)
            s = self.sessions[sid] = Session(sid, self._feed(), now, self.per_minute)
        if s is not None:
            s.last_used = now
            self.sessions.move_to_end(sid)
        return s

    def take_rate(self, s: Session) -> None:
        """Count one post attempt, or raise 429 with Retry-After."""
        now = self.clock()
        mine = s.rate.retry_after(now)
        if mine is not None:
            raise _too_many(mine, f"Too many test posts: at most {self.per_minute} a minute.")
        site = self.global_rate.retry_after(now)
        if site is not None:
            raise _too_many(site, "The site is getting a lot of test posts right now.")
        s.rate.add(now)
        self.global_rate.add(now)

    def limits(self) -> dict:
        return {"text_max": TEXT_MAX, "image_max_bytes": IMAGE_MAX_BYTES, "posts_max": self.posts_max,
                "per_minute": self.per_minute}

    def state(self, s: Session | None) -> dict:
        f = s.feed if s is not None else self._empty
        return {"feed": f.feed, "clusters": f.cluster_views(), "pins": f.pins, "flags": f.flags,
                "counters": f.counters if s is not None else empty_counters(),
                "help": f.help_geojson(test=True),
                "limits": self.limits(), "detect": self.detect_label,
                "next_n": s.next_n if s is not None else 1}

    async def add(self, s: Session, text: str, code: int | None, image: dict | None) -> dict:
        """Number, check and keep one validated post. -> the checked post."""
        async with s.lock:
            if len(s.feed.feed) >= self.posts_max:
                raise _full(self.posts_max)
            n = s.next_n
            s.next_n += 1
            loc = self.zones.resolve(code)
            post = {"id": f"test_{n}", "author": f"test_{n}", "location_code": code, "text": text,
                    "posted_at": iso(self.wall()), "image": image, "test": True,
                    "location_label": self.zones.label(loc)}
            return await s.feed.submit(post)

    async def reset(self, s: Session | None) -> dict:
        if s is not None:
            async with s.lock:
                s.feed.clear(counters=True)
                s.feed.reset_window()
                s.next_n = 1
        return self.state(s)


def _too_many(wait_s: float, msg: str) -> HTTPException:
    secs = max(1, math.ceil(wait_s))
    return HTTPException(429, f"{msg} Try again in {secs} s.", headers={"Retry-After": str(secs)})


def _full(limit: int) -> HTTPException:
    return HTTPException(409, f"Reset your test feed to post more (a test feed holds {limit} posts).")


def _session_id(request: Request) -> str:
    sid = (request.headers.get(SESSION_HEADER) or "").strip()
    if not SESSION_RX.fullmatch(sid):
        raise HTTPException(400, f"Missing or invalid {SESSION_HEADER} header: send 16-64 letters, digits, "
                                 "'-' or '_' (the Ponder page makes one for you).")
    return sid


async def _read_capped(request: Request, cap: int) -> bytes:
    """The request body, refusing (413) more than `cap` bytes before reading them all."""
    too_big = HTTPException(413, f"Image too large: the limit is {IMAGE_MAX_BYTES // (1024 * 1024)} MB.")
    cl = request.headers.get("content-length")
    if cl and cl.isdigit() and int(cl) > cap:
        raise too_big
    buf = bytearray()
    async for chunk in request.stream():
        buf += chunk
        if len(buf) > cap:
            raise too_big
    return bytes(buf)


def _text(v) -> str:
    if not isinstance(v, str) or not v.strip():
        raise HTTPException(400, f"Write the post text (1-{TEXT_MAX} characters). Send it as the 'text' field "
                                 "of a multipart/form-data request.")
    t = v.strip()
    if len(t) > TEXT_MAX:
        raise HTTPException(400, f"The text is too long: {len(t)} characters, the limit is {TEXT_MAX}.")
    return t


def _code(v) -> int | None:
    if v is None or (isinstance(v, str) and not v.strip()):
        return None
    s = v.strip() if isinstance(v, str) else ""
    if not CODE_RX.fullmatch(s) or not (CODE_MIN <= int(s) <= CODE_MAX):
        raise HTTPException(400, f"The location code must be a number from {CODE_MIN} to {CODE_MAX}, "
                                 "or empty when the place is unknown.")
    return int(s)


async def _image(v) -> tuple[bytes, str | None] | None:
    if v is None or (isinstance(v, str) and not v):
        return None
    if not isinstance(v, UploadFile):
        raise HTTPException(415, "Send the image as a file (the 'image' field of a multipart/form-data request).")
    data = await v.read(IMAGE_MAX_BYTES + 1)
    if not data:
        return None
    if len(data) > IMAGE_MAX_BYTES:
        raise HTTPException(413, f"Image too large: the limit is {IMAGE_MAX_BYTES // (1024 * 1024)} MB.")
    return data, _name(v.filename)


async def read_post_form(request: Request) -> tuple[str, int | None, dict | None]:
    """The multipart test post: (text, location code, image info). 400 / 413 / 415 on bad input.
    The image bytes are read with a cap, inspected in a worker thread and dropped."""
    body = await _read_capped(request, IMAGE_MAX_BYTES + FORM_SLACK_BYTES)

    async def replay():
        return {"type": "http.request", "body": body, "more_body": False}

    form = await Request(request.scope, replay).form(max_files=2, max_fields=10, max_part_size=FORM_SLACK_BYTES)
    try:
        text = _text(form.get("text"))
        code = _code(form.get("location_code"))
        upload = await _image(form.get("image"))
    finally:
        await form.close()
    del body
    image = None
    if upload is not None:
        data, name = upload
        info = await asyncio.to_thread(inspect_image, data)
        if info is None:
            raise HTTPException(415, "That file is not an image this site can read. "
                                     "Use a JPEG, PNG, WebP, GIF or TIFF file.")
        image = {"name": name, "size": len(data), **info}
        del data
    return text, code, image


def install(app, engine, zones, official=None) -> TestPosts:
    store = TestPosts(engine, zones, official=official)
    app.state.test_posts = store

    @app.post("/posts/test")
    async def post_test(request: Request):
        """Check one test post (multipart: text, location_code, image) in this viewer's own feed."""
        st: TestPosts = app.state.test_posts
        sid = _session_id(request)
        site = st.global_rate.retry_after(st.clock())
        if site is not None:
            raise _too_many(site, "The site is getting a lot of test posts right now.")
        s = st.session(sid, create=True)
        st.take_rate(s)
        if len(s.feed.feed) >= st.posts_max:
            raise _full(st.posts_max)
        if engine.cells is None:
            raise HTTPException(503, "The map has not computed yet; try again in a few seconds.",
                                headers={"Retry-After": "5"})
        text, code, image = await read_post_form(request)
        post = await st.add(s, text, code, image)
        return {"post": post, "state": st.state(s)}

    @app.get("/posts/test")
    async def get_test(request: Request):
        """This viewer's test feed (empty for a new session)."""
        st: TestPosts = app.state.test_posts
        return st.state(st.session(_session_id(request)))

    @app.post("/posts/test/reset")
    async def reset_test(request: Request):
        """Clear this viewer's test feed: posts, detect window, clusters, pins, counters; n restarts at 1."""
        st: TestPosts = app.state.test_posts
        return await st.reset(st.session(_session_id(request)))

    return store
