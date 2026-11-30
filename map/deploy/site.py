"""Ponder, the public site: one ASGI app holding a live app and a demo app.

    /ponder/...          live app, root_path /ponder: live feeds, the Ponder page, test posts, live switch
    /ponder/demo/...     demo app, root_path /ponder/demo: replay (calm at start), scenes 1-3. Matched first.
    /ponder, /ponder/demo     308 to the same path with a trailing slash
    /demo, /demo/<rest>       308 to /ponder/demo/<rest> (the old link; query string kept)
    anything else             404

A reverse proxy or tunnel in front may forward the full path without stripping it, so each app gets its prefix as the
ASGI root_path and its own routes (/cells, /posts/test, /static/...) match unchanged. The pages work
out the prefix from their own URL.

Public instance, so writes are refused (403) except these POSTs:
    live app   /posts/test, /posts/test/reset, /live/refresh,
               /admin/posts/<id>/false|resolved|restore (token-checked by the app)
    demo app   /demo/scene/<n>, /demo/step, /demo/reset
The live app is built with reports=True (checked posts can raise scores for 30 minutes,
validation with the small local model, admin review); the demo app uses reports=False.
Source kill/revive, scenario switches, recompute and /detect would change the shared map for every
visitor (and test posts on the demo app are not offered there).

Lifespan: startup and shutdown are forwarded to BOTH apps (each runs as its own task with its own
queues), so both schedulers start and both snapshots load. If either app fails to start, the other
is shut down again and startup.failed is reported; this handler never raises (uvicorn would then
treat lifespan as unsupported and serve with no scheduler, so the live map would never update).

Run from map/ (the systemd unit deploy/hm-demo.service does this on port 8770):
    python -m uvicorn deploy.site:app --host 127.0.0.1 --port 8790
Importing this module is cheap: `app` is built on first access.
"""
from __future__ import annotations

import asyncio
import re
from urllib.parse import quote

LIVE_PREFIX = "/ponder"
DEMO_PREFIX = "/ponder/demo"
OLD_DEMO = "/demo"
LIVE_POST_OK = re.compile(r"^/(posts/test|posts/test/reset|live/refresh)$"
                          r"|^/admin/posts/[A-Za-z0-9_-]+/(false|resolved|restore)$")
DEMO_POST_OK = re.compile(r"^/demo/(scene/\d+|step|reset)$")
READ_ONLY = b"Read-only on the public site.\n"
NOT_FOUND = b"Not found. The live map is at /ponder/ and the demo at /ponder/demo/.\n"
LIFESPAN_TIMEOUT_S = 60.0


def build_site(live_engine=None, demo_engine=None, start_scheduler: bool = True, *, judge=None,
               data_dir=None) -> "Site":
    """The site's ASGI app. Engines default to live feeds with snapshot-live.json, and
    replay starting at "calm" with snapshot-replay.json, both under DANGER_MAP_DATA.
    judge / data_dir go to the live app (default: Judge() from PONDER_LLM, and DANGER_MAP_DATA)."""
    from danger_map import config
    from danger_map.app import create_app
    from danger_map.engine import Engine
    from danger_map.sources import all_sources

    if live_engine is None:
        live_engine = Engine(all_sources(), mode="live", snapshot_path=config.DATA_DIR / "snapshot-live.json")
    if demo_engine is None:
        demo_engine = Engine(all_sources(), mode="replay", scenario=config.SCENARIOS[0],
                             snapshot_path=config.DATA_DIR / "snapshot-replay.json")
    live = create_app(engine=live_engine, cycle=False, start_scheduler=start_scheduler, reports=True,
                      judge=judge, data_dir=data_dir)
    demo = create_app(engine=demo_engine, cycle=False, start_scheduler=start_scheduler, reports=False)
    return Site(live, demo)


async def _plain(send, status: int, body: bytes = b"", headers=()) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain; charset=utf-8"),
                            (b"content-length", str(len(body)).encode()), *headers]})
    await send({"type": "http.response.body", "body": body})


async def _redirect(send, location: str, query: bytes) -> None:
    loc = location.encode("latin-1") + (b"?" + query if query else b"")
    await _plain(send, 308, b"Moved to " + loc + b"\n", [(b"location", loc)])


def _raw_rest(scope, prefix: str) -> str:
    """The part of the request path after `prefix`, still percent-encoded as received."""
    raw = scope.get("raw_path")
    if isinstance(raw, (bytes, bytearray)):
        raw = bytes(raw).split(b"?", 1)[0]
        if raw.startswith(prefix.encode()):
            return raw[len(prefix):].decode("latin-1")
    return quote(scope.get("path", "")[len(prefix):], safe="/:@!$&'()*+,;=-._~")


class Site:
    def __init__(self, live, demo):
        self.live, self.demo = live, demo
        self.mounts = [(DEMO_PREFIX, demo, DEMO_POST_OK), (LIVE_PREFIX, live, LIVE_POST_OK)]

    async def __call__(self, scope, receive, send):
        kind = scope["type"]
        if kind == "lifespan":
            await lifespan_fanout([self.live, self.demo], scope, receive, send)
            return
        path = scope.get("path", "")
        if kind != "http":
            if kind == "websocket":
                await send({"type": "websocket.close", "code": 1000})
            return
        query = scope.get("query_string", b"")
        if path in (LIVE_PREFIX, DEMO_PREFIX):
            await _redirect(send, path + "/", query)
            return
        if path == OLD_DEMO or path.startswith(OLD_DEMO + "/"):
            await _redirect(send, DEMO_PREFIX + (_raw_rest(scope, OLD_DEMO) or "/"), query)
            return
        for prefix, app, post_ok in self.mounts:
            if path.startswith(prefix + "/"):
                method = scope.get("method")
                if method not in ("GET", "HEAD") and not (method == "POST" and post_ok.match(path[len(prefix):])):
                    await _plain(send, 403, READ_ONLY)
                    return
                await app(dict(scope, root_path=scope.get("root_path", "") + prefix), receive, send)
                return
        await _plain(send, 404, NOT_FOUND)


class _Inner:
    """One inner app's lifespan, run as a task with its own receive / send queues."""

    def __init__(self, app, scope):
        self.app, self.scope = app, dict(scope)
        self.inbox: asyncio.Queue = asyncio.Queue()
        self.outbox: asyncio.Queue = asyncio.Queue()
        self.task: asyncio.Task | None = None

    def start(self) -> None:
        self.task = asyncio.create_task(self.app(self.scope, self.inbox.get, self.outbox.put))
        self.task.add_done_callback(lambda t: t.cancelled() or t.exception())

    async def call(self, msg: dict, event: str, timeout_s: float = LIFESPAN_TIMEOUT_S) -> tuple[bool, str]:
        """Forward one lifespan event and wait for the reply, or for the app to end. -> (ok, why)."""
        if self.task is None or self.task.done():
            return False, "the app's lifespan is not running"
        await self.inbox.put(msg)
        getter = asyncio.ensure_future(self.outbox.get())
        try:
            done, _ = await asyncio.wait({getter, self.task}, timeout=timeout_s,
                                         return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            getter.cancel()
            raise
        if getter in done:
            reply = getter.result()
        else:
            getter.cancel()
            if not self.outbox.empty():
                reply = self.outbox.get_nowait()
            elif self.task in done:
                exc = None if self.task.cancelled() else self.task.exception()
                return False, (f"{type(exc).__name__}: {exc}" if exc else "the app ended without replying")
            else:
                return False, f"no reply to {event} within {timeout_s:.0f} s"
        kind = str(reply.get("type", ""))
        if kind == event + ".complete":
            return True, ""
        return False, str(reply.get("message") or kind or "unexpected reply")

    async def stop(self) -> None:
        if self.task is not None and not self.task.done():
            self.task.cancel()
            try:
                await self.task
            except BaseException:  # noqa: BLE001
                pass


async def lifespan_fanout(apps, scope, receive, send) -> None:
    """Forward lifespan.startup / lifespan.shutdown to every app and answer for all of them."""
    inner = [_Inner(a, scope) for a in apps]
    phase = "startup"
    try:
        msg = await receive()
        if msg.get("type") != "lifespan.startup":
            return
        for i in inner:
            i.start()
        results = await asyncio.gather(*(i.call(msg, "lifespan.startup") for i in inner))
        failed = [f"app {n}: {why}" for n, (ok, why) in enumerate(results) if not ok]
        if failed:
            await asyncio.gather(*(i.call({"type": "lifespan.shutdown"}, "lifespan.shutdown")
                                   for i, (ok, _) in zip(inner, results) if ok))
            await send({"type": "lifespan.startup.failed", "message": "; ".join(failed)})
            return
        await send({"type": "lifespan.startup.complete"})
        phase = "shutdown"

        msg = await receive()
        if msg.get("type") != "lifespan.shutdown":
            return
        results = await asyncio.gather(*(i.call(msg, "lifespan.shutdown") for i in inner))
        failed = [f"app {n}: {why}" for n, (ok, why) in enumerate(results) if not ok]
        if failed:
            await send({"type": "lifespan.shutdown.failed", "message": "; ".join(failed)})
        else:
            await send({"type": "lifespan.shutdown.complete"})
    except asyncio.CancelledError:
        raise
    except Exception as e:  # noqa: BLE001
        try:
            await send({"type": f"lifespan.{phase}.failed", "message": f"{type(e).__name__}: {e}"})
        except Exception:  # noqa: BLE001
            pass
    finally:
        for i in inner:
            await i.stop()


def __getattr__(name):
    if name == "app":
        a = build_site()
        globals()["app"] = a
        return a
    raise AttributeError(name)
