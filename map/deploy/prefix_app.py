"""Serve the danger-map demo under a path prefix (default /demo), e.g. https://example.org/demo/.

A reverse proxy or tunnel in front may forward the full path (/demo/cells) without stripping it. This wrapper marks the
prefix as the ASGI root_path, so the app's own routes (/cells, /demo/step, /static/...) match unchanged;
the pages work out the prefix from their own URL. /demo redirects to /demo/; other paths answer 404.
The app's lifespan (scheduler, snapshot) passes through untouched. Deploy-only: the app itself is unchanged.

Run from map/:
    SCENARIO=demo python -m uvicorn deploy.prefix_app:app --host 127.0.0.1 --port 8770
"""
import os
import re

from danger_map.app import create_app

_p = os.environ.get("URL_PREFIX", "demo").strip("/")
PREFIX = "/" + _p if _p else ""
POST_OK = re.compile(r"^/demo/(scene/\d+|step|reset)$")
inner = create_app()


async def _plain(send, status: int, headers=(), body: bytes = b"") -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain; charset=utf-8"), *headers]})
    await send({"type": "http.response.body", "body": body})


async def app(scope, receive, send):
    if scope["type"] != "http":
        await inner(scope, receive, send)
        return
    path = scope.get("path", "")
    if PREFIX and path == PREFIX:
        qs = scope.get("query_string", b"")
        loc = (PREFIX + "/").encode() + (b"?" + qs if qs else b"")
        await _plain(send, 308, [(b"location", loc)])
        return
    if PREFIX and not path.startswith(PREFIX + "/"):
        await _plain(send, 404, body=b"Not found. The demo is at " + PREFIX.encode() + b"/\n")
        return
    if scope.get("method") not in ("GET", "HEAD") and not POST_OK.match(path[len(PREFIX):]):
        await _plain(send, 403, body=b"Read-only on the public demo.\n")
        return
    await inner(dict(scope, root_path=scope.get("root_path", "") + PREFIX), receive, send)
