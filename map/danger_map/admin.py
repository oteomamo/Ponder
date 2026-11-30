"""Admin review for the live app.

Token: the PONDER_ADMIN_TOKEN env var, else the file DATA_DIR/admin_token, created on first start
with secrets.token_urlsafe(24) and mode 0600. The log names the file, never the token.
Every admin request sends ``X-Ponder-Admin: <token>``, compared with hmac.compare_digest. A wrong
or missing token gets 401; after 10 failures in a minute from one client IP every admin request
from it gets 429 until the minute has passed.

    GET  /admin/check                               -> {ok: true}
    GET  /admin/posts                               -> {posts: [newest first, full text], counts, ttl_s, now}
    POST /admin/posts/{id}/false|resolved|restore   -> {post, meta}: scores recomputed at once
"""
from __future__ import annotations

import hmac
import logging
import os
import secrets
import time
from pathlib import Path

from fastapi import HTTPException, Request

from .test_posts import RateLimiter, _too_many

ADMIN_HEADER = "X-Ponder-Admin"
TOKEN_ENV = "PONDER_ADMIN_TOKEN"
TOKEN_FILE = "admin_token"
FAILURES_PER_MINUTE = 10
TRACKED_IPS_MAX = 10_000
ACTIONS = ("false", "resolved", "restore")

log = logging.getLogger("danger_map.admin")


def client_ip(request: Request) -> str:
    """The visitor's address: Cloudflare's CF-Connecting-IP header, else the peer address."""
    ip = (request.headers.get("cf-connecting-ip") or "").strip()
    if not ip and request.client is not None:
        ip = request.client.host or ""
    return ip[:64] or "unknown"


class Admin:
    def __init__(self, data_dir: Path | str, clock=time.monotonic, failures_per_minute: int = FAILURES_PER_MINUTE):
        self.data_dir = Path(data_dir)
        self.clock = clock
        self.failures_per_minute = failures_per_minute
        self._token: bytes | None = None
        self.source: str | None = None
        self.error: str | None = None
        self._failures: dict[str, RateLimiter] = {}

    @property
    def path(self) -> Path:
        return self.data_dir / TOKEN_FILE

    def load(self) -> bool:
        """Read (or create) the token. True when admin is usable."""
        if self._token is not None:
            return True
        env = (os.environ.get(TOKEN_ENV) or "").strip()
        if env:
            self._token, self.source, self.error = env.encode("utf-8"), "env", None
            return True
        p = self.path
        try:
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
                with os.fdopen(fd, "w") as f:
                    f.write(secrets.token_urlsafe(24) + "\n")
                log.warning("Ponder admin token created in %s (mode 0600); send it as the %s header.", p, ADMIN_HEADER)
            tok = p.read_text().strip()
            if not tok:
                raise ValueError(f"{p} is empty")
            self._token, self.source, self.error = tok.encode("utf-8"), str(p), None
            return True
        except (OSError, ValueError) as e:
            self.error = f"{type(e).__name__}: {e}"[:200]
            log.warning("Ponder admin is off: cannot read or create %s (%s).", p, type(e).__name__)
            return False

    def status(self) -> dict:
        return {"configured": self._token is not None, "source": "env" if self.source == "env" else
                ("file" if self.source else None), "error": self.error}

    def _limiter(self, ip: str) -> RateLimiter:
        lim = self._failures.get(ip)
        if lim is None:
            if len(self._failures) >= TRACKED_IPS_MAX:
                now = self.clock()
                for k in [k for k, v in self._failures.items() if v.retry_after(now) is None and not v.times]:
                    del self._failures[k]
                if len(self._failures) >= TRACKED_IPS_MAX:
                    self._failures.clear()
            lim = self._failures[ip] = RateLimiter(self.failures_per_minute)
        return lim

    def require(self, request: Request) -> None:
        """Raise 429 (too many failures from this IP), 503 (no token) or 401 (wrong token)."""
        ip = client_ip(request)
        now = self.clock()
        lim = self._failures.get(ip)
        wait = lim.retry_after(now) if lim is not None else None
        if wait is not None:
            raise _too_many(wait, "Too many wrong admin tokens from this address.")
        if not self.load():
            raise HTTPException(503, "Admin is not set up on this server (no token).")
        given = request.headers.get(ADMIN_HEADER) or ""
        ok = bool(given) and hmac.compare_digest(given.strip().encode("utf-8", "replace"), self._token)
        if not ok:
            self._limiter(ip).add(now)
            raise HTTPException(401, f"Wrong or missing admin token (send it in the {ADMIN_HEADER} header).")


def install(app, store, admin: Admin, engine) -> None:
    @app.get("/admin/check")
    async def admin_check(request: Request):
        admin.require(request)
        return {"ok": True}

    @app.get("/admin/posts")
    async def admin_posts(request: Request):
        """All posts, newest first, with full text, session prefix, tag, validation, impact and status."""
        admin.require(request)
        return store.admin_posts()

    @app.post("/admin/posts/{pid}/{action}")
    async def admin_mark(pid: str, action: str, request: Request):
        """false / resolved end the post's impact now; restore makes it active again within its TTL."""
        admin.require(request)
        if action not in ACTIONS:
            raise HTTPException(404, f"Unknown action {action!r}; use one of {', '.join(ACTIONS)}.")
        post = store.mark(pid, action)
        payload = engine.public_cells() or {}
        return {"post": post, "meta": payload.get("meta")}
