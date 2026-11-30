"""detect: tag one simulated social post. Cheapest checks first; stop as soon as the tag is decided.

    step 1  ai_marker       image metadata only                      ~0.01 ms
    step 2  keywords        regexes; scam -> MISLEADING, importance < 4 (no hazard named) -> no tag,
                            both stop here (a post naming a hazard always has importance >= 4)
    step 4  official_check  danger-map snapshot (cached)             rules 2-4 need only steps 1 and 4
    step 3  source_check    difflib over the 30-min window           only when rules 2-4 did not decide
    step 5  tagger          first matching rule

Step 4 runs before step 3: every tag past step 2 needs it, and a supported claim or an AI marker
decides the tag without step 3. The post is still added to the window, so it can corroborate
later posts. Step 4 checks the post's main topic and, when that is not confirmed, an outage the
post also reports (a downed line plus "the power is out": the outage can be confirmed).

Input  {id, author, ip_code, text, image_meta|null, ts}   (image_meta = {c2pa_generator, iptc_source_type, software})
Output {post_id, tag, reasons[], note, official_source{name,url,verified_at}, next_step, latency_ms}

Run:
    python -m detect.pipeline serve [--port 8100] [--cells-url http://127.0.0.1:8000/cells]
        POST /detect      a post -> the output above (?debug=1 adds the step details)
        GET  /            feed.html, a simulated social feed tagged live
        GET  /samples     sample_posts.json
        GET  /official    which official snapshots are in use
        POST /image-meta  raw image bytes -> image_meta (Pillow + c2pa-python)
        POST /reset       forget the 30-min window
    python -m detect.pipeline run [posts.json]   tag a file of posts, print one line each
Without --cells-url the saved snapshots in detect/snapshots/ are used (no network at all).
"""
import argparse
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from . import ai_marker, keywords, official_check, source_check, tagger

HERE = Path(__file__).resolve().parent
SAMPLES = HERE / "sample_posts.json"
FEED = HERE / "feed.html"
IMPORTANCE_MIN = 4
SECOND_TOPICS = ("outage",)
MAX_ID = 200


@dataclass
class Post:
    id: str
    author: str
    ip_code: str
    text: str
    image_meta: dict | None
    ts: datetime


def parse_post(d: dict) -> Post:
    """Validate one post. Raises ValueError with a message that says what to fix."""
    if not isinstance(d, dict):
        raise ValueError("a post is a JSON object {id, author, ip_code, text, image_meta, ts}")
    pid = d.get("id")
    if pid is None or str(pid).strip() == "":
        raise ValueError("post needs an 'id'")
    text = d.get("text")
    if text is not None and not isinstance(text, str):
        raise ValueError("'text' must be a string")
    ts_raw = d.get("ts")
    ts = official_check.parse_time(ts_raw) if ts_raw not in (None, "") else datetime.now(timezone.utc)
    if ts is None:
        raise ValueError(f"'ts' {ts_raw!r} is not an ISO-8601 time such as 2026-09-22T15:04:00Z")
    meta = d.get("image_meta")
    if meta is not None and not isinstance(meta, dict):
        raise ValueError("'image_meta' must be null or {c2pa_generator, iptc_source_type, software}")
    ip = d.get("ip_code")
    return Post(id=str(pid)[:MAX_ID], author=str(d.get("author") or "unknown")[:MAX_ID],
                ip_code="" if ip is None else str(ip).strip()[:8], text=text or "", image_meta=meta, ts=ts)


def default_provider():
    url = os.environ.get("DETECT_CELLS_URL", "").strip()
    return official_check.HttpCells(url) if url else official_check.ReplaySnapshots()


class Detector:
    def __init__(self, official=None, window: source_check.SourceWindow | None = None):
        self.official = official or default_provider()
        self.window = window or source_check.SourceWindow()

    def reset(self) -> None:
        self.window.clear()

    def detect(self, raw: dict, debug: bool = False) -> dict:
        t0 = time.perf_counter()
        post = parse_post(raw)
        steps = []

        marker = ai_marker.check(post.image_meta)
        steps.append("ai_marker")
        ip_zone = keywords.zone_of_ip(post.ip_code)
        text = keywords.analyze(post.text, ip_zone)
        steps.append("keywords")

        off = src = None
        if text.scam:
            res = tagger.decide(text, marker, None, None, post.ts)
        elif text.importance < IMPORTANCE_MIN:
            res = tagger.TagResult(None, [], f"No emergency claim to check (importance {text.importance}/10).",
                                   None, 0)
        else:
            off = self._official(text, post.ts)
            steps.append("official_check")
            entry = source_check.Entry(id=post.id, author=post.author.strip().lower(), ip=post.ip_code,
                                       ip_zone=ip_zone, topic=text.topic or "", zone=text.zone or "",
                                       ts=post.ts.timestamp(), text=source_check.normalize(post.text))
            self.window.add(entry)
            if off.status != "supported" and not marker.found:
                src = self.window.check(entry)
                steps.append("source_check")
            res = tagger.decide(text, marker, src, off, post.ts, local=ip_zone == text.zone)
        steps.append("tagger")

        out = {
            "post_id": post.id,
            "tag": res.tag,
            "reasons": res.reasons,
            "note": res.note,
            "official_source": off.source if off is not None else None,
            "next_step": res.next_step,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 2),
        }
        if debug:
            out["detail"] = {
                "rule": res.rule, "steps": steps, "ip_zone": ip_zone,
                "marker": marker.as_dict(), "text": text.as_dict(),
                "official": off.as_dict() if off is not None else None,
                "sources": src.as_dict() if src is not None else None,
            }
        return out

    def _official(self, text: keywords.TextResult, ts: datetime) -> official_check.OfficialResult:
        first = official_check.check(self.official, text.topic, text.zone, ts)
        if first.status == "supported":
            return first
        hazards = [t for t in text.topics if t in SECOND_TOPICS and t != text.topic]
        for t in hazards:
            r = official_check.check(self.official, t, text.zone, ts)
            if r.status == "supported":
                return r
        return first

    def detect_many(self, posts: list[dict], debug: bool = False) -> list[dict]:
        return [self.detect(p, debug=debug) for p in sorted(posts, key=_ts_key)]


def _ts_key(p: dict):
    t = official_check.parse_time(p.get("ts")) if isinstance(p, dict) else None
    return (t or datetime.max.replace(tzinfo=timezone.utc)).timestamp()


def load_samples(path: Path = SAMPLES) -> list[dict]:
    d = json.loads(Path(path).read_text())
    return d["posts"] if isinstance(d, dict) else d


def create_app(detector: Detector | None = None):
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, JSONResponse

    det = detector or Detector()
    app = FastAPI(title="detect: social post filter", version="0.1")
    app.state.detector = det

    @app.post("/detect")
    def detect(post: dict = Body(...), debug: bool = False):
        try:
            return det.detect(post, debug=debug)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/reset")
    def reset():
        det.reset()
        return {"ok": True, "window": len(det.window)}

    @app.get("/samples")
    def samples():
        return JSONResponse(json.loads(SAMPLES.read_text()))

    @app.get("/official")
    def official():
        return det.official.describe()

    @app.post("/image-meta")
    async def image_meta(request: Request):
        data = await request.body()
        if not data:
            raise HTTPException(400, "send the image bytes as the request body")
        if len(data) > ai_marker.MAX_BYTES:
            raise HTTPException(413, f"image over {ai_marker.MAX_BYTES // (1024 * 1024)} MB")
        meta = ai_marker.read_image_meta(data)
        return {"image_meta": meta, "marker": ai_marker.check(meta).as_dict(),
                "c2pa_reader": ai_marker.c2pa_available()}

    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(FEED, headers={"Cache-Control": "no-cache"})

    return app


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m detect.pipeline", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="serve POST /detect and the feed")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8100)
    s.add_argument("--cells-url", default=None, help="read a running danger map, e.g. http://127.0.0.1:8000/cells")
    r = sub.add_parser("run", help="tag a JSON file of posts (default: the samples)")
    r.add_argument("path", nargs="?", default=str(SAMPLES))
    r.add_argument("--cells-url", default=None)
    r.add_argument("--debug", action="store_true")
    a = ap.parse_args(argv)

    provider = official_check.HttpCells(a.cells_url) if a.cells_url else default_provider()
    det = Detector(official=provider)
    if a.cmd == "serve":
        import uvicorn
        uvicorn.run(create_app(det), host=a.host, port=a.port)
        return 0
    for out in det.detect_many(load_samples(Path(a.path)), debug=a.debug):
        tag = out["tag"] or "-"
        if out["reasons"]:
            tag += " [" + ", ".join(out["reasons"]) + "]"
        print(f"{out['post_id']:>6}  {tag:<44} {out['latency_ms']:>6.2f} ms  {out['note']}")
        if a.debug:
            print("        " + json.dumps(out["detail"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
