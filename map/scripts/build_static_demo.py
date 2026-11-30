"""Build the static replay demo (map/static/demo.html with no server) for GitHub Pages.

Usage, from any folder, with a Python that has the map app's dependencies::

    python map/scripts/build_static_demo.py [--out DIR] [--data-dir DIR] [--live-url URL]

    --out       output folder, replaced on every build (default map/build/pages)
    --data-dir  scratch folder for the app's DANGER_MAP_DATA (default: a new temporary folder);
                a fresh subfolder is made inside it, so map/data is never read or written
    --live-url  where the page's "Live map" button should point (default: the button is removed)

Preview it under a sub-path, the way GitHub Pages serves a project site::

    mkdir -p /tmp/site && ln -sfn "$PWD/map/build/pages" /tmp/site/Ponder
    python -m http.server 8123 --directory /tmp/site      then open http://127.0.0.1:8123/Ponder/

What it does:

1. Starts the real app in process (fastapi TestClient over danger_map.app.create_app with
   SCENARIO=demo) and records its answers. Nothing is sent to a running server.
   For every scene it resets the demo, loads the scene, then steps until the scene is done,
   saving the load response, every step response and GET /help after each of them. It also
   saves POST /demo/reset, the /help after it and GET /cells once per scenario reached.
2. Checks the recording: detect must be available and every post checked without error, and
   playing the scenes in another order without resets (3, 1, 2) must give the same responses
   apart from the counters and check times. That second check is what makes per-scene
   recording valid: a scene load clears the feed, pins, clusters, flags and detect's
   corroboration window, so only the counters carry over from one scene to the next.
3. Writes the folder: index.html (demo.html with one injected script tag; the "Live map"
   button, the sources note and the noscript text are adjusted for a static site; demo.html
   itself is not changed), static/vendor and static/demo copied byte for byte (the page's
   integrity hashes depend on that), static_demo/shim.js and static_demo/data/*.json.

How the page runs without a server (static_demo/shim.js): the shim replaces window.fetch for
the page's API paths under the page's base path (the same BASE rule the page uses, so it works
at https://oteomamo.github.io/Ponder/) and answers from the recorded JSON. It keeps the cursor
(scene, step) and recomputes the counters the server keeps across scenes: posts checked and
posts limited are running sums, the average check time is the mean of every check time since
the last reset, and help requests routed is the number of distinct (scene, cell, service) help
pins seen since the last reset. So scenes can be played in any order, repeated or reset.
GET /cells with ?exclude= answers 400, which makes the page drop the viewer's unticked sources;
the source checkboxes are disabled with a note, because 2^13 source selections per scenario
cannot be recorded. Pacing stays in the page.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAP = HERE.parent
REPO = MAP.parent
SHIM = HERE / "static_demo" / "shim.js"
PAGE = MAP / "static" / "demo.html"
DEFAULT_OUT = MAP / "build" / "pages"

INJECT_BEFORE = '<script src="static/vendor/leaflet/leaflet.js"'
SHIM_TAG = '<script src="static_demo/shim.js"></script>\n'
LIVE_LINK = '<a class="btn" href="../" style="text-decoration:none">Live map</a>'
SRC_HELP = ('<p class="src-help">Untick a source to leave it out of your map (only for you, saved in this browser). '
            'A red dot means the feed is stale; a hollow dot means you unticked it.</p>')
SRC_HELP_STATIC = ('<p class="src-help"><b>Static replay:</b> these are the sources behind the recorded scores. '
                   'Turning sources off needs the full app. A red dot means the feed was stale when recorded.</p>')
NOSCRIPT_START = '<noscript>'
NOSCRIPT_END = '</noscript>'
NOSCRIPT_STATIC = ('<noscript><p style="padding:12px">This demo needs JavaScript. The recorded data is in '
                   '<a href="static_demo/data/demo.json">static_demo/data/demo.json</a>.</p></noscript>')

VOLATILE = {"ms", "avg_check_ms", "latency_ms", "counters", "computed_at", "next_recompute_at",
            "fetched_at", "age_s", "verified_at"}


class BuildError(RuntimeError):
    pass


def prepare_env(data_dir: Path) -> None:
    """Point the app at a scratch data folder and replay mode before danger_map is imported."""
    os.environ["SCENARIO"] = "demo"
    os.environ["DANGER_MAP_DATA"] = str(data_dir)
    os.environ.pop("DETECT_URL", None)
    os.environ.setdefault("PONDER_LLM", "off")
    for p in (str(REPO), str(MAP)):
        if p not in sys.path:
            sys.path.insert(0, p)


class App:
    """The real demo app in process, with its own fresh data folder."""

    def __init__(self, data_root: Path):
        from fastapi.testclient import TestClient

        from danger_map import config
        from danger_map.app import create_app
        config.DATA_DIR = Path(tempfile.mkdtemp(prefix="run-", dir=data_root))
        self.client = TestClient(create_app(start_scheduler=False))

    def __enter__(self):
        self.client.__enter__()
        self.call("POST", "/recompute")
        return self

    def __exit__(self, *exc):
        return self.client.__exit__(*exc)

    def call(self, method: str, path: str):
        r = self.client.request(method, path)
        if r.status_code != 200:
            raise BuildError(f"{method} {path}: HTTP {r.status_code} {r.text[:200]}")
        return r.json()


def play_scene(app: App, n: int) -> dict:
    """Load scene n and step it to the end. -> {load, help, steps: [{post, state, help}]}"""
    out = {"load": app.call("POST", f"/demo/scene/{n}"), "help": app.call("GET", "/help"), "steps": []}
    for _ in range(1000):
        r = app.call("POST", "/demo/step")
        if r["post"] is None:
            if r["state"] != (out["steps"][-1]["state"] if out["steps"] else out["load"]):
                raise BuildError(f"scene {n}: the final empty step changed the state")
            return out
        out["steps"].append({"post": r["post"], "state": r["state"], "help": app.call("GET", "/help")})
    raise BuildError(f"scene {n} did not finish")


def record(data_root: Path) -> tuple[dict, dict]:
    """-> (demo recording, {scenario: /cells payload})."""
    cells: dict[str, dict] = {}

    def grab_cells(app: App, scenario: str):
        fc = app.call("GET", "/cells")
        if fc["meta"]["scenario"] != scenario:
            raise BuildError(f"/cells is for {fc['meta']['scenario']}, the demo state says {scenario}")
        if scenario in cells and strip(cells[scenario]) != strip(fc):
            raise BuildError(f"/cells for {scenario} differs between runs")
        cells.setdefault(scenario, fc)

    with App(data_root) as app:
        reset = app.call("POST", "/demo/reset")
        demo = {"format": 1, "reset": {"state": reset, "help": app.call("GET", "/help")}, "scenes": {}}
        grab_cells(app, reset["scenario"])
        for s in reset["scenes"]:
            n = s["id"]
            app.call("POST", "/demo/reset")
            sc = play_scene(app, n)
            grab_cells(app, sc["load"]["scenario"])
            demo["scenes"][str(n)] = sc
    return demo, cells


def strip(v):
    """A copy without the fields that legitimately differ between runs (counters, timings, clocks)."""
    if isinstance(v, dict):
        return {k: strip(x) for k, x in v.items() if k not in VOLATILE}
    if isinstance(v, list):
        return [strip(x) for x in v]
    return v


def check(demo: dict, data_root: Path) -> list[str]:
    """Fail on an incomplete recording; replay 3, 1, 2 without resets and compare. -> notes."""
    notes = []
    if not demo["reset"]["state"].get("detect"):
        raise BuildError("detect is not available in the app; the posts would not be checked")
    for n, sc in demo["scenes"].items():
        if not sc["steps"] or not sc["steps"][-1]["state"]["scene"]["done"]:
            raise BuildError(f"scene {n} has no finished steps")
        for st in sc["steps"]:
            p = st["post"]
            if not p.get("checked") or p.get("error") or not p.get("tag"):
                raise BuildError(f"scene {n} post {p.get('id')}: not checked ({p.get('error') or p.get('note')})")
    order = sorted(demo["scenes"], key=int, reverse=True)
    order = order[:1] + sorted(order[1:], key=int)
    with App(data_root) as app:
        app.call("POST", "/demo/reset")
        for n in order:
            again = play_scene(app, int(n))
            if strip(again) != strip(demo["scenes"][n]):
                raise BuildError(f"scene {n} played after other scenes differs from scene {n} after a reset")
    notes.append(f"order {', '.join(order)} without resets matches the per-scene recordings")
    return notes


def rooted_strings(v, out: set):
    if isinstance(v, dict):
        for x in v.values():
            rooted_strings(x, out)
    elif isinstance(v, list):
        for x in v:
            rooted_strings(x, out)
    elif isinstance(v, str) and v.startswith("/") and not v.startswith("//") and " " not in v:
        out.add(v)
    return out


def page_html(live_url: str | None) -> str:
    html = PAGE.read_text(encoding="utf-8")
    for needle in (INJECT_BEFORE, LIVE_LINK, SRC_HELP, NOSCRIPT_START):
        if html.count(needle) != 1:
            raise BuildError(f"demo.html changed: expected exactly one {needle[:60]!r}")
    html = html.replace(INJECT_BEFORE, SHIM_TAG + INJECT_BEFORE, 1)
    live = "" if not live_url else LIVE_LINK.replace('href="../"', f'href="{live_url}" target="_blank" rel="noopener"')
    html = html.replace(LIVE_LINK, live, 1)
    html = html.replace(SRC_HELP, SRC_HELP_STATIC, 1)
    a = html.index(NOSCRIPT_START)
    b = html.index(NOSCRIPT_END, a) + len(NOSCRIPT_END)
    return html[:a] + NOSCRIPT_STATIC + html[b:]


def write_site(out: Path, demo: dict, cells: dict, live_url: str | None) -> list[str]:
    notes = []
    if out.exists():
        if not (out / "index.html").exists() and any(out.iterdir()):
            raise BuildError(f"{out} exists and is not an earlier build; choose an empty --out")
        shutil.rmtree(out)
    data = out / "static_demo" / "data"
    data.mkdir(parents=True)
    names = {}
    for scenario, fc in cells.items():
        names[scenario] = f"cells-{scenario}.json"
        (data / names[scenario]).write_text(json.dumps(fc, separators=(",", ":")), encoding="utf-8")
    demo = {**demo, "cells": names}
    (data / "demo.json").write_text(json.dumps(demo, separators=(",", ":")), encoding="utf-8")
    shutil.copy2(SHIM, out / "static_demo" / "shim.js")
    for sub in ("vendor", "demo"):
        shutil.copytree(MAP / "static" / sub, out / "static" / sub)
    (out / "index.html").write_text(page_html(live_url), encoding="utf-8")
    (out / ".nojekyll").write_text("", encoding="utf-8")
    missing, copied = [], 0
    for path in sorted(rooted_strings([demo, cells], set())):
        rel = path.split("?")[0].split("#")[0].lstrip("/")
        if (out / rel).is_file():
            continue
        src = MAP / rel
        if rel.startswith("fixtures/") and src.is_file():
            (out / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, out / rel)
            copied += 1
        else:
            missing.append(path)
    if copied:
        notes.append(f"copied {copied} replay fixture files that the source links point to")
    if missing:
        notes.append("root-relative strings with no file (shown as text, not links): " + ", ".join(missing[:12]))
    return notes


def build(out: Path, data_dir: Path | None, live_url: str | None) -> list[str]:
    base = Path(data_dir) if data_dir else Path(tempfile.mkdtemp(prefix="ponder-static-"))
    base.mkdir(parents=True, exist_ok=True)
    prepare_env(base)
    demo, cells = record(base)
    notes = check(demo, base)
    notes += write_site(out, demo, cells, live_url)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    posts = sum(len(s["steps"]) for s in demo["scenes"].values())
    notes.append(f"{len(demo['scenes'])} scenes, {posts} posts, scenarios {', '.join(cells)}; "
                 f"{size / 1e6:.1f} MB in {out}")
    return notes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--data-dir", type=Path, default=None)
    ap.add_argument("--live-url", default=None)
    a = ap.parse_args(argv)
    try:
        notes = build(a.out.resolve(), a.data_dir, a.live_url)
    except BuildError as e:
        print(f"build_static_demo: {e}", file=sys.stderr)
        return 1
    for n in notes:
        print(n)
    return 0


if __name__ == "__main__":
    sys.exit(main())
