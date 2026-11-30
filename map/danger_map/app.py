"""FastAPI app: /cells, /health, /layers, replay controls, and the map page.

    SCENARIO unset            live feeds
    SCENARIO=calm|approach|landfall|aftermath   replay that scenario's fixtures
    SCENARIO=demo             replay + the combined demo page (scenes 1-3, feed, help layer) at /
    SCENARIO=cycle            replay, stepping calm -> approach -> landfall -> aftermath every
                              DEMO_STEP_SECONDS (default 45 s), then starting over
The heatmap on its own is always at /map. In live mode / is the Ponder page (static/ponder.html:
live switch, test posts) when that file exists. Test posts (/posts/test) and /live/refresh are
installed in both modes. deploy/site.py serves a live app at /ponder/ and a demo app at /ponder/demo/.

create_app(..., reports=True) is the live app (deploy/site.py passes it for the live app only):
one global post store (live_posts.py), the validation step after detect (validate/check.py, with the small local model judge loaded in the background), resident
reports that raise /cells scores for 30 minutes (reports.py; engine.cells stays official-only and
/cells?exclude=reports serves it), admin review (admin.py) and /health "llm". With reports=False
(the demo app, local runs) posts never change a score.
"""
from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone

from apscheduler.schedulers.asyncio import AsyncIOScheduler
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import config
from .engine import Engine
from .sources import all_sources
from .sources.base import iso, parse_time, utcnow


def engine_from_env() -> tuple[Engine, bool]:
    """-> (engine, cycle). Reads SCENARIO."""
    mode_env = config.MODE_ENV
    cycle = mode_env == "cycle"
    if mode_env in ("demo", "cycle") or mode_env in config.SCENARIOS:
        scenario = config.SCENARIOS[0] if mode_env in ("demo", "cycle") else mode_env
        eng = Engine(all_sources(), mode="replay", scenario=scenario,
                     snapshot_path=config.DATA_DIR / "snapshot-replay.json")
    elif mode_env in ("", "live"):
        eng = Engine(all_sources(), mode="live", snapshot_path=config.DATA_DIR / "snapshot-live.json")
    else:
        raise SystemExit(f"SCENARIO={mode_env!r}: use one of {', '.join(config.SCENARIOS)}, demo, cycle, or leave unset")
    return eng, cycle


def create_app(engine: Engine | None = None, cycle: bool | None = None, start_scheduler: bool = True,
               reports: bool = False, *, judge=None, data_dir=None) -> FastAPI:
    """cycle: step through the replay scenarios on a timer (SCENARIO=cycle).
    reports: the live app (global posts, validation, score impact, admin).
    judge: a validate.llm.Judge to use (default: Judge(), model from PONDER_LLM; "off" disables it).
    data_dir: where posts.json and admin_token live (default config.DATA_DIR at call time)."""
    if engine is None:
        engine, env_cycle = engine_from_env()
        cycle = env_cycle if cycle is None else cycle
    demo = bool(cycle)
    scheduler = AsyncIOScheduler(timezone=timezone.utc)
    live = None
    engine.reports = None

    def _note_next():
        job = scheduler.get_job("recompute") if scheduler.running else None
        engine.next_tick_at = iso(job.next_run_time) if job and job.next_run_time else None

    async def recompute_job():
        await engine.tick()
        _note_next()

    async def demo_job():
        order = config.SCENARIOS
        i = order.index(engine.scenario) if engine.scenario in order else -1
        engine.set_scenario(order[(i + 1) % len(order)])
        await engine.tick()
        _note_next()

    async def reports_job():
        live["store"].periodic()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        engine.load_snapshot()
        if live is not None:
            live["admin"].load()
            live["store"].load()
            live["judge"].start_background_load()
        if start_scheduler:
            now = datetime.now(timezone.utc)
            scheduler.add_job(recompute_job, "interval", id="recompute", seconds=config.RECOMPUTE_SECONDS,
                              next_run_time=now, max_instances=1, coalesce=True, misfire_grace_time=120)
            if demo:
                scheduler.add_job(demo_job, "interval", id="demo", seconds=config.DEMO_STEP_SECONDS,
                                  next_run_time=now + timedelta(seconds=config.DEMO_STEP_SECONDS),
                                  max_instances=1, coalesce=True)
            if live is not None:
                scheduler.add_job(reports_job, "interval", id="reports", seconds=config.REPORT_EXPIRY_CHECK_SECONDS,
                                  max_instances=1, coalesce=True)
            scheduler.start()
        try:
            yield
        finally:
            if scheduler.running:
                scheduler.shutdown(wait=False)
            if live is not None:
                live["store"].flush()
                live["judge"].unload()

    app = FastAPI(title="Tallahassee danger map", version="0.1", lifespan=lifespan)
    app.state.engine = engine
    app.state.demo = demo

    def _controls_allowed():
        if engine.mode != "replay" and not config.ALLOW_SOURCE_KILL:
            raise HTTPException(403, "Only in replay mode (SCENARIO=...) or with ALLOW_SOURCE_KILL=1.")

    @app.get("/", include_in_schema=False)
    async def index():
        """Replay: the demo page. Live: the Ponder page (live switch, test posts), else the heatmap."""
        main = "demo.html" if engine.mode == "replay" else "ponder.html"
        page = main if (config.STATIC_WEB / main).exists() else "index.html"
        return FileResponse(config.STATIC_WEB / page, headers={"Cache-Control": "no-cache"})

    @app.get("/map", include_in_schema=False)
    async def heatmap_only():
        return FileResponse(config.STATIC_WEB / "index.html", headers={"Cache-Control": "no-cache"})

    def _exclude(exclude: str | None) -> frozenset:
        try:
            return engine.check_exclude((exclude or "").split(","))
        except KeyError as e:
            raise HTTPException(400, f"Unknown source(s) in exclude: {e.args[0]}. "
                                     f"Valid names: {', '.join(engine.sources)}.") from None

    @app.get("/cells")
    async def cells(exclude: str | None = None):
        """Cells as GeoJSON. ?exclude=a,b scores without those sources (the viewer's unchecked boxes).
        Live app (reports=True): official data plus active resident reports; ?exclude=reports gives
        the official-only payload."""
        ex = _exclude(exclude)
        if live is not None:
            live["store"].expire_tick()
            payload = engine.public_cells(ex)
        else:
            payload = engine.cells_for(ex)
        if payload is None:
            return JSONResponse({"detail": "first recompute has not finished yet; retry in a few seconds"},
                                status_code=503, headers={"Retry-After": "5"})
        meta = payload.get("meta")
        if isinstance(meta, dict) and meta.get("next_recompute_at") != engine.next_tick_at:
            payload = {**payload, "meta": {**meta, "next_recompute_at": engine.next_tick_at}}
        return JSONResponse(payload, headers={"Cache-Control": "no-cache"})

    @app.get("/health")
    async def health():
        h = engine.health()
        if live is not None:
            h["llm"] = live["judge"].status()
            h["reports"] = live["store"].reports_info()
            h["admin"] = {"configured": live["admin"].status()["configured"]}
        return h

    @app.get("/resources")
    async def resources_registry():
        """The resources registry: which official source can check which kind of post."""
        from .validate.resources import registry_json
        return registry_json()

    @app.get("/layers")
    async def layers(exclude: str | None = None):
        return engine.layers(_exclude(exclude))

    @app.get("/replay")
    async def replay_state():
        return {"mode": engine.mode, "demo": demo, "scenario": engine.scenario,
                "scenarios": config.SCENARIOS if engine.mode == "replay" else [],
                "info": engine.scenario_info, "killed": sorted(engine.killed),
                "demo_step_seconds": config.DEMO_STEP_SECONDS if demo else None}

    @app.post("/replay/next")
    async def replay_next():
        if engine.mode != "replay":
            raise HTTPException(409, "Not in replay mode. Start with SCENARIO=calm (or demo).")
        order = config.SCENARIOS
        i = order.index(engine.scenario) if engine.scenario in order else -1
        engine.set_scenario(order[(i + 1) % len(order)])
        await engine.tick()
        _note_next()
        return {"scenario": engine.scenario, "meta": engine.cells["meta"]}

    @app.post("/replay/{name}")
    async def replay_set(name: str):
        if engine.mode != "replay":
            raise HTTPException(409, "Not in replay mode. Start with SCENARIO=calm (or demo).")
        if name not in config.SCENARIOS:
            raise HTTPException(404, f"Unknown scenario {name!r}; use one of {', '.join(config.SCENARIOS)}.")
        engine.set_scenario(name)
        await engine.tick()
        _note_next()
        return {"scenario": engine.scenario, "meta": engine.cells["meta"]}

    @app.post("/sources/{name}/kill")
    async def kill(name: str):
        _controls_allowed()
        if name not in engine.sources:
            raise HTTPException(404, f"Unknown source {name!r}; see /health for names.")
        engine.kill(name)
        await engine.tick()
        _note_next()
        return {"killed": sorted(engine.killed), "meta": engine.cells["meta"]}

    @app.post("/sources/{name}/revive")
    async def revive(name: str):
        _controls_allowed()
        if name not in engine.sources:
            raise HTTPException(404, f"Unknown source {name!r}; see /health for names.")
        engine.revive(name)
        await engine.tick()
        _note_next()
        return {"killed": sorted(engine.killed), "meta": engine.cells["meta"]}

    @app.post("/recompute")
    async def recompute():
        _controls_allowed()
        await engine.tick()
        _note_next()
        return engine.cells["meta"]

    refresh_lock = asyncio.Lock()

    def _refresh_reply(refreshed: bool, reason: str, fetched: list[str]) -> dict:
        meta = (engine.cells or {}).get("meta") or {}
        return {"mode": engine.mode, "refreshed": refreshed, "reason": reason,
                "computed_at": meta.get("computed_at"), "next_recompute_at": engine.next_tick_at,
                "fetched": fetched}

    @app.post("/live/refresh")
    async def live_refresh():
        """The page's live switch: recompute now unless the last tick finished under
        LIVE_REFRESH_MIN_SECONDS ago. Sources refetch only when due; the 5-min scheduler keeps running."""
        if engine.mode != "live":
            return _refresh_reply(False, "replay", [])
        async with refresh_lock:
            last = parse_time((engine.last_tick or {}).get("at"))
            if last is not None and (utcnow() - last).total_seconds() < config.LIVE_REFRESH_MIN_SECONDS:
                return _refresh_reply(False, "recent", [])
            await engine.tick()
            _note_next()
            return _refresh_reply(True, "first" if last is None else "due", list(engine.last_tick["fetched"]))

    from .demo.routes import install as install_demo
    demo_runner = install_demo(app, engine)
    if reports:
        from . import admin as admin_mod
        from .live_posts import LivePosts, install as install_live_posts
        from .reports import ReportsLayer
        from .validate.check import Validator
        if judge is None:
            from .validate.llm import Judge
            judge = Judge()
        ddir = data_dir if data_dir is not None else config.DATA_DIR
        store = LivePosts(engine, demo_runner.zones, official=demo_runner.bridge.official,
                          validator=Validator(engine, judge), data_dir=ddir)
        admin = admin_mod.Admin(ddir)
        live = {"store": store, "judge": judge, "admin": admin}
        engine.reports = ReportsLayer(store)
        app.state.judge, app.state.admin = judge, admin
        app.state.live_help = lambda: store.help_geojson()
        install_live_posts(app, engine, store)
        admin_mod.install(app, store, admin, engine)
    else:
        from .test_posts import install as install_test_posts
        install_test_posts(app, engine, demo_runner.zones, official=demo_runner.bridge.official)
    app.state.reports = reports

    if engine.mode == "replay":
        app.mount("/fixtures", StaticFiles(directory=config.FIXTURES), name="fixtures")
    app.mount("/static", StaticFiles(directory=config.STATIC_WEB), name="static")

    return app


def __getattr__(name):
    if name == "app":
        a = create_app()
        globals()["app"] = a
        return a
    raise AttributeError(name)
