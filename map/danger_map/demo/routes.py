"""Demo endpoints: scenes, help-needed layer, zones, official picture."""
from __future__ import annotations

import asyncio

from fastapi import HTTPException

from .detect_bridge import DetectBridge, EngineCells
from .official import official_picture
from .scenes import Demo
from .zones import default_zones


def install(app, engine) -> Demo:
    """Demo routes. The demo's bridge.official (one EngineCells for this engine) is shared with the
    test-post sessions (danger_map/test_posts.py)."""
    zones = default_zones()
    demo = Demo(engine, zones, DetectBridge(engine=engine, app=app, official=EngineCells(engine)))
    app.state.demo = demo
    lock = asyncio.Lock()

    def need_replay():
        if engine.mode != "replay":
            raise HTTPException(409, "Demo scenes run in replay mode only. Start with SCENARIO=demo.")

    @app.post("/demo/scene/{n}")
    async def demo_scene(n: int):
        need_replay()
        if n not in demo.scenes:
            raise HTTPException(404, f"No scene {n}; scenes are {sorted(demo.scenes)}.")
        async with lock:
            return await demo.load_scene(n)

    @app.post("/demo/step")
    async def demo_step():
        """Check the next queued post of the current scene. post is null when the scene is done."""
        need_replay()
        async with lock:
            post = await demo.step()
            return {"post": post, "state": demo.state()}

    @app.post("/demo/reset")
    async def demo_reset():
        need_replay()
        async with lock:
            return await demo.reset()

    @app.get("/demo/state")
    async def demo_state():
        return demo.state()

    @app.get("/help")
    async def help_layer():
        """Help-needed pins per cell and service, plus zone flags. Never changes /cells.
        The live app (reports=True) serves its global help layer from every visitor's active posts."""
        live = getattr(app.state, "live_help", None)
        return live() if live is not None else demo.help_geojson()

    @app.get("/zones")
    async def zones_geojson():
        """Zone outlines; codes.ranges (code ranges with labels) and codes.by_cell {h3: location_code}."""
        return zones.geojson()

    @app.get("/zones/resolve")
    async def zones_resolve(code: str):
        return zones.resolve(code).to_dict()

    @app.get("/official")
    async def official(zone: str | None = None, cell: str | None = None):
        """What official data says for a zone or cell (alerts, sub-scores, outages, evacuation, storm)."""
        if zone and zone not in zones.zones:
            raise HTTPException(404, f"Unknown zone {zone!r}; zones are {sorted(zones.zones)}.")
        if cell and cell not in engine.grid.by_id:
            raise HTTPException(404, "Unknown cell id for this grid.")
        pic = official_picture(engine, zones, zone=zone, cell=cell)
        if not pic.get("ready"):
            raise HTTPException(503, "first recompute has not finished yet")
        return pic

    return demo
