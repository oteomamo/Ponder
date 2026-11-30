"""Demo scene runner: load a scene, check its posts one at a time, keep feed, help layer, counters.

The client paces the run (one POST /demo/step about every 1.5 s). Every post goes through the
real detect pipeline (DetectBridge) via Feed.submit, the same path a visitor's test post takes;
tags are never written here. Posts only feed the help-needed layer, never the danger score.
"""
from __future__ import annotations

import json
import re

from .. import config
from .detect_bridge import DetectBridge
from .feed import CAMPAIGN_MIN, FLAG_MIN, ZONE_RX, Feed, _similar, _tokens, claimed_zone  # noqa: F401
from .official import local_time, official_picture
from .zones import Zones

SCENES_FILE = config.FIXTURES / "demo" / "scenes.json"


class Demo:
    def __init__(self, engine, zones: Zones, bridge: DetectBridge, scenes_file=SCENES_FILE):
        self.engine, self.zones, self.bridge = engine, zones, bridge
        self.scenes = {s["id"]: s for s in json.loads(scenes_file.read_text())["scenes"]}
        self.stream = Feed(engine, zones, bridge)
        self._clear(all_=True)

    feed = property(lambda self: self.stream.feed)
    clusters = property(lambda self: self.stream.clusters)
    pins = property(lambda self: self.stream.pins)
    flags = property(lambda self: self.stream.flags)
    counters = property(lambda self: self.stream.counters)

    def _clear(self, all_: bool = False):
        self.scene = None
        self.queue: list[dict] = []
        self.pins_before: dict | None = None
        self.cards = {"resident": None, "authorities": None}
        self.done = False
        self.stream.clear(counters=all_)
        if all_:
            self.history: list[dict] = []

    async def reset(self) -> dict:
        self._clear(all_=True)
        self.bridge.reset()
        if self.engine.mode == "replay" and self.engine.scenario != config.SCENARIOS[0]:
            self.engine.set_scenario(config.SCENARIOS[0])
            await self.engine.tick()
        return self.state()

    async def load_scene(self, n: int) -> dict:
        s = self.scenes[n]
        self._clear()
        self.bridge.reset()
        self.scene = s
        if self.engine.scenario != s["scenario"]:
            self.engine.set_scenario(s["scenario"])
            await self.engine.tick()
        self.queue = [dict(p) for p in s["posts"]]
        return self.state()

    async def step(self) -> dict | None:
        if not self.queue:
            return None
        post = self.queue.pop(0)
        s = self.scene or {}
        checked = await self.stream.submit(post, default_zone=s.get("zone"), scope=s["id"] if self.scene else 0)
        if not self.queue:
            self._finish()
        return checked

    def _cluster_view(self, c: dict) -> dict:
        return self.stream.cluster_view(c)

    def _finish(self):
        self.done = True
        s = self.scene
        if s is None:
            return
        zone = s.get("zone")
        off = official_picture(self.engine, self.zones, zone=zone)
        when = local_time(off.get("data_time"))
        resident = authorities = None
        kind = s.get("card")
        checked = [p for p in self.feed if p["checked"]]
        if kind == "outage_confirmed":
            target, street = s["target_cell"], s.get("street", "your street")
            power_pin = any(p["cell"] == target and p["service"] == "power_crew" for p in self.pins)
            utility = any(o["cell"] == target for o in off.get("outages") or [])
            verified = any(p["tag"] in ("VERIFIED", "DANGER") and p["location"]["cell"] == target for p in checked)
            if power_pin and utility and verified:
                resident = f"Outage confirmed on {street}. Crew requested."
            elif power_pin:
                resident = f"Outage reported on {street}; the utility has not confirmed it yet. Crew request pending."
            else:
                resident = f"No confirmed outage on {street} yet. Report it to City of Tallahassee Utilities."
            ems = any(p["cell"] == target and p["service"] == "ems" for p in self.pins)
            if ems and any("oxygen" in (p.get("text") or "").lower() for p in checked):
                resident += " If the oxygen battery is under 2 hours, call 911 now."
        elif kind == "rumor_debunked":
            flood = (off.get("max") or {}).get("flood")
            flood_alerts = [a for a in off.get("alerts") or [] if re.search(r"flood|dam", a["event"], re.I)]
            all_limited = bool(checked) and all(p["tag"] == "MISLEADING" for p in checked)
            if all_limited and flood is not None and flood <= 1 and not flood_alerts:
                resident = f"No flooding or dam failure reported as of {when}."
                storm = off.get("storm") or {}
                if storm.get("eta_text"):
                    resident += f" Storm arrives in {storm['eta_text']}."
                resident += " Finish your prep."
            elif all_limited:
                resident = "That post was false. Follow official alerts only."
            else:
                resident = "This report could not be confirmed yet. Follow official alerts only."
        elif kind == "campaign":
            views = [self._cluster_view(c) for c in self.clusters]
            camp = max(views, key=lambda v: v["count"]) if views else None
            ev = off.get("evacuation") or {}
            if camp and camp["campaign"] and ev.get("county_list_known") and not ev.get("in_effect"):
                resident = (f"No evacuation order is in effect as of {when} (county emergency management). "
                            "Stay put. Do not share.")
                authorities = (f"False evacuation campaign targeting Zone {zone}. Possible pretext for theft. "
                               "Suggest patrol.")
            elif camp and camp["campaign"]:
                resident = "Evacuation status could not be confirmed. Check county emergency management directly."
                authorities = f"Coordinated posts about Zone {zone}; official status unknown. Verify and respond."
        self.cards = {"resident": resident and {"zone": zone, "text": resident, "as_of": off.get("data_time"),
                                                "as_of_local": when, "scene": s["id"]},
                      "authorities": authorities and {"zone": zone, "text": authorities, "scene": s["id"]}}
        self.history.append({"scene": s["id"], "cards": self.cards})

    def help_geojson(self) -> dict:
        return self.stream.help_geojson(scene=(self.scene or {}).get("id"))

    def state(self) -> dict:
        s = self.scene
        return {
            "scene": None if s is None else {"id": s["id"], "title": s["title"], "scenario": s["scenario"],
                                             "zone": s.get("zone"), "total": len(s["posts"]),
                                             "remaining": len(self.queue), "done": self.done},
            "scenes": [{"id": x["id"], "title": x["title"], "scenario": x["scenario"]} for x in self.scenes.values()],
            "scenario": self.engine.scenario, "scenario_title": (self.engine.scenario_info or {}).get("title"),
            "data_time": (self.engine.cells or {}).get("meta", {}).get("data_time"),
            "feed": self.feed,
            "clusters": self.stream.cluster_views(),
            "pins": self.pins,
            "flags": self.flags,
            "counters": self.counters,
            "cards": self.cards,
            "detect": self.bridge.available(),
        }
