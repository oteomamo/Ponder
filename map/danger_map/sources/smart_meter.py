"""Simulated smart-meter pings: per cell, how many meters answered the last poll.

There is no public smart-meter feed, so this source is simulated and labelled as such everywhere.
It has the same fetcher interface as the real feeds. In replay it reads the scenario fixture; in
live mode it is off unless SIMULATE_METERS=1, so invented numbers never move a live score by default.

Raw payload (live simulation and fixtures alike):
    {"generated_at": ISO, "simulated": true,
     "meters": [{"h3": cell id, "responding": int, "total": int}, ...]}
Normalized value:
    {"cells": {cell id: fraction responding 0..1}, "simulated": true, "meters_total": int}
"""
from __future__ import annotations

import hashlib
from typing import Any

from .. import config
from .base import Context, Source, SourceError, iso


def meters_in_cell(cell: str) -> int:
    """A stable, plausible meter count per res-9 cell (roughly 60-180 premises)."""
    h = int(hashlib.sha256(cell.encode()).hexdigest()[:8], 16)
    return 60 + h % 121


def simulate(ctx: Context, base: float = 0.985, spread: float = 0.015) -> dict:
    """Calm-day pings: 97-100 % responding, varying every 5 minutes, deterministic."""
    bucket = int(ctx.now.timestamp()) // 300
    meters = []
    for c in ctx.grid.cells:
        total = meters_in_cell(c.h3)
        h = int(hashlib.sha256(f"{c.h3}:{bucket}".encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        frac = min(1.0, max(0.0, base + spread * (2 * h - 1)))
        meters.append({"h3": c.h3, "responding": int(round(total * frac)), "total": total})
    return {"generated_at": iso(ctx.now), "simulated": True, "meters": meters}


class SmartMeter(Source):
    name = "smart_meter"
    title = "Smart-meter pings (simulated)"
    url = "simulated://smart-meter-pings"
    poll_seconds = 300
    modifies = ("outage",)
    kind = "simulated"
    live_enabled = config.SIMULATE_METERS_LIVE

    async def fetch_raw(self, client, ctx: Context) -> Any:
        return simulate(ctx)

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict) or not isinstance(raw.get("meters"), list):
            raise SourceError("expected {'meters': [...]}")
        cells, total = {}, 0
        for m in raw["meters"]:
            try:
                c, r, t = str(m["h3"]), int(m["responding"]), int(m["total"])
            except (KeyError, TypeError, ValueError):
                continue
            if t <= 0 or c not in ctx.grid.by_id:
                continue
            cells[c] = round(max(0.0, min(1.0, r / t)), 4)
            total += t
        return {"cells": cells, "simulated": True, "meters_total": total,
                "generated_at": raw.get("generated_at")}


def make() -> Source:
    return SmartMeter()
