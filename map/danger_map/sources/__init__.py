"""Source registry. Each module danger_map/sources/<name>.py defines make() -> Source."""
from __future__ import annotations

import importlib

from .base import Source

SOURCE_MODULES = [
    "nws_alerts",
    "open_meteo",
    "talgov_outages",
    "fl511",
    "fema_flood",
    "nwps_stages",
    "smart_meter",
    "svi",
    "usgs_gauges",
    "nhc_storms",
    "iem_lsr",
    "empower",
    "evacuation_orders",
]


def all_sources(names: list[str] | None = None, strict: bool = True) -> list[Source]:
    """Instantiate every registered source. strict=False skips modules that are not written yet."""
    out = []
    for m in names or SOURCE_MODULES:
        try:
            mod = importlib.import_module(f"{__name__}.{m}")
        except ModuleNotFoundError as e:
            if not strict and e.name == f"{__name__}.{m}":
                continue
            raise
        out.append(mod.make())
    return out
