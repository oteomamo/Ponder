"""Demo zones and author location codes -> zone / cell.

Location codes say where a post's author is (same ranges as detect/keywords.py zone_of_ip): 100-199 Zone A = the map box (local, has cells), 200-299 Zone B ring, 300-499 Tallahassee, 500-899 Florida,
900-999 outside Florida. Only Zone A codes resolve to a cell.
The registry lives in fixtures/demo/zones.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache

from shapely.ops import unary_union

from .. import config
from ..grid import Grid, default_grid

ZONES_FILE = config.FIXTURES / "demo" / "zones.json"

RANGE_LABELS = {
    "A": "Zone A: the map area (pick a hexagon)",
    "B": "Zone B: ring around the map area",
    "TLH": "Rest of Tallahassee",
    "FL": "Rest of Florida",
    "OUT": "Outside Florida",
}


@dataclass(frozen=True)
class Location:
    code: int | None
    local: bool
    zone: str | None
    cell: str | None
    street: str | None = None

    def to_dict(self) -> dict:
        return {"code": self.code, "local": self.local, "zone": self.zone, "cell": self.cell, "street": self.street}


class Zones:
    def __init__(self, grid: Grid | None = None, path=ZONES_FILE):
        self.grid = grid or default_grid()
        doc = json.loads(path.read_text())
        self.doc = doc
        self.zones = {z["id"]: z for z in doc["zones"]}
        self.blocks = doc.get("blocks", [])
        self.local_range = tuple(doc.get("local_codes", [100, 899]))
        self.nonlocal_range = tuple(doc.get("nonlocal_codes", [900, 999]))
        zoned = {c for z in self.zones.values() for c in z["cells"]}
        self.unzoned = [c.h3 for c in self.grid.cells if c.h3 not in zoned]
        self._codes: dict[str, list[int]] | None = None

    def codes_by_cell(self) -> dict[str, list[int]]:
        """Every local code (100-199) inverted through resolve(): {h3: sorted codes}. Cached.
        Only cells of this grid are listed; zones.json itself is never renumbered."""
        if self._codes is None:
            lo, hi = self.local_range
            out: dict[str, list[int]] = {}
            for n in range(lo, hi + 1):
                loc = self.resolve(n)
                if loc.local and loc.cell in self.grid.by_id:
                    out.setdefault(loc.cell, []).append(n)
            self._codes = {c: sorted(v) for c, v in out.items()}
        return self._codes

    def code_of(self, cell: str) -> int | None:
        """The cell's location code: the smallest code that resolves to it (Levy Ave -> 101)."""
        codes = self.codes_by_cell().get(cell)
        return codes[0] if codes else None

    def street_of(self, cell: str) -> str | None:
        return next((b.get("street") for b in self.blocks if b.get("cell") == cell), None)

    def cell_props(self, cell: str) -> dict:
        """The three properties every /cells feature carries."""
        codes = self.codes_by_cell().get(cell) or []
        return {"location_code": codes[0] if codes else None, "location_codes": list(codes),
                "street": self.street_of(cell)}

    def ranges(self) -> list[dict]:
        """Code ranges with plain labels: [{from, to, zone, local, label}]."""
        lo, hi = self.local_range
        zone_a = next(iter(self.zones), "A")
        out = [{"from": lo, "to": hi, "zone": zone_a, "local": True, "label": RANGE_LABELS.get(zone_a, f"Zone {zone_a}")}]
        for z, (a, b) in (self.doc.get("other_codes") or {}).items():
            out.append({"from": a, "to": b, "zone": z, "local": False, "label": RANGE_LABELS.get(z, z)})
        return out

    def label(self, loc: "Location") -> str:
        """One line for a post's location: "Levy Ave, Zone A", "Zone A (map area)", "Rest of Florida"."""
        if loc.code is None:
            return "No location given (counted as outside Florida)"
        if loc.local:
            zone = f"Zone {loc.zone}" if loc.zone else "the map area"
            return f"{loc.street}, {zone}" if loc.street else f"{zone} (map area)"
        r = next((r for r in self.ranges() if r["from"] <= loc.code <= r["to"]), None)
        return r["label"] if r else RANGE_LABELS["OUT"]

    def zone_of_cell(self, cell: str) -> str | None:
        return next((zid for zid, z in self.zones.items() if cell in z["cells"]), None)

    def resolve(self, code) -> Location:
        """Location code (int or digit string, e.g. 101 or "101") -> Location."""
        try:
            n = int(str(code).strip().lstrip("#"))
        except (TypeError, ValueError):
            return Location(None, False, None, None)
        if self.nonlocal_range[0] <= n <= self.nonlocal_range[1] or not (
                self.local_range[0] <= n <= self.local_range[1]):
            other = next((z for z, (lo, hi) in (self.doc.get("other_codes") or {}).items() if lo <= n <= hi), "OUT")
            return Location(n, False, other, None)
        for b in self.blocks:
            if b["from"] <= n <= b["to"]:
                return Location(n, True, self.zone_of_cell(b["cell"]), b["cell"], b.get("street"))
        for zid, z in self.zones.items():
            lo, hi = z["codes"]
            if lo <= n <= hi:
                cells = z["cells"]
                return Location(n, True, zid, cells[(n - lo) % len(cells)])
        cells = self.unzoned or [c.h3 for c in self.grid.cells]
        return Location(n, True, None, cells[n % len(cells)])

    def outline(self, zone_id: str) -> dict:
        z = self.zones[zone_id]
        shape = unary_union([self.grid.hexes_ll[c] for c in z["cells"]]).buffer(0)
        return shape.__geo_interface__

    def feature(self, zone_id: str, **props) -> dict:
        z = self.zones[zone_id]
        return {"type": "Feature", "id": zone_id, "geometry": self.outline(zone_id),
                "properties": {"zone": zone_id, "name": z["name"], "area": z["area"], "cells": z["cells"],
                               "center": z["center"], "codes": z["codes"], **props}}

    def geojson(self) -> dict:
        return {"type": "FeatureCollection", "features": [self.feature(z) for z in self.zones],
                "codes": {"local": list(self.local_range), "nonlocal": list(self.nonlocal_range),
                          "blocks": self.blocks, "ranges": self.ranges(),
                          "by_cell": {c: v[0] for c, v in self.codes_by_cell().items()}}}


@lru_cache(maxsize=1)
def default_zones() -> Zones:
    return Zones()
