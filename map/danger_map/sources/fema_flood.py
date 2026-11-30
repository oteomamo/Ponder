"""FEMA National Flood Hazard Layer: flood hazard zones (static; fetched once, cached on disk).

Layer 28 (S_FLD_HAZ_AR) of hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer, queried by
the box envelope widened by 1 km, as GeoJSON, paged with resultOffset.

Raw payload: one GeoJSON FeatureCollection (all pages merged) with properties FLD_ZONE,
ZONE_SUBTY, SFHA_TF. Normalized value: {"zones": [{"fld_zone", "zone_subty", "sfha", "geometry"}]}.
"""
from __future__ import annotations

import asyncio
from typing import Any

import httpx

from .base import Context, SourceError, StaticSource

URL = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28/query"
MARGIN_M = 1000.0
PAGE = 2000
MAX_PAGES = 20


def query_params(ctx: Context) -> dict:
    w, s, e, n = ctx.grid.bbox_with_margin(MARGIN_M)
    return {
        "where": "1=1",
        "geometry": f"{w:.5f},{s:.5f},{e:.5f},{n:.5f}",
        "geometryType": "esriGeometryEnvelope", "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": "FLD_ZONE,ZONE_SUBTY,SFHA_TF",
        "returnGeometry": "true", "outSR": "4326", "f": "geojson",
        "geometryPrecision": "6", "maxAllowableOffset": "0.00003",
        "orderByFields": "OBJECTID", "resultRecordCount": str(PAGE),
    }


class FemaFlood(StaticSource):
    name = "fema_flood"
    title = "FEMA flood hazard zones (NFHL)"
    url = "https://hazards.fema.gov/arcgis/rest/services/public/NFHL/MapServer/28"
    modifies = ("flood",)
    timeout_s = 180.0

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        params = query_params(ctx)
        feats: list[dict] = []
        offset = 0
        for _ in range(MAX_PAGES):
            d = None
            for attempt in range(4):
                try:
                    r = await client.get(URL, params={**params, "resultOffset": str(offset)}, timeout=60.0)
                    if r.status_code >= 400:
                        raise SourceError(f"HTTP {r.status_code} from hazards.fema.gov")
                    d = r.json()
                    break
                except (httpx.TransportError, ValueError):
                    await asyncio.sleep(3 * (attempt + 1))
            if d is None:
                raise SourceError("FEMA NFHL unreachable after 4 tries")
            if isinstance(d, dict) and "error" in d:
                raise SourceError(f"FEMA NFHL error: {str(d['error'])[:120]}")
            page = d.get("features") or []
            feats += page
            more = d.get("exceededTransferLimit") or (d.get("properties") or {}).get("exceededTransferLimit")
            if not more or not page:
                break
            offset += len(page)
        else:
            raise SourceError(f"FEMA NFHL: more than {MAX_PAGES} pages")
        return {"type": "FeatureCollection", "features": feats}

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict) or not isinstance(raw.get("features"), list):
            raise SourceError("expected a GeoJSON FeatureCollection")
        zones = []
        for f in raw["features"]:
            p = f.get("properties") or {}
            g = f.get("geometry")
            if not g:
                continue
            zones.append({"fld_zone": p.get("FLD_ZONE"), "zone_subty": p.get("ZONE_SUBTY"),
                          "sfha": str(p.get("SFHA_TF") or "").upper() == "T", "geometry": g})
        if not zones:
            raise SourceError("no flood zones returned for the box")
        return {"zones": zones, "sfha_count": sum(1 for z in zones if z["sfha"])}


def make() -> StaticSource:
    return FemaFlood()
