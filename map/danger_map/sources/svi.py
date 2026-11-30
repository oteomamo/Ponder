"""CDC/ATSDR Social Vulnerability Index 2022, by census tract (static; fetched once, cached on disk).

Tract layer (id 2) of the CDC's "CDC_ATSDR_Social_Vulnerability_Index_2022_USA" FeatureServer on
ArcGIS Online, queried for Leon County (STCNTY='12073') by the box envelope widened by 1 km, as
GeoJSON in lon/lat, paged with resultOffset.

Raw payload: one GeoJSON FeatureCollection (all pages merged) with the properties in OUT_FIELDS.
Normalized value:
    {"tracts": [{"fips", "rpl_themes", "rpl_themes_fl", "name", "location", "e_totpop",
                 "rpl_theme1".."rpl_theme4", "f_total", "cells_in_box", "geometry"}],
     "release": 2022, "ranking": "national"}

``rpl_themes`` is the overall percentile rank among all US tracts (what the CDC map shows). The
CDC writes -999 when a rank cannot be computed (tract 12073001300, the FSU campus: everyone lives
in group quarters); any negative or out-of-range rank becomes null, which the scorer treats as
vulnerability 1.0. The Florida-ranked value is only in the CDC's CSV, not in this layer, so
``rpl_themes_fl`` is null here.
"""
from __future__ import annotations

import math
from typing import Any

import httpx
from shapely.prepared import prep

from ..grid import geojson_to_shape
from .base import Context, SourceError, StaticSource, get_json

LAYER_URL = ("https://services3.arcgis.com/ZvidGQkLaDJxRSJ2/arcgis/rest/services/"
             "CDC_ATSDR_Social_Vulnerability_Index_2022_USA/FeatureServer/2")
URL = LAYER_URL + "/query"
COUNTY = "12073"
MARGIN_M = 1000.0
PAGE = 2000
MAX_PAGES = 10
RELEASE = 2022
OUT_FIELDS = ("FIPS,STCNTY,COUNTY,STATE,LOCATION,AREA_SQMI,E_TOTPOP,"
              "RPL_THEME1,RPL_THEME2,RPL_THEME3,RPL_THEME4,RPL_THEMES,F_TOTAL")


def query_params(ctx: Context) -> dict:
    w, s, e, n = ctx.grid.bbox_with_margin(MARGIN_M)
    return {
        "where": f"STCNTY='{COUNTY}'",
        "geometry": f"{w:.5f},{s:.5f},{e:.5f},{n:.5f}",
        "geometryType": "esriGeometryEnvelope", "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": OUT_FIELDS,
        "returnGeometry": "true", "outSR": "4326", "f": "geojson",
        "geometryPrecision": "6",
        "orderByFields": "FIPS", "resultRecordCount": str(PAGE),
    }


def _error_text(d: Any) -> str | None:
    """ArcGIS sends errors as HTTP 200 with an `error` member (an empty or null one is not an error)."""
    if isinstance(d, dict) and d.get("error") not in (None, "", {}, []):
        e = d["error"]
        if isinstance(e, dict):
            details = e.get("details") or []
            if not isinstance(details, list):
                details = [details]
            parts = [str(e.get("code") or ""), str(e.get("message") or "")] + [str(x) for x in details]
            return "; ".join(p for p in parts if p)[:160] or "error"
        return str(e)[:160]
    return None


def _exceeded(d: dict) -> bool:
    return bool(d.get("exceededTransferLimit") or (d.get("properties") or {}).get("exceededTransferLimit"))


async def query_all(client: httpx.AsyncClient, url: str, params: dict, label: str) -> dict:
    """Run a paged ArcGIS f=geojson query -> one FeatureCollection with every page's features."""
    feats: list[dict] = []
    offset = 0
    for _ in range(MAX_PAGES):
        d = await get_json(client, url, params={**params, "resultOffset": str(offset)})
        err = _error_text(d)
        if err:
            raise SourceError(f"{label} error: {err}")
        if not isinstance(d, dict) or not isinstance(d.get("features"), list):
            raise SourceError(f"{label}: expected a GeoJSON FeatureCollection")
        page = d["features"]
        feats += page
        if not _exceeded(d) or not page:
            break
        offset += len(page)
    else:
        raise SourceError(f"{label}: more than {MAX_PAGES} pages")
    return {"type": "FeatureCollection", "features": feats}


def _num(v: Any) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(x) or math.isinf(x) else x


def rank(v: Any) -> float | None:
    """A percentile rank 0..1; the -999 sentinel (any negative) and anything above 1 -> None."""
    x = _num(v)
    return x if x is not None and 0.0 <= x <= 1.0 else None


def count(v: Any) -> int | None:
    x = _num(v)
    return int(x) if x is not None and x >= 0 else None


def fips11(v: Any) -> str | None:
    """Tract FIPS as an 11-digit string (state 2 + county 3 + tract 6), zero-padded."""
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float):
        if not v.is_integer():
            return None
        v = int(v)
    s = str(v).strip()
    if s.endswith(".0"):
        s = s[:-2]
    return s.zfill(11) if s.isdigit() and len(s) <= 11 else (s or None)


def tract_name(location: Any) -> str | None:
    """'Census Tract 5.01; Leon County; Florida' -> 'Census Tract 5.01'."""
    if not location:
        return None
    return str(location).split(";")[0].strip() or None


class Svi(StaticSource):
    name = "svi"
    title = "CDC/ATSDR Social Vulnerability Index 2022 (tracts)"
    url = LAYER_URL
    poll_seconds = 30 * 24 * 3600
    primary_for = ()
    modifies = ()
    timeout_s = 60.0

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        return await query_all(client, URL, query_params(ctx), "CDC SVI")

    def parse(self, raw: Any, ctx: Context) -> dict:
        err = _error_text(raw)
        if err:
            raise SourceError(f"CDC SVI error: {err}")
        if not isinstance(raw, dict) or not isinstance(raw.get("features"), list):
            raise SourceError("expected a GeoJSON FeatureCollection")
        centroids = list(ctx.grid.centroids_ll.values())
        tracts = []
        for f in raw["features"]:
            if not isinstance(f, dict):
                continue
            p = f.get("properties")
            if not isinstance(p, dict):
                p = {}
            g = f.get("geometry")
            shp = geojson_to_shape(g)
            if shp is None or shp.geom_type not in ("Polygon", "MultiPolygon"):
                continue
            pg = prep(shp)
            tracts.append({
                "fips": fips11(p.get("FIPS")),
                "rpl_themes": rank(p.get("RPL_THEMES")),
                "rpl_themes_fl": None,
                "name": tract_name(p.get("LOCATION")),
                "location": p.get("LOCATION"),
                "e_totpop": count(p.get("E_TOTPOP")),
                "rpl_theme1": rank(p.get("RPL_THEME1")),
                "rpl_theme2": rank(p.get("RPL_THEME2")),
                "rpl_theme3": rank(p.get("RPL_THEME3")),
                "rpl_theme4": rank(p.get("RPL_THEME4")),
                "f_total": count(p.get("F_TOTAL")),
                "rpl_themes_raw": _num(p.get("RPL_THEMES")),
                "cells_in_box": sum(1 for pt in centroids if pg.covers(pt)),
                "geometry": g,
            })
        if not tracts:
            raise SourceError("no SVI tracts returned for the box")
        return {"tracts": tracts, "release": RELEASE, "ranking": "national",
                "tracts_without_rank": sum(1 for t in tracts if t["rpl_themes"] is None)}


def make() -> StaticSource:
    return Svi()
