"""HHS emPOWER: Medicare beneficiaries who rely on electricity-dependent equipment, by ZIP code.

Static context layer (not scored; fetched once, cached on disk). Layer 1 ("Electricity Dependent
DME - ALL - ZipLevel") of the public HHS_emPOWER_REST_Service_Public FeatureServer, queried for
Florida ZIPs whose polygon intersects the box envelope widened by 1 km, as GeoJSON, paged with
resultOffset. A second request reads the layer metadata for ``editingInfo.dataLastEditDate``, the
time HHS loaded the monthly refresh (``as_of``).

Raw payload: {"query": <FeatureCollection, all pages merged>, "layer": <layer metadata ?f=json>}.
Normalized value:
    {"zips": [{"zip", "electricity_dependent", "electricity_dependent_masked",
               "electricity_dependent_text", "medicare_beneficiaries", "medicare_beneficiaries_masked",
               "medicare_beneficiaries_text", "zip_code_recode", "place", "county", "county_fips",
               "state", "cells_in_box", "as_of", "geometry"}],
     "as_of", "masking"}

Masking: HHS publishes every count from 1 to 10 as 11, so 11 means "1 to 11" (flag ``*_masked``,
text "1-11") and 0 is a true zero. The data is de-identified aggregate context: never present 11
as an exact count and never use it to locate anyone.
"""
from __future__ import annotations

import math
from typing import Any

import httpx
from shapely.prepared import prep

from ..grid import geojson_to_shape
from .base import Context, SourceError, StaticSource, get_json, iso_time

LAYER_URL = ("https://services2.arcgis.com/ZQ4jTQn6k7VPXEwO/arcgis/rest/services/"
             "HHS_emPOWER_REST_Service_Public/FeatureServer/1")
URL = LAYER_URL + "/query"
STATE_FIPS = "12"
MARGIN_M = 1000.0
PAGE = 2000
MAX_PAGES = 10
MASKED = 11
MASKING = "HHS publishes counts of 1 to 10 as 11: a value of 11 means 1 to 11 (see *_masked); 0 is a true zero."
OUT_FIELDS = ("Zip_Code,Zip_Code_Recode,PA_NAME,COUNTY,FIPS_Code,STATE,"
              "Medicare_Benes,Power_Dependent_Devices_DME")


def query_params(ctx: Context) -> dict:
    w, s, e, n = ctx.grid.bbox_with_margin(MARGIN_M)
    return {
        "where": f"State_FIPS_Code='{STATE_FIPS}'",
        "geometry": f"{w:.5f},{s:.5f},{e:.5f},{n:.5f}",
        "geometryType": "esriGeometryEnvelope", "inSR": "4326",
        "spatialRel": "esriSpatialRelIntersects",
        "outFields": OUT_FIELDS,
        "returnGeometry": "true", "outSR": "4326", "f": "geojson",
        "geometryPrecision": "6",
        "orderByFields": "Zip_Code", "resultRecordCount": str(PAGE),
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


def count(v: Any) -> int | None:
    """A published count -> int, or None when missing, null, negative or not a number."""
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    if math.isnan(x) or math.isinf(x) or x < 0:
        return None
    return int(x)


def count_text(n: int | None) -> str | None:
    if n is None:
        return None
    return "1-11" if n == MASKED else str(n)


def zip5(v: Any) -> str | None:
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, float) and v.is_integer():
        v = int(v)
    s = str(v).strip()
    if s.endswith(".0") and s[:-2].isdigit():
        s = s[:-2]
    return s.zfill(5) if s.isdigit() and len(s) <= 5 else (s or None)


def layer_as_of(layer: Any) -> str | None:
    """editingInfo.dataLastEditDate (epoch ms, UTC) -> ISO UTC, or None."""
    if not isinstance(layer, dict):
        return None
    info = layer.get("editingInfo") or {}
    return iso_time(info.get("dataLastEditDate") or info.get("lastEditDate")) if isinstance(info, dict) else None


class Empower(StaticSource):
    name = "empower"
    title = "HHS emPOWER electricity-dependent Medicare beneficiaries (ZIP)"
    url = LAYER_URL
    poll_seconds = 30 * 24 * 3600
    primary_for = ()
    modifies = ()
    kind = "static"
    timeout_s = 60.0

    async def fetch_raw(self, client: httpx.AsyncClient, ctx: Context) -> Any:
        query = await query_all(client, URL, query_params(ctx), "HHS emPOWER")
        layer = await get_json(client, LAYER_URL, params={"f": "json"})
        err = _error_text(layer)
        if err:
            raise SourceError(f"HHS emPOWER layer metadata error: {err}")
        if not isinstance(layer, dict):
            raise SourceError("HHS emPOWER layer metadata: expected a JSON object")
        return {"query": query, "layer": layer}

    def parse(self, raw: Any, ctx: Context) -> dict:
        if not isinstance(raw, dict) or "query" not in raw:
            raise SourceError("expected {'query': FeatureCollection, 'layer': layer metadata}")
        q, layer = raw.get("query"), raw.get("layer")
        for part, d in (("query", q), ("layer metadata", layer)):
            err = _error_text(d)
            if err:
                raise SourceError(f"HHS emPOWER {part} error: {err}")
        if not isinstance(q, dict) or not isinstance(q.get("features"), list):
            raise SourceError("query: expected a FeatureCollection with a features list")
        if layer is not None and not isinstance(layer, dict):
            raise SourceError("layer metadata: expected a JSON object")
        as_of = layer_as_of(layer)
        centroids = list(ctx.grid.centroids_ll.values())
        zips = []
        for f in q["features"]:
            if not isinstance(f, dict):
                continue
            p = f.get("properties") or f.get("attributes")
            if not isinstance(p, dict):
                p = {}
            z = zip5(p.get("Zip_Code"))
            if z is None:
                continue
            g = f.get("geometry")
            shp = geojson_to_shape(g)
            pg = prep(shp) if shp is not None else None
            dme, benes = count(p.get("Power_Dependent_Devices_DME")), count(p.get("Medicare_Benes"))
            zips.append({
                "zip": z,
                "electricity_dependent": dme,
                "electricity_dependent_masked": dme == MASKED,
                "electricity_dependent_text": count_text(dme),
                "medicare_beneficiaries": benes,
                "medicare_beneficiaries_masked": benes == MASKED,
                "medicare_beneficiaries_text": count_text(benes),
                "zip_code_recode": zip5(p.get("Zip_Code_Recode")),
                "place": p.get("PA_NAME"),
                "county": p.get("COUNTY"),
                "county_fips": p.get("FIPS_Code"),
                "state": p.get("STATE"),
                "cells_in_box": sum(1 for pt in centroids if pg.covers(pt)) if pg is not None else 0,
                "as_of": as_of,
                "geometry": g if shp is not None else None,
            })
        if not zips:
            raise SourceError("no emPOWER ZIPs returned for the box")
        return {"zips": zips, "as_of": as_of, "masking": MASKING}


def make() -> StaticSource:
    return Empower()
