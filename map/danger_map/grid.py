"""The H3 grid over the box, plus the small amount of geometry the scorer needs.

Distances and areas use a local equirectangular projection around the box centre
(metres). Over a few kilometres the error is far below anything that matters here,
and it avoids a pyproj dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Iterable

import h3
import numpy as np
import shapely
from shapely.geometry import Point, Polygon, box as shapely_box, shape
from shapely.geometry.base import BaseGeometry

from . import config


class LocalProjection:
    """lon/lat degrees <-> metres east/north of an origin."""

    def __init__(self, lat0: float, lon0: float):
        self.lat0, self.lon0 = lat0, lon0
        phi = math.radians(lat0)
        self.m_per_deg_lat = 111132.954 - 559.822 * math.cos(2 * phi) + 1.175 * math.cos(4 * phi)
        self.m_per_deg_lon = 111412.84 * math.cos(phi) - 93.5 * math.cos(3 * phi)

    def xy(self, lon: float, lat: float) -> tuple[float, float]:
        return (lon - self.lon0) * self.m_per_deg_lon, (lat - self.lat0) * self.m_per_deg_lat

    def lonlat(self, x: float, y: float) -> tuple[float, float]:
        return self.lon0 + x / self.m_per_deg_lon, self.lat0 + y / self.m_per_deg_lat

    def to_local(self, geom: BaseGeometry) -> BaseGeometry:
        """Shapely geometry in lon/lat -> the same geometry in local metres."""
        off = np.array([self.lon0, self.lat0])
        k = np.array([self.m_per_deg_lon, self.m_per_deg_lat])
        return shapely.transform(geom, lambda a: (a - off) * k)


def geojson_to_shape(geom: dict | None) -> BaseGeometry | None:
    """GeoJSON geometry dict -> shapely geometry (lon/lat), or None if missing or invalid."""
    if not geom or not isinstance(geom, dict) or not geom.get("type"):
        return None
    try:
        g = shape(geom)
    except Exception:
        return None
    if g.is_empty:
        return None
    if not g.is_valid and g.geom_type in ("Polygon", "MultiPolygon"):
        g = g.buffer(0)
    return g


@dataclass(frozen=True)
class Cell:
    h3: str
    lat: float
    lon: float
    boundary: tuple

    @property
    def geojson(self) -> dict:
        ring = [[round(lon, 6), round(lat, 6)] for lat, lon in self.boundary]
        ring.append(ring[0])
        return {"type": "Polygon", "coordinates": [ring]}


@dataclass
class Grid:
    center: tuple[float, float] = config.CENTER
    half_side_m: float = config.HALF_SIDE_M
    res: int = config.H3_RES
    n_sample: int = config.SAMPLE_GRID
    cells: list[Cell] = field(init=False)

    def __post_init__(self):
        lat0, lon0 = self.center
        self.proj = LocalProjection(lat0, lon0)
        dlat = self.half_side_m / self.proj.m_per_deg_lat
        dlon = self.half_side_m / self.proj.m_per_deg_lon
        self.south, self.north = lat0 - dlat, lat0 + dlat
        self.west, self.east = lon0 - dlon, lon0 + dlon
        poly = h3.LatLngPoly([(self.south, self.west), (self.south, self.east),
                              (self.north, self.east), (self.north, self.west)])
        ids = sorted(h3.h3shape_to_cells(poly, self.res))
        self.cells = [Cell(c, *h3.cell_to_latlng(c), tuple(h3.cell_to_boundary(c))) for c in ids]
        self.by_id = {c.h3: c for c in self.cells}

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        """(west, south, east, north) in degrees."""
        return self.west, self.south, self.east, self.north

    def bbox_with_margin(self, margin_m: float) -> tuple[float, float, float, float]:
        dlat = margin_m / self.proj.m_per_deg_lat
        dlon = margin_m / self.proj.m_per_deg_lon
        return self.west - dlon, self.south - dlat, self.east + dlon, self.north + dlat

    def box_shape(self, margin_m: float = 0.0) -> Polygon:
        return shapely_box(*self.bbox_with_margin(margin_m))

    @cached_property
    def sample_points(self) -> list[tuple[float, float]]:
        """n x n points (lat, lon) at the centres of an n x n split of the box, row-major from south-west.

        For n = 3 these are the box fractions 1/6, 1/2, 5/6, so "nearest point" splits the box into
        nine equal rectangles.
        """
        n = self.n_sample
        fr = [(2 * i + 1) / (2 * n) for i in range(n)]
        lats = [round(self.south + f * (self.north - self.south), 5) for f in fr]
        lons = [round(self.west + f * (self.east - self.west), 5) for f in fr]
        return [(la, lo) for la in lats for lo in lons]

    @cached_property
    def nearest_sample(self) -> dict[str, int]:
        """cell id -> index into sample_points of its nearest point (local metres)."""
        pts = [self.proj.xy(lo, la) for la, lo in self.sample_points]
        out = {}
        for c in self.cells:
            x, y = self.proj.xy(c.lon, c.lat)
            out[c.h3] = min(range(len(pts)), key=lambda i: ((pts[i][0] - x) ** 2 + (pts[i][1] - y) ** 2, i))
        return out

    @cached_property
    def centroids_ll(self) -> dict[str, Point]:
        return {c.h3: Point(c.lon, c.lat) for c in self.cells}

    @cached_property
    def centroids_xy(self) -> dict[str, Point]:
        return {c.h3: Point(*self.proj.xy(c.lon, c.lat)) for c in self.cells}

    @cached_property
    def hexes_ll(self) -> dict[str, Polygon]:
        return {c.h3: Polygon([(lon, lat) for lat, lon in c.boundary]) for c in self.cells}

    @cached_property
    def hexes_xy(self) -> dict[str, Polygon]:
        return {k: self.proj.to_local(p) for k, p in self.hexes_ll.items()}

    def distance_m(self, cell_id: str, geom_ll: BaseGeometry) -> float:
        """Distance in metres from a cell centroid to a lon/lat geometry."""
        return self.centroids_xy[cell_id].distance(self.proj.to_local(geom_ll))

    def cells_within(self, geom_ll: BaseGeometry, radius_m: float) -> dict[str, float]:
        """Cells whose centroid is within radius_m of the geometry -> distance in metres."""
        g = self.proj.to_local(geom_ll)
        out = {}
        for k, p in self.centroids_xy.items():
            d = p.distance(g)
            if d <= radius_m:
                out[k] = d
        return out

    def cells_containing_centroid(self, geom_ll: BaseGeometry) -> list[str]:
        from shapely.prepared import prep
        pg = prep(geom_ll)
        return [k for k, p in self.centroids_ll.items() if pg.covers(p)]

    def cells_intersecting(self, geom_ll: BaseGeometry) -> list[str]:
        from shapely.prepared import prep
        pg = prep(geom_ll)
        return [k for k, h in self.hexes_ll.items() if pg.intersects(h)]


_GRID: Grid | None = None


def default_grid() -> Grid:
    global _GRID
    if _GRID is None:
        _GRID = Grid()
    return _GRID


def iter_geoms(features: Iterable[dict[str, Any]]) -> Iterable[tuple[dict, BaseGeometry]]:
    for f in features:
        g = geojson_to_shape(f.get("geometry"))
        if g is not None:
            yield f, g
