"""Parametric storm wind: track advisories and the modified Rankine vortex, shared by storm_context and allocate.

    track = track_fixes(df)                 # validated, sorted advisories (ToolFail when none is usable)
    mph = wind_at(lat, lon, t_s, track)     # sustained wind at each point and moment, on the device

A model estimate, not observations: no terrain, land decay or storm-motion asymmetry.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
import torch

from . import device, geo
from .data import roles, seconds
from .result import ToolFail

OUTER_EXP = 0.6
VMAX_MAX_MPH = 250.0
RMW_MAX_KM = 500.0
WIND_BLOCK = 1 << 20

_VMAX = {"vmax_mph": 1.0, "vmax": 1.0, "max_wind_mph": 1.0, "vmax_kt": 1.150779, "vmax_kts": 1.150779, "vmax_kph": 0.621371, "vmax_kmh": 0.621371, "vmax_ms": 2.236936}
_RMW = {"rmw_km": 1.0, "rmw": 1.0, "rmax_km": 1.0, "rmw_nm": 1.852, "rmw_nmi": 1.852, "rmw_mi": 1.609344}
_TIME = {"time": 1.0, "timestamp": 1.0, "datetime": 1.0, "advisory_time": 1.0, "valid_time": 1.0}
_LAT = {"lat": 1.0, "latitude": 1.0, "lat_deg": 1.0, "y_lat": 1.0}
_LON = {"lon": 1.0, "lng": 1.0, "long": 1.0, "longitude": 1.0, "lon_deg": 1.0, "x_lon": 1.0}
VMAX_UNITS, RMW_UNITS, TIME_NAMES, LAT_NAMES, LON_NAMES = _VMAX, _RMW, _TIME, _LAT, _LON

NO_ADVISORY_HINT = (
    "Each row needs a time, lat within -90..90, lon within -180..180 (or 0..360), vmax_mph 0-250 and rmw_km > 0 "
    "(at most 500), all as numbers."
)


def _unit_col(df: pd.DataFrame, names: dict[str, float]) -> tuple[str | None, float]:
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name, factor in names.items():
        if name in lower:
            return lower[name], factor
    return None, 1.0


def _degrees(df: pd.DataFrame, lat_col: str, lon_col: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Latitude and longitude as float arrays (NaN where missing) and how many rows held something that is not a number."""
    out = []
    junk = np.zeros(len(df), dtype=bool)
    for col in (lat_col, lon_col):
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if not pd.api.types.is_numeric_dtype(df[col]):
            junk |= np.isnan(values) & df[col].notna().to_numpy() & (df[col].astype("string").str.strip().fillna("") != "").to_numpy()
        out.append(values)
    return out[0], out[1], int(junk.sum())


def _interp(tq: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Rows of `y` [m, k] linearly interpolated at times `tq`; held at the end values outside the track."""
    if t.numel() == 1:
        return y.expand(tq.numel(), -1)
    hi = torch.searchsorted(t, tq, right=True).clamp(1, t.numel() - 1)
    lo = hi - 1
    w = ((tq - t[lo]) / (t[hi] - t[lo])).clamp(0.0, 1.0)
    return y[lo] + w[:, None] * (y[hi] - y[lo])


def _rankine(r: torch.Tensor, vmax: torch.Tensor, rmw: torch.Tensor) -> torch.Tensor:
    """Modified Rankine vortex: wind rises linearly to vmax at the radius of maximum wind, then decays as (rmw / r) ** 0.6."""
    return torch.where(r <= rmw, vmax * r / rmw, vmax * (rmw / r.clamp_min(1e-9)) ** OUTER_EXP)


unit_col, degrees, interp, rankine = _unit_col, _degrees, _interp, _rankine


@dataclass
class Track:
    """Usable advisories, sorted by time with one row per time: columns t_s, lat, lon, vmax_mph, rmw_km."""

    fixes: np.ndarray
    time_is_datetime: bool
    warnings: list[str]
    t0: float
    t1: float
    used: dict[str, str] = field(default_factory=dict)


def track_fixes(df: pd.DataFrame) -> Track:
    """Validate a track table (time, lat, lon, vmax_mph, rmw_km; unit variants such as vmax_kt or rmw_nm are converted).

    Rows with missing or impossible values are dropped with a warning; so are rows with vmax above VMAX_MAX_MPH or
    rmw above RMW_MAX_KM (almost always a unit mistake). Raises ToolFail when a column is missing or no row is usable.
    """
    warnings: list[str] = []
    repeated = sorted({str(c) for c in df.columns[df.columns.duplicated()]})
    if repeated:
        raise ToolFail(
            f"track has repeated column names {repeated[:10]}",
            hint="Rename or drop the repeated columns so each name appears once (e.g. keep one 'lat'), then pass the track again.",
        )
    tr = roles(df)
    vmax_col, vmax_factor = _unit_col(df, _VMAX)
    rmw_col, rmw_factor = _unit_col(df, _RMW)
    track_time = tr.time or _unit_col(df, _TIME)[0]
    need = {"time": track_time, "lat": tr.lat or _unit_col(df, _LAT)[0], "lon": tr.lon or _unit_col(df, _LON)[0], "vmax_mph": vmax_col, "rmw_km": rmw_col}
    absent = [k for k, v in need.items() if not v]
    if absent:
        raise ToolFail(
            f"track is missing {absent}",
            hint=f"A track needs time, lat, lon, vmax_mph (maximum sustained wind) and rmw_km (radius of maximum wind). Columns: {list(map(str, df.columns))[:30]}",
        )
    track_is_dt = not pd.api.types.is_numeric_dtype(df[track_time])
    t_lat, t_lon, _ = _degrees(df, need["lat"], need["lon"])
    east = (t_lon > 180.0) & (t_lon <= 360.0)
    if east.any():
        t_lon = np.where(east, t_lon - 360.0, t_lon)
        warnings.append(f"{int(east.sum())} track longitudes above 180 read as degrees east (0-360) and wrapped")
    fixes = np.column_stack(
        [
            seconds(df[track_time]),
            t_lat,
            t_lon,
            pd.to_numeric(df[vmax_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) * vmax_factor,
            pd.to_numeric(df[rmw_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) * rmw_factor,
        ]
    )
    good = np.isfinite(fixes).all(axis=1) & geo.valid(fixes[:, 1], fixes[:, 2]) & (fixes[:, 3] >= 0) & (fixes[:, 4] > 0)
    if (~good).any():
        warnings.append(f"{int((~good).sum())} track rows with missing or impossible values ignored")
    fast = good & (fixes[:, 3] > VMAX_MAX_MPH)
    wide = good & ~fast & (fixes[:, 4] > RMW_MAX_KM)
    if fast.any():
        warnings.append(f"{int(fast.sum())} track rows with vmax above {VMAX_MAX_MPH:.0f} mph ignored: check the units (vmax_kt, vmax_ms)")
    if wide.any():
        warnings.append(f"{int(wide.sum())} track rows with rmw above {RMW_MAX_KM:.0f} km ignored: check the units (rmw_nm, rmw_mi)")
    fixes = fixes[good & ~fast & ~wide]
    fixes = fixes[np.argsort(fixes[:, 0], kind="stable")]
    if len(fixes):
        last = np.concatenate([fixes[1:, 0] > fixes[:-1, 0], [True]])
        if (~last).any():
            kept_at = np.searchsorted(np.flatnonzero(last), np.arange(len(fixes)))
            kept_rows = fixes[np.flatnonzero(last)][kept_at]
            differs = ~last & ~np.all(np.isclose(fixes, kept_rows, rtol=0.0, atol=1e-9), axis=1)
            if differs.any():
                times = int(len(np.unique(fixes[differs, 0])))
                warnings.append(
                    f"{int(differs.sum())} track rows share a time with a later row that gives another centre or strength "
                    f"({times} time{'s' if times != 1 else ''}): the last row given for each time was used; drop the others or fix their times"
                )
        fixes = fixes[last]
    if not len(fixes):
        raise ToolFail("track has no usable advisory", hint=NO_ADVISORY_HINT)
    return Track(fixes=fixes, time_is_datetime=track_is_dt, warnings=warnings, t0=float(fixes[0, 0]), t1=float(fixes[-1, 0]), used={k: str(v) for k, v in need.items()})


def track_tensors(track: Track) -> tuple[torch.Tensor, torch.Tensor]:
    """(t_fix [m], y_fix [m, 4] = lat, lon, vmax_mph, rmw_km) on the device; longitude unwrapped across the antimeridian."""
    fix = device.tensor(track.fixes)
    t_fix = fix[:, 0].contiguous()
    lon_fix = fix[:, 2]
    if fix.shape[0] > 1:
        jump = torch.diff(lon_fix)
        lon_fix = torch.cat([lon_fix[:1], lon_fix[1:] - 360.0 * torch.cumsum(torch.round(jump / 360.0), dim=0)])
    y_fix = torch.stack([fix[:, 1], lon_fix, fix[:, 3], fix[:, 4]], dim=1)
    return t_fix, y_fix


def _as_float(x: Any, *, is_time: bool) -> torch.Tensor:
    """Array-like as a float64 tensor on the device; values that are not numbers become NaN (never an exception).

    Times may also be datetime64 values, Timestamps or ISO text: they become epoch seconds.
    """
    if isinstance(x, torch.Tensor):
        return device.tensor(x)
    if isinstance(x, (pd.Series, pd.Index)) and pd.api.types.is_datetime64_any_dtype(x):
        return device.tensor(seconds(pd.Series(x)))
    arr = np.asarray(x)
    if arr.dtype.kind in "biuf":
        return device.tensor(arr)
    flat = pd.Series(arr.reshape(-1), dtype=object if arr.dtype.kind not in "mM" else arr.dtype)
    if arr.dtype.kind == "M":
        vals = seconds(flat)
    elif arr.dtype.kind == "m":
        vals = (flat / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64, na_value=np.nan)
    elif is_time and any(isinstance(v, (datetime, np.datetime64)) for v in flat):
        vals = seconds(pd.Series(pd.to_datetime(flat, utc=True, errors="coerce")))
    else:
        vals = np.array(pd.to_numeric(flat, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan))
        unread = np.isnan(vals) & flat.notna().to_numpy()
        if is_time and unread.any():
            try:
                vals[unread] = seconds(flat[unread].astype(str).reset_index(drop=True))
            except (ToolFail, TypeError, ValueError):
                pass
    return device.tensor(np.asarray(vals, dtype=np.float64).reshape(arr.shape))


def wind_at(lat: Any, lon: Any, t_s: Any, track: Track) -> torch.Tensor:
    """Sustained wind in mph (float64 tensor on the device) at each point and moment.

    lat, lon and t_s broadcast to one shape (t_s in the track's time base: epoch seconds for a datetime track;
    datetime64 values or ISO text are converted to epoch seconds). The centre is interpolated to each moment and the
    Rankine profile read at the haversine distance. NaN where the coordinates are invalid or not numbers, or the time
    is NaN or outside [track.t0, track.t1] (the track is not extrapolated). NaN means no estimate, never "calm".
    """
    parts = (_as_float(lat, is_time=False), _as_float(lon, is_time=False), _as_float(t_s, is_time=True))
    try:
        la, lo, tq = torch.broadcast_tensors(*parts)
    except RuntimeError as exc:
        raise ValueError(f"wind_at: lat, lon and t_s do not broadcast to one shape {[tuple(p.shape) for p in parts]}") from exc
    shape = la.shape
    la, lo, tq = la.reshape(-1), lo.reshape(-1), tq.reshape(-1)
    if la.numel() == 0:
        return la.reshape(shape).clone()
    t_fix, y_fix = track_tensors(track)
    out = torch.empty_like(la)
    step = WIND_BLOCK
    for start in range(0, la.numel(), step):
        a, o, t = la[start : start + step], lo[start : start + step], tq[start : start + step]
        here = _interp(torch.nan_to_num(t, nan=track.t0).clamp(track.t0, track.t1).contiguous(), t_fix, y_fix)
        w = _rankine(geo.haversine_km(a, o, here[:, 0], here[:, 1]), here[:, 2], here[:, 3])
        ok_pt = torch.isfinite(a) & torch.isfinite(o) & (a.abs() <= 90) & (o.abs() <= 180)
        ok_t = torch.isfinite(t) & (t >= track.t0) & (t <= track.t1)
        out[start : start + step] = torch.where(ok_pt & ok_t, w, torch.full_like(w, float("nan")))
    return out.reshape(shape)
