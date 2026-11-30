"""storm_context: expected wind at each point and time from a storm track (a parametric model, not observations)."""

from __future__ import annotations

from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, clean, device, dumps, ensure_id, fit_summary, geo, iso, ok, parse_time, resolve, roles, save, seconds, sig, tool
from ..core.storm import LAT_NAMES, LON_NAMES, TIME_NAMES, degrees, interp, rankine, track_fixes, track_tensors, unit_col

DEFAULT_TOP_K = 10
BUDGET_CHARS = 3900
GUST_FACTOR = 1.3
DAMAGE_HIGH_MPH = 50.0
DAMAGE_POSSIBLE_MPH = 30.0
GRID_STEP_S = 120.0
GRID_MAX_STEPS = 2000
REFINE = 12
TIE = 1e-9
LABELS = ("high", "possible", "low", "unknown")

def _first_max(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Row maxima of `w` [rows, cols] and the FIRST column that reaches each, so ties resolve the same on any device."""
    top = w.max(dim=1).values
    cols = torch.arange(w.shape[1], device=w.device)
    first = torch.where(w >= top[:, None] * (1 - TIE), cols[None, :], w.shape[1]).min(dim=1).values
    return top, first


@tool
def storm_context(
    points: Annotated[
        str | list[dict[str, Any]],
        Field(description='Rows with lat, lon and usually a time (reports, claims, tasks, crews, assets).'),
    ],
    track: Annotated[
        str | list[dict[str, Any]],
        Field(description='Storm track: time, lat, lon (centre), vmax_mph, rmw_km (radius of maximum wind).'),
    ],
    time_field: Annotated[str | None, Field(description='Time column of points.')] = None,
    lat_field: Annotated[str | None, Field(description='Latitude column of points.')] = None,
    lon_field: Annotated[str | None, Field(description='Longitude column of points.')] = None,
    work_limit_mph: Annotated[float, Field(description='Sustained wind at or above which crew work is unsafe (bucket-truck limit).', gt=0, le=200)] = 35,
    at: Annotated[
        str | None,
        Field(description="Evaluate every row at this time instead of its own, e.g. the plan start. Default: each row's own time (rows without one get only the whole-track peak).", max_length=64),
    ] = None,
    top_k: Annotated[int, Field(description='Rows to return, strongest gust first.', ge=1, le=50)] = DEFAULT_TOP_K,
    save_as: Annotated[str | None, Field(description='Handle for the full table.')] = None,
) -> dict[str, Any]:
    """Estimate wind and gust at each point and time from a storm track (time, lat, lon, vmax_mph, rmw_km) with a
    parametric vortex model: a model estimate, not observations.

    Returns counts by damage_plausible (high, possible, low), points unsafe for crew work, top rows, and a handle
    adding wind_mph, gust_mph, dist_km, work_safe, damage_plausible and peak gust. For crew safety pass at= (plan
    start): a report's own time is not when crews work. Not for comparing claims with meter or SCADA data
    (use crosscheck_reports).
    """
    pts = resolve(points, what="points")
    trk = resolve(track, what="track")
    warnings: list[str] = []

    trk_fixes = track_fixes(trk)
    warnings.extend(trk_fixes.warnings)
    fixes, track_is_dt, t0, t1 = trk_fixes.fixes, trk_fixes.time_is_datetime, trk_fixes.t0, trk_fixes.t1

    pts, id_col = ensure_id(pts)
    pr = roles(pts, time=time_field, lat=lat_field, lon=lon_field)
    lat_col, lon_col = pr.lat or unit_col(pts, LAT_NAMES)[0], pr.lon or unit_col(pts, LON_NAMES)[0]
    via_asset = "asset_lat" in pts.columns and "asset_lon" in pts.columns
    if not ((lat_col and lon_col) or via_asset):
        raise ToolFail(
            "points has no latitude/longitude columns",
            hint=f"Pass lat_field= and lon_field=, or run resolve_assets first to place rows at their asset. Columns: {list(map(str, pts.columns))[:30]}",
        )
    n = len(pts)
    lat, lon = np.full(n, np.nan), np.full(n, np.nan)
    if lat_col and lon_col:
        lat, lon, junk = degrees(pts, lat_col, lon_col)
        if junk:
            warnings.append(f"{junk:,} points have a {lat_col}/{lon_col} that is not a number: treated as no coordinates")
    if via_asset:
        own = geo.valid(lat, lon)
        a_lat, a_lon, _ = degrees(pts, "asset_lat", "asset_lon")
        moved = ~own & geo.valid(a_lat, a_lon)
        lat, lon = np.where(moved, a_lat, lat), np.where(moved, a_lon, lon)
        if moved.any():
            warnings.append(f"{int(moved.sum()):,} points without coordinates placed at their resolved asset (asset_lat, asset_lon)")
    placed = geo.valid(lat, lon)
    point_time = pr.time or unit_col(pts, TIME_NAMES)[0]
    at_time = parse_time(at, "at") if at and at.strip() else None
    if at_time is None:
        when = seconds(pts[point_time]) if point_time else np.full(n, np.nan)
    else:
        try:
            when = seconds(pts[point_time]) if point_time else np.full(n, np.nan)
            own_time = int(np.isfinite(when).sum())
        except ToolFail:
            own_time = int(pts[point_time].notna().sum())
        when = np.full(n, at_time.timestamp())
        if own_time:
            warnings.append(f"{own_time:,} rows carry their own time; at= overrides it")
        if not track_is_dt:
            warnings.append("track times are plain numbers: at= is read as epoch seconds, so give the track ISO times if they are not")
    timed = np.isfinite(when)
    in_track = timed & (when >= t0) & (when <= t1)
    early = timed & (when < t0)
    for count, what in (
        (int((~placed).sum()), "points without usable coordinates: no estimate"),
        (int((placed & ~timed).sum()), "points without a time: only the whole-track peak; pass at= to evaluate them at one moment"),
        (int((placed & early).sum()), "points dated before the first advisory: no estimate (the track is not extrapolated)"),
        (int((placed & timed & (when > t1)).sum()), "points dated after the last advisory: wind at that time unknown, peak taken over the whole track"),
    ):
        if count:
            warnings.append(f"{count:,} {what}")

    t_fix, y_fix = track_tensors(trk_fixes)
    steps = int(min(GRID_MAX_STEPS, max(1, np.ceil((t1 - t0) / GRID_STEP_S))))
    grid = device.tensor(np.unique(np.concatenate([np.linspace(t0, t1, steps + 1), fixes[:, 0]])))
    fine = device.tensor(np.linspace(-1.0, 1.0, 2 * REFINE + 1) * ((t1 - t0) / steps))
    c_lat, c_lon, c_vmax, c_rmw = interp(grid, t_fix, y_fix).unbind(1)

    idx = np.flatnonzero(placed)
    wind = np.full(n, np.nan)
    dist = np.full(n, np.nan)
    so_far = np.full(n, np.nan)
    peak = np.full(n, np.nan)
    peak_at = np.full(n, np.nan)
    step = device.row_chunk(grid.numel() * 12)
    for start in range(0, len(idx), step):
        rows = idx[start : start + step]
        p_lat, p_lon = device.tensor(lat[rows]), device.tensor(lon[rows])
        tq = device.tensor(when[rows])
        inside = device.tensor(in_track[rows], dtype=None)
        here = interp(torch.nan_to_num(tq, nan=t0).clamp(t0, t1), t_fix, y_fix)
        d_now = geo.haversine_km(p_lat, p_lon, here[:, 0], here[:, 1])
        nan = torch.full_like(d_now, float("nan"))
        w_now = torch.where(inside, rankine(d_now, here[:, 2], here[:, 3]), nan)
        d_all = geo.haversine_km(p_lat[:, None], p_lon[:, None], c_lat[None, :], c_lon[None, :])
        w_all = rankine(d_all, c_vmax[None, :], c_rmw[None, :])
        w_peak, j_peak = _first_max(w_all)
        t_peak = grid[j_peak]
        t_fine = (t_peak[:, None] + fine[None, :]).clamp(t0, t1)
        c_fine = interp(t_fine.reshape(-1), t_fix, y_fix).reshape(t_fine.shape[0], t_fine.shape[1], 4)
        w_fine = rankine(geo.haversine_km(p_lat[:, None], p_lon[:, None], c_fine[..., 0], c_fine[..., 1]), c_fine[..., 2], c_fine[..., 3])
        w_best, j_best = _first_max(w_fine)
        better = w_best > w_peak * (1 + TIE)
        w_peak, t_peak = torch.where(better, w_best, w_peak), torch.where(better, t_fine.gather(1, j_best[:, None]).squeeze(1), t_peak)
        beats = inside & (w_now > w_peak)
        w_peak, t_peak = torch.where(beats, w_now, w_peak), torch.where(beats, tq, t_peak)
        t_row = torch.nan_to_num(tq, nan=float("inf"))
        j = torch.searchsorted(grid, t_row, right=True) - 1
        w_before = torch.cummax(w_all, dim=1).values.gather(1, j.clamp_min(0)[:, None]).squeeze(1)
        w_before = torch.where(t_peak <= t_row, w_peak, w_before)
        w_so_far = torch.where(j >= 0, torch.fmax(w_before, w_now), nan)
        wind[rows], dist[rows] = device.numpy(w_now), device.numpy(torch.where(inside, d_now, nan))
        so_far[rows], peak[rows], peak_at[rows] = device.numpy(w_so_far), device.numpy(w_peak), device.numpy(t_peak)

    tenth = lambda x: torch.round(device.tensor(x) * 10.0) / 10.0  # noqa: E731
    wind_t, gust_t, so_far_t, peak_t = tenth(wind), tenth(GUST_FACTOR * wind), tenth(GUST_FACTOR * so_far), tenth(GUST_FACTOR * peak)
    code = torch.where(so_far_t >= DAMAGE_HIGH_MPH, 0, torch.where(so_far_t >= DAMAGE_POSSIBLE_MPH, 1, 2))
    code = torch.where(torch.isnan(so_far_t), 3, code)
    wind, gust, gust_so_far, peak_gust = (device.numpy(x) for x in (wind_t, gust_t, so_far_t, peak_t))
    label = np.array(LABELS, dtype=object)[device.numpy(code)]
    known = device.numpy(~torch.isnan(wind_t))
    unsafe = device.numpy(wind_t >= work_limit_mph)
    work_safe = np.where(known, ~unsafe, None)

    out = pts.copy()
    out["wind_mph"] = wind
    out["gust_mph"] = gust
    out["dist_km"] = np.round(dist, 1)
    out["work_safe"] = work_safe
    out["damage_plausible"] = label
    out["gust_so_far_mph"] = gust_so_far
    out["peak_gust_mph"] = peak_gust
    out["peak_time"] = pd.to_datetime(np.round(peak_at), unit="s", utc=True) if track_is_dt else peak_at
    evaluated = np.where(placed & timed, when, np.nan)
    out["wind_time"] = pd.to_datetime(np.round(evaluated), unit="s", utc=True) if track_is_dt else evaluated
    handle = save(out, save_as=save_as, source=points, suffix="storm", note="points with modelled storm wind", roles_map={**pr.as_dict(), "id": id_col})

    order = device.tensor(np.nan_to_num(gust_so_far, nan=-1.0))
    order = torch.sort(order, descending=True, stable=True).indices
    order = order[torch.sort(device.tensor(np.nan_to_num(gust, nan=-1.0))[order], descending=True, stable=True).indices]
    shown, more = cap(device.numpy(order).tolist(), top_k)
    show = [id_col, "wind_mph", "gust_mph", "dist_km", "work_safe", "damage_plausible", "gust_so_far_mph", "peak_gust_mph", "peak_time"]
    rows = clean([{c: out.iloc[i][c] for c in show} for i in shown])

    counts = {name: int((label == name).sum()) for name in LABELS if name != "unknown" or (label == "unknown").any()}
    n_unsafe, n_known = int(unsafe.sum()), int(known.sum())
    top_gust = sig(float(np.nanmax(peak_gust)), 3) if np.isfinite(peak_gust).any() else None
    head = f"{n:,} point{'' if n == 1 else 's'}: damage plausible high {counts['high']:,}, possible {counts['possible']:,}, low {counts['low']:,}"
    if counts.get("unknown"):
        head += f", unknown {counts['unknown']:,}"
    limit = f" (wind >= {sig(work_limit_mph, 3)} mph)"
    if n_known == n:
        crew = f"{n_unsafe:,} unsafe for crews"
    elif n_known:
        crew = f"{n_unsafe:,} unsafe for crews of {n_known:,} with a wind estimate"
    else:
        crew, limit = "crew safety not assessed (no wind at a time)", ""
    tail = f"peak gust {top_gust} mph" if top_gust is not None else ""
    summary = fit_summary(head, [f"{crew}{limit}", tail])
    if summary != "; ".join(x for x in (head, f"{crew}{limit}", tail) if x):
        summary = fit_summary(head, [crew, tail])
    used = {
        "points": {k: v for k, v in dict(id=id_col, time=None if at_time is not None else point_time, lat=lat_col, lon=lon_col).items() if v},
        "track": dict(trk_fixes.used),
    }
    if via_asset:
        used["points"]["fallback"] = "asset_lat, asset_lon"
    if at_time is not None:
        used["at"] = iso(at_time)
    hint = None
    if n == 0:
        hint = "points has no rows: nothing to estimate."
    elif not placed.any():
        hint = "No row has usable coordinates: pass lat_field= and lon_field=, or run resolve_assets first to place rows at their asset (asset_lat, asset_lon)."
    elif not known.any() and at_time is not None:
        span = f"{iso(pd.Timestamp(t0, unit='s', tz='UTC'))} to {iso(pd.Timestamp(t1, unit='s', tz='UTC'))}" if track_is_dt else f"{sig(t0, 6)} to {sig(t1, 6)}"
        hint = f"at= lies outside the track ({span}): pass a time inside it, or omit at= to use each row's own time."
    elif not known.any():
        hint = "No row has wind at a time, so work_safe is empty: give points a time inside the track span (pass time_field=) or pass at=."
    elif not placed.all() and not via_asset:
        hint = f"{int((~placed).sum()):,} rows have no coordinates: run resolve_assets on them first (it adds asset_lat, asset_lon) to place them at their asset."
    moment = f"at= {iso(at_time)}" if at_time is not None else "the row's own time"
    assumptions = [
        "parametric wind model (modified Rankine vortex along the track), not observations: no terrain, land decay or storm-motion asymmetry",
        f"gust = {GUST_FACTOR} x sustained wind; work_safe = sustained wind below {sig(work_limit_mph, 3)} mph at wind_time ({moment})",
        f"damage_plausible uses the strongest gust up to wind_time (gust_so_far_mph): high >= {DAMAGE_HIGH_MPH:.0f} mph, possible {DAMAGE_POSSIBLE_MPH:.0f}-{DAMAGE_HIGH_MPH:.0f}, low below; 'low' does not refute a hazard report (damage has other causes)",
    ]

    def result() -> dict[str, Any]:
        return ok(
            summary,
            total=n,
            damage=counts,
            unsafe=n_unsafe if n_known else None,
            no_wind=(n - n_known) or None,
            rows=rows,
            more=more,
            handle=handle,
            used=used,
            assumptions=assumptions,
            hint=hint,
            warnings=warnings or None,
        )

    while top_k <= DEFAULT_TOP_K and len(rows) > 3 and len(dumps(result())) > BUDGET_CHARS:
        rows.pop()
        more += 1
    return result()
