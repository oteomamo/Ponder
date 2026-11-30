"""Great-circle geometry on the compute device."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

from . import device

EARTH_KM = 6371.0088


def valid(lat: Any, lon: Any) -> np.ndarray:
    """Boolean mask of rows with usable coordinates."""
    la, lo = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    return np.isfinite(la) & np.isfinite(lo) & (np.abs(la) <= 90) & (np.abs(lo) <= 180)


def haversine_km(lat1: Any, lon1: Any, lat2: Any, lon2: Any) -> torch.Tensor:
    """Great-circle distance in km. Inputs broadcast (degrees; arrays or tensors)."""
    a1, o1, a2, o2 = (torch.deg2rad(device.tensor(v)) for v in (lat1, lon1, lat2, lon2))
    h = torch.sin((a2 - a1) / 2) ** 2 + torch.cos(a1) * torch.cos(a2) * torch.sin((o2 - o1) / 2) ** 2
    return 2 * EARTH_KM * torch.asin(torch.sqrt(torch.clamp(h, 0.0, 1.0)))


def cross_km(qlat: Any, qlon: Any, lat: Any, lon: Any) -> torch.Tensor:
    """[n_query, n_points] distance matrix in km. Chunk the queries yourself for large inputs (see `nearest`)."""
    ql, qo = device.tensor(qlat), device.tensor(qlon)
    pl, po = device.tensor(lat), device.tensor(lon)
    return haversine_km(ql[:, None], qo[:, None], pl[None, :], po[None, :])


def nearest(qlat: Any, qlon: Any, lat: Any, lon: Any, k: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """For each query point, the k nearest reference points: (dist_km [nq, k], index [nq, k]).

    Rows with invalid coordinates get distance inf and index -1. Runs in row
    blocks sized to the device memory, so it scales to large tables.
    """
    qlat, qlon = np.asarray(qlat, dtype=np.float64), np.asarray(qlon, dtype=np.float64)
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    nq = len(qlat)
    ref_ok = valid(lat, lon)
    ref_idx = np.flatnonzero(ref_ok)
    k_eff = min(k, len(ref_idx))
    dist = np.full((nq, k), np.inf)
    index = np.full((nq, k), -1, dtype=np.int64)
    q_ok = valid(qlat, qlon)
    if k_eff == 0 or not q_ok.any():
        return dist, index
    q_idx = np.flatnonzero(q_ok)
    pl, po = device.tensor(lat[ref_idx]), device.tensor(lon[ref_idx])
    step = device.row_chunk(len(ref_idx) * 4)
    for start in range(0, len(q_idx), step):
        rows = q_idx[start : start + step]
        d = haversine_km(device.tensor(qlat[rows])[:, None], device.tensor(qlon[rows])[:, None], pl[None, :], po[None, :])
        if k_eff == 1:
            best = torch.argmin(d, dim=1, keepdim=True)
            dist[rows, :1] = device.numpy(torch.gather(d, 1, best))
            index[rows, :1] = ref_idx[device.numpy(best)]
            continue
        top = torch.topk(d, k_eff, dim=1, largest=False)
        dist[rows, :k_eff] = device.numpy(top.values)
        index[rows, :k_eff] = ref_idx[device.numpy(top.indices)]
    return dist, index


def pairs_within(
    lat: Any,
    lon: Any,
    radius_km: float,
    qlat: Any = None,
    qlon: Any = None,
    max_pairs: int = 20_000_000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All pairs closer than `radius_km`: (i, j, dist_km).

    With only `lat`/`lon`, pairs are within one set and returned once (i < j).
    With `qlat`/`qlon`, i indexes the query set and j the reference set.
    Invalid coordinates never match. Stops with ToolFail past `max_pairs`.
    """
    from .result import ToolFail

    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    self_join = qlat is None
    ql = lat if self_join else np.asarray(qlat, dtype=np.float64)
    qo = lon if self_join else np.asarray(qlon, dtype=np.float64)
    ref_idx = np.flatnonzero(valid(lat, lon))
    q_idx = np.flatnonzero(valid(ql, qo))
    out_i: list[np.ndarray] = []
    out_j: list[np.ndarray] = []
    out_d: list[np.ndarray] = []
    if len(ref_idx) == 0 or len(q_idx) == 0:
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    pl, po = device.tensor(lat[ref_idx]), device.tensor(lon[ref_idx])
    ref_t = device.tensor(ref_idx, dtype=None)
    step = device.row_chunk(len(ref_idx) * 4)
    total = 0
    for start in range(0, len(q_idx), step):
        rows = q_idx[start : start + step]
        d = haversine_km(device.tensor(ql[rows])[:, None], device.tensor(qo[rows])[:, None], pl[None, :], po[None, :])
        hit = d <= radius_km
        if self_join:
            hit &= device.tensor(rows, dtype=None)[:, None] < ref_t[None, :]
        r, c = torch.nonzero(hit, as_tuple=True)
        total += int(r.numel())
        if total > max_pairs:
            raise ToolFail(
                f"more than {max_pairs:,} point pairs within {radius_km} km",
                hint="Lower radius_km, or filter the data first with query_data.",
            )
        out_i.append(rows[device.numpy(r)])
        out_j.append(ref_idx[device.numpy(c)])
        out_d.append(device.numpy(d[r, c]))
    return np.concatenate(out_i), np.concatenate(out_j), np.concatenate(out_d)
