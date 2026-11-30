"""detect_anomalies: physically or statistically inconsistent readings in sensor time series.

The long table (entity, time, value) is pivoted on the compute device into a padded
[entities x samples] tensor: row e holds entity e's readings in time order, NaN-padded on
the right. Every check is a vectorised tensor kernel over that grid; comparisons between
entities ("at the same time") go through time bins one sampling interval wide.

Scores are multiples of the cut-off of the check that fired (1 = just flagged), so the
different checks can be ranked against each other.
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy import stats

from ..core import ToolFail, cap, cut_as_of, device, dumps, expr, fit_summary, get_store, iso, ok, pack, require, resolve, roles, save, seconds, sig, tool
from ..core.data import _ROLE_NAMES

Check = Literal["auto", "spike", "rate", "stuck", "replay", "gap", "range", "peer", "rules"]
CHECKS = ("spike", "rate", "stuck", "replay", "gap", "range", "peer", "rules")
CODES = ("SPIKE", "RATE", "STUCK", "REPLAY", "GAP", "OUT_OF_RANGE", "PEER_DISAGREE")
BIT = {code: i for i, code in enumerate(CODES)}
RULE_BIT0 = len(CODES)
MAX_RULES = 16
CAUSES = ("comm loss", "sensor fault", "real event or switching", "manipulated or replayed data")
CLASSES = ("data_integrity", "unknown", "physical")
VALUE_CODES = ("SPIKE", "RATE", "OUT_OF_RANGE")
INTEGRITY_CODES = ("STUCK", "REPLAY", "GAP")
TAMPER_CODES = ("STUCK", "REPLAY")

_KIND_NAMES = (
    "kind", "point_kind", "point_type", "sensor_type", "metric", "quantity", "signal", "measure",
    "parameter", "analyte", "tag", "measurand", "variable", "unit",
)
_ZONE_NAMES = ("zone", "pressure_zone", "dma", "district", "parent_id", "site_id", "station_id", "feeder_id")
_QUALITY_NAMES = ("quality", "quality_flag", "qual")
_PATH_NAMES = ("rtu_id", "gateway_id", "collector_id")
_NOUNS = ("point", "sensor", "meter", "device", "station", "asset", "node", "feeder", "transformer")
_MIN_WINDOW = 5
SHORT = 5
_MAX_BINS = 20_000_000
_P1, _P2 = 2_147_483_647, 2_147_483_629
_B1, _B2 = 1_000_003, 911_382_323
NAN = float("nan")


def _nanmedian(x: torch.Tensor) -> torch.Tensor:
    """Exact median along the last dim ignoring NaN (mean of the two middle values). NaN where there is no value."""
    ordered, _ = torch.sort(x, dim=-1)
    n = (~torch.isnan(x)).sum(-1)
    lo = ((n - 1).clamp(min=0) // 2).unsqueeze(-1)
    hi = (n // 2).clamp(max=x.shape[-1] - 1).unsqueeze(-1)
    med = (ordered.gather(-1, lo) + ordered.gather(-1, hi)).squeeze(-1) / 2
    return torch.where(n > 0, med, torch.full_like(med, NAN))


def _others_median(values: torch.Tensor, seg: torch.Tensor, n_seg: int, include: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """For every element, the exact median of the OTHER elements sharing its segment id, and how many others there are.

    `values` holds no NaN. The median is NaN for an element alone in its segment. One sort; no per-segment loop.
    With `include`, only included elements make up the medians: an excluded element gets the median of every
    included element of its segment (it is not one of them).
    """
    if include is not None and not bool(include.all()):
        med, others = torch.full_like(values, NAN), torch.zeros_like(seg)
        if bool(include.any()):
            med[include], others[include] = _others_median(values[include], seg[include], n_seg)
        iv, iseg = values[include], seg[include]
        order = torch.argsort(iv)
        order = order[torch.argsort(iseg[order], stable=True)]
        v = iv[order]
        count = torch.bincount(iseg, minlength=n_seg)
        start = torch.cumsum(count, 0) - count
        ex = ~include
        c, st = count[seg[ex]], start[seg[ex]]
        if v.numel():
            last = int(v.numel()) - 1
            full = (v[(st + (c - 1).clamp(min=0) // 2).clamp(max=last)] + v[(st + c // 2).clamp(max=last)]) / 2
            med[ex] = torch.where(c > 0, full, torch.full_like(full, NAN))
        others[ex] = c
        return med, others
    order = torch.argsort(values)
    order = order[torch.argsort(seg[order], stable=True)]
    v, s = values[order], seg[order]
    count = torch.bincount(seg, minlength=n_seg)
    start = (torch.cumsum(count, 0) - count)[s]
    rank = torch.arange(v.numel(), device=v.device) - start
    m = count[s] - 1
    lo, hi = (m - 1).clamp(min=0) // 2, m // 2
    lo, hi = lo + (lo >= rank).to(torch.int64), hi + (hi >= rank).to(torch.int64)
    last = max(int(v.numel()) - 1, 0)
    med = (v[(start + lo).clamp(max=last)] + v[(start + hi).clamp(max=last)]) / 2
    med = torch.where(m > 0, med, torch.full_like(med, NAN))
    out, others = torch.empty_like(values), torch.empty_like(seg)
    out[order], others[order] = med, m
    return out, others


def _robust_line(
    x: torch.Tensor, c: torch.Tensor, valid: torch.Tensor, floor: torch.Tensor, iters: int = 12, fit: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row-wise robust straight-line fit x ~ a + b * c (bisquare M-estimate with a MAD scale, by reweighted least squares).

    The line and its scale are fitted on `fit` (default: `valid`); residuals are reported for every `valid` sample.
    Returns (residuals, NaN where not `valid`; robust residual scale per row, never below `floor`).
    """
    fit = valid if fit is None else (fit & valid)
    xz, cz = torch.where(valid, x, torch.zeros_like(x)), torch.where(valid, c, torch.zeros_like(c))
    nan = torch.full_like(x, NAN)

    def weights(inside: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        t = (torch.nan_to_num(inside, nan=0.0) / (4.685 * scale.clamp(min=1e-300))).clamp(min=-1.0, max=1.0)
        return torch.where(fit, torch.where(scale > 0, (1 - t * t) ** 2, (inside == 0).to(device.F64)), torch.zeros_like(x))

    def irls(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        resid, scale = nan, floor[:, None]
        for _ in range(iters):
            sw = w.sum(1, keepdim=True).clamp(min=1e-300)
            mx, mc = (w * xz).sum(1, keepdim=True) / sw, (w * cz).sum(1, keepdim=True) / sw
            dc = cz - mc
            sxx = (w * dc * dc).sum(1, keepdim=True)
            slope = torch.where(sxx > 1e-12 * sw, (w * dc * (xz - mx)).sum(1, keepdim=True) / sxx.clamp(min=1e-300), torch.zeros_like(sxx))
            resid = torch.where(valid, x - (mx - slope * mc) - slope * c, nan)
            inside = torch.where(fit, resid, nan)
            scale = torch.maximum(torch.nan_to_num(1.4826 * _nanmedian(inside.abs()), nan=0.0), floor)[:, None]
            w = weights(inside, scale)
        return resid, scale.squeeze(1)

    resid, scale = irls(fit.to(device.F64))
    centred = torch.where(fit, x - _nanmedian(torch.where(fit, x, nan))[:, None], nan)
    spread = torch.maximum(torch.nan_to_num(1.4826 * _nanmedian(centred.abs()), nan=0.0), floor)[:, None]
    resid0, scale0 = irls(weights(centred, spread))
    better = scale0 < 0.98 * scale
    return torch.where(better[:, None], resid0, resid), torch.where(better, scale0, scale)


def _rolling_robust(x: torch.Tensor, window: int, n: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centred rolling statistics over `window` samples along dim 1.

    Sample j uses offsets -(window // 2) .. window - 1 - window // 2. Near either end of a series (`n` valid
    samples per row, default all) the window shrinks symmetrically, to at most min(j, n - 1 - j) samples each
    side, so a trend never biases the median there. Returns (median, MAD, mean absolute deviation, valid
    count), each shaped like `x`. NaN entries are ignored.
    """
    n_rows, length = x.shape
    half = window // 2
    med, mad, mean_ad = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    count = torch.empty(x.shape, dtype=torch.int64, device=x.device)
    if n is None:
        n = torch.full((n_rows,), length, dtype=torch.int64, device=x.device)
    col = torch.arange(length, device=x.device)[None, :]
    reach = torch.minimum(col, n[:, None] - 1 - col)
    offset = (torch.arange(window, device=x.device) - half).abs()
    step = device.row_chunk(max(1, length) * window * 5)
    for a in range(0, n_rows, step):
        block = torch.nn.functional.pad(x[a : a + step], (half, window - 1 - half), value=NAN)
        win = block.unfold(1, window, 1)
        win = torch.where(offset[None, None, :] <= reach[a : a + step, :, None], win, torch.full_like(win, NAN))
        m = _nanmedian(win)
        dev = (win - m.unsqueeze(-1)).abs()
        med[a : a + step] = m
        mad[a : a + step] = _nanmedian(dev)
        mean_ad[a : a + step] = torch.nanmean(dev, dim=-1)
        count[a : a + step] = (~torch.isnan(win)).sum(-1)
    return med, mad, mean_ad, count


REACH = 3


def _local_line(X: torch.Tensor, T: torch.Tensor, fallback: torch.Tensor) -> torch.Tensor:
    """What each reading should have been from its neighbours alone: a Theil-Sen line through the REACH readings each
    side (the reading itself left out), read at its own time.

    A median of the readings around it lags behind on a steep part of a daily cycle: there the window median is
    usually the reading itself (residual 0), and when it is not, the residual is a whole step of the slope, so a
    reading 15 noise SDs off its neighbours scored only 4-5 'usual sizes'. A line through the neighbours follows the
    slope; the median of 15 pairwise slopes and of 6 intercepts is not moved by one or two odd neighbours. Real
    times are used, so a hole in the data does not bend the line. Where fewer than 3 neighbours exist, `fallback`."""
    n_rows, length = X.shape
    offsets = [o for o in range(-REACH, REACH + 1) if o != 0]
    pairs = [(a, b) for i, a in enumerate(range(len(offsets))) for b in range(i + 1, len(offsets))]
    ia = torch.tensor([a for a, _ in pairs], device=X.device)
    ib = torch.tensor([b for _, b in pairs], device=X.device)
    out = torch.empty_like(X)
    step = device.row_chunk(max(1, length) * (len(offsets) * 4 + len(pairs) * 4))
    for a in range(0, n_rows, step):
        x, t = X[a : a + step], T[a : a + step]
        px = torch.nn.functional.pad(x, (REACH, REACH), value=NAN).unfold(1, 2 * REACH + 1, 1)
        pt = torch.nn.functional.pad(t, (REACH, REACH), value=NAN).unfold(1, 2 * REACH + 1, 1)
        keep = [o + REACH for o in offsets]
        vx, vt = px[..., keep], pt[..., keep] - t.unsqueeze(-1)
        dt = vt[..., ib] - vt[..., ia]
        slope = torch.where(dt != 0, (vx[..., ib] - vx[..., ia]) / dt, torch.full_like(dt, NAN))
        b = _nanmedian(slope)
        line = _nanmedian(vx - torch.nan_to_num(b, nan=0.0).unsqueeze(-1) * vt)
        enough = (~torch.isnan(vx)).sum(-1) >= 3
        out[a : a + step] = torch.where(enough & torch.isfinite(line), line, fallback[a : a + step])
    return out


def _shift(A: torch.Tensor, o: int) -> torch.Tensor:
    """out[:, j] = A[:, j + o], NaN where that sample does not exist."""
    out = torch.full_like(A, NAN)
    if o > 0 and o < A.shape[1]:
        out[:, :-o] = A[:, o:]
    elif o < 0 and -o < A.shape[1]:
        out[:, -o:] = A[:, :o]
    return out


def _lagrange(x: dict[int, torch.Tensor], t: dict[int, torch.Tensor], points: tuple[int, ...], at: torch.Tensor) -> torch.Tensor:
    """The line (two points) or parabola (three) through the readings at the given offsets, read at time `at`
    (times are relative to the reading under test). NaN where a point is missing or two share a time."""
    out = torch.zeros_like(at)
    for i in points:
        w = torch.ones_like(at)
        for j in points:
            if j != i:
                w = w * (at - t[j]) / (t[i] - t[j])
        out = out + x[i] * w
    return torch.where(torch.isfinite(out), out, torch.full_like(out, NAN))


def _theil_sen(x: dict[int, torch.Tensor], t: dict[int, torch.Tensor], points: tuple[int, ...], at: list[torch.Tensor]) -> list[torch.Tensor]:
    """The Theil-Sen line through the readings at the given offsets (median pairwise slope, median intercept), read
    at each time in `at`: one or two odd readings among six do not move it."""
    xs = torch.stack([x[o] for o in points], dim=-1)
    ts = torch.stack([t[o] for o in points], dim=-1)
    ia = torch.tensor([i for i in range(len(points)) for _ in range(i + 1, len(points))], device=xs.device)
    ib = torch.tensor([j for i in range(len(points)) for j in range(i + 1, len(points))], device=xs.device)
    dt = ts[..., ib] - ts[..., ia]
    slope = _nanmedian(torch.where(dt != 0, (xs[..., ib] - xs[..., ia]) / dt, torch.full_like(dt, NAN)))
    level = _nanmedian(xs - slope.unsqueeze(-1) * ts)
    return [level + slope * a for a in at]


SINGLE_VIEWS = ((-1, 1), (-2, -1, 1), (-1, 1, 2), (-2, -1), (1, 2))
PAIR_VIEWS = ((-1, 2), (-2, -1, 2), (-1, 2, 3), (-2, -1), (2, 3))


def _neighbour_views(X: torch.Tensor, T: torch.Tensor, line: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """What each reading should have been, read from its nearest neighbours alone (the reading itself left out), at
    real times, so a hole in the data does not bend them. Five views:

    - between the two nearest neighbours (a straight line: off by half the curvature),
    - a parabola through two neighbours on one side and one on the other, both ways (exact on a smooth cycle),
    - a straight line continued from the two neighbours before, and from the two after (exact on each side of a step).

    A reading has to be far from all five, and from `line` (the Theil-Sen line through 3 neighbours each side, see
    `_local_line`), to be a spike. One odd neighbour (another spike, a step, a held value) leaves at least one view
    clean, and the line keeps a precise clean view next to a spike (alone, the line continued from the far side is
    noisy enough to flag the spike's neighbour), while a single reading far off a steep or curving cycle is far from
    every one.
    Two odd readings together (a two-sample glitch) look like a step to the views on their side, so the same five
    views are also read around each reading and its next (or previous) neighbour from the readings outside the pair:
    a pair counts as far only when both readings are far from every such view (and from a Theil-Sen line through
    three readings each side of it, which an odd reading nearby does not tilt), so a step is never a pair.

    Returns (closest single view, median single view, distance of the pair far from every pair view (0 when not),
    the closest pair view) for each reading."""
    x = {o: _shift(X, o) for o in range(-4, 5) if o}
    x[0] = X
    t = {o: _shift(T, o) - T for o in range(-4, 5) if o}
    t[0] = torch.zeros_like(T)
    zero = t[0]
    single = torch.stack([_lagrange(x, t, v, zero) for v in SINGLE_VIEWS], dim=-1)
    middle = _nanmedian(single)
    single = torch.cat([single, line.unsqueeze(-1)], dim=-1)
    gap = (single - X.unsqueeze(-1)).abs()
    closest = single.gather(-1, torch.nan_to_num(gap, nan=math.inf).argmin(-1, keepdim=True)).squeeze(-1)
    pair_far = torch.zeros_like(X)
    pair_at = torch.full_like(X, NAN)
    for sign in (1, -1):
        views = [tuple(sign * o for o in v) for v in PAIR_VIEWS]
        robust = _theil_sen(x, t, tuple(sign * o for o in (-3, -2, -1, 2, 3, 4)), [zero, t[sign]])
        here = torch.stack([_lagrange(x, t, v, zero) for v in views] + [robust[0]], dim=-1)
        there = torch.stack([_lagrange(x, t, v, t[sign]) for v in views] + [robust[1]], dim=-1)
        far = torch.minimum((here - X.unsqueeze(-1)).abs(), (there - x[sign].unsqueeze(-1)).abs())
        pick = torch.nan_to_num(far, nan=math.inf).argmin(-1, keepdim=True)
        dist = torch.nan_to_num(far.gather(-1, pick).squeeze(-1), nan=0.0, posinf=0.0)
        better = dist > pair_far
        pair_far = torch.where(better, dist, pair_far)
        pair_at = torch.where(better, here.gather(-1, pick).squeeze(-1), pair_at)
    return closest, middle, pair_far, pair_at


def _runs(start: torch.Tensor, member: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Run lengths along rows. `start` marks the first sample of each run, `member` the samples that belong to runs.

    Returns (length of the run each sample is in, 0 outside runs; table-wide run id, valid only where `member`).
    """
    n_rows, length = start.shape
    rid = torch.cumsum(start.to(torch.int64), 1) - 1 + torch.arange(n_rows, device=start.device)[:, None] * length
    rid = torch.where(member, rid, torch.zeros_like(rid))
    size = torch.bincount(rid[member], minlength=n_rows * length)
    return torch.where(member, size[rid], torch.zeros_like(rid)), rid


def _powers(base: int, n: int, mod: int, dev: torch.device) -> torch.Tensor:
    """base^0 .. base^(n-1) modulo `mod`, built by doubling (about log2(n) tensor steps)."""
    out = torch.ones(n, dtype=torch.int64, device=dev)
    k, cur = 1, base % mod
    while k < n:
        m = min(k, n - k)
        out[k : k + m] = out[:m] * cur % mod
        cur = cur * cur % mod
        k *= 2
    return out


def _fit(out: dict[str, Any], limit: int = 3900) -> dict[str, Any]:
    """Keep a default-sized result under `limit` characters: trailing rows move into `more` (they stay in the handle)."""
    rows = out.get("rows") or []
    while len(rows) > 1 and len(dumps(out)) > limit:
        rows.pop()
        out["more"] = int(out.get("more") or 0) + 1
    return out


def _clean_score(x: torch.Tensor) -> torch.Tensor:
    return torch.nan_to_num(x, nan=0.0, posinf=1e6, neginf=0.0).clamp(max=1e6)


def _cut(S: SimpleNamespace, n: torch.Tensor, cap: float | None = None) -> torch.Tensor:
    """The z-score cut-off per entity, widened for short series (never below `S.thr`).

    A robust z-score whose scale is estimated from n readings is not Gaussian. Measured on clean Gaussian
    series, the tails of the three scores used here match Student's t with about n / 2 degrees of freedom
    (the spike check's rolling window caps that at `cap`). Holding the chance of a false flag per reading at
    what `S.thr` promises therefore takes the t quantile: about 16 instead of 4.6 for a 12-sample series,
    5.2 for 100 samples, 4.7 for 700.
    """
    counts, inverse = np.unique(device.numpy(n).astype(np.int64), return_inverse=True)
    df = np.maximum(counts / 2.0, 1.0)
    if cap:
        df = np.minimum(df, cap)
    cut = np.nan_to_num(stats.t.isf(S.p_tail / 2, df), nan=1e6, posinf=1e6)
    return device.tensor(np.maximum(cut, S.thr)[inverse.reshape(-1)])


def _table(source: Any, what: str = "data") -> pd.DataFrame:
    """core.resolve with a guard for records passed as one JSON string (CPU: text).

    JSON text is parsed here, before anything probes it as a file path (the operating system refuses a path
    that long with an OSError), and a parse error names an example this tool accepts.
    """
    if isinstance(source, str) and source.lstrip()[:1] in ("[", "{"):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"{what} looks like JSON but does not parse: {exc.msg} at character {exc.pos}",
                hint=f'Pass {what} as a handle, a file path, or a list of records such as [{{"point_id": "P1", "time": "2026-11-13T12:00:00Z", "value": 13.2}}].',
            ) from exc
    try:
        return resolve(source, what=what)
    except OSError as exc:
        raise ToolFail(
            f"{what} is not a handle, a file path or records",
            hint=f"{get_store().suggest(str(source)[:64])} Pass a handle, an absolute file path, or a list of records.",
        ) from exc


def _first_present(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _entity_column(df: pd.DataFrame, entity_field: str | None) -> str | None:
    if entity_field:
        return require(df, entity_field, "entity_field")
    lower = {str(c).lower(): str(c) for c in df.columns}
    ordered = sorted(_ROLE_NAMES["entity"], key=lambda n: not any(w in n for w in ("point", "sensor", "meter", "device", "station")))
    cands = [lower[n] for n in ordered if n in lower]
    saved = (df.attrs.get("roles") or {}).get("entity")
    if saved in df.columns and saved not in cands:
        cands.append(saved)
    if not cands:
        return None
    return max(cands, key=lambda c: df[c].nunique(dropna=True))


def _site_column(df: pd.DataFrame, entity_col: str | None) -> str | None:
    """The column naming the asset several measurement points sit on (the finest key coarser than the entity)."""
    if not entity_col:
        return None
    lower = {str(c).lower(): str(c) for c in df.columns}
    n_entity = df[entity_col].nunique(dropna=True)
    cands = [(df[lower[n]].nunique(dropna=True), lower[n]) for n in _ROLE_NAMES["entity"] if n in lower and lower[n] != entity_col]
    cands = [(n, c) for n, c in cands if 0 < n < n_entity]
    return max(cands, key=lambda v: v[0])[1] if cands else None


def _asset_key(v: Any) -> str:
    """An asset id as text: '' for a missing value, '12' for 12.0 (CPU: labels)."""
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT:
        return ""
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


_PARENT_NAMES = ("parent_id", "parent", "parent_asset_id", "upstream_id")
_MAX_DEPTH = 64


def _tree_zones(
    df: pd.DataFrame, tree: pd.DataFrame, first_rows: np.ndarray, group: np.ndarray, cands: list[str], min_group: int
) -> tuple[np.ndarray, str, int, list[str]]:
    """Peer subgroups from an asset tree: (zone code per entity, -1 for none; the readings column that
    places each entity in the tree; entities placed; warnings).

    Each entity starts at the asset its readings name. While its (kind, asset) group holds fewer than `min_group`
    entities, the deepest such groups move up to their parent, so siblings under one pressure zone or feeder are
    compared with each other before anything wider. CPU: ids and parent links are labels.
    """
    lower = {str(c).lower(): str(c) for c in tree.columns}
    id_col = lower.get("asset_id") or roles(tree).id
    parent_col = next((lower[n] for n in _PARENT_NAMES if n in lower), None)
    if not id_col or not parent_col:
        raise ToolFail(
            "assets has no asset_id and parent_id columns",
            hint=f"Pass the asset registry (asset_id, parent_id per row, e.g. resolve_assets' or generate_scenario's 'assets'). Columns: {list(map(str, tree.columns))[:20]}",
        )
    warnings: list[str] = []
    parent: dict[str, str] = {}
    for a, p in zip(map(_asset_key, tree[id_col].to_numpy()), map(_asset_key, tree[parent_col].to_numpy())):
        if a and p and p != a:
            parent.setdefault(a, p)
    known = set(parent) | set(parent.values()) | {k for k in map(_asset_key, tree[id_col].to_numpy()) if k}
    if not known:
        raise ToolFail("assets has no asset ids", hint=f"Fill the '{id_col}' column of assets, or leave assets out to compare each kind as a whole.")
    looped: list[str] = []
    clean: set[str] = set()
    for node in sorted(known):
        seen: set[str] = set()
        cur = node
        while cur in parent and cur not in clean:
            if cur in seen or len(seen) >= _MAX_DEPTH:
                looped.append(cur)
                parent.pop(cur)
                break
            seen.add(cur)
            cur = parent[cur]
        clean |= seen | {cur}
    depth: dict[str, int] = {}
    for node in sorted(known):
        chain, cur = [], node
        while cur in parent and cur not in depth:
            chain.append(cur)
            cur = parent[cur]
        base = depth.setdefault(cur, 0)
        for k, n in enumerate(reversed(chain), 1):
            depth[n] = base + k
    if looped:
        warnings.append(f"assets tree has a cycle (or more than {_MAX_DEPTH} levels) at {sorted(set(looped))[:3]}: treated as top-level assets there")

    best, best_hits, best_labels = None, 0, None
    for col in cands:
        labels = np.array([_asset_key(v) for v in df[col].to_numpy()[first_rows]], dtype=object)
        hits = int(sum(1 for v in labels if v in known))
        if hits > best_hits:
            best, best_hits, best_labels = col, hits, labels
    if best is None:
        raise ToolFail(
            "no readings column names an asset in assets",
            hint=f"The readings need a column (e.g. site_id or asset_id) holding asset_id values of assets; columns tried: {cands[:10]}. Or leave assets out.",
        )
    label = np.array([v if v in known else "" for v in best_labels], dtype=object)
    live = (label != "") & (group >= 0)
    while True:
        keys = pd.Series(list(zip(group[live].tolist(), label[live].tolist())), dtype=object)
        sizes = keys.map(keys.value_counts()).to_numpy() if len(keys) else np.zeros(0, dtype=np.int64)
        idx = np.flatnonzero(live)
        small = [e for e, n in zip(idx, sizes) if n < min_group and label[e] in parent]
        if not small:
            break
        deepest = max(depth.get(label[e], 0) for e in small)
        for e in small:
            if depth.get(label[e], 0) == deepest:
                label[e] = parent[label[e]]
    zone = np.full(len(label), -1, dtype=np.int64)
    if live.any():
        pair = pd.Series(list(zip(group[live].tolist(), label[live].tolist())), dtype=object)
        zone[live] = pd.factorize(pair)[0]
    missing = len(label) - best_hits
    if missing:
        warnings.append(f"{missing:,} of {len(label):,} entities not found in assets via '{best}': compared with their whole kind")
    return zone, best, best_hits, warnings


def _value_column(df: pd.DataFrame, found: Any, exclude: set[str | None]) -> str:
    if found.value:
        return found.value
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in _ROLE_NAMES["value"]:
        col = lower.get(name)
        if col and col not in exclude:
            present = df[col].notna()
            if present.any() and pd.to_numeric(df[col], errors="coerce").notna().sum() >= 0.8 * present.sum():
                return col
    skip = {c for c in exclude if c} | {c for c in (found.lat, found.lon) if c}
    numeric = [
        str(c)
        for c in df.columns
        if pd.api.types.is_numeric_dtype(df[c])
        and not pd.api.types.is_bool_dtype(df[c])
        and not pd.api.types.is_datetime64_any_dtype(df[c])
        and str(c) not in skip
        and not str(c).lower().endswith("_id")
    ]
    if len(numeric) == 1:
        return numeric[0]
    raise ToolFail(
        "no value column found",
        hint=f"Set value_field to the numeric reading column. Numeric columns: {numeric[:20] or 'none'}. "
        f"All columns: {list(map(str, df.columns))[:30]}",
    )


def _parse_checks(checks: Any) -> tuple[list[str], bool]:
    """(checks to run in a fixed order, whether 'rules' was asked for by name)."""
    if isinstance(checks, str):
        checks = [checks]
    items = [str(c).strip().lower() for c in (checks or ["auto"])]
    bad = sorted(set(items) - {"auto", *CHECKS})
    if bad:
        raise ToolFail(f"unknown check(s) {bad}", hint=f"Valid checks: {['auto', *CHECKS]}")
    want = set(CHECKS) if "auto" in items else set(items)
    return [c for c in CHECKS if c in want], "rules" in items


def _parse_rules(rules: Any) -> list[tuple[str, str]]:
    if isinstance(rules, str):
        rules = [rules]
    out: list[tuple[str, str]] = []
    for i, raw in enumerate(rules or []):
        text = str(raw).strip()
        body, arrow, name = text.rpartition("->")
        if not arrow:
            body, name = text, ""
        name = re.sub(r"[^A-Za-z0-9_]+", "_", name.strip()).strip("_").upper()[:32] or f"R{i + 1}"
        if not body.strip():
            raise ToolFail(f"rule {i + 1} has no expression", hint="Write 'expression -> NAME', e.g. 'value >= 0 -> NON_NEGATIVE'.")
        out.append((body.strip(), name))
    if len(out) > MAX_RULES:
        raise ToolFail(f"{len(out)} rules given; at most {MAX_RULES} per call", hint="Split the rules over several calls.")
    names = [n for _, n in out]
    if len(set(names)) != len(names):
        raise ToolFail("two rules share a name", hint=f"Give each rule its own name after '->'. Names: {names}")
    return out


def _policy(limits: Any) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any], dict[str, Any], list[str], str]:
    """The limits pack split into (per-kind limits, check cut-offs, quality labels, causes, default rules, pack label)."""
    if limits is not None and not isinstance(limits, (str, dict)):
        raise ToolFail("limits must be a pack name, a .json path or an object", hint="Example: limits={'kv': {'min': 12.5, 'max': 13.9, 'max_rate': 0.5}}")
    if isinstance(limits, str) and limits.lstrip()[:1] == "{":
        try:
            limits = json.loads(limits)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"limits looks like JSON but does not parse: {exc.msg}", hint="Example: limits={'kv': {'min': 12.5, 'max': 13.9}}") from exc
    chosen = pack("limits", limits)
    base = chosen if limits in (None, "", "default") else pack("limits", None)

    def part(key: str) -> dict[str, Any]:
        own = chosen.get(key)
        if own is not None and not isinstance(own, dict):
            raise ToolFail(f"limits['{key}'] must be an object", hint=f"Example: {{'{key}': {{...}}}}; see the _about text of the default limits pack.")
        return {**(base.get(key) or {}), **(own or {})}

    number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)  # noqa: E731
    kinds: dict[str, dict[str, Any]] = {}
    own_kinds = any(not str(key).startswith("_") for key in chosen)
    for key, spec in (chosen if own_kinds else base).items():
        if str(key).startswith("_"):
            continue
        if not isinstance(spec, dict):
            raise ToolFail(
                f"limits for '{key}' must be an object",
                hint='Example: {"kv": {"min": 12.5, "max": 13.9, "max_rate": 0.5}, "status": {"allowed": [0, 1]}}',
            )
        for field in ("min", "max", "max_rate"):
            if spec.get(field) is not None and not number(spec[field]):
                raise ToolFail(f"limits['{key}']['{field}'] must be a number", hint="Use numbers, e.g. {'min': 12.5, 'max': 13.9}.")
        if spec.get("min") is not None and spec.get("max") is not None and spec["min"] > spec["max"]:
            raise ToolFail(f"limits['{key}'] has min {spec['min']} above max {spec['max']}", hint="Swap them: min is the lowest plausible reading, max the highest.")
        if spec.get("max_rate") is not None and spec["max_rate"] <= 0:
            raise ToolFail(f"limits['{key}']['max_rate'] must be above 0", hint="max_rate is the largest plausible change per minute, e.g. 0.5; leave it out to use the statistical rate test.")
        legal = spec.get("allowed")
        if legal is not None and not (isinstance(legal, (list, tuple)) and all(number(v) for v in legal)):
            raise ToolFail(f"limits['{key}']['allowed'] must be a list of numbers", hint="Example: {'status': {'allowed': [0, 1]}}.")
        kinds[str(key).strip().lower()] = spec

    cuts = part("_checks")
    for name, low, whole, example in (
        ("stuck_min_samples", 2, True, 10),
        ("gap_cadences", 1, False, 3),
        ("peer_min_group", 2, True, 3),
        ("peer_min_run", 1, True, 3),
        ("shared_fraction", 0.01, False, 0.5),
        ("threshold_calibrated_n", 1, True, 30),
    ):
        value = cuts.get(name)
        if value is None:
            continue
        if not number(value) or value < low or (whole and value != int(value)) or (name == "shared_fraction" and value > 1):
            what = "a whole number" if whole else "a number"
            upper = " and at most 1" if name == "shared_fraction" else ""
            raise ToolFail(f"limits['_checks']['{name}']={value!r} is not valid", hint=f"Use {what} of at least {low}{upper}, e.g. {example}.")
    ignore = cuts.get("stuck_ignore_values")
    if ignore is not None and not (isinstance(ignore, (list, tuple)) and all(number(v) for v in ignore)):
        raise ToolFail("limits['_checks']['stuck_ignore_values'] must be a list of numbers", hint="Example: [0] (a de-energised circuit reads 0); [] to switch it off.")
    quality = part("_quality")
    for name in ("online", "missing"):
        if quality.get(name) is not None and not isinstance(quality[name], (list, tuple)):
            raise ToolFail(f"limits['_quality']['{name}'] must be a list of labels", hint="Example: {'_quality': {'online': ['ONLINE'], 'missing': ['COMM_LOST']}}.")
    default_rules = part("_rules").get("rules") or []
    if isinstance(default_rules, str):
        default_rules = [default_rules]
    if not (isinstance(default_rules, (list, tuple)) and all(isinstance(r, str) for r in default_rules)):
        raise ToolFail("limits['_rules']['rules'] must be a list of expressions", hint="Example: {'_rules': {'rules': ['status == 1 or amps < 5 -> OPEN_BREAKER_CARRIES_CURRENT']}}.")
    label = "default" if limits in (None, "", "default") or not own_kinds else ("inline" if isinstance(limits, dict) else str(limits))
    return kinds, cuts, quality, part("_causes"), list(default_rules), label


def _labels(df: pd.DataFrame, col: str, rows: np.ndarray) -> np.ndarray:
    """Each entity's label in `col`, stripped and lower-cased ('' where missing). CPU: strings."""
    values = df[col].to_numpy()[rows]
    missing = pd.isna(values)
    return np.array(["" if gone else str(v).strip().lower() for v, gone in zip(values, missing)], dtype=object)


def _limits_column(
    df: pd.DataFrame, kinds: dict[str, Any], kind_col: str | None, kind_of: np.ndarray, value_col: str, rows: np.ndarray, chosen: bool, skip: set[Any]
) -> str | None:
    """When none of the caller's limit keys is a kind value, the one other text column whose values they are; else ToolFail.

    Returns None when the keys already match (or there are none besides '*').
    """
    keys = sorted(k for k in kinds if k != "*")
    present = {str(v) for v in kind_of}
    if not keys or set(keys) & present:
        return None
    where = f"in column '{kind_col}'" if kind_col else f"(the table has no kind column, so the kind is the value column name '{value_col}')"
    if not chosen:
        cands = []
        for col in df.columns:
            if col in skip or col == kind_col or not (pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col])):
                continue
            if set(keys) & set(_labels(df, col, rows)):
                cands.append(str(col))
        if len(cands) == 1:
            return cands[0]
        if len(cands) > 1:
            where += f"; columns {cands[:5]} each hold some of them"
    shown = sorted(present - {""})[:8] or "it holds no values"
    raise ToolFail(
        f"limits keys {keys[:8]} match no kind value {where} ({shown})",
        hint="Key limits by those values, or set kind_field= to the column your keys come from.",
    )


def _noun(entity_col: str | None) -> str:
    base = re.sub(r"(_id|_name)$", "", (entity_col or "").lower())
    return f"{base}s" if base in _NOUNS else ("series" if not entity_col else "entities")


def _pivot(codes: np.ndarray, secs: np.ndarray, vals: np.ndarray, online: np.ndarray, n_entities: int) -> SimpleNamespace:
    """Long rows -> padded [entities x samples] tensors, each row in time order. Sorting runs on the compute device."""
    c = device.tensor(codes, dtype=None).to(torch.int64)
    t = device.tensor(secs)
    v = device.tensor(vals) + 0.0
    by_time = torch.argsort(t, stable=True)
    order = by_time[torch.argsort(c[by_time], stable=True)]
    c, t, v = c[order], t[order], v[order]
    n_dup = 0
    if c.numel() > 1:
        dup = torch.zeros_like(c, dtype=torch.bool)
        dup[:-1] = (c[1:] == c[:-1]) & (t[1:] == t[:-1])
        n_dup = int(dup.sum())
        if n_dup:
            keep = ~dup
            c, t, v, order = c[keep], t[keep], v[keep], order[keep]
    n = torch.bincount(c, minlength=n_entities)
    start = torch.cumsum(n, 0) - n
    pos = torch.arange(c.numel(), device=c.device) - start[c]
    length = int(n.max())
    cells = n_entities * length
    budget = int(device.free_bytes() * 0.6 // 120)
    if cells > budget:
        raise ToolFail(
            f"series too large or too uneven for one pass: {n_entities:,} entities x {length:,} samples",
            hint="Narrow the time range or the entities with query_data, or run long and short series in separate calls.",
        )
    dev = c.device
    X = torch.full((n_entities, length), NAN, dtype=device.F64, device=dev)
    T = torch.full((n_entities, length), NAN, dtype=device.F64, device=dev)
    R = torch.full((n_entities, length), -1, dtype=torch.int64, device=dev)
    ONL = torch.ones((n_entities, length), dtype=torch.bool, device=dev)
    X[c, pos], T[c, pos], R[c, pos] = v, t, order
    ONL[c, pos] = device.tensor(online, dtype=None)[order]
    M = torch.arange(length, device=dev)[None, :] < n[:, None]
    return SimpleNamespace(X=X, T=T, R=R, M=M, n=n, online=ONL, E=n_entities, L=length, n_dup=n_dup, n_samples=int(c.numel()))


def _derive(S: SimpleNamespace, window: int, group: np.ndarray, zone: np.ndarray | None = None) -> None:
    """Cadence, time bins, the local baseline, value resolution and the peer-group alignment keys.

    `group` is each entity's peer group (-1: none); `zone`, when given, its (kind, zone) subgroup (-1: none).
    """
    X, T, M, E, L = S.X, S.T, S.M, S.E, S.L
    dev = X.device
    if L > 1:
        S.dT = T[:, 1:] - T[:, :-1]
        S.cad = _nanmedian(S.dT)
    else:
        S.dT = torch.empty((E, 0), dtype=device.F64, device=dev)
        S.cad = torch.full((E,), NAN, dtype=device.F64, device=dev)
    finite = S.cad[torch.isfinite(S.cad)]
    S.cadence = float(_nanmedian(finite[None, :])[0]) if finite.numel() else None
    S.t_start = float(T[M].min())
    S.t_end = float(T[M].max())

    S.same = torch.zeros_like(M)
    if L > 1:
        S.same[:, 1:] = X[:, 1:] == X[:, :-1]
    S.has_prev = M.clone()
    S.has_prev[:, 0] = False
    S.n_distinct = (S.has_prev & ~S.same).sum(1) + (S.n > 0).to(torch.int64)

    ordered, _ = torch.sort(X, dim=1)
    top = torch.nan_to_num(X.abs(), nan=0.0).amax(1, keepdim=True)
    gap = ordered[:, 1:] - ordered[:, :-1] if L > 1 else torch.empty((E, 0), dtype=device.F64, device=dev)
    S.tol = 1e-9 * top.squeeze(1)
    distinct = gap > S.tol[:, None]
    S.q = torch.nan_to_num(_nanmedian(torch.where(distinct, gap, torch.full_like(gap, NAN))), nan=0.0) if L > 1 else torch.zeros(E, dtype=device.F64, device=dev)
    first = torch.ones_like(M)
    if L > 1:
        first[:, 1:] = distinct
    size, _ = _runs(first & M, M)
    S.collide = size.to(device.F64).sum(1) / (S.n.clamp(min=1).to(device.F64) ** 2)

    median = _rolling_robust(X, min(SHORT, window), S.n)[0]
    line = _local_line(X, T, median)
    fallback = torch.where((X - line).abs() < (X - median).abs(), line, median)
    S.base, S.middle = torch.empty_like(X), torch.empty_like(X)
    S.pair_far, S.pair_at = torch.zeros_like(X), torch.empty_like(X)
    step = device.row_chunk(max(1, L) * 120)
    for a in range(0, E, step):
        closest, middle, pair_far, pair_at = _neighbour_views(X[a : a + step], T[a : a + step], line[a : a + step])
        S.base[a : a + step] = torch.where(torch.isfinite(closest), closest, fallback[a : a + step])
        S.middle[a : a + step] = torch.where(torch.isfinite(middle), middle, fallback[a : a + step])
        S.pair_far[a : a + step], S.pair_at[a : a + step] = pair_far, pair_at
    S.line = line
    before, after = _shift(X, -1), _shift(X, 1)
    S.between = (X >= torch.minimum(before, after)) & (X <= torch.maximum(before, after))
    S.window = window

    g = device.tensor(group, dtype=None).to(torch.int64)
    z = device.tensor(zone, dtype=None).to(torch.int64) if zone is not None else None
    n_groups = int(g.max()) + 1 if g.numel() and int(g.max()) >= 0 else 0
    n_zones = int(z.max()) + 1 if z is not None and z.numel() and int(z.max()) >= 0 else 0
    width = S.cadence or 1.0
    span = S.t_end - S.t_start
    while max(n_groups, n_zones, 1) * (span / width + 2) > _MAX_BINS:
        width *= 2
    S.bins = torch.nan_to_num(torch.floor((T - S.t_start) / width + 0.5), nan=0.0).to(torch.int64)
    S.n_bins = int(S.bins.max()) + 1
    S.__dict__.update(vars(_segments(S, g)))
    S.zone = _segments(S, z) if n_zones else None


def _segments(S: SimpleNamespace, g: torch.Tensor) -> SimpleNamespace:
    """Alignment keys for one grouping of the entities (-1 = in no group): segment = (group, time bin)."""
    n_groups = int(g.max()) + 1 if g.numel() and int(g.max()) >= 0 else 0
    pe, pj = torch.nonzero(S.M & (g[:, None] >= 0), as_tuple=True)
    pkey = g[pe] * S.n_bins + S.bins[pe, pj]
    n_seg = max(n_groups, 1) * S.n_bins
    return SimpleNamespace(
        group=g, n_groups=n_groups, group_size=torch.bincount(g[g >= 0], minlength=max(n_groups, 1)),
        pe=pe, pj=pj, pkey=pkey, n_seg=n_seg, present=torch.bincount(pkey, minlength=n_seg),
    )


def _check_spike(S: SimpleNamespace) -> tuple[Any, str | None]:
    if int(S.n.max()) < _MIN_WINDOW:
        return None, f"needs {_MIN_WINDOW}+ samples per entity"
    single = torch.where(S.between, torch.zeros_like(S.X), (S.X - S.base).abs())
    z_resid = torch.maximum(single, S.pair_far)
    S.base = torch.where(S.pair_far > single, S.pair_at, S.base)
    resid = S.X - S.middle
    size = resid.abs()
    m, _, _, S.count = _rolling_robust(size, S.window, S.n)
    local = 1.4826 * m
    zero = S.M & ~(m > S.tol[:, None])
    if bool(zero.any()):
        moved = torch.where(size > S.tol[:, None], size, torch.full_like(size, NAN))
        local = torch.where(zero, 1.4826 * torch.nan_to_num(_rolling_robust(moved, S.window, S.n)[0], nan=0.0), local)
    typical = torch.nan_to_num(1.4826 * _nanmedian(torch.where(resid != 0, size, torch.full_like(resid, NAN))), nan=0.0)
    local = torch.where(S.count < max(_MIN_WINDOW, S.window // 2), torch.zeros_like(local), local)
    scale = torch.maximum(torch.nan_to_num(local, nan=0.0), torch.maximum(typical, S.q)[:, None])
    z = z_resid / scale
    cut = _cut(S, S.n_distinct, cap=100.0)[:, None]
    score = _clean_score(torch.where(S.M & (S.count >= _MIN_WINDOW) & (scale > 0), z / cut, torch.zeros_like(z)))
    return (score > 1, score), None


def _check_rate(S: SimpleNamespace, max_rate: torch.Tensor, window: int) -> tuple[Any, str | None]:
    S.rate_suppressed = 0
    if S.L < 2:
        return None, "needs 2+ samples per entity"
    rate = (S.X[:, 1:] - S.X[:, :-1]) / (S.dT / 60.0).clamp(min=1.0)
    live = torch.where(rate != 0, rate, torch.full_like(rate, NAN))
    med = _nanmedian(live)
    dev = (live - med[:, None]).abs()
    mad = _nanmedian(dev)
    overall = torch.where(mad > S.tol, 1.4826 * mad, 1.2533 * torch.nanmean(dev, dim=1))
    _, near_mad, _, near_n = _rolling_robust(live, window, (S.n - 1).clamp(min=0))
    nearby = torch.where(near_n >= _MIN_WINDOW, 1.4826 * torch.nan_to_num(near_mad, nan=0.0), torch.zeros_like(near_mad))
    floor = S.q / (S.cad / 60.0).clamp(min=1.0)
    scale = torch.maximum(nearby, torch.maximum(overall, floor)[:, None])
    n_live = (~torch.isnan(live)).sum(1)
    enough = n_live >= _MIN_WINDOW + 1
    cut = _cut(S, n_live)
    by_z = torch.where(enough[:, None] & (scale > 0), dev / scale / cut[:, None], torch.zeros_like(dev))
    by_limit = rate.abs() / max_rate[:, None]
    inside = torch.isfinite(max_rate) & enough & (max_rate < S.thr * overall)
    limited = torch.isfinite(max_rate) & ~inside
    score = torch.zeros_like(S.X)
    score[:, 1:] = _clean_score(torch.where(limited[:, None], by_limit, by_z))
    present = S.M[:, 1:]
    hidden = limited[:, None] & present & (_clean_score(by_z) > 1) & ~(_clean_score(by_limit) > 1)
    S.rate_suppressed = int(hidden.sum())
    notes = []
    n_inside = int(inside.sum())
    if n_inside:
        notes.append(f"max_rate is inside the normal variation of {n_inside} entities: statistical test used")
    if S.rate_suppressed:
        notes.append(
            f"max_rate removed {S.rate_suppressed:,} statistical RATE flags on {int(hidden.any(1).sum()):,} entities "
            "(the per-minute limit is looser than the data's own variation)"
        )
    return (S.M & (score > 1), score), "; ".join(notes) or None


def _check_range(S: SimpleNamespace, lo: torch.Tensor, hi: torch.Tensor, allowed: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[Any, str | None]:
    X = S.X
    excess = torch.maximum(torch.nan_to_num(lo[:, None] - X, nan=0.0), torch.nan_to_num(X - hi[:, None], nan=0.0)).clamp(min=0)
    span = hi - lo
    ref = torch.where(
        torch.isfinite(span) & (span > 0),
        span,
        torch.maximum(torch.nan_to_num(lo.abs(), nan=0.0), torch.nan_to_num(hi.abs(), nan=0.0)).clamp(min=1.0),
    )
    score = torch.where(excess > 0, 1 + excess / ref[:, None], torch.zeros_like(X))
    for rows, legal in allowed:
        dist = (X[rows].unsqueeze(-1) - legal).abs().amin(-1)
        tol = 1e-9 * max(1.0, float(legal.abs().max()))
        width = max(float(legal.max() - legal.min()), 1.0)
        score[rows] = torch.maximum(score[rows], torch.where(dist > tol, 1 + dist / width, torch.zeros_like(dist)))
    score = _clean_score(score)
    return (S.M & (score > 0), score), None


def _check_gap(S: SimpleNamespace, cadences: float) -> tuple[Any, str | None]:
    if S.L < 2:
        return None, "needs 2+ samples per entity"
    jitter = _nanmedian((S.dT - S.cad[:, None]).abs())
    regular = (S.n >= _MIN_WINDOW) & (jitter <= 0.25 * S.cad)
    if not bool(regular.any()):
        return None, "no entity reports at a regular cadence"
    limit = cadences * S.cad
    score = torch.zeros_like(S.X)
    score[:, :-1] = torch.nan_to_num(S.dT / limit[:, None], nan=0.0)
    last = (S.n - 1).clamp(min=0)
    rows = torch.arange(S.E, device=S.X.device)
    trailing = torch.nan_to_num((S.t_end - S.T[rows, last]) / limit, nan=0.0)
    score[rows, last] = torch.maximum(score[rows, last], trailing)
    score = _clean_score(torch.where(regular[:, None], score, torch.zeros_like(score)))
    skipped = int((~regular).sum())
    return (S.M & (score > 1), score), (f"{skipped} of {S.E} entities have no regular cadence" if skipped else None)


def _peer_groups(S: SimpleNamespace, min_group: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per entity: whether it is compared within its zone subgroup (big enough) rather than its whole kind, and the size of the group used."""
    kind_size = torch.where(S.group >= 0, S.group_size[S.group.clamp(min=0)], torch.zeros_like(S.group))
    if S.zone is None:
        return torch.zeros_like(S.group, dtype=torch.bool), kind_size
    zone_size = torch.where(S.zone.group >= 0, S.zone.group_size[S.zone.group.clamp(min=0)], torch.zeros_like(S.zone.group))
    use = zone_size >= min_group
    return use, torch.where(use, zone_size, kind_size)


def _check_peer(S: SimpleNamespace, min_group: int, window: int, min_run: int = 1, exclude: torch.Tensor | None = None) -> tuple[Any, str | None]:
    """Readings that are not where the entity's peers put them, kept only where that persists for `min_run` samples.

    `exclude` marks samples the stuck and replay checks flagged: they never shape a consensus or the entity's own
    fit (a frozen or replayed span would otherwise drag its peers' median and its own line), but they are still judged.
    """
    if S.pe.numel() == 0 or int(S.group_size.max()) < min_group:
        return None, f"no peer group of {min_group}+ entities"
    X = S.X
    clean = S.M if exclude is None else S.M & ~exclude
    def standard(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        xm = torch.where(mask, X, torch.full_like(X, NAN))
        mean = torch.nanmean(xm, dim=1, keepdim=True)
        return mean, torch.sqrt(torch.nanmean((xm - mean) ** 2, dim=1, keepdim=True))

    mean, sd = standard(S.M)
    if exclude is not None:
        mean_c, sd_c = standard(clean)
        own = (clean.sum(1, keepdim=True) >= 2 * _MIN_WINDOW) & torch.isfinite(sd_c)
        mean, sd = torch.where(own, mean_c, mean), torch.where(own, sd_c, sd)
    U = torch.where(sd > 0, (X - mean) / sd.clamp(min=1e-300), torch.zeros_like(X))

    def consensus_of(seg: SimpleNamespace) -> torch.Tensor:
        centre, others = _others_median(U[seg.pe, seg.pj], seg.pkey, seg.n_seg, clean[seg.pe, seg.pj])
        out = torch.full_like(X, NAN)
        out[seg.pe, seg.pj] = torch.where(others >= min_group - 1, centre, torch.full_like(centre, NAN))
        return out

    use_zone, size = _peer_groups(S, min_group)
    consensus = consensus_of(S)
    if bool(use_zone.any()):
        consensus = torch.where(use_zone[:, None], consensus_of(S.zone), consensus)
    valid = S.M & torch.isfinite(consensus)
    fit = valid & clean
    enough = fit.sum(1) >= 2 * _MIN_WINDOW
    resid, overall = _robust_line(X, consensus, valid, S.q, fit=fit)
    if bool((fit != valid).any()):
        overall = torch.maximum(overall, _robust_line(X, consensus, valid, S.q)[1])
    nearby = torch.zeros_like(X)
    if S.L > 1:
        steady = torch.where(clean, resid, torch.full_like(resid, NAN))
        _, step_mad, _, step_n = _rolling_robust(steady[:, 1:] - steady[:, :-1], window, (S.n - 1).clamp(min=0))
        nearby[:, 1:] = torch.where(step_n >= _MIN_WINDOW, 1.4826 / math.sqrt(2.0) * torch.nan_to_num(step_mad, nan=0.0), torch.zeros_like(step_mad))
        nearby[:, 0] = nearby[:, 1]
    scale = torch.maximum(nearby, overall[:, None])
    cut = _cut(S, torch.minimum(valid.sum(1), S.n_distinct))[:, None]
    z = torch.where(valid & enough[:, None] & (scale > 0), resid.abs() / scale.clamp(min=1e-300) / cut, torch.zeros_like(X))
    score = _clean_score(z)
    flag = S.M & (score > 1)
    if min_run > 1:
        begin = flag.clone()
        begin[:, 1:] &= ~flag[:, :-1]
        length, _ = _runs(begin, flag)
        flag &= length >= min_run
    small = int((size < min_group).sum())
    return (flag, torch.where(flag, score, torch.zeros_like(score))), (f"{small} of {S.E} entities have fewer than {min_group} peers" if small else None)


def _check_stuck(S: SimpleNamespace, min_run: int, ignore: list[float], peer: Any = None) -> tuple[Any, str | None]:
    """Flat runs that are too long to be chance. `peer` is the peer check's (flag, score), or None when it could not run."""
    if S.L < min_run:
        return None, f"needs {min_run}+ samples per entity"
    X, M = S.X, S.M
    length, rid = _runs(M & ~S.same, M)
    n_runs = S.E * S.L
    flat_rid = rid[M]
    not_online = torch.bincount(flat_rid, weights=(~S.online)[M].to(device.F64), minlength=n_runs)
    changed = S.has_prev & ~S.same
    p_peer = torch.full_like(X, NAN)
    if S.pe.numel():
        had = S.has_prev[S.pe, S.pj].to(device.F64)
        chg = changed[S.pe, S.pj].to(device.F64)
        others = torch.bincount(S.pkey, weights=had, minlength=S.n_seg)[S.pkey] - had
        others_changed = torch.bincount(S.pkey, weights=chg, minlength=S.n_seg)[S.pkey] - chg
        p_peer[S.pe, S.pj] = torch.where(others >= 2, others_changed / others.clamp(min=1), torch.full_like(others, NAN))
    known = torch.isfinite(p_peer)
    p_known = torch.nan_to_num(p_peer, nan=0.0)
    p_sum = torch.bincount(flat_rid, weights=p_known[M], minlength=n_runs)
    p_cnt = torch.bincount(flat_rid, weights=known[M].to(device.F64), minlength=n_runs)
    steps = (length - 1).clamp(min=0).to(device.F64)
    own_changes = changed.sum(1, keepdim=True).to(device.F64)
    own_steps = (S.has_prev.sum(1, keepdim=True).to(device.F64) - steps).clamp(min=0)
    own_rate = own_changes / own_steps.clamp(min=1)
    peer_out_cnt = known.sum(1, keepdim=True).to(device.F64) - p_cnt[rid]
    peer_out = (p_known.sum(1, keepdim=True) - p_sum[rid]) / peer_out_cnt.clamp(min=1)
    judged = (own_steps >= min_run) & (peer_out_cnt >= min_run) & (peer_out > 0)
    habit = torch.where(judged, (own_rate / peer_out.clamp(min=1e-300)).clamp(max=1.0), torch.ones_like(own_rate))
    p_run = torch.where(p_cnt[rid] > 0, habit * p_sum[rid] / p_cnt[rid].clamp(min=1), own_rate.clamp(max=1.0))
    log_chance = steps * torch.log1p(-p_run.clamp(min=0.0, max=1.0))
    rare = log_chance <= math.log(S.p_tail)
    legit = torch.zeros_like(M)
    if ignore:
        legit = torch.isin(X, torch.tensor(ignore, dtype=device.F64, device=X.device))
    flag = M & (length >= min_run) & (not_online[rid] == 0) & rare & ~legit
    change = torch.full_like(X, NAN)
    if S.L > 1:
        change[:, 1:] = torch.where(changed[:, 1:], (X[:, 1:] - X[:, :-1]).abs(), torch.full_like(X[:, 1:], NAN))
    coarse = (S.q > S.tol) & (_nanmedian(change) <= 1.5 * S.q)
    backed = torch.zeros_like(M)
    if peer is not None:
        backed = (torch.bincount(flat_rid, weights=peer[0][M].to(device.F64), minlength=n_runs) > 0)[rid]
    held = flag & coarse[:, None] & ~backed
    flag = flag & ~held
    score = _clean_score(torch.where(flag, length.to(device.F64) / min_run, torch.zeros_like(X)))
    n_held = int(held.any(1).sum())
    note = f"{n_held} entities read in coarse steps: their flat runs count as stuck only where peers disagree" if n_held else None
    return (flag, score), note


def _check_replay(S: SimpleNamespace, width: int) -> tuple[Any, str | None]:
    X, M, E, L = S.X, S.M, S.E, S.L
    dev = X.device
    if L < 2 * width:
        return None, f"needs {2 * width}+ samples per entity (2 x replay_window)"
    n_win = L - width + 1
    raw = torch.where(M, X, torch.zeros_like(X)).view(torch.int64)
    parts = []
    for base, mod, shift in ((_B1, _P1, 0), (_B2, _P2, 29)):
        code = torch.remainder(raw ^ (raw >> shift) if shift else raw, mod)
        pw = _powers(base, L, mod, dev)
        prefix = torch.nn.functional.pad(torch.cumsum(code * pw[None, :] % mod, 1), (1, 0))
        win = torch.remainder(prefix[:, width:] - prefix[:, :-width], mod)
        parts.append(win * pw[:n_win].flip(0)[None, :] % mod)
    key = parts[0] * (1 << 31) + parts[1]
    col = torch.arange(n_win, device=dev)[None, :]
    changes = torch.cumsum((S.has_prev & ~S.same).to(torch.int64), 1)
    varied = (changes[:, width - 1 :] - changes[:, :n_win]) >= math.ceil((width - 1) / 2)
    nf = S.n.clamp(min=1).to(device.F64)
    chance = 2 * torch.log(nf) - math.log(2.0) + width * torch.log(S.collide.clamp(min=1e-300))
    able = (S.n >= 2 * width) & (chance < math.log(0.01))
    valid = (col + width <= S.n[:, None]) & varied & able[:, None]
    key = torch.where(valid, key, -(col + 1).expand(E, n_win))
    ordered, idx = torch.sort(key, dim=1, stable=True)
    again = torch.zeros_like(valid)
    again[:, 1:] = ordered[:, 1:] == ordered[:, :-1]
    source = torch.zeros_like(idx)
    source[:, 1:] = idx[:, :-1]
    cyclic = (again & (idx - source < width)).sum(1) > 0.1 * valid.sum(1)
    able &= ~cyclic
    repeat = again & (idx - source >= width) & able[:, None]
    er, sr = torch.nonzero(repeat, as_tuple=True)
    cover = torch.zeros((E, L + 1), dtype=torch.int64, device=dev)
    if er.numel():
        j, j0 = idx[er, sr], source[er, sr]
        exact = torch.ones_like(er, dtype=torch.bool)
        offs = torch.arange(width, device=dev)[None, :]
        step = device.row_chunk(width * 4)
        for a in range(0, int(er.numel()), step):
            e, b, b0 = er[a : a + step, None], j[a : a + step, None], j0[a : a + step, None]
            exact[a : a + step] = (X[e, b + offs] == X[e, b0 + offs]).all(1)
        er, j = er[exact], j[exact]
        one = torch.ones_like(er)
        cover.index_put_((er, j), one, accumulate=True)
        cover.index_put_((er, j + width), -one, accumulate=True)
    covered = torch.cumsum(cover, 1)[:, :L] > 0
    begin = covered.clone()
    begin[:, 1:] &= ~covered[:, :-1]
    length, _ = _runs(begin, covered)
    score = _clean_score(length.to(device.F64) / width)
    unable = int((~able).sum())
    return (covered, score), (f"{unable} of {E} entities are too short, too coarsely quantised or periodic" if unable else None)


def _wide_view(S: SimpleNamespace, site: np.ndarray, kind: np.ndarray) -> SimpleNamespace | None:
    """One row per (site, time bin) with a column per kind, so a rule can relate the points of one asset.

    `site` and `kind` are per-entity labels (None where missing). Returns None when the table has nothing to
    relate: fewer than two kinds, no site key, or several points of one kind on a site (the pairing would be a guess).
    """
    s_code, _ = pd.factorize(site)
    k_code, k_labels = pd.factorize(kind)
    usable = (s_code >= 0) & (k_code >= 0)
    n_kind = len(k_labels)
    if n_kind < 2 or not usable.any() or len(np.unique(s_code[usable] * n_kind + k_code[usable])) < int(usable.sum()):
        return None
    dev = S.X.device
    s_t = device.tensor(np.where(usable, s_code, -1), dtype=None).to(torch.int64)
    k_t = device.tensor(np.where(usable, k_code, 0), dtype=None).to(torch.int64)
    ee, jj = torch.nonzero(S.M & (s_t[:, None] >= 0), as_tuple=True)
    _, row = torch.unique(s_t[ee] * S.n_bins + S.bins[ee, jj], return_inverse=True)
    n_rows = int(row.max()) + 1 if row.numel() else 0
    cell = torch.full((n_rows * n_kind,), -1, dtype=torch.int64, device=dev)
    cell.scatter_reduce_(0, row * n_kind + k_t[ee], ee * S.L + jj, reduce="amax", include_self=True)
    cell = cell.view(n_rows, n_kind)
    values = torch.where(cell >= 0, S.X.reshape(-1)[cell.clamp(min=0)], torch.full(cell.shape, NAN, dtype=device.F64, device=dev))
    labels = [str(v) for v in k_labels]
    return SimpleNamespace(frame=pd.DataFrame(device.numpy(values), columns=labels), cell=cell, column={v: i for i, v in enumerate(labels)})


def _check_rules(
    S: SimpleNamespace, df: pd.DataFrame, rules: list[tuple[str, str]], rows_idx: np.ndarray, wide: SimpleNamespace | None, strict: bool
) -> tuple[list[torch.Tensor], list[tuple[str, str]], list[str], bool]:
    """One flag grid per rule that could be evaluated: True where an expression that must hold is broken.

    A rule over the table's columns is checked row by row. A rule over kind names (status, amps ...) is checked
    across the points of one site at the same time, and every reading it names is flagged: the rule shows that
    they contradict each other, not which one is wrong. With `strict` a rule that cannot be evaluated fails;
    otherwise (the pack's default rules) it is skipped. Returns (grids, rules run, notes, any rule ran across kinds).
    """
    dev = S.X.device
    notes: list[str] = []
    at = torch.full((len(df),), -1, dtype=torch.int64, device=dev)
    valid = S.R >= 0
    at[device.tensor(rows_idx, dtype=None)[S.R[valid]]] = torch.arange(S.E * S.L, device=dev).view(S.E, S.L)[valid]
    grids, ran, crossed = [], [], False
    for text, name in rules:
        flag = torch.zeros(S.E * S.L, dtype=torch.bool, device=dev)
        try:
            across = [c for c in (expr.columns_in(text, wide.frame) if wide is not None else []) if c not in df.columns]
            if across and expr.columns_in(text, df):
                raise ToolFail(
                    f"rule {name} mixes table columns {expr.columns_in(text, df)} with kind names {across}",
                    hint="Use table columns only (checked row by row) or kind names only (checked across the points of one asset).",
                )
            if across:
                frame = wide.frame
                cols = expr.columns_in(text, frame)
                holds = device.tensor(expr.mask(text, frame), dtype=None)
                known = device.tensor(frame[cols].notna().all(axis=1).to_numpy(), dtype=None)
                rows = torch.nonzero(~holds & known, as_tuple=True)[0]
                for col in cols:
                    flag[wide.cell[rows, wide.column[col]]] = True
                crossed = True
            else:
                holds = device.tensor(expr.mask(text, df), dtype=None)
                known = np.ones(len(df), dtype=bool)
                for col in expr.columns_in(text, df):
                    known &= df[col].notna().to_numpy()
                n_unknown = int((~known[rows_idx]).sum())
                if n_unknown:
                    notes.append(f"rule {name}: {n_unknown} rows not evaluated (missing fields)")
                flag[at[~holds & device.tensor(known, dtype=None) & (at >= 0)]] = True
        except ToolFail as exc:
            if not strict:
                continue
            if "unknown name" in exc.error:
                extra = (
                    f"Kind names usable across the points of one asset: {list(wide.column)}."
                    if wide is not None
                    else "Rules over kind names need a kind column, an asset column several points share, and one point per kind per asset."
                )
                exc.hint = f"{exc.hint or ''} {extra}".strip()
            raise
        grids.append(flag.view(S.E, S.L))
        ran.append((text, name))
    return grids, ran, notes, crossed


def _shared_with_peers(S: SimpleNamespace, value_flag: torch.Tensor, weight: torch.Tensor, fraction: float, seg: SimpleNamespace | None = None) -> torch.Tensor:
    """Per entity: the summed `weight` of its value flags that most of its group (`seg`, default the peer group) shows too, within one time bin either side."""
    seg = S if seg is None else seg
    near = value_flag.clone()
    if S.L > 1:
        near[:, 1:] |= value_flag[:, :-1]
        near[:, :-1] |= value_flag[:, 1:]
    near &= S.M
    out = torch.zeros(S.E, dtype=device.F64, device=S.X.device)
    if not seg.pe.numel():
        return out
    n_near = torch.bincount(seg.pkey, weights=near[seg.pe, seg.pj].to(device.F64), minlength=seg.n_seg)
    others = n_near[seg.pkey] - 1
    peers = (seg.present[seg.pkey] - 1).to(device.F64)
    shared = value_flag[seg.pe, seg.pj] & (peers >= 2) & (others >= fraction * peers)
    return out.index_add_(0, seg.pe, shared.to(device.F64) * weight[seg.pe, seg.pj])


def _onset(S: SimpleNamespace, flagged: torch.Tensor, score: torch.Tensor) -> torch.Tensor:
    """Per entity: when its first strong run of consecutive flagged samples starts (inf when unflagged).

    A run is strong when it scores at least half as high as the entity's highest-scoring run. A stray marginal
    flag does not date the event (a frozen span is dated by where it froze), while a drop and its recovery,
    scoring alike, are dated by the drop.
    """
    begin = flagged.clone()
    begin[:, 1:] &= ~flagged[:, :-1]
    _, rid = _runs(begin, flagged)
    best_of_run = torch.zeros(S.E * S.L, dtype=device.F64, device=S.X.device)
    best_of_run.scatter_reduce_(0, rid[flagged], score[flagged], reduce="amax", include_self=True)
    run_score = torch.where(flagged, best_of_run[rid], torch.full_like(score, -1.0))
    top = run_score.amax(1, keepdim=True)
    starts = begin & (run_score >= 0.5 * top)
    return torch.where(starts, S.T, torch.full_like(S.T, float("inf"))).amin(1)


def _cause_ranking(reason_sets: list[tuple[str, ...]], physical: bool, table: dict[str, Any]) -> list[str]:
    """Ranked candidate causes for a set of reason codes (positional votes from the limits pack)."""
    votes = {c: 0.0 for c in CAUSES}
    for code in reason_sets:
        key = "RULE" if code.startswith("RULE:") else code
        if physical and (key in VALUE_CODES or key == "PEER_DISAGREE"):
            key = "SHARED"
        weight = 2.0 if key in INTEGRITY_CODES or key == "RULE" else 1.0
        for rank, cause in enumerate(table.get(key) or []):
            if cause in votes:
                votes[cause] += weight * (3 - min(rank, 2))
    ranked = sorted((c for c in CAUSES if votes[c] > 0), key=lambda c: (-votes[c], CAUSES.index(c)))
    if physical:
        ranked = ["real event or switching"] + [c for c in ranked if c != "real event or switching"]
    return ranked[:2]


def _common_paths(df: pd.DataFrame, path_cols: list[str], first_rows: np.ndarray, integrity: np.ndarray) -> tuple[list[dict[str, Any]], int]:
    """How concentrated the data-integrity entities are behind each value of each path column."""
    out: list[dict[str, Any]] = []
    tested = 0
    n_bad = int(integrity.sum())
    for col in path_cols:
        codes, labels = pd.factorize(df[col].to_numpy()[first_rows])
        known = codes >= 0
        if not known.any():
            continue
        c = device.tensor(codes[known], dtype=None).to(torch.int64)
        total = device.numpy(torch.bincount(c, minlength=len(labels)))
        hit = device.numpy(torch.bincount(c, weights=device.tensor(integrity[known].astype(np.float64)), minlength=len(labels)))
        hit = np.rint(hit).astype(np.int64)
        tested += len(labels)
        p = stats.hypergeom.sf(hit - 1, int(known.sum()), int(integrity[known].sum()), total)
        informative = (hit >= 2) & (total < int(known.sum()))
        for i in np.flatnonzero(informative):
            out.append(
                {
                    "path": f"{col}={labels[i]}",
                    "flagged": int(hit[i]),
                    "total": int(total[i]),
                    "share_of_flagged": sig(hit[i] / n_bad, 3),
                    "share_of_path": sig(hit[i] / total[i], 3),
                    "p": float(p[i]),
                }
            )
    out.sort(key=lambda r: (r["p"], -r["flagged"], r["path"]))
    return out, tested


@tool
def detect_anomalies(
    data: Annotated[
        str | list[dict[str, Any]],
        Field(description='Sensor readings, long format: one row per entity per time.'),
    ],
    value_field: Annotated[str | None, Field(description='Reading column.')] = None,
    time_field: Annotated[str | None, Field(description='Sample time column.')] = None,
    entity_field: Annotated[
        str | None,
        Field(description='Series column. Default: the finest-grained entity column.'),
    ] = None,
    checks: Annotated[
        list[Check],
        Field(description="Checks to run, e.g. ['replay', 'stuck']; auto = all the data supports (`skipped` and `partial` name those that could not run or not cover every entity)."),
    ] = ["auto"],
    kind_field: Annotated[
        str | None,
        Field(description='Column naming what each series measures; limits are keyed by its values.'),
    ] = None,
    peer_field: Annotated[
        str | None,
        Field(description='Column grouping comparable entities. Default: the kind column, split by a zone column (zone, pressure_zone, dma, feeder_id ...) where zones are big enough.'),
    ] = None,
    assets: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Asset tree (asset_id, parent_id) for peer groups when no usable zone: each series is compared with same-kind series under the nearest parent holding 3 or more.'),
    ] = None,
    path_fields: Annotated[
        list[str] | None,
        Field(description='Data-path columns tested for a shared path. Default: rtu_id, gateway_id, collector_id.'),
    ] = None,
    rules: Annotated[
        list[str] | None,
        Field(description="Expressions that must hold, optionally 'expr -> NAME', over columns (row by row) or lower-case kind names (one asset's points at one time), e.g. ['status == 1 or amps < 5 -> OPEN_BREAKER_CARRIES_CURRENT']. Default: the limits pack's rules."),
    ] = None,
    limits: Annotated[
        str | dict[str, Any] | None,
        Field(description="Limits pack, or inline per kind (case-insensitive), e.g. {'kv': {'min': 12.5, 'max': 13.9, 'max_rate': 0.5}} ('*' = other kinds; max_rate per minute); inline kinds replace the built-in assumed limits."),
    ] = None,
    threshold: Annotated[
        float,
        Field(description='Robust z cut-off for spike, rate and peer; raised on larger tables (threshold_used) and widened for short series, so chance flags stay rare.', gt=0),
    ] = 3.5,
    window: Annotated[int, Field(description='Rolling window in samples for the spike check.', ge=5, le=500)] = 30,
    replay_window: Annotated[
        int, Field(description='Consecutive samples that must repeat exactly to count as a replay.', ge=4, le=500)
    ] = 20,
    as_of: Annotated[str | None, Field(description='Use only readings known by this time.')] = None,
    level: Annotated[
        Literal["entity", "point"],
        Field(description='entity: one row per flagged series; point: one row per flagged reading (entity, time, value, expected baseline, score, reasons).'),
    ] = "entity",
    top_k: Annotated[int, Field(description='Rows to return.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the flagged readings.')] = None,
) -> dict[str, Any]:
    """Find physically or statistically inconsistent readings in sensor time series (long format: entity, time,
    value): spikes, rate jumps, stuck or replayed values, gaps, out-of-range, peer disagreement, broken rules.

    Returns flagged entities with reason codes, score (multiples of the cut-off), class (data_integrity, physical,
    unknown), ranked candidate causes and any shared data path. Reports inconsistency, never attributes an attack.
    Not for ordering events across tables (use build_timeline).
    """
    want, rules_named = _parse_checks(checks)
    user_rules = _parse_rules(rules)
    if not (isinstance(threshold, (int, float)) and not isinstance(threshold, bool) and 0 < threshold < math.inf):
        raise ToolFail("threshold must be a positive number", hint="Use threshold=3.5; lower flags more, higher flags less.")
    if not 5 <= int(window) <= 500:
        raise ToolFail(f"window={window} is out of range", hint="Use a window of 5 to 500 samples, e.g. window=30.")
    if not 4 <= int(replay_window) <= 500:
        raise ToolFail(f"replay_window={replay_window} is out of range", hint="Use 4 to 500 samples, e.g. replay_window=20.")
    if level not in ("entity", "point"):
        raise ToolFail(f"level='{level}' is not valid", hint="Use level='entity' or level='point'.")
    top_k = max(1, min(int(top_k), 50))
    window, replay_window = int(window), int(replay_window)
    kind_limits, cuts, quality, cause_table, default_rules, limits_label = _policy(limits)

    df = _table(data)
    found = roles(df, time=time_field, value=value_field)
    time_col = found.time
    if not time_col:
        raise ToolFail("no time column found", hint=f"Set time_field. Columns: {list(map(str, df.columns))[:30]}")
    df = cut_as_of(df, as_of, time_col)
    entity_col = _entity_column(df, entity_field)
    value_col = _value_column(df, found, {time_col, entity_col})
    kind_col = require(df, kind_field, "kind_field") if kind_field else _first_present(df, _KIND_NAMES)
    quality_col = _first_present(df, _QUALITY_NAMES)
    peer_col = require(df, peer_field, "peer_field") if peer_field else None
    if path_fields is None:
        path_cols = [c for c in (_first_present(df, (n,)) for n in _PATH_NAMES) if c]
    else:
        path_cols = [require(df, c, "path_fields") for c in ([path_fields] if isinstance(path_fields, str) else path_fields)]
    used: dict[str, Any] = {"entity": entity_col, "time": time_col, "value": value_col, "kind": kind_col, "peer": peer_col or kind_col, "quality": quality_col, "paths": path_cols or None}
    noun = _noun(entity_col)
    if not len(df):
        return ok(f"0 readings known at as_of={as_of}", total=0, used={k: v for k, v in used.items() if v}, hint="Use a later as_of, or omit it.")

    vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    secs = seconds(df[time_col])
    lost = np.zeros(len(df), dtype=bool)
    online = np.ones(len(df), dtype=bool)
    if quality_col:
        q_codes, q_labels = pd.factorize(df[quality_col])
        if len(q_labels):
            labels = np.array([str(v).strip().upper() for v in q_labels], dtype=object)
            is_missing = np.isin(labels, [str(v).upper() for v in quality.get("missing") or []])
            is_online = np.isin(labels, [str(v).upper() for v in quality.get("online") or []])
            lost = (q_codes >= 0) & is_missing[q_codes]
            online = (q_codes < 0) | is_online[q_codes]
    has_entity = df[entity_col].notna().to_numpy() if entity_col else np.ones(len(df), dtype=bool)
    usable = np.isfinite(vals) & np.isfinite(secs) & has_entity
    rows_idx = np.flatnonzero(usable & ~lost)
    warnings: list[str] = []
    if int((~usable).sum()):
        warnings.append(f"{int((~usable).sum()):,} rows skipped: missing value, time or entity")
    if int((usable & lost).sum()):
        marks = "/".join(sorted({str(v) for v in pd.unique(df[quality_col].to_numpy()[usable & lost])}))[:40]
        warnings.append(f"{int((usable & lost).sum()):,} readings marked {marks} treated as missing samples")
    if not len(rows_idx):
        if usable.any():
            raise ToolFail(
                f"no live readings: all {int(usable.sum()):,} rows are marked {marks} in '{quality_col}', which the limits pack treats as missing samples",
                hint="That is a total loss of data, not something to scan for anomalies. If the label means something else here, pass limits={'_quality': {'missing': []}}.",
            )
        raise ToolFail(
            "no usable readings: every row lacks a numeric value, a time or an entity",
            hint=f"Check value_field ('{value_col}'), time_field ('{time_col}') and entity_field ('{entity_col}'). Columns: {list(map(str, df.columns))[:30]}",
        )
    if entity_col:
        codes, uniq = pd.factorize(df[entity_col].to_numpy()[rows_idx])
        names = np.array([str(u) for u in uniq], dtype=object)
    else:
        codes, names = np.zeros(len(rows_idx), dtype=np.int64), np.array(["all"], dtype=object)
        warnings.append("no entity column: the table is treated as one series")

    S = _pivot(codes, secs[rows_idx], vals[rows_idx], online[rows_idx], len(names))
    if S.n_dup:
        warnings.append(f"{S.n_dup:,} duplicate (entity, time) rows: the last one given is used")
    first_rows = rows_idx[device.numpy(S.R[:, 0])]

    if kind_col:
        kind_of = _labels(df, kind_col, first_rows)
    else:
        kind_of = np.full(S.E, value_col.strip().lower(), dtype=object)
    if {"range", "rate"} & set(want) and limits_label != "default":
        switched = _limits_column(df, kind_limits, kind_col, kind_of, value_col, first_rows, bool(kind_field), {entity_col, time_col, value_col, quality_col})
        if switched:
            warnings.append(f"limits keys matched column '{switched}', not '{kind_col}': using it (set kind_field to choose)")
            kind_col, kind_of = switched, _labels(df, switched, first_rows)
            used["kind"] = kind_col
            if not peer_field:
                used["peer"] = kind_col

    min_group = max(2, int(cuts.get("peer_min_group", 3)))
    zone_col = None
    if peer_field or kind_col:
        group_col = peer_col or kind_col
        group, _ = pd.factorize(df[group_col].to_numpy()[first_rows])
        if (group < 0).all():
            group = np.zeros(S.E, dtype=np.int64)
            warnings.append(f"peer column '{group_col}' is empty: every entity is treated as a peer of every other")
    else:
        group = np.zeros(S.E, dtype=np.int64)
    group = np.asarray(group, dtype=np.int64)
    zone = None
    if assets is not None:
        tree = _table(assets, what="assets")
        lower = {str(c).lower(): str(c) for c in df.columns}
        names_tried = [entity_col, *(lower.get(n) for n in (*_ZONE_NAMES, "asset_id", "substation_id")), _site_column(df, entity_col)]
        cands = [c for c in dict.fromkeys(names_tried) if c and c not in (time_col, value_col, kind_col)]
        zone, zone_col, _, tree_notes = _tree_zones(df, tree, first_rows, group, cands, min_group)
        warnings += tree_notes
        sizes = np.bincount(zone[zone >= 0], minlength=1)
        if sizes.max() >= min_group:
            used["peer"] = [kind_col or peer_col, "assets"] if (kind_col or peer_col) else ["assets"]
            used["tree"] = zone_col
        else:
            warnings.append(f"assets tree gives no peer group of {min_group}+ same-kind entities: each kind is compared as a whole")
            zone, zone_col = None, None
    elif not peer_field:
        zone_col = next((c for c in (_first_present(df, (n,)) for n in _ZONE_NAMES) if c and c not in (entity_col, kind_col)), None)
    if zone_col and assets is None:
        z_code, _ = pd.factorize(df[zone_col].to_numpy()[first_rows])
        pair = np.where((group >= 0) & (z_code >= 0), group * (int(z_code.max()) + 1) + z_code, -1)
        zone = np.full(S.E, -1, dtype=np.int64)
        zone[pair >= 0] = pd.factorize(pair[pair >= 0])[0]
        sizes = np.bincount(zone[zone >= 0], minlength=1)
        if sizes.max() >= min_group:
            used["peer"] = [kind_col, zone_col] if kind_col else [zone_col]
        elif sizes.max() < 3:
            zone = None
    if zone is not None and assets is None:
        used["zone"] = zone_col
    used = {k: v for k, v in used.items() if v}
    _derive(S, window, group, zone)

    calibrated = max(1, int(cuts.get("threshold_calibrated_n", 30)))
    tail = 2 * float(stats.norm.sf(threshold))
    S.thr = float(threshold)
    if S.n_samples > calibrated and tail > 0:
        S.thr = max(S.thr, float(stats.norm.isf(tail * calibrated / (2 * S.n_samples))))
    S.p_tail = max(2 * float(stats.norm.sf(S.thr)), 1e-300)

    lo, hi, max_rate = (np.full(S.E, np.nan) for _ in range(3))
    allowed: list[tuple[torch.Tensor, torch.Tensor]] = []
    unlimited: dict[str, int] = {}
    rangeless: set[str] = set()
    for kind in pd.unique(kind_of):
        rows = np.flatnonzero(kind_of == kind)
        spec = kind_limits.get(kind, kind_limits.get("*"))
        if not spec or all(spec.get(f) is None for f in ("min", "max", "allowed")):
            unlimited[kind or "(blank)"] = len(rows)
            if spec:
                rangeless.add(kind or "(blank)")
        if not spec:
            continue
        lo[rows] = np.nan if spec.get("min") is None else float(spec["min"])
        hi[rows] = np.nan if spec.get("max") is None else float(spec["max"])
        max_rate[rows] = np.nan if spec.get("max_rate") is None else float(spec["max_rate"])
        if spec.get("allowed"):
            allowed.append((device.tensor(rows, dtype=None), device.tensor([float(v) for v in spec["allowed"]])))
    has_range = len(unlimited) < len(pd.unique(kind_of))

    bits = torch.zeros((S.E, S.L), dtype=torch.int64, device=S.X.device)
    score = torch.zeros((S.E, S.L), dtype=device.F64, device=S.X.device)
    ran: list[str] = []
    skipped: dict[str, str] = {}
    partial: dict[str, str] = {}
    memo: dict[str, tuple[Any, str | None]] = {}
    stuck_min = max(2, int(cuts.get("stuck_min_samples", 10)))
    stuck_ignore = [float(v) for v in cuts.get("stuck_ignore_values") or []]

    def replay_check() -> tuple[Any, str | None]:
        if "replay" not in memo:
            memo["replay"] = _check_replay(S, replay_window)
        return memo["replay"]

    def peer_check() -> tuple[Any, str | None]:
        """The peer comparison, computed once: its own check, and the evidence the stuck check needs for coarse sensors.

        Stuck and replay run first: the spans they flag are kept out of every peer consensus and out of the
        entity's own fit, so one frozen or replayed sensor neither drags its peers nor misdates its own onset.
        """
        if "peer" not in memo:
            exclude = torch.zeros_like(S.M)
            for result, _ in (_check_stuck(S, stuck_min, stuck_ignore, None), replay_check()):
                if result is not None:
                    exclude |= result[0]
            memo["peer"] = _check_peer(S, min_group, window, max(1, int(cuts.get("peer_min_run", 3))), exclude)
        return memo["peer"]

    limit_keys = sorted(k for k in kind_limits if k != "*")
    keyless = sorted(set(unlimited) - rangeless)
    no_limits = "; ".join(
        ([f"no limits for kind {keyless[:4]}" + (f" (limits keys: {limit_keys[:6]})" if limits_label != "default" else "")] if keyless else [])
        + ([f"limits for kind {sorted(rangeless)[:4]} give no min, max or allowed"] if rangeless else []))
    runners = {
        "spike": lambda: _check_spike(S),
        "rate": lambda: _check_rate(S, device.tensor(max_rate), window),
        "stuck": lambda: _check_stuck(S, stuck_min, stuck_ignore, peer_check()[0]),
        "replay": replay_check,
        "gap": lambda: _check_gap(S, float(cuts.get("gap_cadences", 3))),
        "range": lambda: _check_range(S, device.tensor(lo), device.tensor(hi), allowed) if has_range else (None, f"{no_limits}; " + ("pass limits= keyed by these kinds, or set kind_field=" if keyless else "add min and max (or allowed) to those limits")),
        "peer": peer_check,
    }
    code_of = {"spike": "SPIKE", "rate": "RATE", "stuck": "STUCK", "replay": "REPLAY", "gap": "GAP", "range": "OUT_OF_RANGE", "peer": "PEER_DISAGREE"}
    rule_list: list[tuple[str, str]] = []
    for name in want:
        if name == "rules":
            site_col = _site_column(df, entity_col)
            wide = _wide_view(S, df[site_col].to_numpy()[first_rows], np.where(kind_of == "", None, kind_of)) if site_col and kind_col else None
            grids, rule_list, notes, crossed = _check_rules(S, df, user_rules or _parse_rules(default_rules), rows_idx, wide, strict=bool(user_rules))
            if not rule_list:
                if rules_named:
                    raise ToolFail(
                        "checks includes 'rules' but no rules were given and no default rule fits this table",
                        hint="Pass rules=['status == 1 or amps < 5 -> OPEN_BREAKER_CARRIES_CURRENT'] (kind names, checked per asset) or a row rule such as 'value >= 0'.",
                    )
                continue
            warnings += notes
            for i, flag in enumerate(grids):
                bits |= flag.to(torch.int64) << (RULE_BIT0 + i)
                score = torch.maximum(score, flag.to(device.F64))
            ran.append(name)
            if crossed:
                used["site"] = site_col
            continue
        result, note = runners[name]()
        if result is None:
            skipped[name] = note or "not supported by this data"
            continue
        flag, sc = result
        if name == "range" and limits_label == "default":
            kind_code, kind_labels = pd.factorize(kind_of)
            outside = np.bincount(kind_code, weights=device.numpy(flag.sum(1)).astype(np.float64), minlength=len(kind_labels))
            readings = np.bincount(kind_code, weights=device.numpy(S.n).astype(np.float64), minlength=len(kind_labels))
            misfit = (readings >= 20) & (outside >= 0.8 * readings)
            if misfit.any():
                flag = flag & ~device.tensor(misfit[kind_code], dtype=None)[:, None]
                note = f"assumed limits do not fit kind {sorted(str(v) for v in kind_labels[misfit])[:4]} (80%+ of its readings fall outside): not applied; pass limits= with this system's ratings"
        bits |= flag.to(torch.int64) << BIT[code_of[name]]
        score = torch.maximum(score, torch.where(flag, sc, torch.zeros_like(sc)))
        ran.append(name)
        if name == "range" and unlimited:
            note = "; ".join(v for v in (note, f"{no_limits} ({sum(unlimited.values())} entities)") if v)
        if note:
            partial[name] = note

    all_codes = list(CODES) + [f"RULE:{n}" for _, n in rule_list]
    flagged = bits != 0
    n_flag = flagged.sum(1)
    ent_bits = torch.stack([((bits >> b) & 1).any(1) for b in range(len(all_codes))], dim=1)
    mask_of = lambda codes_: sum(1 << all_codes.index(c) for c in codes_)  # noqa: E731
    integrity_mask = mask_of(TAMPER_CODES) | sum(1 << (RULE_BIT0 + i) for i in range(len(rule_list)))
    fraction = float(cuts.get("shared_fraction", 0.5))
    value_flag = (bits & mask_of(VALUE_CODES)) != 0
    w_value = torch.where(value_flag, score, torch.zeros_like(score))
    w_shared = _shared_with_peers(S, value_flag, w_value, fraction)
    shared = value_flag.any(1) & (w_shared >= 0.5 * w_value.sum(1))
    if S.zone is not None:
        zone_flag = (bits & mask_of((*VALUE_CODES, "PEER_DISAGREE"))) != 0
        w_zone = torch.where(zone_flag, score, torch.zeros_like(score))
        shared |= zone_flag.any(1) & (_shared_with_peers(S, zone_flag, w_zone, fraction, S.zone) >= 0.5 * w_zone.sum(1))
    is_integrity = ((bits & integrity_mask) != 0).any(1)
    is_physical = ~is_integrity & shared
    is_flagged = n_flag > 0
    cls = torch.where(is_integrity, 0, torch.where(is_physical, 2, 1))
    inf = torch.full_like(S.T, float("inf"))
    first_t = torch.where(flagged, S.T, inf).amin(1)
    last_t = torch.where(flagged, S.T, -inf).amax(1)
    ent_score = score.amax(1)
    onset = _onset(S, flagged, score)

    cls_np, flagged_np = device.numpy(cls), device.numpy(is_flagged)
    n_flag_np, n_np = device.numpy(n_flag), device.numpy(S.n)
    ent_bits_np, ent_score_np = device.numpy(ent_bits), device.numpy(ent_score)
    first_np, last_np, onset_np = device.numpy(first_t), device.numpy(last_t), device.numpy(onset)
    is_time = pd.api.types.is_datetime64_any_dtype(df[time_col])
    stamp = (lambda s: iso(pd.Timestamp(float(s), unit="s", tz="UTC"))) if is_time else sig

    ids = np.flatnonzero(flagged_np)
    order = ids[np.lexsort((names[ids].astype(str), -n_flag_np[ids], -ent_score_np[ids], cls_np[ids]))]
    by_class = {CLASSES[k]: int((cls_np[ids] == k).sum()) for k in (0, 2, 1)}
    by_reason = {c: int(ent_bits_np[ids, b].sum()) for b, c in enumerate(all_codes) if ent_bits_np[ids, b].any()}
    integrity_np = flagged_np & (cls_np == 0)
    n_bad = int(integrity_np.sum())

    paths, n_tested = _common_paths(df, path_cols, first_rows, integrity_np) if n_bad else ([], 0)
    lead = paths[0] if paths and paths[0]["flagged"] >= 2 and paths[0]["p"] * max(n_tested, 1) <= 0.05 else None
    shown_paths = [{**p, "p": sig(p["p"], 2)} for p in paths[:3]]

    if S.zone is None and S.cadence:
        live = np.flatnonzero(flagged_np & (cls_np == 1) & np.isfinite(onset_np))
        if len(live) >= min_group:
            at = onset_np[live]
            ranked = live[np.argsort(at, kind="stable")]
            at = np.sort(at)
            breaks = np.flatnonzero(np.diff(at) > S.cadence * 1.5) + 1
            groups = [g for g in np.split(ranked, breaks) if len(g) >= min_group]
            if groups:
                biggest = max(groups, key=len)
                shown = ", ".join(str(n) for n in names[biggest][:3])
                warnings.append(
                    f"{len(biggest)} {_noun(entity_col)} ({shown}{', …' if len(biggest) > 3 else ''}) were first flagged together at "
                    f"{stamp(onset_np[biggest].min())}: a zone-wide event or a shared fault; pass assets= (asset_id, parent_id) to compare sensors under one parent"
                )

    fe, fj = torch.nonzero(flagged, as_tuple=True)
    fe_np = device.numpy(fe)
    point_bits = device.numpy(bits[fe, fj])
    combos, inverse = np.unique(point_bits, return_inverse=True)
    combo_codes = [[c for b, c in enumerate(all_codes) if (int(m) >> b) & 1] for m in combos]
    t_flag = device.numpy(S.T[fe, fj])
    points = pd.DataFrame(
        {
            "entity": names[fe_np],
            "time": pd.to_datetime(t_flag, unit="s", utc=True) if is_time else t_flag,
            "value": device.numpy(S.X[fe, fj]),
            "expected": device.numpy(S.base[fe, fj]),
            "score": device.numpy(score[fe, fj]),
            "reasons": np.array([",".join(c) for c in combo_codes], dtype=object)[inverse] if len(combos) else np.array([], dtype=object),
            "class": np.array(CLASSES, dtype=object)[cls_np[fe_np]],
        }
    )
    keep = [entity_col, _site_column(df, entity_col), zone_col, kind_col]
    for col in dict.fromkeys(c for c in keep if c):
        if col not in points.columns:
            points[col] = df[col].to_numpy()[first_rows][fe_np]
    handle = save(
        points, save_as=save_as, source=data, suffix="anomalies", note=f"flagged readings from detect_anomalies ({', '.join(ran)})",
        roles_map={"entity": "entity", "time": "time", "value": "value"},
    )

    if level == "entity":
        shown, more = cap(order.tolist(), top_k)
        total, items = len(order), []
        for e in shown:
            codes_e = tuple(c for b, c in enumerate(all_codes) if ent_bits_np[e, b])
            items.append(
                {
                    "entity": names[e],
                    "n_points": int(n_np[e]),
                    "n_flagged": int(n_flag_np[e]),
                    "first_flag": stamp(onset_np[e]),
                    "last_flag": stamp(last_np[e]),
                    "score": sig(ent_score_np[e], 3),
                    "reasons": list(codes_e),
                    "class": CLASSES[cls_np[e]],
                    "causes": _cause_ranking(list(codes_e), bool(cls_np[e] == 2), cause_table),
                }
            )
            if first_np[e] < onset_np[e]:
                items[-1]["first_any"] = stamp(first_np[e])
    else:
        ranked = points.sort_values(["score", "entity", "time"], ascending=[False, True, True], kind="stable")
        shown, more = cap(ranked.index.tolist(), top_k)
        total = len(points)
        items = [
            {"entity": r.entity, "time": stamp(r.time.timestamp()) if is_time else sig(r.time), "value": sig(r.value, 5), "expected": sig(r.expected, 5), "score": sig(r.score, 3), "reasons": r.reasons.split(",")}
            for r in ranked.loc[shown].itertuples(index=False)
        ]

    n_flagged_entities = len(ids)
    n_silent = int((flagged_np & ent_bits_np[:, BIT["GAP"]] & (ent_bits_np.sum(1) == 1)).sum())
    head = f"{n_flagged_entities:,} of {S.E:,} {noun} flagged"
    clauses: list[str] = []
    if n_flagged_entities:
        parts = [f"{by_class['data_integrity']:,} data-integrity", f"{by_class['physical']:,} physical"]
        if by_class["unknown"]:
            parts.append(f"{by_class['unknown']:,} unknown")
        head += f" ({', '.join(parts)})"
        if lead:
            clauses.append(f"{lead['flagged']:,} of the {n_bad:,} sit behind {lead['path']}")
        elif paths:
            top = paths[0]
            for text in (
                f"top path {top['path']}: {top['flagged']:,} of {n_bad:,} data-integrity ({top['flagged']:,} of {top['total']:,} on it), "
                f"p {top['p']:.2g}, not significant after correction over {n_tested:,}",
                f"top path {top['path']}: {top['flagged']:,} of {n_bad:,} data-integrity, p {top['p']:.2g}, not significant over {n_tested:,} paths",
                f"top path {top['path']} not significant (p {top['p']:.2g}, {n_tested:,} paths)",
            ):
                if len(f"{head}; {text}") <= 160:
                    break
            clauses.append(text)
        elif n_bad >= 2 and path_cols:
            clauses.append("no shared data path stands out")
        if n_silent:
            clauses.append(f"{n_silent:,} only silent (GAP)")
    else:
        head += f" in {S.n_samples:,} readings"
    summary = fit_summary(head, clauses)

    assumptions = []
    if S.thr > threshold + 0.05:
        assumptions.append(f"threshold raised {sig(threshold)} -> {sig(S.thr, 3)}: {S.n_samples:,} readings, chance flags held to what {calibrated} would give")
    varying = S.n_distinct[S.n_distinct > 1]
    if {"spike", "rate", "peer"} & set(ran) and varying.numel():
        short_cut = float(_cut(S, torch.median(varying)[None])[0])
        if short_cut > 1.1 * S.thr:
            assumptions.append(f"short series (median {int(torch.median(varying))} distinct readings): z cut-off widened to {sig(short_cut, 3)} (Student's t, n/2 df); only large deviations flag")
    assumed = []
    if ("range" in ran or ("rate" in ran and np.isfinite(max_rate).any())) and limits_label == "default":
        assumed.append("limits")
    if "rules" in ran and not user_rules:
        assumed.append("rules")
    if assumed:
        assumptions.append(f"{' and '.join(assumed)}: built-in assumed defaults, not this system's ratings")
    if n_flagged_entities:
        assumptions.append("causes are candidates to check, not findings")
    hint = None
    if not n_flagged_entities:
        gaps = (f"; could not run: {sorted(skipped)}" if skipped else "") + (f"; limited coverage: {sorted(partial)} (see partial)" if partial else "")
        hint = f"Nothing inconsistent at threshold {sig(S.thr, 3)}{gaps}. Lower threshold to flag more."
    elif n_silent and n_silent >= n_bad:
        hint = f"{n_silent:,} of the {n_flagged_entities:,} flagged {noun} show only silence (GAP): lost communications or lost power, not evidence of altered data. For smart meters, confirm with infer_outage."
    elif n_bad >= 2 and not path_cols:
        hint = "Set path_fields (e.g. ['gateway_id']) to test whether the data-integrity entities share a data path."

    out = ok(
        summary,
        total=total,
        entities=S.E,
        samples=S.n_samples,
        flagged_samples=len(points),
        by_class=by_class if n_flagged_entities else None,
        by_reason=by_reason or None,
        rows=items,
        more=more,
        common_paths=shown_paths or None,
        handle=handle,
        checks=ran,
        skipped=skipped or None,
        partial=partial or None,
        rate_flags_suppressed_by_limit=getattr(S, "rate_suppressed", 0) or None,
        threshold_used=sig(S.thr, 3),
        used=used,
        warnings=warnings or None,
        assumptions=assumptions or None,
        hint=hint,
    )
    return _fit(out) if top_k <= 10 else out
