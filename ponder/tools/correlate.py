"""correlate: correlation between the columns of a table, on the compute device (GPU when present).

One pairwise-complete Pearson kernel does the work. With X0 = X with missing
values set to 0 and M the validity mask, the pairwise n, sums, sums of squares
and cross products of every column pair are a handful of matrix products.
Spearman ranks first, partial correlation residualises first, a lag slices the
rows, a rolling window differences cumulative sums, Kendall multiplies sign
matrices. Nothing loops over rows or over pairs in Python.

What the p-values assume is decided by the shape of the table, not left to the
caller: rows with a time are ordered and tested with an effective sample size;
several series sharing one time axis (one row per station and time, the label
column found by name, by series_field or by structure through core.tables) are
ordered inside each series, so that neither autocorrelation, a lag nor a
difference ever crosses from one series into the next, and a lag on such a panel
is taken after removing each series' own mean. Pairs whose effective n leaves
no degree of freedom get no p (NOT_ESTIMABLE); lags over rows that repeat a
timestamp are reported in rows and not tested (ROW_STEPS).
"""

from __future__ import annotations

import difflib
import json
import math
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy import special

from ..core import ToolFail, cap, device, fit_summary, iso, ok, require, resolve, roles, save, seconds, sig, snippet, tool
from ..core.tables import is_panel, panel_key

F64, F32 = device.F64, device.F32
NAN = float("nan")

METHODS = ("auto", "pearson", "spearman", "kendall")
DETRENDS = ("none", "diff", "linear")
MAX_PAIRS = 500_000
MAX_CELLS = 200_000_000
KENDALL_COLS, KENDALL_ROWS = 30, 5_000
KENDALL_EXACT = 33
LAG_COLS = 50
MAX_LAG = 5_000
MAX_LEVELS = 200
MAX_GROUPS = 200
EXACT_RANK_CELLS = 20_000_000
BREAK_LOW, BREAK_HIGH = 0.3, 0.6
MIN_WINDOW = 20
HORIZON = 2
MIN_SPANS = 3.5
SIGMAS = 3.0
SPIKE, SPIKE_HALF = 6.0, 4
SIMPSON_R = 0.2
BETWEEN_R = 0.5
VAR_TOL = 1e-12
BETWEEN_SHARE = 0.5
FLAGS = ("LOW_N", "SIMPSON", "DECOUPLED", "CONSTANT", "NOT_ESTIMABLE", "ROW_STEPS")
UNCOUNTED = ("NOT_ESTIMABLE", "ROW_STEPS")
ROW_STEP_SHARE = 0.05
SERIES_NAMES = ("point_id", "series", "series_id", "tag", "metric", "variable", "signal", "sensor_id", "sensor", "station_id")


def _zeros(*shape: int) -> torch.Tensor:
    return torch.zeros(shape, dtype=F64, device=device.get())


def _rank(X: torch.Tensor) -> torch.Tensor:
    """Average ranks (ties share their mean rank) of each column over its own finite values; missing stays NaN."""
    n, k = X.shape
    if n == 0 or k == 0:
        return torch.empty_like(X)
    out = torch.empty((k, n), dtype=F64, device=X.device)
    pos = torch.arange(n, device=X.device, dtype=F64)[None, :]
    step = max(1, device.row_chunk(n * 8))
    for s in range(0, k, step):
        x = X[:, s : s + step].T.contiguous()
        bad = ~torch.isfinite(x)
        vals, idx = torch.sort(torch.where(bad, torch.inf, x), dim=1)
        start = torch.ones_like(vals, dtype=torch.bool)
        start[:, 1:] = vals[:, 1:] != vals[:, :-1]
        end = torch.ones_like(start)
        end[:, :-1] = start[:, 1:]
        first = torch.cummax(torch.where(start, pos, 0.0), dim=1).values
        last = torch.flip(torch.cummin(torch.flip(torch.where(end, pos, float(n)), [1]), dim=1).values, [1])
        ranks = torch.empty_like(vals).scatter_(1, idx, (first + last) / 2 + 1)
        out[s : s + step] = torch.where(bad, NAN, ranks)
    return out.T.contiguous()


def _standardise(Z: torch.Tensor) -> torch.Tensor:
    """Each column to mean 0, sd 1 over its finite values. Correlation is unchanged; the kernel's sums stay well conditioned."""
    m = torch.isfinite(Z)
    cnt = m.sum(0).clamp(min=1)
    mean = torch.where(m, Z, 0.0).sum(0) / cnt
    c = torch.where(m, Z - mean, 0.0)
    sd = torch.sqrt((c * c).sum(0) / cnt)
    return torch.where(m, c / torch.where(sd > 0, sd, 1.0), NAN)


def _pack(Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(X0, M, X0^2): what the Pearson kernel multiplies. Built once and sliced for every lag."""
    m = torch.isfinite(Z)
    x0 = torch.where(m, Z, 0.0)
    return x0, m.to(F64), x0 * x0


def _pearson(
    a: tuple[torch.Tensor, ...],
    b: tuple[torch.Tensor, ...] | None = None,
    rows_a: slice = slice(None),
    rows_b: slice = slice(None),
    keep: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pairwise-complete Pearson r of every column of `a` with every column of `b` (`b=None`: `a` with itself).

    Returns (r [ka, kb], n [ka, kb]). Each pair uses exactly the rows where both
    are present: four matrix products when b is a, six otherwise. `keep` ([rows, 1]
    of 0/1, with `b`) leaves row pairs out, for lags that would reach into another series.
    """
    a0, am, a2 = (t[rows_a] for t in a)
    if keep is not None:
        a0, am, a2 = a0 * keep, am * keep, a2 * keep
    if b is None:
        n, sa, saa, sab = am.T @ am, a0.T @ am, a2.T @ am, a0.T @ a0
        sb, sbb = sa.T, saa.T
    else:
        b0, bm, b2 = (t[rows_b] for t in b)
        n, sa, saa, sab = am.T @ bm, a0.T @ bm, a2.T @ bm, a0.T @ b0
        sb, sbb = am.T @ b0, am.T @ b2
    nc = n.clamp(min=1.0)
    cov = sab - sa * sb / nc
    va = saa - sa * sa / nc
    vb = sbb - sb * sb / nc
    good = (n >= 2) & (va > VAR_TOL * saa) & (vb > VAR_TOL * sbb)
    r = torch.where(good, cov / torch.sqrt(torch.where(good, va * vb, 1.0)), NAN)
    return r.clamp(-1.0, 1.0), n


def _paired(U: torch.Tensor, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Column-by-column Pearson r of U[:, c] with V[:, c] over rows where both are finite: (r [c], n [c])."""
    m = torch.isfinite(U) & torch.isfinite(V)
    n = m.sum(0).to(F64)
    nc = n.clamp(min=1.0)
    u, v = torch.where(m, U, 0.0), torch.where(m, V, 0.0)
    du = torch.where(m, U - u.sum(0) / nc, 0.0)
    dv = torch.where(m, V - v.sum(0) / nc, 0.0)
    suu, svv, suv = (du * du).sum(0), (dv * dv).sum(0), (du * dv).sum(0)
    good = (n >= 2) & (suu > VAR_TOL * (u * u).sum(0)) & (svv > VAR_TOL * (v * v).sum(0))
    r = torch.where(good, suv / torch.sqrt(torch.where(good, suu * svv, 1.0)), NAN)
    return r.clamp(-1.0, 1.0), n


def _spearman_exact(XA: torch.Tensor, XB: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Spearman r where every pair is re-ranked over just the rows it shares (what scipy does with nan_policy='omit')."""
    n, ka, kb = XA.shape[0], XA.shape[1], XB.shape[1]
    both = (torch.isfinite(XA)[:, :, None] & torch.isfinite(XB)[:, None, :]).reshape(n, ka * kb)
    u = _rank(torch.where(both, XA[:, :, None].expand(n, ka, kb).reshape(n, -1), NAN))
    v = _rank(torch.where(both, XB[:, None, :].expand(n, ka, kb).reshape(n, -1), NAN))
    r, cnt = _paired(u, v)
    return r.reshape(ka, kb), cnt.reshape(ka, kb)


def _kendall(Z: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Kendall tau-b for every column pair on the rows the pair shares: (tau [k, k], n [k, k], (z, S, tied)).

    D_i[a, b] = sign(x_i[a] - x_i[b]) is one sign matrix per column, flattened to
    a row of G. Concordant minus discordant pairs for all column pairs at once is
    S = G @ G.T / 2, accumulated over row blocks in float32 (each block sum is an
    integer below 2**24, so it is exact). z is the normal approximation with the
    tie correction scipy.stats.kendalltau uses; `tied` marks pairs where either
    column repeats a value on the shared rows (no exact test for those).
    """
    n, k = Z.shape
    m = torch.isfinite(Z)
    xt = torch.where(m, Z, 0.0).T.contiguous()
    mt = m.T.to(F32).contiguous()
    s_acc, u_acc, t1, t2, t3 = (_zeros(k, k) for _ in range(5))
    step = max(1, min(device.row_chunk(k * n * 4), (1 << 24) // max(n, 1)))
    for s in range(0, n, step):
        e = min(n, s + step)
        diff = xt[:, s:e, None] - xt[:, None, :]
        both = mt[:, s:e, None] * mt[:, None, :]
        d = torch.sign(diff).to(F32) * both
        eq = (diff == 0).to(F32) * both
        del diff
        g = d.reshape(k, -1)
        s_acc += (g @ g.T).to(F64)
        u_acc += ((g * g) @ both.reshape(k, -1).T).to(F64)
        size = (eq @ mt.T).to(F64)
        here = (mt[:, s:e, None] * mt.T[None, s:e, :]).to(F64)
        t1 += (here * (size - 1)).sum(1)
        t2 += (here * (size - 1) * (size - 2)).sum(1)
        t3 += (here * (size - 1) * (2 * size + 5)).sum(1)
    mf = m.to(F64)
    cnt = mf.T @ mf
    stat = s_acc / 2
    untied_x, untied_y = u_acc / 2, u_acc.T / 2
    good = (cnt >= 3) & (untied_x > 0) & (untied_y > 0)
    tau = torch.where(good, stat / torch.sqrt(torch.where(good, untied_x * untied_y, 1.0)), NAN).clamp(-1.0, 1.0)
    pairs = (cnt * (cnt - 1)).clamp(min=1.0)
    var = (pairs * (2 * cnt + 5) - t3 - t3.T) / 18 + (t1 * t1.T / 2) / pairs + t2 * t2.T / (9 * pairs * (cnt - 2).clamp(min=1.0))
    z = torch.where(good & (var > 0), stat / torch.sqrt(torch.where(var > 0, var, 1.0)), NAN)
    return tau, cnt, (z, stat, (t1 > 0) | (t1.T > 0))


def _kendall_exact(n: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Exact two-sided p of Kendall's S for n untied points, where scipy.stats.kendalltau uses it too.

    That is n <= KENDALL_EXACT, or at most one pair out of order; NaN elsewhere.
    The null distribution of the number of discordant pairs is the number of
    permutations by inversion count. A tiny closed form on the reduced vectors (CPU).
    """
    n = np.asarray(n, dtype=np.int64)
    total = n * (n - 1) // 2
    fewer = np.rint((total - np.abs(s)) / 2).astype(np.int64)
    out = np.full(len(n), np.nan)
    edge = fewer <= 1
    with np.errstate(under="ignore"):
        out[edge] = np.minimum(1.0, 2.0 * np.exp(-special.gammaln(np.where(fewer[edge] == 0, n[edge] + 1.0, n[edge] * 1.0))))
    small = (n <= KENDALL_EXACT) & ~edge
    for size in np.unique(n[small]).tolist():
        counts = np.ones(1)
        for m in range(2, size + 1):
            counts = np.convolve(counts, np.ones(m))
        cdf = np.cumsum(counts) / counts.sum()
        pick = small & (n == size)
        out[pick] = np.minimum(1.0, 2.0 * cdf[fewer[pick]])
    return out


def _lag_search(
    pk: tuple[torch.Tensor, ...], ti: int | None, others: list[int], max_lag: int, min_n: int, seg: torch.Tensor | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """For every pair, the lag in -max_lag..max_lag with the largest |r|: (r, n, lag, lags tried).

    r at lag L is corr(a[t], b[t + L]), so L > 0 means a leads b. Each lag runs
    the same pairwise-complete kernel on the shifted rows; equal |r| keeps the
    smaller |lag|. With no target the matrix at -L is the transpose of the one at +L.
    With `seg` (a series code per row, rows sorted by series then time) a row is
    only ever paired with a row of its own series.
    """
    n = pk[0].shape[0]
    a = pk if ti is None else tuple(x[:, ti : ti + 1] for x in pk)
    b = pk if ti is None else tuple(x[:, others] for x in pk)
    best_r, best_n = _pearson(a, None if ti is None else b)
    best_r = torch.where(best_n >= min_n, best_r, NAN)
    best_lag = torch.zeros_like(best_n)
    tried = 1
    for lag in range(1, max_lag + 1):
        if n - lag < max(2, min_n):
            break
        same = None if seg is None else (seg[: n - lag] == seg[lag:]).to(F64)[:, None]
        fwd = _pearson(a, b, slice(0, n - lag), slice(lag, n), same)
        back = (fwd[0].T, fwd[1].T) if ti is None else _pearson(a, b, slice(lag, n), slice(0, n - lag), same)
        tried += 2
        for sign, (r, cnt) in ((1.0, fwd), (-1.0, back)):
            better = torch.isfinite(r) & (cnt >= min_n) & (~torch.isfinite(best_r) | (r.abs() > best_r.abs() + 1e-12))
            best_r = torch.where(better, r, best_r)
            best_n = torch.where(better, cnt, best_n)
            best_lag = torch.where(better, sign * lag, best_lag)
    return best_r, best_n, best_lag, tried


def _lag1(Z: torch.Tensor, seg: torch.Tensor | None) -> torch.Tensor:
    """Lag-1 autocorrelation of each column between consecutive present values (inside one group when `seg` is given).

    Gaps are closed up first (a stable sort that moves each column's missing
    values to the end), so a series sampled every third row is still compared
    with its own previous reading.
    """
    n, k = Z.shape
    if n < 4:
        return _zeros(k)
    present = torch.isfinite(Z)
    if bool(present.all()):
        return _lag1_dense(Z, None if seg is None else seg[:, None])
    out = _zeros(k)
    step = max(1, device.row_chunk(n * 6))
    for s in range(0, k, step):
        order = torch.argsort((~present[:, s : s + step]).to(torch.uint8), dim=0, stable=True)
        out[s : s + step] = _lag1_dense(torch.gather(Z[:, s : s + step], 0, order), None if seg is None else seg[order])
    return out


def _lag1_dense(Z: torch.Tensor, seg: torch.Tensor | None) -> torch.Tensor:
    a, b = Z[:-1], Z[1:]
    usable = torch.isfinite(a) & torch.isfinite(b)
    if seg is not None:
        usable &= seg[1:] == seg[:-1]
    r, cnt = _paired(torch.where(usable, a, NAN), torch.where(usable, b, NAN))
    return torch.where(torch.isfinite(r) & (cnt >= 3), r, 0.0)


def _diff(X: torch.Tensor, seg: torch.Tensor | None) -> torch.Tensor:
    """Change from the previous row (never across a group boundary). The row count is kept; row 0 becomes missing."""
    out = torch.full_like(X, NAN)
    if X.shape[0] > 1:
        d = X[1:] - X[:-1]
        out[1:] = d if seg is None else torch.where((seg[1:] == seg[:-1])[:, None], d, NAN)
    return out


def _group_sums(X: torch.Tensor, seg: torch.Tensor, groups: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per group and column: (count of finite values, sum of finite values), each [groups, k]."""
    m = torch.isfinite(X)
    cnt = _zeros(groups, X.shape[1]).index_add_(0, seg, m.to(F64))
    return cnt, _zeros(groups, X.shape[1]).index_add_(0, seg, torch.where(m, X, 0.0))


def _centre(X: torch.Tensor, seg: torch.Tensor, groups: int) -> torch.Tensor:
    """Each column minus its own mean inside each group (missing values stay missing)."""
    cnt, total = _group_sums(X, seg, groups)
    return X - (total / cnt.clamp(min=1.0))[seg]


def _between_share(X: torch.Tensor, seg: torch.Tensor, groups: int) -> torch.Tensor:
    """Share of each column's variance that lies between the group means (one-way ANOVA: between SS / total SS)."""
    cnt, total = _group_sums(X, seg, groups)
    grand = total.sum(0) / cnt.sum(0).clamp(min=1.0)
    between = (cnt * (total / cnt.clamp(min=1.0) - grand) ** 2).sum(0)
    spread = torch.where(torch.isfinite(X), (X - grand) ** 2, 0.0).sum(0)
    return torch.where(spread > 0, between / torch.where(spread > 0, spread, 1.0), 0.0)


def _detrend_linear(X: torch.Tensor, t: torch.Tensor | None, seg: torch.Tensor | None, groups: int) -> torch.Tensor:
    """Residual of a straight-line fit of each column against time (or row order), fitted per group. Closed form."""
    n, k = X.shape
    axis = torch.arange(n, dtype=F64, device=X.device) if t is None else t
    span = axis.max() - axis.min()
    axis = (axis - axis.min()) / span if span > 0 else torch.zeros_like(axis)
    if seg is None:
        seg, groups = torch.zeros(n, dtype=torch.long, device=X.device), 1
    centre = torch.zeros(groups, dtype=F64, device=X.device).index_add_(0, seg, axis)
    centre /= torch.zeros(groups, dtype=F64, device=X.device).index_add_(0, seg, torch.ones_like(axis)).clamp(min=1.0)
    axis = (axis - centre[seg])[:, None]
    m = torch.isfinite(X)
    mf, x0 = m.to(F64), torch.where(m, X, 0.0)

    def total(v: torch.Tensor) -> torch.Tensor:
        return _zeros(groups, k).index_add_(0, seg, v)

    cnt = total(mf).clamp(min=1.0)
    st, sy, stt, sty = total(mf * axis), total(x0), total(mf * axis * axis), total(x0 * axis)
    den = stt - st * st / cnt
    slope = torch.where(den > 1e-18, (sty - st * sy / cnt) / den.clamp(min=1e-18), 0.0)
    icpt = (sy - slope * st) / cnt
    return X - (icpt[seg] + slope[seg] * axis)


def _residualise(Y: torch.Tensor, C: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Residuals of every column of Y after least squares on [1, C] (rows are complete cases).

    Returns (residuals, mask of columns the controls explain entirely), or None
    when the controls are linearly dependent.
    """
    n = Y.shape[0]
    C = (C - C.mean(0)) / C.std(0, unbiased=False).clamp(min=1e-300)
    A = torch.cat([torch.ones((n, 1), dtype=F64, device=Y.device), C], dim=1)
    eig = torch.linalg.eigvalsh(A.T @ A / n)
    if not bool(eig[0] > 1e-10 * eig[-1]):
        return None
    Yc = Y - Y.mean(0)
    resid = Yc - A @ torch.linalg.lstsq(A, Yc).solution
    explained = (resid * resid).sum(0) <= 1e-10 * (Yc * Yc).sum(0)
    resid[:, explained] = NAN
    return resid, explained


def _prepare(X: torch.Tensor, k: int, rank: bool, kc: int) -> tuple[torch.Tensor, torch.Tensor, bool]:
    """[analysed | controls] -> the [rows, k] matrix the Pearson kernel correlates.

    Ranks for Spearman; with controls, residuals of a regression on the controls
    over the complete rows (other rows become missing, so row positions survive
    for lags). Returns (Z, columns the controls explain entirely, controls singular).
    """
    gone = torch.zeros(k, dtype=torch.bool, device=X.device)
    if not kc:
        return (_rank(X) if rank else X), gone, False
    out = torch.full((X.shape[0], k), NAN, dtype=F64, device=X.device)
    rows = torch.nonzero(torch.isfinite(X).all(1))[:, 0]
    if rows.numel() < kc + 3:
        return out, gone, False
    sub = _rank(X[rows]) if rank else X[rows]
    fit = _residualise(sub[:, :k], sub[:, k:])
    if fit is None:
        return out, gone, True
    out[rows] = fit[0]
    return out, fit[1], False


def _shift(B: torch.Tensor, lag: torch.Tensor) -> torch.Tensor:
    """Row t of column j becomes B[t + lag[j], j], so every column lines up with the target at its best lag."""
    n = B.shape[0]
    idx = torch.arange(n, device=B.device)[:, None] + lag[None, :]
    inside = (idx >= 0) & (idx < n)
    return torch.where(inside, torch.gather(B, 0, idx.clamp(0, n - 1)), NAN)


def _despike(Z: torch.Tensor) -> torch.Tensor:
    """Isolated wild readings set to missing (a Hampel filter), so one spike cannot depress a whole window of rolling r.

    A reading is wild when it lies more than SPIKE robust standard deviations from
    the running median of the 2 * SPIKE_HALF + 1 readings around it; the scale is
    the column's median absolute deviation from that running median, taken over
    the readings that differ from it (a long flat stretch has deviation 0 and
    would otherwise shrink the scale until live readings looked wild). A level
    shift or a flat stretch is not a spike: the running median follows it.
    """
    n, k = Z.shape
    span = 2 * SPIKE_HALF + 1
    if n < span or k == 0:
        return Z
    out = torch.empty_like(Z)
    step = max(1, device.row_chunk(n * 3 * span))
    for s in range(0, k, step):
        x = Z[:, s : s + step].T.contiguous()
        near = torch.nn.functional.pad(x, (SPIKE_HALF, SPIKE_HALF), value=NAN).unfold(1, span, 1)
        off = (x - torch.nanmedian(near, dim=2).values).abs()
        scale = 1.4826 * torch.nanmedian(torch.where(off > 0, off, NAN), dim=1, keepdim=True).values
        wild = off > SPIKE * scale
        out[:, s : s + step] = torch.where(wild, NAN, x).T
    return out


def _rolling(a: torch.Tensor, B: torch.Tensor, w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rolling Pearson r of every column of B against `a` over windows of `w` rows, from cumulative sums.

    Returns (decoupled [k], row of the last sample of the first broken window [k], flat [k], swing [k]).

    A window says something about a column only when the reference moved enough
    inside it for a column that still tracks to show it, and how much is enough
    depends on the column's own noise. That is judged from the rows BEFORE the
    window: with r0 the correlation over those rows and g the window's reference
    variance relative to the earlier variance, a column that still follows the
    same line with the same noise has r^2 = r0^2 g / (r0^2 g + 1 - r0^2) inside
    the window. Windows where that expected r is under BREAK_HIGH are undefined
    (nothing can be seen to track a quiet reference), which is what lets a
    trending reference such as feeder load or wind speed be used at all: most of
    its windows hold a small share of the overall variance and still carry a
    clear signal for a low-noise sensor.

    A column breaks at the first defined window where r, in the direction of r0,
    is below BREAK_LOW after at least half of the earlier defined windows (and
    at least `w` of them) had r >= BREAK_HIGH. Rolling r is looked at thousands
    of times, so two more conditions keep a healthy sensor from being flagged by
    chance. The drop must stay: at least half of the defined windows from it to
    HORIZON window lengths later are below BREAK_LOW too, and at least w / 2 of
    them (windows overlap, so one odd stretch of readings depresses several in a
    row). And the drop must be unusual for the pair: its shortfall against the
    expected r (on Fisher's z scale) is more than SIGMAS standard deviations
    beyond the shortfalls of the earlier windows. `swing` marks columns that
    dipped only inside their usual range. A column that is flat for a whole
    window in which it was expected to track counts as r = 0 there.

    Simulated on 1,500 rows with white, AR(1), random-walk and load-shaped
    references (windows 20 to 60, both methods): 1 false flag in 7,500 healthy or
    unrelated columns and none in 1,200 healthy columns carrying wild spikes;
    breaks (noise, frozen, replayed) found in 96-100% of columns behind a white
    or AR(0.9) reference, and in 40-100% behind slow references (AR(0.99),
    random walk, load shape) when the sensor follows them closely (overall r
    0.95), with break_at within about one window after the true row and never
    before it. A noisy sensor behind a slow reference (overall r 0.8) is found
    in 0-70%: inside a short window such a sensor never tracked visibly, and
    the remedy is a longer window.
    """
    n, k = B.shape
    dev = B.device
    windows = n - w + 1
    need = max(5, w // 2)
    horizon = HORIZON * w
    hold = max(3, w // 2)
    a_row = a[None, :]
    a_ok = torch.isfinite(a_row)
    pos = torch.arange(windows, device=dev)[None, :]
    first = torch.full((k,), windows, dtype=torch.long, device=dev)
    flat = torch.zeros(k, dtype=torch.bool, device=dev)
    swing = torch.zeros(k, dtype=torch.bool, device=dev)

    upto_row = ((pos - horizon).clamp(min=w) - 1).clamp(max=n - 1)

    def sums(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(sum over each window, sum over the earlier rows it is judged against), from one cumulative sum."""
        c = torch.cumsum(x, dim=1)
        inside = torch.cat([c[:, w - 1 : w], c[:, w:] - c[:, :-w]], dim=1)
        return inside, torch.gather(c, 1, upto_row.expand(c.shape[0], -1))

    def ahead_of(c: torch.Tensor) -> torch.Tensor:
        """A running count read `horizon - 1` windows ahead (held at its last value past the end)."""
        return torch.cat([c[:, horizon - 1 :], c[:, -1:].expand(-1, min(horizon - 1, windows))], dim=1)[:, :windows]

    step = max(1, device.row_chunk(n * 40))
    for s in range(0, k, step):
        b = B[:, s : s + step].T.contiguous()
        v = a_ok & torch.isfinite(b)
        a0, b0 = torch.where(v, a_row, 0.0), torch.where(v, b, 0.0)
        (cnt, cnt0), (sa, sa0), (sb, sb0) = sums(v.to(F64)), sums(a0), sums(b0)
        (saa, saa0), (sbb, sbb0), (sab, sab0) = sums(a0 * a0), sums(b0 * b0), sums(a0 * b0)
        nc, nc0 = cnt.clamp(min=1.0), cnt0.clamp(min=1.0)
        va, vb, cov = saa - sa * sa / nc, sbb - sb * sb / nc, sab - sa * sb / nc
        va0, vb0, cov0 = saa0 - sa0 * sa0 / nc0, sbb0 - sb0 * sb0 / nc0, sab0 - sa0 * sb0 / nc0
        del saa, sbb, sab, saa0, sbb0, sab0, sa, sb, sa0, sb0
        enough = cnt >= need
        known = (pos >= w) & (cnt0 >= need) & (va0 > 1e-9 * nc0) & (vb0 > 1e-9 * nc0)
        r0 = torch.where(known, cov0 / torch.sqrt(torch.where(known, va0 * vb0, 1.0)), 0.0).clamp(-1.0, 1.0)
        carried = r0 * r0 * (va / nc) / torch.where(known, va0 / nc0, 1.0)
        expect2 = carried / (carried + (1.0 - r0 * r0)).clamp(min=1e-300)
        telling = enough & known & (expect2 >= BREAK_HIGH * BREAK_HIGH)
        b_flat = vb <= 1e-9 * nc
        live = telling & ~b_flat
        q = torch.where(live, torch.sign(r0) * cov / torch.sqrt(torch.where(live, va * vb, 1.0)), NAN).clamp(-1.0, 1.0)
        q = torch.where(telling & b_flat, 0.0, q)
        flat[s : s + step] = (enough & b_flat & (va > 1e-9 * nc)).any(1)
        defined = torch.isfinite(q)
        short = torch.where(defined, torch.atanh(torch.sqrt(expect2).clamp(max=0.999)) - torch.atanh(q.clamp(-0.999, 0.999)), 0.0)
        del va, vb, cov, va0, vb0, cov0, carried, expect2
        upto = torch.cumsum(defined, dim=1)
        seen = upto - defined.to(torch.long)
        ahead = ahead_of(upto) - seen
        before = seen.clamp(min=1)
        mean_before = (torch.cumsum(short, dim=1) - short) / before
        sd_before = torch.sqrt(((torch.cumsum(short * short, dim=1) - short * short) / before - mean_before * mean_before).clamp(min=0.0))
        high, low = defined & (q >= BREAK_HIGH), defined & (q < BREAK_LOW)
        high_before = torch.cumsum(high, dim=1) - high.to(torch.long)
        low_upto = torch.cumsum(low, dim=1)
        low_ahead = ahead_of(low_upto) - (low_upto - low.to(torch.long))
        dipped = low & (seen >= w) & (2 * high_before >= seen) & (2 * low_ahead >= ahead) & (low_ahead >= hold)
        unusual = short - mean_before >= SIGMAS * sd_before
        block_first = torch.where(dipped & unusual, pos, windows).amin(1)
        first[s : s + step] = block_first
        swing[s : s + step] = (dipped & ~unusual).any(1) & (block_first == windows)
    return first < windows, first + (w - 1), flat, swing


def _bh(p: torch.Tensor) -> torch.Tensor:
    """Benjamini-Hochberg q-values for a vector of p-values."""
    m = p.numel()
    if m == 0:
        return p
    order = torch.argsort(p, stable=True)
    ranked = p[order] * m / torch.arange(1, m + 1, dtype=F64, device=p.device)
    q = torch.flip(torch.cummin(torch.flip(ranked, [0]), dim=0).values, [0]).clamp(max=1.0)
    return torch.empty_like(p).scatter_(0, order, q)


def _categorical(codes: torch.Tensor, levels: list[int], Zs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Association of categorical columns with each other (bias-corrected Cramer's V) and with numeric columns (eta).

    Every categorical column is one-hot encoded side by side into O. Then
    O.T @ O holds every pair's contingency table as a block, and O.T @ X0,
    O.T @ M, O.T @ X0^2 hold every group sum, count and sum of squares, so all
    pairs come from four matrix products accumulated over row blocks.
    """
    n, c = codes.shape
    k = Zs.shape[1]
    dev = codes.device
    total = int(sum(levels))
    offset = torch.tensor(np.concatenate([[0], np.cumsum(levels)[:-1]]), dtype=torch.long, device=dev)
    owner = torch.repeat_interleave(torch.arange(c, device=dev), torch.tensor(levels, device=dev))
    block = _zeros(total, c).scatter_(1, owner[:, None], 1.0)
    cc, on, os_, oq = _zeros(total, total), _zeros(total, k), _zeros(total, k), _zeros(total, k)
    step = device.row_chunk(total + 1 + 3 * k)
    for s in range(0, n, step):
        cb = codes[s : s + step]
        slot = torch.where(cb >= 0, cb + offset[None, :], total)
        o = _zeros(cb.shape[0], total + 1).scatter_(1, slot, 1.0)[:, :total]
        z = Zs[s : s + step]
        m = torch.isfinite(z)
        z0, mf = torch.where(m, z, 0.0), m.to(F64)
        cc += o.T @ o
        on += o.T @ mf
        os_ += o.T @ z0
        oq += o.T @ (z0 * z0)
    cnt = block.T @ on
    nc = cnt.clamp(min=1.0)
    s_all = block.T @ os_
    between = block.T @ torch.where(on > 0, os_ * os_ / on.clamp(min=1.0), 0.0) - s_all * s_all / nc
    q_all = block.T @ oq
    within_total = q_all - s_all * s_all / nc
    lv = block.T @ (on > 0).to(F64)
    good = (lv >= 2) & (cnt > lv) & (within_total > VAR_TOL * q_all)
    eta2 = torch.where(good, between / torch.where(good, within_total, 1.0), NAN).clamp(0.0, 1.0)
    margin = cc @ block
    n_ab = block.T @ margin
    cross = margin[:, owner]
    den = cross * cross.T
    chi2 = (n_ab * (block.T @ torch.where(den > 0, cc * cc / den.clamp(min=1.0), 0.0) @ block) - n_ab).clamp(min=0.0)
    seen = block.T @ (margin > 0).to(F64)
    rws, cls = seen, seen.T
    dof = (rws - 1) * (cls - 1)
    n1 = (n_ab - 1).clamp(min=1.0)
    phi2 = (chi2 / n_ab.clamp(min=1.0) - dof / n1).clamp(min=0.0)
    shrunk = torch.minimum(rws - (rws - 1) ** 2 / n1, cls - (cls - 1) ** 2 / n1) - 1
    fine = (rws >= 2) & (cls >= 2) & (n_ab >= 2) & (shrunk > 0)
    v = torch.where(fine, torch.sqrt(phi2 / torch.where(fine, shrunk, 1.0)), NAN).clamp(0.0, 1.0)
    return {"eta": torch.sqrt(eta2), "eta_n": cnt, "eta_levels": lv, "v": v, "v_n": n_ab, "v_chi2": chi2, "v_dof": dof}


@dataclass
class _Table:
    X: torch.Tensor
    names: list[str]
    controls: list[str]
    t: torch.Tensor | None = None
    clock: bool = False
    seg: torch.Tensor | None = None
    groups: int = 0
    within: bool = False
    cats: dict[str, torch.Tensor] = field(default_factory=dict)
    levels: dict[str, int] = field(default_factory=dict)
    used: dict[str, Any] = field(default_factory=dict)
    cadence: float | None = None


def _as_list(x: Any) -> list[str]:
    if x is None:
        return []
    if isinstance(x, str):
        return [x]
    return [str(v) for v in dict.fromkeys(x)]


def _read(data: Any) -> pd.DataFrame:
    """The table behind `data`, with unique string column names.

    core.resolve() probes a long JSON string as a file path first and fails inside
    the operating system, so inline JSON text is parsed here; and a stored handle
    may carry duplicate or non-string column names, which core.roles() cannot read.
    """
    if isinstance(data, str) and data.lstrip()[:1] in ("[", "{"):
        try:
            data = json.loads(data)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"data looks like JSON but does not parse: {snippet(exc, 80)}",
                hint="Pass records as a list of objects, or a handle or file path.",
            ) from exc
    df = resolve(data)
    names, seen = [], {}
    for col in df.columns:
        base = str(col)
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    if names != list(df.columns):
        df = df.set_axis(names, axis=1)
    return df


def _is_number(s: pd.Series) -> bool:
    if pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
        return True
    present = s.dropna()
    return len(present) == 0 or bool(pd.to_numeric(present, errors="coerce").notna().all())


_is_panel = is_panel


def _repeats_time(df: pd.DataFrame, time_col: str | None) -> bool:
    """On average at least two rows per timestamp: the precondition of a panel (cheap, checked before panel_key)."""
    if not time_col or time_col not in df.columns:
        return False
    n = int(df[time_col].notna().sum())
    return n >= 4 and int(df[time_col].nunique()) <= n // 2


def _series_key(df: pd.DataFrame, time_col: str | None, exclude: set[str]) -> str | None:
    """The label column that tells interleaved series apart (core.tables.panel_key), found by structure, not by name.

    Float columns are measurements, never keys, and are left out up front: counting the distinct values of every
    float column of a large table costs more than the whole correlation.
    """
    if not _repeats_time(df, time_col):
        return None
    skip = set(exclude) | {str(c) for c in df.columns if pd.api.types.is_float_dtype(df[c])}
    key = panel_key(df, time_col, exclude=sorted(skip))
    return None if key is None else str(key)


def _label_column(df: pd.DataFrame, time_col: str | None, skip: set[str]) -> str | None:
    """A column that could name the series of long data, for a hint: the panel key, else the first text label column."""
    key = _series_key(df, time_col, skip)
    if key:
        return key
    for c in df.columns:
        s = df[c]
        if str(c) in skip or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        try:
            if 2 <= int(s.nunique(dropna=True)) <= MAX_LEVELS:
                return str(c)
        except TypeError:
            continue
    return None


def _value_of(df: pd.DataFrame, target: str, skip: set[str]) -> str | None:
    """The text column (at most MAX_LEVELS distinct values) that holds `target` as a value, if any: a sign of long data."""
    for c in df.columns:
        s = df[c]
        if str(c) in skip or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        try:
            if int(s.nunique(dropna=True)) <= MAX_LEVELS and target in {str(v) for v in s.dropna().unique()}:
                return str(c)
        except TypeError:
            continue
    return None


def _missing_target(df: pd.DataFrame, target: str, value: str | None, skip: set[str]) -> None:
    """Fail for a target that is not a column, saying so when it is a value of a label column (long data)."""
    label = _value_of(df, target, skip)
    if label:
        reading = value or next(iter(_numeric_names(df, skip)), "value")
        raise ToolFail(
            f"target '{snippet(target, 60)}' is not a column; it is a value of '{label}'",
            hint=f"This is long data: set series_field='{label}' (value_field='{reading}' if needed).",
        )
    try:
        require(df, target, "target")
    except ToolFail as exc:
        raise ToolFail(exc.error, hint=f"{exc.hint} For long data (one row per reading) set series_field.") from None


def _nice_bucket(secs: float) -> str:
    """The smallest everyday time step that is at least `secs` long, as a pandas offset."""
    ladder = (
        (1, "1s"), (5, "5s"), (10, "10s"), (15, "15s"), (30, "30s"), (60, "1min"), (300, "5min"), (600, "10min"),
        (900, "15min"), (1800, "30min"), (3600, "1h"), (7200, "2h"), (21600, "6h"), (43200, "12h"), (86400, "24h"),
    )
    return next((name for size, name in ladder if size >= secs), "24h")


def _numeric_names(df: pd.DataFrame, skip: set[str]) -> list[str]:
    return [
        str(c)
        for c in df.columns
        if c not in skip
        and (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
        and not pd.api.types.is_datetime64_any_dtype(df[c])
    ]


def _matrix(df: pd.DataFrame, names: list[str]) -> np.ndarray:
    out = np.empty((len(df), len(names)), dtype=np.float64)
    for i, c in enumerate(names):
        out[:, i] = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    return out


def _echo(names: list[str], limit: int = 12) -> list[str]:
    return names if len(names) <= limit else names[:limit] + [f"+{len(names) - limit} more"]


def _bucket_seconds(bucket: str) -> float:
    try:
        secs = float(pd.Timedelta(pd.tseries.frequencies.to_offset(bucket)).total_seconds())
    except Exception as exc:
        raise ToolFail(f"bucket='{bucket}' is not a fixed time step", hint="Use a pandas offset such as '5min', '1h' or '30s'.") from exc
    if not secs > 0:
        raise ToolFail(f"bucket='{bucket}' is not a positive time step", hint="Use a pandas offset such as '5min', '1h' or '30s'.")
    return secs


def _grid(t: torch.Tensor, bucket_s: float, width: int) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Row of the regular grid each time falls in, the number of grid rows, and the grid times (bucket starts)."""
    b = torch.floor(t / bucket_s)
    b0 = b.min()
    rows = int((b.max() - b0).item()) + 1
    if rows * max(width, 1) > MAX_CELLS:
        raise ToolFail(
            f"bucket would make {rows:,} rows x {width} columns",
            hint="Use a coarser bucket (e.g. '15min'), or name fewer columns.",
        )
    return (b - b0).long(), rows, (b0 + torch.arange(rows, dtype=F64, device=t.device)) * bucket_s


def _wide(
    df: pd.DataFrame, cols: list[str], target: str | None, ctrl: list[str], group_by: str | None, panel: str | None,
    time_col: str | None, skip: set[str], bucket_s: float | None, method: str, warnings: list[str],
) -> _Table:
    reserved = skip | {c for c in (time_col, group_by, panel) if c} | set(ctrl)
    named = [require(df, c, "column") for c in cols]
    if target:
        require(df, target, "target")
        if not cols:
            named = _numeric_names(df, reserved)
        named = list(dict.fromkeys(named + [target]))
    elif not cols:
        named = _numeric_names(df, reserved)
    named = [c for c in named if c not in ctrl]
    nums, cats = [], []
    for c in named:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            raise ToolFail(f"column '{c}' is a time, not a measurement", hint="Pass it as time_field; correlate numeric or categorical columns.")
        (nums if _is_number(df[c]) else cats).append(c)
    for c in ctrl:
        if not _is_number(df[require(df, c, "control")]):
            raise ToolFail(f"control '{c}' is not numeric", hint=f"Numeric columns: {_numeric_names(df, set())[:30]}")
    if cats and method != "auto":
        raise ToolFail(
            f"column '{cats[0]}' is not numeric",
            hint="method='auto' measures categorical columns with Cramer's V and eta; other methods need numeric columns.",
        )
    if cats and bucket_s:
        raise ToolFail(f"bucket averages numbers; column '{cats[0]}' is categorical", hint="Drop bucket, or name only numeric columns.")
    if len(nums) + len(cats) < 2:
        label = _label_column(df, time_col, skip | {c for c in (group_by,) if c})
        series = f"series_field='{label}'" if label else "series_field"
        raise ToolFail(
            "need at least two columns to correlate",
            hint=f"Numeric columns: {_numeric_names(df, set())[:30] or 'none'} (id, time, lat and lon are used only when "
            f"named in columns=[...]). For long data (one row per reading) set {series} and value_field. "
            "Text columns named in columns get Cramer's V / eta.",
        )

    X = device.tensor(_matrix(df, nums + ctrl))
    X = torch.where(torch.isfinite(X), X, NAN)
    tab = _Table(X=X, names=nums, controls=ctrl)
    keep = torch.ones(len(df), dtype=torch.bool, device=X.device)
    lost = []
    if time_col:
        tab.t = device.tensor(seconds(df[time_col]))
        tab.clock = bool(pd.api.types.is_datetime64_any_dtype(df[time_col]))
        keep &= torch.isfinite(tab.t)
        lost.append("time")
        tab.used["time"] = time_col
    if group_by or panel:
        codes, labels = pd.factorize(df[group_by or panel], sort=True)
        tab.seg, tab.groups = device.tensor(codes, dtype=None).long(), len(labels)
        keep &= tab.seg >= 0
        lost.append("group")
        tab.within = bool(group_by)
        if panel:
            tab.used["panel"] = panel
    for c in cats:
        codes, labels = pd.factorize(df[c], sort=True)
        if len(labels) > MAX_LEVELS:
            raise ToolFail(
                f"column '{c}' has {len(labels):,} distinct values, too many for a category",
                hint=f"Categorical columns may have at most {MAX_LEVELS} values. Drop it from columns, or bin it first.",
            )
        tab.cats[c], tab.levels[c] = device.tensor(codes, dtype=None).long(), len(labels)
    if not bool(keep.all()):
        warnings.append(f"{int((~keep).sum())} rows skipped: no usable {' or '.join(lost)}")
    order = torch.nonzero(keep)[:, 0]
    if tab.t is not None:
        order = order[torch.argsort(tab.t[order], stable=True)]
    if tab.seg is not None:
        order = order[torch.argsort(tab.seg[order], stable=True)]
    if order.numel() != len(df) or not bool((order[1:] > order[:-1]).all()):
        tab.X = tab.X[order]
        tab.t = None if tab.t is None else tab.t[order]
        tab.seg = None if tab.seg is None else tab.seg[order]
        tab.cats = {c: v[order] for c, v in tab.cats.items()}
    if bucket_s and tab.X.shape[0]:
        row, rows, grid = _grid(tab.t, bucket_s, tab.X.shape[1])
        m = torch.isfinite(tab.X)
        sums = _zeros(rows, tab.X.shape[1]).index_add_(0, row, torch.where(m, tab.X, 0.0))
        tab.X = sums / _zeros(rows, tab.X.shape[1]).index_add_(0, row, m.to(F64))
        tab.t = grid
    if not cols:
        tab.used["columns"] = _echo(nums)
    return tab


def _long(
    df: pd.DataFrame, cols: list[str], target: str | None, ctrl: list[str], series_col: str, value_col: str,
    time_col: str, bucket_s: float | None, warnings: list[str],
) -> _Table:
    secs = seconds(df[time_col])
    vals = pd.to_numeric(df[value_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    codes, labels = pd.factorize(df[series_col], sort=True)
    names = [str(v) for v in labels]
    wanted = list(dict.fromkeys(cols + ([target] if target else []) + ctrl))
    for w in wanted:
        if w not in names:
            close = difflib.get_close_matches(w, names, n=3, cutoff=0.5)
            raise ToolFail(
                f"'{w}' is not a series in '{series_col}'",
                hint=f"{'Did you mean ' + ', '.join(close) + '? ' if close else ''}Series: {names[:30]}",
            )
    analysed = [c for c in (cols or names) if c not in ctrl]
    if target and target not in analysed:
        analysed.append(target)
    chosen = analysed + ctrl
    if len(analysed) < 2:
        raise ToolFail("need at least two series to correlate", hint=f"Series in '{series_col}': {names[:30]}")
    remap = np.full(len(names) + 1, -1, dtype=np.int64)
    where = {name: i for i, name in enumerate(names)}
    remap[[where[c] for c in chosen]] = np.arange(len(chosen))
    col = remap[codes]
    usable = np.isfinite(secs) & np.isfinite(vals) & (codes >= 0)
    if not usable.all():
        warnings.append(f"{int((~usable).sum())} rows skipped: missing time, series or value")
    pick = usable & (col >= 0)
    width = len(chosen)
    tab = _Table(X=_zeros(0, width), names=analysed, controls=ctrl)
    tab.clock = bool(pd.api.types.is_datetime64_any_dtype(df[time_col]))
    tab.used = {"series": series_col, "value": value_col, "time": time_col}
    if not pick.any():
        tab.t = _zeros(0)
        return tab
    t = device.tensor(secs[pick])
    if bucket_s:
        row, rows, grid = _grid(t, bucket_s, width)
    else:
        grid, row = torch.unique(t, sorted=True, return_inverse=True)
        rows = int(grid.numel())
        if rows * width > MAX_CELLS:
            raise ToolFail(f"pivot would make {rows:,} rows x {width} columns", hint="Set bucket= (e.g. '5min'), or name fewer columns.")
    cell = row * width + device.tensor(col[pick], dtype=None).long()
    cnt = _zeros(rows * width).index_add_(0, cell, torch.ones_like(t))
    tab.X = (_zeros(rows * width).index_add_(0, cell, device.tensor(vals[pick])) / cnt).reshape(rows, width)
    tab.t = grid
    span = float(t.max() - t.min())
    if span > 0:
        tab.cadence = span * int((cnt.reshape(rows, width).sum(0) > 0).sum()) / max(int(pick.sum()), 1)
    doubled = int((cnt > 1).sum())
    if doubled and not bucket_s:
        warnings.append(f"{doubled} (time, series) cells held several readings and were averaged; check series_field")
    return tab


class _Nothing(Exception):
    """Nothing could be tested. A property of the data, not a caller error: reported as ok with tested=0 and a hint."""

    def __init__(self, reason: str, hint: str) -> None:
        super().__init__(reason)
        self.reason, self.hint = reason, hint


def _block(a: np.ndarray, b: np.ndarray, stat: str, r: np.ndarray, p: np.ndarray, n: np.ndarray, **extra: np.ndarray) -> dict[str, np.ndarray]:
    """Pairs of one statistic as equal-length arrays; optional columns default to 'not applicable'."""
    size = len(r)
    out = {
        "a": a, "b": b, "stat": np.full(size, stat, dtype=object), "r": r, "p": p, "n": n,
        "lag": np.zeros(size), "n_eff": np.full(size, np.nan), "break_row": np.full(size, -1, dtype=np.int64),
        "r_within": np.full(size, np.nan), **{flag: np.zeros(size, dtype=bool) for flag in FLAGS},
    }
    out.update(extra)
    return out


def _p_from_r(r: np.ndarray, dof: np.ndarray) -> np.ndarray:
    """Two-sided p of a correlation under the t distribution with `dof` degrees of freedom (NaN when dof <= 0: not estimable).

    Closed form on the already-reduced r and n arrays (scipy.special, CPU):
    P(|T| > t) = I_{1 - r^2}(dof / 2, 1 / 2).
    """
    safe = np.where(dof > 0, dof, 1.0)
    p = special.betainc(safe / 2.0, 0.5, np.clip((1.0 - r) * (1.0 + r), 0.0, 1.0))
    return np.where(dof > 0, p, np.nan)


def _pair_matrices(
    Z: torch.Tensor, stat: str, ti: int | None, others: list[int]
) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, ...] | None]:
    """r, n (and Kendall's z, S, tied) for one block of rows: [k, k] for all pairs, [1, k - 1] against a target column."""
    if stat == "kendall":
        tau, cnt, extra = _kendall(Z)
        if ti is None:
            return tau, cnt, extra
        return tau[ti : ti + 1][:, others], cnt[ti : ti + 1][:, others], tuple(m[ti : ti + 1][:, others] for m in extra)
    pk = _pack(_standardise(Z))
    if ti is None:
        return (*_pearson(pk), None)
    return (*_pearson(tuple(x[:, ti : ti + 1] for x in pk), tuple(x[:, others] for x in pk)), None)


def _numeric_pairs(
    X: torch.Tensor, names: list[str], ctrl: list[str], tab: _Table, target: str | None, stat: str, max_lag: int,
    rolling: int | None, min_n: int, alpha: float, ordered: bool, warnings: list[str], assumptions: list[str],
) -> tuple[dict[str, np.ndarray], torch.Tensor | None, torch.Tensor, list[str]]:
    """Every numeric pair that can be tested, as arrays: r, p, n, lag, n_eff and flags.

    X is [rows, analysed | controls] after detrending. Returns (pairs, lag-1
    autocorrelation per analysed column or None, X and names without the
    columns the controls explain entirely).
    """
    dev, n_rows, k, kc = X.device, int(X.shape[0]), len(names), len(ctrl)
    rank = stat == "spearman"
    here = torch.isfinite(X[:, :k])
    ragged = not bool((here.all(1) | ~here.any(1)).all())
    Z, gone, singular = _prepare(X, k, rank, kc)
    if singular:
        raise ToolFail(
            "control columns are linearly dependent (or constant on the complete rows)",
            hint="Drop one control: a control must not be a combination of the others.",
        )
    if kc:
        complete = int(torch.isfinite(X).all(1).sum())
        if complete < n_rows:
            warnings.append(f"control: {n_rows - complete:,} of {n_rows:,} rows unused (a column is missing there)")
        assumptions.append(f"partial correlation: linear effect of {_echo(ctrl, 4)} removed; df reduced by {kc}")
    if bool(gone.any()):
        gone_np = device.numpy(gone)
        explained = [n for n, g in zip(names, gone_np) if g]
        warnings.append(f"dropped {len(explained)} column(s) fully explained by the controls: {_echo(explained, 5)}")
        if target in explained:
            raise _Nothing(f"target '{snippet(target, 40)}' is fully explained by the controls", "Use other controls.")
        keep = torch.nonzero(~gone)[:, 0]
        Z, X = Z[:, keep], torch.cat([X[:, :k][:, keep], X[:, k:]], dim=1)
        names = [n for n, g in zip(names, gone_np) if not g]
        k = len(names)
    labels = np.array(names, dtype=object)

    ti = names.index(target) if target else None
    others = [i for i in range(k) if i != ti]
    if ti is None:
        ia, ib = torch.triu_indices(k, k, 1, device=dev)
    else:
        ia = torch.full((len(others),), ti, dtype=torch.long, device=dev)
        ib = torch.tensor(others, dtype=torch.long, device=dev)
    size = int(ia.numel())

    def take(mat: torch.Tensor) -> torch.Tensor:
        return mat[ia, ib] if ti is None else mat.reshape(-1)

    kendall, tried = None, 1
    lag = _zeros(size)
    Zs = _standardise(_rank(Z) if stat == "kendall" else Z) if ordered else None
    if size == 0:
        r, cnt = _zeros(0), _zeros(0)
    elif max_lag:
        r_mat, n_mat, lag_mat, tried = _lag_search(_pack(Zs), ti, others, max_lag, min_n, tab.seg)
        r, cnt, lag = take(r_mat), take(n_mat), take(lag_mat)
        assumptions.append(f"p at the best lag is Sidak-corrected for the {tried} lags tried")
        if rank:
            assumptions.append("lagged spearman: each series is ranked once, before shifting")
    elif rank and ragged and not kc and n_rows * (len(others) if ti is not None else k * k) <= EXACT_RANK_CELLS:
        r_mat, n_mat = _spearman_exact(X[:, :k] if ti is None else X[:, ti : ti + 1], X[:, :k] if ti is None else X[:, others])
        r, cnt = take(r_mat), take(n_mat)
    else:
        r_mat, n_mat, extra = _pair_matrices(Z, stat, ti, others)
        r, cnt = take(r_mat), take(n_mat)
        if extra is not None:
            kendall = tuple(take(m) for m in extra)
            assumptions.append(f"kendall p: exact up to n={KENDALL_EXACT} without ties, else normal approximation with tie correction")
        if rank and ragged and not kc:
            assumptions.append("spearman: columns have different gaps and each is ranked over its own rows (approximate)")
    tested = torch.isfinite(r) & (cnt >= min_n)
    short = int((cnt < min_n).sum())
    if short:
        warnings.append(f"{short:,} pairs skipped: fewer than min_n={min_n} shared rows")
    flat_pairs = int(((cnt >= min_n) & ~torch.isfinite(r)).sum())
    if flat_pairs:
        warnings.append(f"{flat_pairs:,} pairs skipped: one side is constant over the shared rows")

    r1, n_eff = None, cnt
    if ordered:
        r1 = _lag1(Zs, tab.seg)
        rho = (r1[ia] * r1[ib]).clamp(max=0.999999)
        n_eff = torch.minimum(cnt, cnt * (1 - rho) / (1 + rho))
        assumptions.append("p uses n_eff = n(1 - r1a*r1b)/(1 + r1a*r1b) from each series' lag-1 autocorrelation")

    decoupled = torch.zeros(size, dtype=torch.bool, device=dev)
    flat, break_row = torch.zeros_like(decoupled), torch.zeros(size, dtype=torch.long, device=dev)
    if rolling is not None and ti is not None and size:
        values = Z if not (rank or stat == "kendall") else X[:, :k]
        if rank and kc:
            refit = _prepare(X, k, False, kc)
            values = Z if refit[2] else refit[0]
        R = _standardise(_despike(values))
        aligned = _shift(R[:, others], torch.where(tested, lag, 0.0).long()) if max_lag else R[:, others]
        decoupled, break_row, flat, swing = _rolling(R[:, ti], aligned, rolling)
        decoupled, flat = decoupled & tested, flat & tested
        if bool((swing & tested).any()):
            warnings.append(
                f"{int((swing & tested).sum())} column(s) dipped below {BREAK_LOW} at rolling={rolling} but within their "
                "own usual scatter, so they are not flagged; a longer window steadies r"
            )
        if bool(decoupled.any()):
            before = torch.arange(n_rows, device=dev)[:, None] < (break_row - (rolling - 1))[None, :]
            a_pre, b_pre = torch.where(before, R[:, ti : ti + 1], NAN), torch.where(before, aligned, NAN)
            r_pre, n_pre = _paired(a_pre, b_pre)
            r1_pre = torch.nan_to_num(_paired(a_pre[:-1], a_pre[1:])[0]) * torch.nan_to_num(_paired(b_pre[:-1], b_pre[1:])[0])
            eff_pre = torch.minimum(n_pre, n_pre * (1 - r1_pre.clamp(max=0.999999)) / (1 + r1_pre.clamp(max=0.999999)))
            p_pre = _p_from_r(np.nan_to_num(device.numpy(r_pre)), device.numpy(eff_pre) - 2 - kc)
            tracked = device.tensor(p_pre <= alpha, dtype=None)
            unsure = int((decoupled & ~tracked).sum())
            if unsure:
                warnings.append(
                    f"{unsure} column(s) dipped but their earlier correlation is not significant once autocorrelation "
                    "is counted, so they are not flagged; detrend='diff' gives a sharper test"
                )
            decoupled &= tracked
        assumptions.append(
            f"DECOUPLED: rolling Pearson r (spikes set aside) stays below {BREAK_LOW} in windows where the earlier fit "
            f"predicts {BREAK_HIGH} or more, after a median of {BREAK_HIGH}+ and a significant earlier correlation"
        )
        if kc:
            warnings.append("control is fitted over the whole series, so a column that broke away bends its own fit and DECOUPLED is less sensitive: check without control too")
        if rolling < 30:
            warnings.append(f"rolling={rolling} is short: r over so few rows is noisy, so DECOUPLED can be a false alarm; use 30 or more")
        if n_rows < MIN_SPANS * rolling:
            warnings.append(f"rolling={rolling} needs {int(MIN_SPANS * rolling)} rows or more to detect a break (got {n_rows})")

    simpson, r_within = torch.zeros(size, dtype=torch.bool, device=dev), None
    if tab.within and size:
        sizes = torch.bincount(tab.seg, minlength=tab.groups)
        starts = device.numpy(torch.cumsum(sizes, 0) - sizes)
        big = torch.nonzero(sizes >= min_n)[:, 0]
        if big.numel() > MAX_GROUPS:
            warnings.append(f"within-group check used the {MAX_GROUPS} largest of {big.numel()} groups")
        if not big.numel():
            warnings.append(f"no group has min_n={min_n} rows, so within-group correlations were not computed")
        big = big[torch.argsort(sizes[big], descending=True, stable=True)][:MAX_GROUPS]
        sizes = device.numpy(sizes)
        valid, against, w_sum, w_n = (_zeros(size) for _ in range(4))
        for g in device.numpy(big).tolist():
            Zg, _, bad = _prepare(X[int(starts[g]) : int(starts[g] + sizes[g])], k, rank, kc)
            if bad:
                continue
            rg, ng = (take(m) for m in _pair_matrices(Zg, stat, ti, others)[:2])
            fine = torch.isfinite(rg) & (ng >= min_n)
            valid += fine
            against += fine & (rg.abs() >= SIMPSON_R) & (torch.sign(rg) == -torch.sign(r))
            w_sum += torch.where(fine, rg * ng, 0.0)
            w_n += torch.where(fine, ng, 0.0)
        simpson = tested & (valid >= 2) & (against > valid / 2)
        r_within = torch.where(w_n > 0, w_sum / w_n.clamp(min=1.0), NAN)
        assumptions.append(f"SIMPSON: pooled sign opposite to most groups, counting groups with |r| >= {SIMPSON_R}; r_within is the n-weighted mean of group r")
        between = int((tested & (r.abs() >= BETWEEN_R) & (r_within.abs() < SIMPSON_R)).sum())
        if between:
            warnings.append(
                f"{between} pair(s) have |r| >= {BETWEEN_R} pooled but |r_within| < {SIMPSON_R}: the link is between "
                "groups, not inside them, so p overstates it"
            )

    idx = torch.nonzero(tested)[:, 0]
    r_np, n_np, eff_np = (device.numpy(v[idx]) for v in (r, cnt, n_eff))
    if kendall is not None:
        z_np = device.numpy(kendall[0][idx]) * np.sqrt(eff_np / np.maximum(n_np, 1.0))
        p_np = np.where(np.isfinite(z_np), special.erfc(np.abs(z_np) / math.sqrt(2.0)), 1.0)
        exact = _kendall_exact(n_np, device.numpy(kendall[1][idx]))
        p_np = np.where(np.isfinite(exact) & ~device.numpy(kendall[2][idx]) & (eff_np >= n_np), exact, p_np)
    else:
        p_np = _p_from_r(r_np, eff_np - 2 - kc)
    blind = (eff_np - 2 - kc) < 1
    p_np = np.where(blind, np.nan, p_np)
    if tried > 1:
        p_np = -np.expm1(tried * np.log1p(-np.minimum(p_np, 1.0 - 1e-16)))
    pairs = _block(
        labels[device.numpy(ia[idx])], labels[device.numpy(ib[idx])], stat, r_np, p_np, n_np,
        lag=device.numpy(lag[idx]),
        n_eff=eff_np if ordered else np.full(len(r_np), np.nan),
        LOW_N=(eff_np - kc) < min_n,
        SIMPSON=device.numpy(simpson[idx]),
        DECOUPLED=device.numpy(decoupled[idx]),
        CONSTANT=device.numpy(flat[idx]),
        NOT_ESTIMABLE=blind,
        break_row=np.where(device.numpy(decoupled[idx]), device.numpy(break_row[idx]), -1),
    )
    if r_within is not None:
        pairs["r_within"] = device.numpy(r_within[idx])
    return pairs, r1, X, names


def _categorical_pairs(
    num: torch.Tensor, names: list[str], cat_names: list[str], tab: _Table, target: str | None, min_n: int, warnings: list[str]
) -> list[dict[str, np.ndarray]]:
    """Cramer's V for categorical pairs and eta for categorical x numeric pairs (the target is always `a`)."""
    k, c = len(names), len(cat_names)
    labels = np.array(names + cat_names, dtype=object)
    codes = torch.stack([tab.cats[name] for name in cat_names], dim=1)
    res = _categorical(codes, [tab.levels[name] for name in cat_names], _standardise(num))
    ci, ni = (grid.reshape(-1) for grid in np.meshgrid(np.arange(c), np.arange(k), indexing="ij"))
    cu = np.triu_indices(c, 1)
    want_eta, want_v = np.ones(len(ci), dtype=bool), np.ones(len(cu[0]), dtype=bool)
    if target in cat_names:
        tc = cat_names.index(target)
        want_eta, want_v = ci == tc, (cu[0] == tc) | (cu[1] == tc)
    elif target:
        want_eta, want_v = ni == names.index(target), np.zeros(len(cu[0]), dtype=bool)

    eta, eta_n, eta_lv = (device.numpy(res[key]).reshape(-1) for key in ("eta", "eta_n", "eta_levels"))
    good = want_eta & np.isfinite(eta) & (eta_n >= min_n)
    with np.errstate(divide="ignore", invalid="ignore"):
        e2 = eta[good] ** 2
        d1, d2 = eta_lv[good] - 1, eta_n[good] - eta_lv[good]
        f_stat = (e2 / d1) / ((1 - e2) / d2)
    p_eta = np.where(np.isfinite(f_stat), special.fdtrc(d1, d2, np.where(np.isfinite(f_stat), f_stat, 1.0)), 0.0)
    a_eta, b_eta = labels[k + ci[good]], labels[ni[good]]
    if target and target not in cat_names:
        a_eta, b_eta = b_eta, a_eta

    v, v_n, chi2, dof = (device.numpy(res[key])[cu] for key in ("v", "v_n", "v_chi2", "v_dof"))
    fine = want_v & np.isfinite(v) & (v_n >= min_n)
    a_v, b_v = labels[k + cu[0][fine]], labels[k + cu[1][fine]]
    if target in cat_names:
        swap = b_v == target
        a_v, b_v = np.where(swap, b_v, a_v), np.where(swap, a_v, b_v)
    skipped = int((want_eta & ~good).sum() + (want_v & ~fine).sum())
    if skipped:
        warnings.append(f"{skipped} categorical pairs skipped: fewer than min_n={min_n} shared rows or a single level")
    return [
        _block(a_eta, b_eta, "eta", eta[good], p_eta, eta_n[good]),
        _block(a_v, b_v, "cramers_v", v[fine], special.chdtrc(dof[fine], chi2[fine]), v_n[fine]),
    ]


def _pair_table(
    blocks: list[dict[str, np.ndarray]], tab: _Table, ordered: bool, rolling: bool
) -> tuple[pd.DataFrame, np.ndarray, dict[str, int], np.ndarray]:
    """One table for every case, strongest |r| first: a, b, stat, r, p, q, n, lag (+ n_eff, flags, break_at, r_within).

    Also returns the break row per pair (-1 when none) in table order, how many pairs carry each flag, and which
    pairs count towards 'k of n significant' (not NOT_ESTIMABLE or ROW_STEPS), in table order.
    q-values are taken over the pairs that have a p-value (NOT_ESTIMABLE pairs have none and get no q).
    """
    cols = {key: np.concatenate([b[key] for b in blocks]) for key in blocks[0]}
    total = len(cols["r"])
    q = np.full(total, np.nan)
    has_p = np.isfinite(cols["p"])
    q[has_p] = device.numpy(_bh(device.tensor(cols["p"][has_p])))
    order = np.argsort(-np.abs(cols["r"]), kind="stable")
    place = np.empty(total, dtype=np.int64)
    place[order] = np.arange(total)
    flags: list[list[str]] = [[] for _ in range(total)]
    for name in FLAGS:
        for i in place[np.flatnonzero(cols[name])]:
            flags[i].append(name)
    table = pd.DataFrame({
        "a": cols["a"][order], "b": cols["b"][order], "stat": cols["stat"][order], "r": cols["r"][order],
        "p": cols["p"][order], "q": q[order], "n": cols["n"][order].astype(np.int64), "lag": cols["lag"][order].astype(np.int64),
    })
    if ordered:
        table["n_eff"] = cols["n_eff"][order]
    table["flags"] = flags
    rows_at = cols["break_row"][order]
    if rolling:
        hit = rows_at >= 0
        if tab.t is None:
            table["break_at"] = pd.array(np.where(hit, rows_at, 0), dtype="Int64")
            table.loc[~hit, "break_at"] = pd.NA
        else:
            when = np.where(hit, device.numpy(tab.t)[np.maximum(rows_at, 0)], np.nan)
            table["break_at"] = pd.to_datetime(when, unit="s", utc=True) if tab.clock else when
    if tab.within:
        table["r_within"] = cols["r_within"][order]
    counted = ~np.logical_or.reduce([cols[name].astype(bool) for name in UNCOUNTED])[order]
    return table, rows_at, {name: int(cols[name].sum()) for name in FLAGS}, counted


def _span(secs: float) -> str:
    for unit, size in (("d", 86400.0), ("h", 3600.0), ("min", 60.0)):
        if secs >= size:
            return f"{sig(secs / size, 3)} {unit}"
    return f"{sig(secs, 3)} s"


def _headline(row: dict[str, Any], step_s: float | None, alpha: float) -> str:
    a, b, lag = snippet(row["a"], 28), snippet(row["b"], 28), int(row["lag"])
    flags = row.get("flags") or []
    value = float(row["r"])
    r = f"r {sig(value, 4)}" if 0.995 <= abs(value) < 1 else f"r {value:.2f}"
    if "NOT_ESTIMABLE" in flags:
        r += " (p not estimable)"
    elif "ROW_STEPS" not in flags and not float(row["q"]) <= alpha:
        r += " (not significant)"
    if not lag:
        return f"{a} ~ {b}: {row['stat']} {r}"
    lead, follow = (a, b) if lag > 0 else (b, a)
    if "ROW_STEPS" in flags:
        return f"{lead} leads {follow} by {abs(lag)} row{'' if abs(lag) == 1 else 's'} (not a time lag), {r}"
    span = f" ({_span(abs(lag) * step_s)})" if step_s else ""
    return f"{lead} leads {follow} by {abs(lag)} step{'' if abs(lag) == 1 else 's'}{span}, {r}"


def _warn_between(
    table: pd.DataFrame, passing: np.ndarray, X: torch.Tensor, names: list[str], tab: _Table, panel: str, warnings: list[str]
) -> None:
    """Warn when the headline pair's columns differ mostly in level between the series of a panel (lag 0, pooled r)."""
    top = table.iloc[int(passing[0]) if len(passing) else 0]
    if top["stat"] in ("eta", "cramers_v") or top["a"] not in names or top["b"] not in names or tab.seg is None:
        return
    share = _between_share(X[:, [names.index(top["a"]), names.index(top["b"])]], tab.seg, tab.groups)
    if bool((share > BETWEEN_SHARE).any()):
        warnings.append(
            f"levels differ between '{snippet(panel, 30)}' series; pooled r mixes between- and within-series "
            f"association: set group_by='{snippet(panel, 30)}' for r_within"
        )


def _when(at: Any) -> Any:
    """break_at for the result: an ISO time, or the row number / numeric time as it is."""
    return iso(at) if isinstance(at, pd.Timestamp) else sig(at, 10)


def _shown(rec: dict[str, Any]) -> dict[str, Any]:
    """One pair as the caller sees it: rounded, with the optional keys only when they say something."""
    row: dict[str, Any] = {
        "a": snippet(rec["a"], 60), "b": snippet(rec["b"], 60), "stat": rec["stat"], "r": sig(rec["r"], 4),
        "p": sig(rec["p"], 3), "q": sig(rec["q"], 3), "n": int(rec["n"]), "lag": int(rec["lag"]),
    }
    n_eff = rec.get("n_eff")
    if n_eff is not None and np.isfinite(n_eff) and n_eff < rec["n"] - 0.5:
        row["n_eff"] = sig(n_eff, 3)
    if rec["flags"]:
        row["flags"] = list(rec["flags"])
    at = rec.get("break_at")
    if at is not None and not pd.isna(at):
        row["break_at"] = _when(at)
    within = rec.get("r_within")
    if within is not None and np.isfinite(within):
        row["r_within"] = sig(within, 3)
    return row


@tool
def correlate(
    data: Annotated[
        str | list[dict[str, Any]],
        Field(description='Wide table (one numeric column per variable) or long (one row per reading, see series_field).'),
    ],
    columns: Annotated[
        list[str] | None,
        Field(description="Columns (series names for long data) to correlate. Default: every numeric column except id, time, lat, lon. Text columns named here get bias-corrected Cramer's V / eta."),
    ] = None,
    target: Annotated[
        str | None,
        Field(description='Test only this column against every other (it is `a` in each pair). Required by rolling.'),
    ] = None,
    method: Annotated[
        Literal["auto", "pearson", "spearman", "kendall"],
        Field(description="auto = spearman for numeric pairs, bias-corrected Cramer's V / eta for text; pearson = linear; kendall = tau-b for small samples (at most 30 columns x 5,000 rows; no control or max_lag)."),
    ] = "auto",
    max_lag: Annotated[
        int,
        Field(description='Search lags -max_lag..max_lag (rows or buckets) and report each pair at its largest |r|; lag > 0 = a leads b. Needs target or at most 50 columns.', ge=0, le=MAX_LAG),
    ] = 0,
    time_field: Annotated[
        str | None,
        Field(description='Time column ordering the rows.'),
    ] = None,
    bucket: Annotated[
        str | None,
        Field(description="Resample by mean onto a regular grid first (pandas offset, e.g. '5min') so different cadences line up."),
    ] = None,
    series_field: Annotated[
        str | None,
        Field(description="Column naming each row's series. Long data is pivoted to one column per series; on a wide table lags, detrending and autocorrelation stay inside each series. Default: a label column with one row per label and time, when there is a single value column."),
    ] = None,
    value_field: Annotated[
        str | None,
        Field(description='Long data: reading column.'),
    ] = None,
    control: Annotated[
        list[str] | None,
        Field(description='Partial correlation: remove the linear effect of these columns first (complete rows only).'),
    ] = None,
    detrend: Annotated[
        Literal["none", "diff", "linear"],
        Field(description='Remove trend first (in a storm everything trends): diff = change from the previous row, linear = residual of a fit against time.'),
    ] = "none",
    group_by: Annotated[
        str | None,
        Field(description='Also correlate inside each group (r_within) and flag SIMPSON where the pooled sign opposes most groups.'),
    ] = None,
    rolling: Annotated[
        int | None,
        Field(description='Window in rows (20 or more, about 3.5 windows of data): rolling r of each column against target; DECOUPLED = r fell below 0.3 and stayed after a median of 0.6+ (break_at = end of the first such window); CONSTANT = flat for a window.', ge=MIN_WINDOW),
    ] = None,
    min_abs: Annotated[float, Field(description='List only pairs with |r| at or above this.', ge=0.0, le=1.0)] = 0.0,
    alpha: Annotated[float, Field(description="False-discovery level: pairs with q <= alpha count as significant.", gt=0.0, le=1.0)] = 0.05,
    min_n: Annotated[
        int,
        Field(description="Skip pairs sharing fewer rows. LOW_N marks pairs whose effective n (after autocorrelation and controls) is below it.", ge=3),
    ] = 10,
    top_k: Annotated[int, Field(description='Pairs to list, strongest |r| first.', ge=1, le=50)] = 10,
    save_as: Annotated[
        str | None,
        Field(description='Handle for the full pair table.'),
    ] = None,
) -> dict[str, Any]:
    """Correlate numeric columns of a table or sensor time series, fast on large tables: Pearson, Spearman, Kendall,
    partial, lagged (lead/lag) and rolling.

    Returns the strongest pairs (r, p, FDR q, n, lag), Simpson-reversal and decoupling flags, and a handle to the
    full pair table. Not for anomalous readings within one series (use detect_anomalies).
    """
    cols, ctrl = _as_list(columns), _as_list(control)
    if method not in METHODS:
        raise ToolFail(f"unknown method '{method}'", hint=f"Valid methods: {list(METHODS)}")
    if detrend not in DETRENDS:
        raise ToolFail(f"unknown detrend '{detrend}'", hint=f"Valid values: {list(DETRENDS)}")
    max_lag = int(max_lag or 0)
    if not 0 <= max_lag <= MAX_LAG:
        raise ToolFail(f"max_lag={max_lag} is out of range", hint=f"Use 0 to {MAX_LAG}.")
    min_n = int(min_n)
    if min_n < 3:
        raise ToolFail(f"min_n={min_n} is too small", hint="Use min_n of 3 or more; a correlation of two points is always +-1.")
    if not 0 < alpha <= 1:
        raise ToolFail(f"alpha={alpha} is out of range", hint="Use a false-discovery level between 0 and 1, e.g. 0.05.")
    if not 0 <= min_abs <= 1:
        raise ToolFail(f"min_abs={min_abs} is out of range", hint="Use a value between 0 and 1, e.g. 0.5.")
    top_k = max(1, min(int(top_k), 50))
    if rolling is not None:
        rolling = int(rolling)
        if rolling < MIN_WINDOW:
            raise ToolFail(
                f"rolling={rolling} is too short",
                hint=f"Use a window of at least {MIN_WINDOW} rows: r over fewer rows swings too much to tell a break from noise.",
            )
        if not target:
            raise ToolFail("rolling needs target", hint="Set target= to the reference column every other column is compared with.")
    if target and target in ctrl:
        raise ToolFail(f"target '{target}' is also a control", hint="Remove it from control.")
    if method == "kendall" and (ctrl or max_lag):
        raise ToolFail(
            "kendall does not support control or max_lag",
            hint="Use method='spearman' (rank based as well) for partial or lagged correlation.",
        )
    if group_by and (max_lag or rolling is not None or bucket or series_field or value_field):
        raise ToolFail(
            "group_by cannot be combined with max_lag, rolling, bucket, series_field or value_field",
            hint=f"Those need one time series per column. To lag or detrend inside each series use series_field='{group_by}' "
            "without group_by; or filter one group first with query_data.",
        )
    bucket_s = _bucket_seconds(bucket) if bucket else None
    stat = "spearman" if method == "auto" else method

    df = _read(data)
    warnings: list[str] = []
    assumptions: list[str] = []
    for what, name in (("series_field", series_field), ("group_by", group_by)):
        if name:
            require(df, name, what)
    found = roles(df, time=time_field, value=value_field, entity=series_field)
    lower = {str(c).lower(): str(c) for c in df.columns}
    skip = {c for c in (found.id, found.time, found.lat, found.lon) if c}
    named = cols + ([target] if target else [])
    series_col = found.entity if series_field else (next((lower[n] for n in SERIES_NAMES if n in lower), None) or found.entity)
    by_name = None if series_field else series_col
    if not series_col and not group_by:
        series_col = _series_key(df, found.time, skip | set(named) | set(ctrl) | {c for c in (found.value,) if c})
    wide = (
        bool(series_field) and not value_field
        and len(_numeric_names(df, skip | {series_field})) >= 2 and all(c in df.columns for c in named)
    )
    is_long = bool(value_field) or (bool(series_field) and not wide)
    if wide and (bucket_s or rolling is not None):
        raise ToolFail(
            "series_field on a wide table cannot be combined with bucket or rolling",
            hint="bucket and rolling need one series per column: filter one series first with query_data, or drop series_field.",
        )
    value_col = found.value
    if not is_long and not group_by and not wide:
        rest = _numeric_names(df, skip | {series_col} if series_col else skip)
        if not value_col and len(rest) == 1 and series_col and found.time:
            value_col = rest[0]
        is_long = (
            len(rest) < 2
            and bool(series_col and value_col and found.time)
            and not (named and all(c in df.columns for c in named))
        )
    if bucket_s and not found.time:
        raise ToolFail("bucket needs a time column", hint=f"Set time_field. Columns: {list(map(str, df.columns))[:30]}")
    if is_long:
        missing = [w for w, c in (("series_field", series_col), ("value_field", value_col), ("time_field", found.time)) if not c]
        if missing:
            raise ToolFail(
                f"long data needs {' and '.join(missing)}",
                hint=f"Name the column for each (series label, numeric reading, time). Columns: {list(map(str, df.columns))[:30]}",
            )
        if not _is_number(df[value_col]):
            raise ToolFail(f"value_field '{value_col}' is not numeric", hint=f"Numeric columns: {_numeric_names(df, set())[:30] or 'none'}")
        tab = _long(df, cols, target, ctrl, series_col, value_col, found.time, bucket_s, warnings)
    else:
        time_col, panel = found.time, None
        needs_order = bool(bucket_s or max_lag or rolling is not None or detrend != "none")
        if time_col and not time_field and not needs_order:
            empty = int(df[time_col].isna().sum())
            if empty > 0.05 * len(df):
                warnings.append(
                    f"time column '{time_col}' is empty in {empty:,} of {len(df):,} rows, so rows are treated as "
                    "unordered; set time_field to order by another column"
                )
                time_col = None
        taken = set(named) | set(ctrl)
        if wide:
            if series_field in taken:
                raise ToolFail(
                    f"series_field '{snippet(series_field, 40)}' is also named in columns, target or control",
                    hint="series_field names the series of each row; take it out of columns/target/control, or drop series_field.",
                )
            try:
                labels = int(df[series_field].nunique(dropna=True))
            except TypeError:
                labels = len(df)
            if labels > len(df) // 2:
                raise ToolFail(
                    f"series_field '{snippet(series_field, 40)}' has a different value in almost every row, so it names no series",
                    hint="Set series_field to the column naming each series (a station, sensor or zone id), or drop it.",
                )
            panel = series_field
            if time_col:
                timed = df[time_col].notna() & df[series_field].notna()
                twice = int(df.loc[timed, [series_field, time_col]].duplicated().sum())
                if twice > 0.05 * int(timed.sum()):
                    warnings.append(
                        f"{twice:,} rows repeat a ('{snippet(series_field, 30)}', time) pair, so '{snippet(series_field, 30)}' "
                        "does not name one series per time: check series_field"
                    )
        elif time_col and not group_by and not bucket_s and rolling is None:
            if series_col and series_col not in taken | {time_col} and is_panel(df, time_col, series_col):
                panel = series_col
            elif by_name:
                panel = _series_key(df, time_col, skip | taken | {by_name, *(c for c in (found.value,) if c)})
        if panel:
            assumptions.append(f"panel: rows are ordered inside each '{snippet(panel, 40)}'; lags, detrending and autocorrelation never cross series")
        if target and target not in df.columns:
            _missing_target(df, target, found.value, skip)
        tab = _wide(df, cols, target, ctrl, group_by, panel, time_col, skip, bucket_s, method, warnings)
    X, names, ctrl = tab.X, list(tab.names), list(tab.controls)
    n_rows = int(X.shape[0])
    ordered = tab.t is not None or max_lag > 0 or rolling is not None or detrend != "none"

    try:
        if n_rows == 0:
            raise _Nothing("no usable rows", "Check the time, series and value columns shown in used.")

        step_s = bucket_s
        row_steps = False
        if tab.t is not None and n_rows > 1 and not bucket_s:
            gaps = tab.t[1:] - tab.t[:-1]
            if tab.seg is not None:
                gaps = gaps[tab.seg[1:] == tab.seg[:-1]]
            moving = gaps[gaps > 0]
            repeats = int((gaps == 0).sum())
            by_step = bool(max_lag or rolling is not None or detrend == "diff")
            row_steps = bool(by_step and repeats and (not moving.numel() or repeats > ROW_STEP_SHARE * int(gaps.numel())))
            if row_steps:
                warnings.append(
                    f"{repeats:,} rows repeat a timestamp, so one step is a row, not a time step: set series_field= "
                    "to the column naming each series, or bucket= (one row per time step)"
                )
            if moving.numel():
                step_s = float(moving.median())
            if row_steps or not moving.numel():
                pass
            elif repeats and by_step:
                warnings.append(
                    f"{repeats:,} rows repeat a timestamp, so a few steps are rows, not time steps: drop the "
                    "duplicate rows or set bucket="
                )
            elif 2 * repeats > int(gaps.numel()) and not tab.within:
                warnings.append(
                    f"{repeats:,} rows repeat a timestamp (several series interleaved?), so p does not see each "
                    "series' autocorrelation: set group_by= to the column naming the series, or bucket="
                )
            elif by_step and float(moving.max()) > 2 * step_s:
                warnings.append(f"time steps are uneven (median {sig(step_s, 3)}, max {sig(float(moving.max()), 3)} s): set bucket= for equal steps")
        if not tab.clock or row_steps:
            step_s = None

        present = torch.isfinite(X)
        scale = torch.where(present, X.abs(), 0.0).amax(0)
        shift = torch.floor(torch.log2(torch.where(scale > 0, scale, 1.0)))
        X, scale = torch.ldexp(X, -shift), torch.ldexp(scale, -shift)
        tab.X = X
        panel_name = tab.used.get("panel")
        centred = bool(panel_name and tab.seg is not None and not tab.within and max_lag and detrend == "none")
        if centred:
            X = _centre(X, tab.seg, tab.groups)
            assumptions.append(
                f"panel lag: each series' own mean removed first, so the lag is a within-series lead/lag, not a "
                f"difference in levels between '{snippet(panel_name, 40)}' series"
            )
        if detrend == "diff":
            X = _diff(X, tab.seg)
        elif detrend == "linear":
            X = _detrend_linear(X, tab.t, tab.seg, tab.groups)
        present = torch.isfinite(X)
        spread = torch.where(present, X, -torch.inf).amax(0) - torch.where(present, X, torch.inf).amin(0)
        dead = device.numpy((present.sum(0) < 2) | ~(spread > (1e-12 if detrend == "none" and not centred else 1e-9) * scale))
        cat_names = [c for c in tab.cats if int(tab.cats[c].max()) >= 1]
        dropped = [n for n, d in zip(names + ctrl, dead) if d] + [c for c in tab.cats if c not in cat_names]
        if dropped:
            warnings.append(f"dropped {len(dropped)} constant or empty column(s): {_echo(dropped, 5)}")
        if target and target in dropped:
            raise _Nothing(f"target '{snippet(target, 40)}' is constant or empty", "Pick a target that varies.")
        if dead.any():
            X = X[:, torch.nonzero(device.tensor(~dead, dtype=None))[:, 0]]
            names, ctrl = [n for n, d in zip(names, dead) if not d], [n for n, d in zip(ctrl, dead[len(names) :]) if not d]
        k = len(names)
        if k + len(cat_names) < 2:
            raise _Nothing("fewer than two columns vary", "Need at least two non-constant columns with data.")

        target_num = target if target in names else None
        n_pairs = (k - 1 if target_num else (0 if target else k * (k - 1) // 2)) + len(cat_names) * (k + len(cat_names))
        if n_pairs > MAX_PAIRS:
            raise ToolFail(
                f"{k} columns make {n_pairs:,} pairs, more than {MAX_PAIRS:,}",
                hint="Set target= to test one column against the rest, or name fewer columns.",
            )
        if stat == "kendall" and (k > KENDALL_COLS or n_rows > KENDALL_ROWS):
            raise ToolFail(
                f"kendall is limited to {KENDALL_COLS} columns x {KENDALL_ROWS:,} rows (got {k} x {n_rows:,})",
                hint="Use method='spearman': rank based too, and it scales to large tables.",
            )
        if max_lag and not target_num and k > LAG_COLS:
            raise ToolFail(
                f"all-pairs lag search is limited to {LAG_COLS} columns (got {k})",
                hint="Set target= to search lags of one column against the rest, or name at most 50 columns.",
            )
        if max_lag >= n_rows:
            raise ToolFail(f"max_lag={max_lag} is not below the {n_rows} rows", hint=f"Use max_lag of at most {max(0, n_rows - min_n)}.")
        if rolling is not None and not target_num:
            raise ToolFail(
                f"rolling needs a numeric target; '{snippet(target, 40)}' is categorical",
                hint=f"Set target= to the numeric reference column. Numeric columns here: {_echo(names, 12)}",
            )
        if rolling is not None and rolling > n_rows:
            raise ToolFail(
                f"rolling={rolling} is longer than the {n_rows} rows",
                hint=f"A break needs about {MIN_SPANS:g} x rolling rows to show: use a shorter window (at least {MIN_WINDOW}) or more data.",
            )

        blocks: list[dict[str, np.ndarray]] = []
        r1 = None
        if k >= 2 and (target_num or not target):
            pairs_num, r1, X, names = _numeric_pairs(
                X, names, ctrl, tab, target_num, stat, max_lag, rolling, min_n, alpha, ordered, warnings, assumptions
            )
            pairs_num["ROW_STEPS"] = np.full(len(pairs_num["r"]), row_steps)
            blocks.append(pairs_num)
        if cat_names:
            blocks += _categorical_pairs(X[:, : len(names)], names, cat_names, tab, target, min_n, warnings)
            assumptions.append(
                "cramers_v is bias-corrected (Bergsma 2013; lower than the textbook sqrt(chi2/(n(k-1))) on small or "
                "sparse tables); cramers_v and eta are unsigned (0-1); their p-values assume independent rows"
            )
            if ctrl or max_lag or rolling is not None:
                warnings.append("control, max_lag and rolling apply to numeric pairs only, not to cramers_v or eta")
        if not sum(len(b["r"]) for b in blocks):
            if is_long and not bucket_s and tab.clock and tab.cadence:
                raise _Nothing(
                    "the series share too few timestamps",
                    f"Set bucket='{_nice_bucket(tab.cadence)}' (about one reading per series per step) so the series line up, or lower min_n (now {min_n}).",
                )
            raise _Nothing(
                "no pair shares enough varying rows",
                f"Lower min_n (now {min_n}), set bucket= so series with different cadence line up, or name columns that overlap.",
            )
    except _Nothing as nothing:
        return ok(
            snippet(f"no pairs tested: {nothing.reason}", 160), pairs=[], tested=0, significant=0, used=tab.used or None,
            warnings=warnings or None, hint=nothing.hint,
        )

    table, rows_at, flagged, counted = _pair_table(blocks, tab, ordered, rolling is not None)
    handle = save(table, save_as=save_as, source=data, suffix="corr", kind="correlations", note=f"{stat} correlation pairs")

    total = len(table)
    strength = np.abs(table["r"].to_numpy())
    significant = int(((table["q"].to_numpy() <= alpha) & counted).sum())
    n_blind = flagged["NOT_ESTIMABLE"]
    passing = np.flatnonzero(strength >= min_abs)
    if rolling is not None:
        broke = rows_at[passing] >= 0
        passing = np.concatenate([passing[broke][np.argsort(rows_at[passing][broke], kind="stable")], passing[~broke]])
    shown, more = cap(passing.tolist(), top_k)
    pairs = [_shown(rec) for rec in table.iloc[shown].to_dict("records")]

    parts = []
    n_broken, n_simpson = flagged["DECOUPLED"], flagged["SIMPSON"]
    if rolling is not None:
        lead = f"{n_broken} of {total} DECOUPLED from {snippet(target, 28)}"
        if n_broken:
            first = int(np.flatnonzero(rows_at >= 0)[np.argmin(rows_at[rows_at >= 0])])
            lead += f", first {snippet(table['b'].iloc[first], 28)} at {'row ' if tab.t is None else ''}{_when(table['break_at'].iloc[first])}"
        parts.append(lead)
    if rolling is None or not n_broken:
        top = table.iloc[int(passing[0]) if len(passing) else 0]
        parts.append(_headline(top.to_dict(), step_s if max_lag else None, alpha))
    n_counted = int(counted.sum())
    untestable = total - n_counted
    flag_sets = [set(f or ()) for f in table["flags"]] if "flags" in table else [set()] * total
    rowstep_u = sum("ROW_STEPS" in f for f, c in zip(flag_sets, counted) if not c)
    blind_u = untestable - rowstep_u
    why_long = ([f"{rowstep_u} ROW_STEPS (rows repeat timestamps: set series_field)"] if rowstep_u else []) + (
        [f"{blind_u} not estimable (n_eff < 3{', try detrend=diff' if detrend == 'none' else ''})"] if blind_u else [])
    why_short = ([f"{rowstep_u} ROW_STEPS"] if rowstep_u else []) + ([f"{blind_u} not estimable"] if blind_u else [])
    counts: list[list[str]] = []
    for why in (why_long, why_short):
        if not n_counted:
            counts.append([f"none of {total} pair{'' if total == 1 else 's'} testable: " + ", ".join(why)])
        elif untestable:
            counts.append([f"{significant} of {n_counted} testable pair{'' if n_counted == 1 else 's'} significant (q<={alpha:g}), "
                           + ("the other " if len(why) == 1 else f"other {untestable}: ") + ", ".join(why)])
        else:
            counts.append([f"{significant} of {total} pairs significant (q<={alpha:g})"])
    tail = [f"{n_simpson} SIMPSON"] if n_simpson else []
    summary = None
    for count in counts:
        clauses = parts[1:] + count + tail
        line = fit_summary(parts[0], clauses)
        if line.endswith(clauses[-1]):
            summary = line
            break
    summary = summary or fit_summary(parts[0], parts[1:] + counts[-1] + tail)
    if panel_name and not tab.within and not max_lag:
        _warn_between(table, passing, X, names, tab, panel_name, warnings)
    hint = None
    if not len(passing):
        hint = f"No pair reaches |r| >= {min_abs:g}; the strongest is {sig(float(strength[0]), 3)}. Lower min_abs."
    elif n_blind:
        hint = (
            f"{n_blind} pair(s) have an effective n below 3 (series too smooth or step-like), so p is not estimable: "
            + ("try detrend='diff'." if detrend == "none" else "use a longer series or a finer bucket.")
        )
    elif r1 is not None and detrend == "none" and float(r1.abs().median()) >= 0.8:
        hint = f"Series are strongly autocorrelated (median lag-1 r {float(r1.abs().median()):.2f}), so a shared trend can inflate r: try detrend='diff'."
    return ok(
        summary,
        pairs=pairs,
        more=more,
        tested=total,
        significant=significant,
        method=stat,
        handle=handle,
        used=tab.used or None,
        step_s=sig(step_s, 4) if (step_s and (max_lag or rolling is not None)) else None,
        not_estimable=n_blind or None,
        decoupled=n_broken if rolling is not None else None,
        simpson=n_simpson if tab.within else None,
        warnings=warnings or None,
        assumptions=assumptions or None,
        hint=hint,
    )
