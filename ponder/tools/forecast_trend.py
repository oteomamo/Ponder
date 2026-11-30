"""forecast_trend: growth of a count series and whether an intervention bent the curve."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Callable, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy import stats as _stats

from ..core import ToolFail, device, expr, fit_summary, iso, ok, parse_time, pct, require, resolve, roles, seconds, sig, snippet, tool

READ_ONLY = True

MIN_BUCKETS = 5
PEAK_MIN_BUCKETS = 12
MAX_BUCKETS = 5000
MIN_SIDE = 3
BEND_ALPHA = 0.01
LEVEL = 0.90
Z = 1.6448536269514722
AIC_MARGIN = 4.0
HAC_MAX_LAG = 6
DRIFT_R1 = 0.2
HAC_DRIFT_LAGS = 3
DRIFT_ALPHA = 0.01
DRIFT_SURE = 1e-6
PRE_TREND_ALPHA = 0.05
PRE_TREND_SHARE = 0.5
NONSPECIFIC_ALPHA = 0.001
STEP_MARGIN = 0.0
MAX_COUNT = 1e12
_NICE =[(1, "1s"), (5, "5s"), (10, "10s"), (30, "30s"), (60, "1min"), (120, "2min"), (300, "5min"), (600, "10min"),
         (900, "15min"), (1800, "30min"), (3600, "1h"), (7200, "2h"), (21600, "6h"), (43200, "12h"), (86400, "1d"), (604800, "7d")]

Predict = Callable[[torch.Tensor], torch.Tensor]
Shape = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _solve(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Batched normal equations [m, k, k] x = [m, k]; a vanishing ridge keeps resamples that lost a regressor solvable."""
    k = a.shape[-1]
    scale = a.diagonal(dim1=-2, dim2=-1).abs().mean(-1).clamp_min(1e-300)
    a = a + (1e-10 * scale)[:, None, None] * torch.eye(k, dtype=a.dtype, device=a.device)
    x, info = torch.linalg.solve_ex(a, b.unsqueeze(-1))
    return x.squeeze(-1), info


def _loglinear(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, iters: int = 25) -> tuple[torch.Tensor, torch.Tensor]:
    """Poisson log-linear regression log(count) = x @ beta, batched over the rows of `w`.

    Each step is a closed-form weighted least-squares fit of the log counts (iteratively reweighted
    least squares), so empty buckets are handled exactly instead of through log(0).
    x is [n, k] or [m, n, k]; y is [n]; w is [m, n] (bootstrap multiplicities, or ones). Returns beta [m, k] and a validity mask.
    """
    m = w.shape[0]
    if x.dim() == 2:
        x = x.unsqueeze(0).expand(m, -1, -1)
    yb = y.unsqueeze(0).expand(m, -1)
    xt = x.transpose(1, 2)
    eta = torch.log(yb + 0.5)
    beta, info = torch.zeros(m, x.shape[-1], dtype=y.dtype, device=y.device), torch.zeros(m, dtype=torch.int32, device=y.device)
    for _ in range(iters):
        mu = torch.exp(eta)
        z = eta + (yb - mu) / mu
        xtw = xt * (w * mu).unsqueeze(1)
        beta, info = _solve(xtw @ x, (xtw @ z.unsqueeze(-1)).squeeze(-1))
        eta = (x @ beta.unsqueeze(-1)).squeeze(-1).clamp(-30.0, 30.0)
    return beta, (info == 0) & torch.isfinite(beta).all(dim=1)


def _linear(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, iters: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    """Straight-line fit count = x @ beta with Poisson (variance = mean) weights, batched over the rows of `w`."""
    m = w.shape[0]
    x = x.unsqueeze(0).expand(m, -1, -1)
    yb = y.unsqueeze(0).expand(m, -1)
    xt = x.transpose(1, 2)
    mu = torch.full_like(yb, float(y.mean()))
    beta, info = torch.zeros(m, x.shape[-1], dtype=y.dtype, device=y.device), torch.zeros(m, dtype=torch.int32, device=y.device)
    for _ in range(iters):
        xtw = xt * (w / mu.clamp_min(0.5)).unsqueeze(1)
        beta, info = _solve(xtw @ x, (xtw @ yb.unsqueeze(-1)).squeeze(-1))
        mu = (x @ beta.unsqueeze(-1)).squeeze(-1)
    return beta, (info == 0) & torch.isfinite(beta).all(dim=1)


def _deviance(y: torch.Tensor, mu: torch.Tensor, w: torch.Tensor | None = None) -> torch.Tensor:
    """Poisson deviance of expected counts `mu` [..., n] against observed `y` [n], optionally weighted per bucket."""
    mu = mu.clamp_min(1e-12)
    parts = 2.0 * (torch.xlogy(y, y / mu) - (y - mu))
    return (parts if w is None else parts * w).sum(dim=-1)


def _logistic_step(v: torch.Tensor, width: torch.Tensor | float, rate: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
    """Share of a logistic S-curve (steepness `rate`, midpoint `mid`) that falls in the bucket ending at `v`."""
    hi = rate * (v - mid)
    lo = hi - rate * width
    return torch.where(hi + lo > 0, torch.sigmoid(-lo) - torch.sigmoid(-hi), torch.sigmoid(hi) - torch.sigmoid(lo))


def _logistic_search(v: torch.Tensor, shape: Shape, y: torch.Tensor, w: torch.Tensor, rates: torch.Tensor, mids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Best (rate, midpoint) on a grid for each row of `w`, by Poisson likelihood with the curve height profiled out.

    `shape(v, rate, mid)` gives the share of the curve in each bucket. For a fixed shape the best height is
    closed-form, so the whole grid is two matrix products per block.
    """
    rr, mm = torch.meshgrid(rates, mids, indexing="ij")
    rr, mm = rr.reshape(-1), mm.reshape(-1)
    wy = w * y
    total = wy.sum(dim=1, keepdim=True)
    best = torch.full((w.shape[0],), -float("inf"), dtype=y.dtype, device=y.device)
    arg = torch.zeros(w.shape[0], dtype=torch.long, device=y.device)
    step = device.row_chunk((v.shape[0] + w.shape[0]) * 4)
    for start in range(0, rr.shape[0], step):
        share = shape(v[None, :], rr[start : start + step, None], mm[start : start + step, None]).clamp_min(1e-300)
        loglik = wy @ torch.log(share).T - total * torch.log((w @ share.T).clamp_min(1e-300))
        value, index = loglik.max(dim=1)
        better = value > best
        best = torch.where(better, value, best)
        arg = torch.where(better, index + start, arg)
    return rr[arg], mm[arg]


def _crossing(pred: torch.Tensor, grid: torch.Tensor, level: torch.Tensor, rising: bool) -> torch.Tensor:
    """First time after now at which each row of `pred` [m, g] reaches `level` [m]; inf when it never does."""
    hit = (pred >= level[:, None]) if rising else (pred <= level[:, None])
    hit[:, 0] = False
    found = hit.any(dim=1)
    j = hit.to(torch.int8).argmax(dim=1).clamp_min(1)
    p1 = pred.gather(1, j[:, None]).squeeze(1)
    p0 = pred.gather(1, (j - 1)[:, None]).squeeze(1)
    span = p1 - p0
    frac = torch.where(span != 0, (level - p0) / torch.where(span != 0, span, torch.ones_like(span)), torch.ones_like(span)).clamp(0.0, 1.0)
    when = grid[j - 1] + frac * (grid[j] - grid[j - 1])
    return torch.where(found, when, torch.full_like(when, float("inf")))


def _pace(pred: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Doublings per unit time (negative: halvings) of each fitted curve, measured from its level now and in the
    direction the curve is heading: a curve that is rising now but turns before it doubles has no doubling time
    (and is not given the halving time of its later decline)."""
    now, soon = pred[:, 0], pred[:, 1]
    up = _crossing(pred, grid, 2.0 * now, rising=True)
    down = _crossing(pred, grid, now / 2.0, rising=False)
    zero = torch.zeros_like(now)
    pace = torch.where((soon > now) & torch.isfinite(up), 1.0 / up, torch.where((soon < now) & torch.isfinite(down), -1.0 / down, zero))
    return torch.where(now > 0, pace, zero)


def _nb_c2(resid2: np.ndarray, mu: np.ndarray, dof: int) -> float:
    """Negative-binomial excess variance c2 (variance = mean + c2 * mean^2) by the Pearson moment equation
    sum (y - mu)^2 / (mu + c2 mu^2) = n - k, the usual starting estimate of a negative-binomial fit.

    A least-squares moment estimate would be ruled by the few largest buckets, whose squared residuals are
    the noisiest, and would ignore the parameters the curve used up, so it comes out low and the 90% band
    covers too little. CPU: a bisection over one number on a few dozen reduced buckets."""
    mu = np.maximum(mu, 1e-9)
    dof = max(1, int(dof))
    pearson = lambda c: float((resid2 / (mu + c * mu * mu)).sum())  # noqa: E731
    if pearson(0.0) <= dof:
        return 0.0
    lo, hi = 0.0, 1.0
    while pearson(hi) > dof and hi < 1e6:
        hi *= 4.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pearson(mid) > dof else (lo, mid)
    return 0.5 * (lo + hi)


def _lag1(y: torch.Tensor, mu: torch.Tensor) -> float:
    """Lag-1 autocorrelation of the Pearson residuals of a fitted curve: do neighbouring buckets move together?"""
    e = (y - mu) / torch.sqrt(mu.clamp_min(1e-9))
    e = e - e.mean()
    den = float((e * e).sum())
    if den <= 1e-9 * e.numel():
        return 0.0
    return float((e[1:] * e[:-1]).sum()) / den


def _serial(r1: float, n: int, k: int = 2) -> float:
    """How much positive lag-1 autocorrelation `r1` understates standard errors that assume independent buckets:
    sqrt((1 + r) / (1 - r)), the first-order autoregressive correction. Residuals of a curve with `k` fitted
    parameters understate the autocorrelation by about k / n, which is added back. 1.0 unless the corrected value
    is significant (one-sided 5%), so independent counts are left alone. A first-order correction: it narrows the
    gap for a drifting feed, it does not close it."""
    if n < 8:
        return 1.0
    r = r1 + k / n
    if r <= Z / math.sqrt(n):
        return 1.0
    r = min(r, 0.9)
    return math.sqrt((1.0 + r) / (1.0 - r))


def _n_eff(r1: float, n: int, k: int = 2) -> float:
    """Effective number of independent buckets behind a test on a drifting feed: n (1 - r) / (1 + r) (Santer et al.
    2000), with the same bias-corrected r and the same significance gate as `_serial`; n itself when the buckets do
    not drift together. Widening the standard error alone (the first-order correction) still names an effect in about
    one drifting feed in five: the t reference distribution must also lose the degrees of freedom."""
    if _serial(r1, n, k) <= 1.0:
        return float(n)
    r = min(r1 + k / n, 0.9)
    return n * (1.0 - r) / (1.0 + r)


def _quantiles(x: torch.Tensor, centre: torch.Tensor | float, widen: float, dim: int = 0) -> tuple[torch.Tensor, torch.Tensor]:
    """90% percentile interval of bootstrap values, stretched about the point estimate by `widen`
    (the small-sample correction: resampling n buckets understates the spread by about sqrt((n-k)/n))."""
    tail = (1.0 - LEVEL) / 2
    q = torch.quantile(x, torch.tensor([tail, 1.0 - tail], dtype=x.dtype, device=x.device), dim=dim)
    return centre - widen * (centre - q[0]).clamp_min(0.0), centre + widen * (q[1] - centre).clamp_min(0.0)


def _fit_exponential(v: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> tuple[Predict, torch.Tensor]:
    beta, valid = _loglinear(torch.stack([torch.ones_like(v), v], dim=1), y, w)
    a, b = beta[:, :1], beta[:, 1:2]
    return (lambda t: torch.exp((a + b * t[None, :]).clamp(-30.0, 30.0))), valid


def _fit_linear(v: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> tuple[Predict, torch.Tensor]:
    beta, valid = _linear(torch.stack([torch.ones_like(v), v], dim=1), y, w)
    a, b = beta[:, :1], beta[:, 1:2]
    return (lambda t: (a + b * t[None, :]).clamp_min(0.0)), valid


def _logistic_polish(v: torch.Tensor, shape: Shape, y: torch.Tensor, w: torch.Tensor, rate: torch.Tensor, mid: torch.Tensor,
                     d_rate: float, d_mid: float, rounds: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    """Zoom in around each row's best grid cell: a 9 x 9 local grid per row, four times finer every round."""
    m, n = w.shape
    wy = w * y
    total = wy.sum(dim=1, keepdim=True)
    offsets = torch.linspace(-1.0, 1.0, 9, dtype=y.dtype, device=y.device)
    rows = device.row_chunk(81 * n * 4)
    for _ in range(rounds):
        rr = (rate[:, None] * torch.exp(d_rate * offsets)[None, :])[:, :, None].expand(-1, -1, 9).reshape(m, 81)
        mm = (mid[:, None] + d_mid * offsets[None, :])[:, None, :].expand(-1, 9, -1).reshape(m, 81)
        pick = []
        for start in range(0, m, rows):
            block = slice(start, start + rows)
            share = shape(v[None, None, :], rr[block, :, None], mm[block, :, None]).clamp_min(1e-300)
            loglik = (wy[block, None, :] * torch.log(share)).sum(-1) - total[block] * torch.log((w[block, None, :] * share).sum(-1).clamp_min(1e-300))
            pick.append(loglik.argmax(dim=1))
        arg = torch.cat(pick)[:, None]
        rate, mid = rr.gather(1, arg).squeeze(1), mm.gather(1, arg).squeeze(1)
        d_rate, d_mid = d_rate / 4, d_mid / 4
    return rate, mid


def _grid_fit(v: torch.Tensor, shape: Shape, y: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Steepness, midpoint and height ([rows, 1] each) of a two-parameter curve shape scaled by a height, for every
    row of `w`, plus a mask of rows whose best fit sits on the edge of the search range (midpoint more than one
    window length ahead, or sharper than the buckets resolve)."""
    rates = torch.exp(torch.linspace(0.0, math.log(200.0), 64, dtype=y.dtype, device=y.device))
    mids = torch.linspace(-1.25, 1.0, 129, dtype=y.dtype, device=y.device)
    rate, mid = _logistic_search(v, shape, y, w, rates, mids)
    d_rate, d_mid = math.log(200.0) / 63, 2.25 / 128
    at_edge = (mid >= 1.0 - d_mid / 2) | (rate >= 200.0 * math.exp(-d_rate / 2))
    rate, mid = _logistic_polish(v, shape, y, w, rate, mid, d_rate, d_mid)
    rate, mid = rate[:, None], mid[:, None]
    height = (w * y).sum(dim=1, keepdim=True) / (w * shape(v[None, :], rate, mid)).sum(dim=1, keepdim=True).clamp_min(1e-300)
    return rate, mid, height, at_edge


def _fit_logistic(v: torch.Tensor, width: float, y: torch.Tensor, w: torch.Tensor) -> tuple[Predict, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Bucket counts as steps of a logistic S-curve (a rise, a peak, a decline), for every row of `w`.

    Returns predict, steepness, midpoint, height (each [rows, 1]) and a mask of rows whose best fit sits on the
    edge of the search range (peak more than one window length ahead, or sharper than the buckets resolve).
    """
    shape = lambda t, rate, mid: _logistic_step(t, width, rate, mid)  # noqa: E731
    rate, mid, height, at_edge = _grid_fit(v, shape, y, w)
    return (lambda t: height * shape(t[None, :], rate, mid)), rate, mid, height, at_edge


def _saturating_shape(t: torch.Tensor, rate: torch.Tensor, mid: torch.Tensor) -> torch.Tensor:
    """Level of a count that rises and then holds: a logistic in the bucket count itself (not in its running total).
    Shares below 1e-12 are held there: they are zero for any count, and on the CPU the subnormal numbers they turn
    into in the fit cost a hundred times the arithmetic."""
    return torch.sigmoid(rate * (t - mid)).clamp_min(1e-12)


def _base_height(y: torch.Tensor, w: torch.Tensor, share: torch.Tensor, iters: int = 4,
                 start: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Poisson fit of counts = base + height * share for every curve shape in `share` [..., n] (bucket weights `w`
    broadcast against it), with base >= 0 and height >= 0. The mean is linear in (base, height), so each step is a
    closed-form 2 x 2 weighted least-squares solve (identity-link IRLS, a fixed number of steps) from `start` (fitted
    counts [n], e.g. the point fit's, for bootstrap rows) or the counts themselves. Returns base, height [...] and the
    fitted counts [..., n]."""
    mu = (y.clamp_min(0.5) if start is None else start.clamp_min(0.5)).expand_as(share)
    tiny = 1e-300
    share2, share_y = share * share, share * y
    for _ in range(iters):
        q = w / mu.clamp_min(1e-9)
        s0, s1, s2 = q.sum(-1), (q * share).sum(-1), (q * share2).sum(-1)
        t0, t1 = q @ y, (q * share_y).sum(-1)
        det = s0 * s2 - s1 * s1
        free = det > 1e-9 * s0 * s2
        height = torch.where(free, (s0 * t1 - s1 * t0) / torch.where(free, det, torch.ones_like(det)), t1 / s2.clamp_min(tiny))
        base = torch.where(free, (t0 - height * s1) / s0.clamp_min(tiny), torch.zeros_like(height))
        low = base < 0
        height = torch.where(low, t1 / s2.clamp_min(tiny), height)
        base = torch.where(low, torch.zeros_like(base), base)
        flat = height < 0
        base = torch.where(flat, t0 / s0.clamp_min(tiny), base)
        height = torch.where(flat, torch.zeros_like(height), height)
        mu = base[..., None] + height[..., None] * share
    return base, height, mu


def _saturating_search(v: torch.Tensor, y: torch.Tensor, w: torch.Tensor, rate: torch.Tensor, mid: torch.Tensor,
                       d_rate: float, d_mid: float, rounds: int, side: int = 9, start_mu: torch.Tensor | None = None,
                       iters: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
    """Local search for the saturating curve: a side x side grid around each row's (rate, mid), (side - 1) / 2 times
    finer every round (9: four times finer; 3, for the bootstrap rows: a pattern search that halves its step)."""
    m, n = w.shape
    cells = side * side
    offsets = torch.linspace(-1.0, 1.0, side, dtype=y.dtype, device=y.device)
    shrink = (side - 1) / 2
    rows = device.row_chunk(cells * n * 8)
    for _ in range(rounds):
        rr = (rate[:, None] * torch.exp(d_rate * offsets)[None, :])[:, :, None].expand(-1, -1, side).reshape(m, cells)
        mm = (mid[:, None] + d_mid * offsets[None, :])[:, None, :].expand(-1, side, -1).reshape(m, cells)
        pick = []
        for start in range(0, m, rows):
            block = slice(start, start + rows)
            share = _saturating_shape(v[None, None, :], rr[block, :, None], mm[block, :, None])
            wb = w[block, None, :]
            _, _, mu = _base_height(y, wb, share, iters, start_mu)
            pick.append(_deviance(y, mu, wb).argmin(dim=1))
        arg = torch.cat(pick)[:, None]
        rate, mid = rr.gather(1, arg).squeeze(1), mm.gather(1, arg).squeeze(1)
        d_rate, d_mid = d_rate / shrink, d_mid / shrink
    return rate, mid


def _fit_saturating(v: torch.Tensor, y: torch.Tensor, w: torch.Tensor,
                    start: tuple[float, float] | None = None) -> tuple[Predict, torch.Tensor, tuple[float, float]]:
    """Bucket counts that rise from a base level and level off at base + height (4 parameters), for every row of `w`.

    Without the base, an S-curve that starts from a non-zero level (15 calls a bucket rising to 400)
    could not be fitted, and a plain exponential through it reported a threshold as reached that no count reached.
    The point fit (`start` None) searches the whole grid; bootstrap rows start from the point fit's (rate, mid) and
    search locally. Returns predict, a mask of rows whose levelling-off lies beyond the search range (then the curve
    is just exponential growth), and the (rate, mid) of the first row."""
    m = w.shape[0]
    rates = torch.exp(torch.linspace(0.0, math.log(200.0), 16, dtype=y.dtype, device=y.device))
    mids = torch.linspace(-1.25, 1.0, 33, dtype=y.dtype, device=y.device)
    d_rate, d_mid = math.log(200.0) / 15, 2.25 / 32
    if start is None:
        rr, mm = torch.meshgrid(rates, mids, indexing="ij")
        rr, mm = rr.reshape(-1), mm.reshape(-1)
        best = torch.full((m,), float("inf"), dtype=y.dtype, device=y.device)
        arg = torch.zeros(m, dtype=torch.long, device=y.device)
        step = max(1, device.row_chunk(v.shape[0] * 8 * max(1, m)))
        for first in range(0, rr.shape[0], step):
            share = _saturating_shape(v[None, None, :], rr[None, first : first + step, None], mm[None, first : first + step, None])
            _, _, mu = _base_height(y, w[:, None, :], share.expand(m, -1, -1))
            value, index = _deviance(y, mu, w[:, None, :]).min(dim=1)
            better = value < best
            best = torch.where(better, value, best)
            arg = torch.where(better, index + first, arg)
        rate, mid = rr[arg], mm[arg]
        rate, mid = _saturating_search(v, y, w, rate, mid, d_rate, d_mid, rounds=4)
    else:
        rate = torch.full((m,), start[0], dtype=y.dtype, device=y.device)
        mid = torch.full((m,), start[1], dtype=y.dtype, device=y.device)
        one = torch.ones(1, w.shape[1], dtype=y.dtype, device=y.device)
        share0 = _saturating_shape(v[None, :], rate[:1, None], mid[:1, None])
        _, _, near = _base_height(y, one, share0)
        rate, mid = _saturating_search(v, y, w, rate, mid, d_rate, d_mid, rounds=4, side=5, start_mu=near[0], iters=2)
    fine_rate, fine_mid = math.log(200.0) / 63, 2.25 / 128
    at_edge = (mid >= 1.0 - fine_mid / 2) | (rate >= 200.0 * math.exp(-fine_rate / 2))
    rate, mid = rate[:, None], mid[:, None]
    base, height, _ = _base_height(y, w, _saturating_shape(v[None, :], rate, mid))
    base, height = base[:, None], height[:, None]
    return (lambda t: base + height * _saturating_shape(t[None, :], rate, mid)), at_edge, (float(rate[0, 0]), float(mid[0, 0]))


def _fit_bent(v: torch.Tensor, y: torch.Tensor, w: torch.Tensor, bends: list[float]) -> tuple[Predict, torch.Tensor]:
    """Exponential whose growth rate changes once (continuous in level): the trend since a changepoint.

    Each row of `w` keeps whichever of the candidate `bends` fits it best, so bootstrap refits carry the
    uncertainty about when the change happened as well as how big it was.
    """
    m = w.shape[0]
    best = torch.full((m,), float("inf"), dtype=y.dtype, device=y.device)
    beta = torch.zeros(m, 3, dtype=y.dtype, device=y.device)
    where = torch.full((m, 1), bends[0], dtype=y.dtype, device=y.device)
    valid = torch.zeros(m, dtype=torch.bool, device=y.device)
    for bend in bends:
        design = torch.stack([torch.ones_like(v), v, (v - bend).clamp_min(0.0)], dim=1)
        b, fine = _loglinear(design, y, w)
        after = (v > bend)[None, :]
        fine = fine & (((w > 0) & after).sum(dim=1) >= 2) & (((w > 0) & ~after).sum(dim=1) >= 2)
        score = _deviance(y, torch.exp((b @ design.T).clamp(-30.0, 30.0)), w)
        score = torch.where(fine, score, torch.full_like(score, float("inf")))
        better = score < best
        best = torch.where(better, score, best)
        beta = torch.where(better[:, None], b, beta)
        where = torch.where(better[:, None], torch.full_like(where, bend), where)
        valid = valid | fine
    a, b1, d = beta[:, :1], beta[:, 1:2], beta[:, 2:3]
    return (lambda t: torch.exp((a + b1 * t[None, :] + d * (t[None, :] - where).clamp_min(0.0)).clamp(-30.0, 30.0))), valid


def _declines(v: torch.Tensor, y: torch.Tensor, after: float) -> bool | None:
    """Do the counts in buckets later than `after` fall? One-sided 5% test on the slope of their log counts
    (over-dispersion allowed). None when fewer than `MIN_SIDE` buckets lie after it, so nothing can be said."""
    late = v > after
    m = int(late.sum())
    if m < MIN_SIDE:
        return None
    vl, yl = v[late], y[late]
    if int((yl > 0).sum()) < 2:
        return True
    design = torch.stack([torch.ones_like(vl), vl], dim=1)
    beta, _ = _loglinear(design, yl, torch.ones(1, m, dtype=y.dtype, device=y.device))
    mu = torch.exp((design @ beta[0]).clamp(-30.0, 30.0))
    spread = max(1.0, float(((yl - mu) ** 2 / mu).sum()) / max(1, m - 2))
    variance = float((torch.linalg.pinv(design.T @ (design * mu[:, None])) * spread)[1, 1])
    return variance > 0 and float(beta[0, 1]) / math.sqrt(variance) < -Z


def _bend_scan(v: torch.Tensor, y: torch.Tensor) -> tuple[int, float, int, list[float]] | None:
    """The one change of slope in log counts that fits best: (bucket index it follows, deviance, candidates tried,
    the candidate times next to it, for the bootstrap).

    Every candidate time is one row of a batched log-linear fit. None when the series is too short to have
    `MIN_SIDE` buckets on each side.
    """
    n = v.shape[0]
    if n < 2 * MIN_SIDE:
        return None
    tried = torch.unique(torch.linspace(MIN_SIDE - 1, n - MIN_SIDE - 1, min(n - 2 * MIN_SIDE + 1, 200), device=v.device).round().long())
    bends = v[tried]
    design = torch.stack([torch.ones_like(v).expand(len(bends), -1), v.expand(len(bends), -1), (v[None, :] - bends[:, None]).clamp_min(0.0)], dim=2)
    beta, fine = _loglinear(design, y, torch.ones(len(bends), n, dtype=y.dtype, device=y.device))
    bent = _deviance(y, torch.exp((design @ beta.unsqueeze(-1)).squeeze(-1).clamp(-30.0, 30.0)))
    bent = torch.where(fine, bent, torch.full_like(bent, float("inf")))
    best = int(torch.argmin(bent))
    if not math.isfinite(float(bent[best])):
        return None
    near = [float(x) for x in bends[max(0, best - 4) : best + 5]]
    return int(tried[best]), float(bent[best]), len(bends), near


def _its_design(vm: torch.Tensor, at: torch.Tensor) -> torch.Tensor:
    """ITS design per break time: [1, t, after, (t - at) * after] on bucket midpoints `vm` [n] for every break in
    `at` [c] -> [c, n, 4]. The step coefficient is then the change of level at the break itself."""
    after = (vm[None, :] >= at[:, None] - 1e-9 * (vm[-1] - vm[0]).abs().clamp_min(1e-12)).to(vm.dtype)
    return torch.stack([torch.ones_like(after), vm[None, :].expand_as(after), after, (vm[None, :] - at[:, None]) * after], dim=2)


def _hac(design: torch.Tensor, y: torch.Tensor, mu: torch.Tensor, r1: float) -> torch.Tensor:
    """Newey-West (HAC) covariance of a Poisson log-linear fit: robust to over-dispersion and to neighbouring
    buckets that drift together. Bartlett weights, L = max(1, floor(4 (n/100)^(2/9))) lags (at least 3 when the
    residual lag-1 correlation `r1` exceeds DRIFT_R1), small-sample factor n / (n - k)."""
    n, k = design.shape
    lags = max(1, int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0))))
    if r1 > DRIFT_R1:
        lags = max(lags, HAC_DRIFT_LAGS)
    lags = min(lags, HAC_MAX_LAG)
    u = design * (y - mu)[:, None]
    meat = u.T @ u
    for lag in range(1, HAC_MAX_LAG + 1):
        weight = 1.0 - lag / (lags + 1.0) if lag <= lags else 0.0
        if weight > 0.0 and lag < n:
            g = u[lag:].T @ u[:-lag]
            meat = meat + weight * (g + g.T)
    bread = torch.linalg.pinv(design.T @ (design * mu[:, None]))
    return bread @ meat @ bread * (n / max(1, n - k))


def _its_scan(vm: torch.Tensor, y: torch.Tensor, step: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The same ITS fit with the break at every bucket boundary that leaves MIN_SIDE buckets on each side, in one
    batched fit: (break times [c], deviance of each [c]; inf where the fit failed)."""
    n = y.shape[0]
    tried = torch.unique(torch.linspace(MIN_SIDE - 1, n - MIN_SIDE - 1, min(n - 2 * MIN_SIDE + 1, 200), device=vm.device).round().long())
    at = vm[tried] + step / 2.0
    design = _its_design(vm, at)
    beta, fine = _loglinear(design, y, torch.ones(len(at), n, dtype=y.dtype, device=y.device))
    dev = _deviance(y, torch.exp((design @ beta.unsqueeze(-1)).squeeze(-1).clamp(-30.0, 30.0)))
    return at, torch.where(fine, dev, torch.full_like(dev, float("inf")))


def _p_two_sided(estimate: float, variance: float, df: float) -> float | None:
    return float(2.0 * _stats.t.sf(abs(estimate) / math.sqrt(variance), max(1.0, df))) if variance > 0 else None


def _intervention(v: torch.Tensor, y: torch.Tensor, step: float, at: float, at_v: float, window_h: float,
                  show: Callable[[float], Any], newest: float, scale: float, dev: dict[str, float],
                  params: dict[str, int]) -> tuple[dict[str, Any], list[list[str]], list[str], list[str]]:
    """Did the counts change at `at`? Returns the intervention dict, summary clause variants (longest first),
    assumptions and warnings.

    1. ITS on bucket midpoints: a step in level and a change of growth rate at `at`, tested jointly with Holm's
       correction; the variance of each is the larger of the model-based one and the HAC one.
    2. When neither passes, the mean rate after against the mean rate before (quasi-Poisson rate ratio), unless
       the counts were already moving that way before `at`.
    3. Timing: the break time that fits best, and whether a smooth curve with no break does as well.
    """
    n = y.shape[0]
    vm = v - step / 2.0
    design = _its_design(vm, torch.tensor([at_v], dtype=v.dtype, device=v.device))[0]
    after = design[:, 2] > 0
    n_before, n_after = int((~after).sum()), int(after.sum())
    beta, _ = _loglinear(design, y, torch.ones(1, n, dtype=y.dtype, device=y.device))
    mu = torch.exp((design @ beta[0]).clamp(-30.0, 30.0))
    scatter = max(1.0, float(((y - mu) ** 2 / mu).sum()) / max(1, n - 4))
    r1 = _lag1(y, mu)
    its_drift = _serial(r1, n, 4)
    r1_adj = r1 + 4.0 / n
    warnings: list[str] = []
    if its_drift > 1.0:
        warnings.append(f"neighbouring buckets move together around the intervention fit: its standard errors are widened x{sig(its_drift, 2)}")
    model_var = (torch.linalg.pinv(design.T @ (design * mu[:, None])) * scatter * its_drift**2).diagonal()
    var = [float(x) for x in torch.maximum(model_var, _hac(design, y, mu, r1_adj).diagonal())]
    slope0, jump, kink = float(beta[0, 1]), float(beta[0, 2]), float(beta[0, 3])
    live_before, live_after = int((y[~after] > 0).sum()) >= 2, int((y[after] > 0).sum()) >= 2
    its_ok = live_before and live_after
    df_its = _n_eff(r1, n, 4) - 4
    p_slope = _p_two_sided(kink, var[3], df_its) if its_ok else None
    p_level = _p_two_sided(jump, var[2], df_its) if its_ok else None
    drifting = r1_adj > DRIFT_R1
    tag = "p~" if drifting else "p"
    before = math.expm1(min(slope0 / window_h, 700.0)) if live_before else None
    after_rate = math.expm1(min((slope0 + kink) / window_h, 700.0)) if its_ok else None
    change_pct = pct((after_rate - before) / abs(before)) if before is not None and after_rate is not None and abs(before) > 1e-9 else None
    level_pct = pct(math.expm1(min(jump, 700.0))) if its_ok else None

    label = {"level": "level_dropped" if jump < 0 else "level_rose", "slope": "slowed" if kink < 0 else "accelerated"}

    s_b, s_a = float(y[~after].sum()), float(y[after].sum())
    c_b, c_a = (s_b if s_b > 0 else 0.5), (s_a if s_a > 0 else 0.5)
    ratio = (c_a / n_after) / (c_b / n_before)
    flat = torch.where(after, torch.full_like(y, s_a / n_after), torch.full_like(y, s_b / n_before))
    pearson = float(torch.where(flat > 0, (y - flat) ** 2 / flat.clamp_min(1e-12), torch.zeros_like(y)).sum())
    phi = max(1.0, pearson / max(1, n - 2))
    r_flat = _lag1(y, flat.clamp_min(1e-9))
    mean_drift = max(its_drift, _serial(r_flat, n, 2))
    se_ratio = math.sqrt(phi * (1.0 / c_b + 1.0 / c_a)) * mean_drift
    n_eff_mean = min(_n_eff(r1, n, 4), _n_eff(r_flat, n, 2))
    z_mean = abs(math.log(ratio)) / se_ratio
    p_mean = float(2.0 * (_stats.norm.sf(z_mean) if n_eff_mean >= n else _stats.t.sf(z_mean, max(1.0, n_eff_mean - 2))))

    breaks, profile = _its_scan(vm, y, step)
    best = int(torch.argmin(profile))
    dev_at = float(_deviance(y, mu))
    dev_min = min(float(profile[best]), dev_at)
    spread = max(1.0, dev_min / max(1, n - 4)) * its_drift**2
    timing_specific = abs(float(breaks[best]) - at_v) <= step * (1.0 + 1e-9) or dev_at - dev_min <= 2.0 * spread
    disp = max(1.0, dev_at / max(1, n - 4)) * its_drift**2
    smooth = min((dev[name] / disp + 2.0 * params[name] for name in ("exponential", "linear", "logistic", "saturating") if name in dev), default=math.inf)
    beats_smooth = bool(smooth - (dev_at / disp + 2.0 * 4) > AIC_MARGIN)
    step_fits = smooth - (float(_deviance(y, flat)) / disp + 2.0 * 2) > STEP_MARGIN
    best_break = show(newest + float(breaks[best]) * scale)

    first_alpha = min(0.025, DRIFT_ALPHA if drifting else 1.0, 1.0 if timing_specific else NONSPECIFIC_ALPHA)
    tests = sorted([(p, name) for p, name in ((p_level, "level"), (p_slope, "slope")) if p is not None], key=lambda t: t[0])
    passed: list[tuple[float, str]] = []
    if tests and tests[0][0] < first_alpha:
        passed.append(tests[0])
        if len(tests) > 1 and tests[1][0] < 0.05:
            passed.append(tests[1])
    p_best = passed[0][0] if passed else p_mean
    maybe = "possibly_" if drifting and p_best >= DRIFT_SURE else ""
    label = {key: maybe + value for key, value in label.items()}
    pre_trend = None
    smooth_explains = False
    effect, also = "no_significant_change", None
    if passed:
        effect = label[passed[0][1]]
        also = label[passed[1][1]] if len(passed) > 1 else None
    elif p_mean < min(0.05, DRIFT_ALPHA if drifting else 1.0, 1.0 if timing_specific else NONSPECIFIC_ALPHA):
        same_way = live_before and (slope0 > 0) == (ratio > 1)
        if same_way:
            p_pre = _p_two_sided(slope0, var[1], n - 4)
            line = torch.exp((float(beta[0, 0]) + slope0 * vm).clamp(-30.0, 30.0))
            carried = math.log(float(line[after].mean()) / float(line[~after].mean()))
            same_way = (p_pre is not None and p_pre < PRE_TREND_ALPHA) or abs(carried) >= PRE_TREND_SHARE * abs(math.log(ratio)) or not beats_smooth
        if same_way:
            pre_trend = "rising" if slope0 > 0 else "falling"
        elif not step_fits:
            pre_trend = "rising" if ratio > 1 else "falling"
            smooth_explains = True
        else:
            effect = maybe + ("mean_rate_fell" if ratio < 1 else "mean_rate_rose")

    out = {key: value for key, value in {
        "effect": effect,
        "also": also,
        "slope_before": sig(before, 3),
        "slope_after": sig(after_rate, 3),
        "change_pct": change_pct,
        "p": sig(p_slope, 2),
        "level_change_pct": level_pct,
        "p_level": sig(p_level, 2),
        "mean_before": sig(s_b / n_before, 3),
        "mean_after": sig(s_a / n_after, 3),
        "rate_ratio": sig(ratio, 3),
        "mean_change_pct": pct(ratio - 1.0),
        "p_mean": sig(p_mean, 2),
        "pre_trend": pre_trend,
        "best_break": best_break,
        "timing_specific": bool(timing_specific),
        "beats_smooth": beats_smooth,
        "caution": (f"buckets drift together (lag-1 r {sig(r1_adj, 2)}): p is approximate"
                    + ("; the effect is only possible, check a placebo time" if maybe and effect.startswith(maybe) else "")) if drifting else None,
    }.items() if value is not None}

    def num(x: float | None) -> str:
        return "" if x is None else f" {'+' if x > 0 else ''}{round(x) if abs(x) >= 10 else sig(x, 2)}%"

    def part(name: str, p: float, lead: bool) -> str:
        number = num(level_pct) if name == "level" else num(change_pct)
        return f"{'intervention' if lead else 'also'} {label[name]}{number} ({tag} {sig(p, 2)})"

    not_specific = effect != "no_significant_change" and not (timing_specific and beats_smooth)
    clock = best_break
    if isinstance(best_break, str) and isinstance(show(at), str) and best_break[:10] == str(show(at))[:10] and len(best_break) >= 16:
        clock = best_break[11:16]
    if not timing_specific:
        caveat = "not specific to this time"
        where, brief = f", {caveat} (best break {best_break})", f", not specific (best break {clock})"
    else:
        caveat = "a smooth curve with no break fits as well"
        where, brief = f", but {caveat}", ", a smooth curve fits as well"
    variants: list[list[str]] = []
    if passed:
        p0 = passed[0][0]
        number = num(level_pct) if passed[0][1] == "level" else num(change_pct)
        one = f"intervention {effect}{number} ({tag} {sig(p0, 2)})"
        if not_specific:
            variants += [[one + where], [f"intervention {effect}{where}"], [f"intervention {effect}{brief}"], [f"intervention {effect}, {caveat}"]]
        elif also:
            variants += [[part(passed[0][1], p0, True), part(passed[1][1], passed[1][0], False)]]
        variants += [[one], [f"intervention {effect} ({tag} {sig(p0, 2)})"], [f"intervention {effect}"]]
    elif "mean_rate" in effect:
        verb = ("possibly " if maybe else "") + ("fell" if ratio < 1 else "rose")
        size = f"{round(abs(ratio - 1.0) * 100)}%"
        stats_txt = f"(rate ratio {sig(ratio, 2)}, {tag} {sig(p_mean, 2)})"
        second = (caveat if timing_specific else f"{caveat} (best break {best_break})") if not_specific else f"slope change not resolved with {n_before} pre-buckets"
        main = f"mean rate {verb} {size} after {show(at)} {stats_txt}"
        if not_specific:
            variants += [[main, second], [f"mean rate {verb} {size} {stats_txt}, {caveat}"],
                         [f"mean rate {verb} {size}{brief}"], [f"intervention {effect}, {caveat}"]]
        else:
            variants += [[main, second]]
        variants += [[main], [f"mean rate {verb} {size} after intervention {stats_txt}"], [f"intervention {effect}"]]
    elif pre_trend:
        why = "a smooth curve with no break fits as well" if smooth_explains else f"already {pre_trend} before"
        variants += [[f"intervention no_significant_change (mean {'rose' if ratio > 1 else 'fell'} {round(abs(ratio - 1.0) * 100)}%, {why})"],
                     ["intervention no_significant_change"]]
    else:
        variants += [["intervention no_significant_change"]]

    assumptions = ["a change at intervention_at shows timing, not cause: compare best_break and a placebo time before crediting the intervention"]
    if "mean_rate" in effect or pre_trend:
        assumptions.append("a before/after mean comparison does not separate the intervention from a trend already under way")
    return out, variants, assumptions, warnings


def _bucket_seconds(bucket: str) -> float:
    hint = "Use a duration such as '10min', '1h' or '1d'."
    if not isinstance(bucket, str) or re.fullmatch(r"\s*[\d.]*\s*", bucket):
        raise ToolFail(f"bucket='{bucket}' has no time unit", hint=hint)
    try:
        width = pd.Timedelta(bucket).total_seconds()
    except (ValueError, TypeError) as exc:
        raise ToolFail(f"bucket='{bucket}' is not a duration", hint=hint) from exc
    if not (width > 0 and math.isfinite(width)):
        raise ToolFail(f"bucket='{bucket}' must be longer than zero", hint=hint)
    return float(width)


def _bucket_label(width: float) -> str:
    for secs, label in _NICE:
        if abs(width - secs) < 1e-9:
            return label
    if width % 3600 == 0:
        return f"{width / 3600:g}h"
    return f"{width / 60:g}min" if width % 60 == 0 else f"{width:g}s"


def _nice_at_most(secs: float) -> str:
    return next((label for width, label in reversed(_NICE) if width <= secs), "1s")


@tool
def forecast_trend(
    data: Annotated[
        str | list[dict[str, Any]],
        Field(description='One row per event (mention, call, report), or a series of counts.'),
    ],
    time_field: Annotated[str | None, Field(description='Time column.')] = None,
    count_field: Annotated[
        str | None,
        Field(description='Count per row to sum per bucket (not a running total). Default: count rows.'),
    ] = None,
    bucket: Annotated[str, Field(description="Bucket width, e.g. '1h'.")] = "10min",
    where: Annotated[str | None, Field(description='Row filter applied first, e.g. \'contains(text, "substation")\'.')] = None,
    model: Annotated[
        Literal["auto", "exponential", "linear", "logistic", "saturating"],
        Field(description='Projection curve: auto picks by AIC; logistic = rise, peak, decline; saturating levels off.'),
    ] = "auto",
    horizon: Annotated[int, Field(description='Future buckets to project.', ge=1, le=24)] = 6,
    threshold: Annotated[
        float | None,
        Field(description='Count per bucket to watch for; adds time_to_threshold.', gt=0),
    ] = None,
    intervention_at: Annotated[
        str | None,
        Field(description='Time of an intervention (rebuttal, fix) to test for a change in growth rate, level or mean rate.'),
    ] = None,
    n_boot: Annotated[int, Field(description='Bootstrap refits behind the intervals.', ge=100, le=5000)] = 500,
    seed: Annotated[int, Field(description='Random seed.')] = 0,
) -> dict[str, Any]:
    """Fit the growth trend of a count series (rumour mentions, calls, outage reports) from event rows or a count
    column, and test whether an intervention bent the curve.

    Returns trend, growth_per_hour (1.0 = doubling hourly), doubling_min with a 90% interval, r2, model_used,
    changepoint, intervention effect, projected points, time_to_threshold and peak. Needs 5 or more time buckets.
    Not for comparing two groups (use compare_values).
    """
    df = resolve(data)
    warnings: list[str] = []
    if where:
        df = df.loc[expr.mask(where, df)].reset_index(drop=True)
        if df.empty:
            return ok("no rows match the where filter; no trend fitted", buckets=0, hint="Loosen where, or check the column values with query_data.")
    time_col = roles(df, time=time_field).time
    if time_col is None:
        raise ToolFail("no time column found", hint=f"Set time_field. Columns: {list(map(str, df.columns))[:40]}")
    used: dict[str, str] = {"time": time_col}
    is_time = pd.api.types.is_datetime64_any_dtype(df[time_col])
    show = (lambda s: iso(pd.Timestamp(float(s), unit="s", tz="UTC"))) if is_time else (lambda s: sig(float(s), 12))
    secs = seconds(df[time_col])
    usable = np.isfinite(secs)
    amounts = None
    if count_field:
        count_col = require(df, count_field, "count_field")
        used["count"] = count_col
        amounts = pd.to_numeric(df[count_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if len(amounts) and np.isnan(amounts).all():
            raise ToolFail(f"count_field '{count_col}' has no numeric values", hint="Name a numeric column, or omit count_field to count rows.")
        usable &= np.isfinite(amounts) & (amounts >= 0)
    if int((~usable).sum()):
        warnings.append(f"{int((~usable).sum())} rows skipped: no usable {time_col}" + (f" or {used['count']}" if count_field else ""))
    if not usable.any():
        return ok("no rows with a usable time; no trend fitted", buckets=0, used=used, warnings=warnings, hint="Check time_field.")

    width = _bucket_seconds(bucket)
    times = device.tensor(secs[usable])
    newest, oldest = float(times.max()), float(times.min())
    span = newest - oldest
    spacing = None
    if amounts is not None:
        distinct = torch.unique(times)
        if distinct.numel() > 1:
            gaps = distinct[1:] - distinct[:-1]
            cadence = float(gaps.median())
            steps = gaps / cadence
            regular = float(((steps - torch.round(steps)).abs() <= 0.1).double().mean()) >= 0.8
            target = width
            if regular:
                spacing = span / max(1, round(span / cadence))
                target = max(1, round(width / spacing)) * spacing
            elif cadence > 1.05 * width:
                target = cadence
            if abs(target - width) > 1e-3 * width:
                warnings.append(f"bucket {'widened' if target > width else 'narrowed'} to {_bucket_label(target)} to match the spacing of the rows")
                width = target
    label = _bucket_label(width)
    nudge = spacing / 2.0 if spacing else 0.0
    n_all = int(math.floor((span + nudge) / width + 1e-9)) + (1 if amounts is not None else 0)
    if n_all > MAX_BUCKETS:
        raise ToolFail(f"{n_all:,} buckets of {label} between {show(oldest)} and {show(newest)} is more than the {MAX_BUCKETS:,} supported",
                       hint=f"Use a wider bucket, e.g. bucket='{_nice_at_most(span / 200)}'. If a few stray timestamps stretch that range, drop them with where.")
    position = torch.floor((newest - times + nudge) / width + 1e-9).long()
    inside = position < n_all
    index = n_all - 1 - position[inside]
    rows_per = torch.bincount(index, minlength=n_all) if n_all else torch.zeros(0, dtype=torch.long, device=times.device)
    left_out = int((~inside).sum())
    if amounts is not None:
        series = torch.zeros(n_all, dtype=device.F64, device=times.device).scatter_add_(0, index, device.tensor(amounts[usable])[inside])
        seen = rows_per > 0
        if n_all > 1 and int(rows_per[0]) < int(rows_per[seen].median()):
            seen[0] = False
            left_out += int(rows_per[0])
    else:
        series = rows_per.to(device.F64)
        seen = torch.ones(n_all, dtype=torch.bool, device=times.device)
    n = int(seen.sum())
    if n < MIN_BUCKETS:
        raise ToolFail(
            f"only {n} complete {label} bucket(s) between {show(oldest)} and {show(newest)}; need at least {MIN_BUCKETS}",
            hint=("All rows share one time; a trend needs rows spread over time." if span <= 0 else
                  f"The count series has too few time points; pass at least {MIN_BUCKETS}." if amounts is not None else
                  f"Use a smaller bucket, e.g. bucket='{_nice_at_most(max(1.0, span / 12))}', or pass rows covering a longer period."),
        )
    y = series[seen]
    if int((y > 0).sum()) < 3:
        raise ToolFail(f"only {int((y > 0).sum())} of {n} buckets have a count above zero; a trend needs at least 3",
                       hint="Use a wider bucket or pass more rows.")
    if float(y.max()) > MAX_COUNT:
        raise ToolFail(f"count_field '{used.get('count', 'rows')}' reaches {sig(float(y.max()), 3)} in one bucket; counts above {MAX_COUNT:g} cannot be fitted",
                       hint="Rescale the column first (e.g. to thousands or millions with query_data), or pass a column of event counts.")
    if amounts is not None and float(y.max()) <= 1.0:
        warnings.append(f"'{used['count']}' never exceeds 1: it looks like a rate or share, not a count; lo-hi bands assume count noise and will be too wide")
    ends = newest - (n_all - 1 - torch.arange(n_all, device=times.device, dtype=device.F64)[seen]) * width
    window_h = n_all * width / 3600.0
    step = 1.0 / n_all
    v = (ends - newest) / (n_all * width)
    ones = torch.ones(1, n, dtype=device.F64, device=y.device)
    total = float(y.sum())

    fits: dict[str, Predict] = {}
    fits["exponential"], _ = _fit_exponential(v, y, ones)
    fits["linear"], _ = _fit_linear(v, y, ones)
    dev = {name: float(_deviance(y, fn(v))[0]) for name, fn in fits.items()}
    null_dev = float(_deviance(y, y.mean().expand(n)))
    params = {"exponential": 2, "linear": 2, "logistic": 3, "saturating": 4, "piecewise_exponential": 4}
    simple = "linear" if (dev["exponential"] - dev["linear"]) / max(1.0, min(dev.values()) / max(1, n - 2)) > AIC_MARGIN else "exponential"

    bend = _bend_scan(v, y)
    bend_v = bend_p = None
    if bend is not None:
        bend_v = float(v[bend[0]])
        fits["piecewise_exponential"], _ = _fit_bent(v, y, ones, [bend_v])
        dev["piecewise_exponential"] = bend[1]
    logistic = None
    saturating_edge = True
    if n >= PEAK_MIN_BUCKETS:
        logistic = _fit_logistic(v, step, y, ones)
        fits["logistic"] = logistic[0]
        dev["logistic"] = float(_deviance(y, logistic[0](v))[0])
        fits["saturating"], edge, saturating_at = _fit_saturating(v, y, ones)
        dev["saturating"] = float(_deviance(y, fits["saturating"](v))[0])
        saturating_edge = bool(edge[0]) or saturating_at[1] > -MIN_SIDE * step
    elif model in ("logistic", "saturating"):
        raise ToolFail(f"model='{model}' needs at least {PEAK_MIN_BUCKETS} buckets, have {n}", hint="Use model='auto', a smaller bucket, or more data.")

    rich_names = [name for name in ("logistic", "piecewise_exponential", "saturating") if name in dev and (name != "saturating" or not saturating_edge)]
    rich = [dev[name] / max(1, n - params[name]) for name in rich_names]
    drift = min((_serial(_lag1(y, fits[name](v)[0]), n, params[name]) for name in rich_names), default=1.0) ** 2
    spread = (max(1.0, min(rich)) if rich else 1.0) * drift
    if bend is not None:
        f_stat = (dev["exponential"] - bend[1]) / (max(1.0, bend[1] / max(1, n - 4)) * drift)
        bend_p = min(1.0, float(_stats.f.sf(max(f_stat, 0.0), 1, max(1, n - 4))) * bend[2])

    def gain_over(base: str, richer: str) -> float:
        """AIC improvement of `richer` over `base` (positive: richer is better), corrected for over-dispersion."""
        return (dev[base] - dev[richer]) / spread - 2.0 * (params[richer] - params[base])

    peak_reason = None
    curved = peak_ok = False
    if logistic is None:
        peak_reason = f"needs at least {PEAK_MIN_BUCKETS} buckets, have {n}"
    else:
        gain = gain_over(simple, "logistic")
        curved = gain > AIC_MARGIN
        peak_v = float(logistic[2][0, 0]) + step / 2.0
        peak_count = float(logistic[3][0, 0] * torch.tanh(logistic[1][0, 0] * step / 4.0))
        if not curved:
            peak_reason = f"a curve with a peak does not fit better than {simple} (AIC gain {sig(gain, 2)}, need more than {AIC_MARGIN:g})"
        elif bool(logistic[4][0]) or not _declines(v, y, peak_v):
            peak_reason = f"growth is slowing, but a peak is only reported once counts have fallen over {MIN_SIDE} or more buckets after it"
        else:
            peak_ok = True
    bend_ok = bend_p is not None and (bend_p < BEND_ALPHA or curved) and gain_over(simple, "piecewise_exponential") > AIC_MARGIN
    if peak_ok and bend_ok and gain_over("logistic", "piecewise_exponential") > AIC_MARGIN:
        peak_ok = False
        peak_reason = "one change of growth rate fits better than a curve with a peak"
    saturating_ok = (not saturating_edge and "saturating" in dev and gain_over(simple, "saturating") > AIC_MARGIN
                     and (not bend_ok or gain_over("piecewise_exponential", "saturating") > AIC_MARGIN)
                     and (not peak_ok or gain_over("logistic", "saturating") > AIC_MARGIN))
    winner = "saturating" if saturating_ok else ("logistic" if peak_ok else ("piecewise_exponential" if bend_ok else simple))
    peaked = winner == "logistic"
    changepoint = show(float(ends[bend[0]])) if winner == "piecewise_exponential" and bend is not None else None

    model_used = model if model != "auto" else winner
    point = fits[model_used]
    k = params[model_used]
    dispersion = max(1.0, dev[model_used] / max(1, n - k))
    widen = math.sqrt(n / max(1, n - k)) * float(_stats.t.ppf(0.95, max(1, n - k))) / Z
    r1 = _lag1(y, point(v)[0])
    drifting = _serial(r1, n, k)
    if drifting > 1.0:
        widen *= drifting
        warnings.append(f"neighbouring buckets move together around the {model_used} curve (lag-1 autocorrelation {sig(r1, 2)}: a drifting feed or a poor fit): intervals widened x{sig(drifting, 2)}")
    r2 = max(0.0, 1.0 - dev[model_used] / null_dev) if null_dev > 0 else None

    rng = np.random.default_rng(seed)
    weights = device.tensor(rng.multinomial(n, np.full(n, 1.0 / n), size=n_boot).astype(np.float64))
    enough = ((weights > 0).sum(dim=1) >= 3) & (((weights > 0) & (y > 0)[None, :]).sum(dim=1) >= 2)
    boot_logistic = _fit_logistic(v, step, y, weights) if (peaked or model_used == "logistic") and logistic is not None else None
    if model_used == "logistic":
        assert boot_logistic is not None
        boot, valid = boot_logistic[0], enough & ~boot_logistic[4]
    elif model_used == "piecewise_exponential":
        assert bend is not None
        boot, valid = _fit_bent(v, y, weights, bend[3])
        valid = valid & enough
    elif model_used == "saturating":
        boot, _, _ = _fit_saturating(v, y, weights, start=saturating_at)
        valid = enough
    else:
        boot, valid = (_fit_exponential if model_used == "exponential" else _fit_linear)(v, y, weights)
        valid = valid & enough
    if int(valid.sum()) < 20:
        warnings.append("too few usable bootstrap refits: intervals omitted")

    grid = torch.cat([torch.zeros(1, dtype=device.F64, device=y.device),
                      torch.exp(torch.linspace(math.log(step / 50.0), math.log(1000.0), 600, dtype=device.F64, device=y.device))])
    hour = torch.tensor([0.0, 1.0 / window_h], dtype=device.F64, device=y.device)
    ahead = step * torch.arange(1, horizon + 1, dtype=device.F64, device=y.device)
    next_bucket = torch.tensor([0.0, step], dtype=device.F64, device=y.device)

    point_grid = point(grid)
    level_now = float(point_grid[0, 0])
    one_hour = point(hour)[0]
    growth = float(one_hour[1] / one_hour[0] - 1.0) if float(one_hour[0]) > 0 else None
    if growth is not None and abs(growth) < 1e-9:
        growth = 0.0
    pace = float(_pace(point_grid, grid)[0]) / window_h
    pace_lo = pace_hi = None
    boot_grid = None
    trend = "flat"
    if int(valid.sum()) >= 20:
        boot_grid = boot(grid)[valid]
        lo_t, hi_t = _quantiles(_pace(boot_grid, grid) / window_h, pace, widen)
        pace_lo, pace_hi = float(lo_t), float(hi_t)
        nxt, nxt_point = boot(next_bucket)[valid], point(next_bucket)[0]
        lo_t, hi_t = _quantiles(nxt[:, 1] / nxt[:, 0].clamp_min(1e-300) - 1.0, float(nxt_point[1] / nxt_point[0].clamp_min(1e-300)) - 1.0, widen)
        if float(lo_t) > (1e-3 if model_used == "saturating" else 1e-9):
            trend = "growing"
        elif float(hi_t) < -1e-9:
            trend = "declining"

    def minutes(per_hour: float | None) -> float | None:
        return 60.0 / abs(per_hour) if per_hour and math.isfinite(per_hour) else None

    doubling = halving = doubling_ci = halving_ci = None
    if pace > 0:
        doubling = minutes(pace)
        if pace_lo is not None:
            doubling_ci = [sig(minutes(pace_hi), 3), sig(minutes(pace_lo), 3) if pace_lo > 0 else None]
    elif pace < 0:
        halving = minutes(pace)
        if pace_hi is not None:
            halving_ci = [sig(minutes(pace_lo), 3), sig(minutes(pace_hi), 3) if pace_hi < 0 else None]

    yhat = point(ahead)[0]
    root = torch.sqrt(yhat)
    mu_fit = point(v)[0].clamp_min(1e-9)
    resid2 = (y - mu_fit) ** 2
    phi = max(dispersion, float((resid2 / mu_fit).sum()) / max(1, n - k))
    c2 = _nb_c2(device.numpy(resid2), device.numpy(mu_fit), n - k)
    var_ratio = torch.maximum(torch.full_like(yhat, phi), 1.0 + c2 * yhat)
    noise = Z * widen * torch.sqrt(var_ratio) / 2.0
    lo_band = hi_band = None
    if int(valid.sum()) >= 20:
        q_lo, q_hi = _quantiles(torch.sqrt(boot(ahead)[valid]), root, widen, dim=0)
        lo_band = (root - torch.sqrt((root - q_lo).clamp_min(0.0) ** 2 + noise**2)).clamp_min(0.0) ** 2
        hi_band = (root + torch.sqrt((q_hi - root).clamp_min(0.0) ** 2 + noise**2)) ** 2
        lo_band = torch.where(yhat < 3.0 * var_ratio, torch.zeros_like(lo_band), lo_band)
    projected = [
        {"t": show(newest + (j + 1) * width), "yhat": sig(float(yhat[j]), 3),
         "lo": sig(float(lo_band[j]), 3) if lo_band is not None else None, "hi": sig(float(hi_band[j]), 3) if hi_band is not None else None}
        for j in range(horizon)
    ]

    reach = None
    slowing = peak_reason is not None and "slowing" in peak_reason
    below = (y < mu_fit).flip(0).to(torch.int64)
    run = int(below.cumprod(0).sum())
    above_counts = False
    if MIN_SIDE <= run <= n - k - 2:
        gap = (y[-run:] - mu_fit[-run:]).double()
        recent = y[-min(n, max(12, 2 * run + 2)):]
        d2 = recent[2:] - 2.0 * recent[1:-1] + recent[:-2]
        phi_local = max(1.0, float((d2 * d2).mean()) / 6.0 / max(1e-9, float(recent.mean())))
        late_mu = mu_fit[-run:]
        z_run = float(gap.sum()) / math.sqrt(phi_local * float(late_mu.sum()))
        above_counts = z_run < -Z and float((-gap / late_mu).mean()) >= 0.05
    latest_count = float(y[-1])
    if above_counts:
        warnings.append(f"the last {run} counts all run below the fitted {model_used} curve (latest {sig(latest_count, 3)} vs fitted "
                        f"{sig(level_now, 3)}): growth may be slowing and the projection may run high")
    if threshold is not None:
        if float(y[-min(3, n):].max()) >= threshold:
            reach = {"status": "already_reached", "count_now": sig(latest_count, 6), "level_now": sig(level_now, 3)}
        elif level_now >= threshold:
            near = latest_count >= threshold - Z * math.sqrt(threshold)
            reach = ({"status": "imminent", "count_now": sig(latest_count, 6), "level_now": sig(level_now, 3),
                      "note": "the fitted level is at the threshold; no recent count has reached it yet"} if near else
                     {"status": "unclear", "count_now": sig(latest_count, 6), "level_now": sig(level_now, 3),
                      "note": "the fitted curve is past the threshold but runs above the recent counts, none of which reached it; no time is given"})
        else:
            target = torch.full((1,), float(threshold), dtype=device.F64, device=y.device)
            when = float(_crossing(point_grid, grid, target, rising=True)[0]) * window_h * 60.0
            if math.isfinite(when) and trend != "growing":
                reach = {"status": "not_on_trend", "level_now": sig(level_now, 3),
                         "note": "no significant growth: the threshold is not reached on the current trend"}
            elif math.isfinite(when):
                reach = {"status": "projected", "minutes": sig(when, 3), "at": show(newest + when * 60.0)}
                if boot_grid is not None:
                    waits = _crossing(boot_grid, grid, target.expand(boot_grid.shape[0]), rising=True) * window_h * 60.0
                    late, soon = _quantiles(1.0 / (1.0 + waits), 1.0 / (1.0 + when), widen)
                    reach["lo"] = sig(max(0.0, 1.0 / min(1.0, float(soon)) - 1.0), 3)
                    reach["hi"] = sig(1.0 / float(late) - 1.0, 3) if float(late) > 0 else None
                if slowing:
                    reach["caution"] = "growth is slowing; the threshold may not be reached"
                elif above_counts:
                    reach["caution"] = f"the latest counts run below the fitted curve (latest {sig(latest_count, 3)} vs fitted {sig(level_now, 3)}): growth may be slowing; the threshold may not be reached"
            else:
                reach = {"status": "never_on_trend", "level_now": sig(level_now, 3)}
                if boot_grid is not None:
                    waits = _crossing(boot_grid, grid, target.expand(boot_grid.shape[0]), rising=True) * window_h * 60.0
                    _, soon = _quantiles(1.0 / (1.0 + waits), 0.0, widen)
                    if float(soon) > 0:
                        reach["lo"] = sig(max(0.0, 1.0 / min(1.0, float(soon)) - 1.0), 3)
                        reach["caution"] = "some refits within the 90% band reach the threshold; lo is the earliest of them in minutes"

    peak = None
    if peaked and logistic is not None:
        peak = {"t": show(newest + peak_v * n_all * width), "count": sig(peak_count, 3)}
        usable_fits = enough & ~boot_logistic[4] if boot_logistic is not None else enough
        if boot_logistic is not None and int(usable_fits.sum()) >= 20:
            stretch = math.sqrt(n / (n - 3)) * float(_stats.t.ppf(0.95, n - 3)) / Z
            early, late = _quantiles(boot_logistic[2][usable_fits, 0] + step / 2.0, peak_v, stretch)
            peak["lo"], peak["hi"] = show(newest + float(early) * n_all * width), show(newest + float(late) * n_all * width)

    intervention = None
    variants: list[list[str]] = [[]]
    caveats: list[str] = []
    if intervention_at is not None:
        at = None
        if not is_time:
            try:
                at = float(intervention_at)
            except ValueError:
                at = None
        if at is None:
            at = parse_time(intervention_at, "intervention_at").timestamp()
        if not math.isfinite(at):
            raise ToolFail(f"intervention_at={intervention_at} is not a finite time", hint=f"Pass a time between {show(float(ends[0]) - width)} and {show(newest)}.")
        at_v = (at - newest) / (n_all * width)
        after_mask = (v - step / 2.0) >= at_v - 1e-9 * step
        n_before, n_after = int((~after_mask).sum()), int(after_mask.sum())
        if n_before < MIN_SIDE or n_after < MIN_SIDE:
            raise ToolFail(
                f"intervention_at={intervention_at} leaves {n_before} bucket(s) before and {n_after} after; need at least {MIN_SIDE} on each side",
                hint=f"Buckets cover {show(float(ends[0]) - width)} to {show(newest)}. Pick a time well inside, or use a smaller bucket.",
            )
        smooth_dev = {}
        for name in ("exponential", "linear", "logistic", "saturating"):
            if name in dev:
                curve = fits[name](v)[0]
                sharp = name in ("logistic", "saturating") and float((curve[1:] - curve[:-1]).abs().max()) >= 0.5 * float(curve.max().clamp_min(1e-300))
                if not sharp:
                    smooth_dev[name] = dev[name]
        intervention, variants, caveats, more_warnings = _intervention(v, y, step, at, at_v, window_h, show, newest, n_all * width, smooth_dev, params)
        warnings.extend(more_warnings)

    what = f"{n} x {label} buckets of {snippet(used.get('count', 'rows'), 24)}"
    if trend == "flat":
        speed_txt = "no significant growth or decline" + (f" ({pct(growth)}%/h)" if growth is not None else "")
    elif doubling is not None:
        speed_txt = f"doubling every {sig(doubling, 3)} min" + (f" (90% {doubling_ci[0]}-{doubling_ci[1] if doubling_ci[1] is not None else 'inf'})" if doubling_ci else "")
    elif halving is not None:
        speed_txt = f"halving every {sig(halving, 3)} min" + (f" (90% {halving_ci[0]}-{halving_ci[1] if halving_ci[1] is not None else 'inf'})" if halving_ci else "")
    else:
        speed_txt = "no doubling or halving on this trend" + (f" ({pct(growth)}%/h now)" if growth is not None else "")
    head = f"{what}: {trend}, {speed_txt}"
    extras = [(f"r2 {sig(r2, 2)}, " if r2 is not None else "") + model_used]
    if left_out:
        extras.append(f"{left_out} in a partial bucket left out")
    if intervention is None and changepoint:
        extras.append(f"growth changed near {changepoint}")
    if peak:
        extras.append(f"peaked {peak['t']}")
    summary = fit_summary(head, extras)
    for lead in variants:
        whole = "; ".join([head, *lead])
        line = next((text for text in (fit_summary(head, [*lead, *extras]), fit_summary(head, lead)) if text.startswith(whole)), None)
        if line is not None:
            summary = line
            break

    assumptions = [
        f"projected, time_to_threshold and peak are what-if values: they assume the fitted {model_used} trend continues unchanged",
        f"lo-hi is a {LEVEL:.0%} what-if band: refit spread plus count noise (quasi-Poisson or negative-binomial variance, whichever is wider)",
    ]
    if model_used == "piecewise_exponential":
        assumptions.append(f"growth, doubling/halving and projection use the rate since the changepoint {changepoint}")
    elif model_used != "exponential":
        assumptions.append(f"growth_per_hour and doubling/halving are read off the {model_used} curve from the latest bucket, not a constant rate")
    if left_out:
        assumptions.append(f"{left_out} row(s) at or before {show(float(ends[0]) - width)} fell in the oldest, partial {label} bucket and were left out")
    assumptions.extend(caveats)
    hint = None
    if changepoint and intervention is None:
        hint = f"Growth changed near {changepoint}: pass intervention_at='{changepoint}' to measure the change."
    return ok(
        summary,
        trend=trend,
        growth_per_hour=sig(growth, 3),
        doubling_min=sig(doubling, 3),
        doubling_min_ci=doubling_ci,
        halving_min=sig(halving, 3),
        halving_min_ci=halving_ci,
        r2=sig(r2, 3),
        model_used=model_used,
        buckets=n,
        bucket=label,
        total=sig(total, 6),
        rows_left_out=left_out or None,
        latest={"t": show(newest), "count": sig(float(y[-1]), 6), "fitted": sig(level_now, 3)},
        changepoint=changepoint,
        intervention=intervention,
        projected=projected,
        band_level=LEVEL,
        time_to_threshold=reach,
        peak=peak,
        peak_reason=peak_reason if peak is None else None,
        used=used,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
