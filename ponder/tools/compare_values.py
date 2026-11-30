"""compare_values: test a quantitative claim ('rates tripled', 'up 40% since noon') against data."""

from __future__ import annotations

import math
import re
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy import special

from ..core import ToolFail, device, expr, iso, ok, parse_time, pct, require, resolve, roles, seconds, sig, snippet, tool

READ_ONLY = True

LEVEL = 0.95
MIN_N = 8
MAX_ROWS = 50_000
BLOCK_BYTES = 1 << 25
_NULL = {"ratio": 1.0, "pct_change": 0.0, "difference": 0.0}
NULL_FLOOR = 0.5
SKEW_LIMIT = 1.0
REACH_CAP = 1.5
_YES = {"true", "t", "yes", "y", "si", "sí"}
_NO = {"false", "f", "no", "n"}


def _stat(x: torch.Tensor, statistic: str) -> torch.Tensor:
    """The statistic along the last axis. 'rate' arrives as a 0/1 indicator, so its statistic is the mean."""
    if statistic == "median":
        s = torch.sort(x, dim=-1).values
        n = s.shape[-1]
        return (s[..., (n - 1) // 2] + s[..., n // 2]) / 2
    return x.mean(dim=-1)


def _effect(a: torch.Tensor, b: torch.Tensor, kind: str) -> torch.Tensor:
    """Effect of side a relative to side b. Division by a zero base gives inf/nan, handled by `_interval`."""
    if kind == "difference":
        return a - b
    if kind == "ratio":
        return a / b
    if kind == "pct_change":
        return (a - b) / b.abs() * 100.0
    return a


def _bootstrap(x: torch.Tensor, n_boot: int, rng: np.random.Generator, statistic: str, errors: list[torch.Tensor] | None = None) -> torch.Tensor:
    """`n_boot` resampled statistics of one side: indices drawn by numpy on the CPU, gathers and reductions on the device.
    With `errors` (a list), the standard error of each resampled mean (sd / sqrt n) is appended to it, for bootstrap-t."""
    n = x.shape[0]
    step = device.row_chunk(n, budget_bytes=BLOCK_BYTES)
    out, err = [], []
    for start in range(0, n_boot, step):
        rows = min(step, n_boot - start)
        idx = device.tensor(rng.integers(0, n, size=(rows, n)), dtype=None)
        drawn = x[idx]
        out.append(_stat(drawn, statistic))
        if errors is not None:
            err.append(drawn.std(dim=-1, unbiased=True) / math.sqrt(n))
    if errors is not None:
        errors.append(torch.cat(err))
    return torch.cat(out)


def _student(
    means: torch.Tensor, errors: torch.Tensor, centre: float, theta: float, se: float, claimed: float | None,
    usable: torch.Tensor | None = None, wide: bool = False, reach: float | None = None,
) -> tuple[float, float, float | None, float] | None:
    """Bootstrap-t (studentized) interval of a statistic on its working scale, and the p of `claimed` read from the
    same t distribution, so the claim is outside the interval exactly when p < 0.05 (the percentile and
    BCa intervals of a small skewed sample's mean cover well under 95%). `means` and `errors` are the resampled
    statistic and its standard error, `centre` the statistic the resamples were drawn from, `theta` and `se` the full
    sample's. With `wide`, each tail is at least as wide as the symmetric |t| quantile, for a change in two means: with
    both sides skewed the equal-tailed t interval of log(a/b) is short on both sides (lognormal sides at n=30: coverage
    0.93 -> 0.95). One mean keeps the equal-tailed interval: its misses sit on the long-tail side, which the symmetric
    quantile does not reach further, while it would stretch the short side. `reach` (the lognormal upper bound, see
    `_lognormal_upper`) widens the upper arm toward it, by at most REACH_CAP times, and the p of a claim above the
    estimate is read on the widened arm, so 'outside' and p < 0.05 still agree. None when too few resamples have a
    usable standard error."""
    usable = (errors > 0) if usable is None else (usable & (errors > 0))
    if not se > 0 or not math.isfinite(theta) or float(usable.double().mean()) < 0.99:
        return None
    t = ((means - centre) / errors)[usable]
    tail = (1.0 - LEVEL) / 2
    q_lo, q_hi = (float(v) for v in torch.quantile(t, device.tensor([tail, 1.0 - tail])))
    q_abs = float(torch.quantile(t.abs(), device.tensor([LEVEL]))[0]) if wide else 0.0
    q_lo, q_hi = min(q_lo, -q_abs), max(q_hi, q_abs)
    lo, hi = theta - q_hi * se, theta - q_lo * se
    stretch = 1.0
    if reach is not None and math.isfinite(reach) and hi > theta and reach > hi:
        stretch = min(reach - theta, REACH_CAP * (hi - theta)) / (hi - theta)
        hi = theta + stretch * (hi - theta)
    p = None
    if claimed is not None:
        t_obs = (theta - claimed) / (se * (stretch if claimed > theta else 1.0))
        k = t.numel()
        upper = (1 + int((t >= t_obs).sum())) / (k + 1)
        lower = (1 + int((t <= t_obs).sum())) / (k + 1)
        p = min(1.0, 2 * min(upper, lower))
        if wide:
            p = max(p, (1 + int((t.abs() >= abs(t_obs)).sum())) / (k + 1))
    return lo, hi, p, stretch


def _student_two(
    boots: list[torch.Tensor], errors: list[torch.Tensor], drawn_stats: list[torch.Tensor], stats: list[float],
    full_errors: list[float], kind: str,
) -> tuple[float, float] | None:
    """Bootstrap-t interval of a change in two means: ratio and pct_change on the log scale (log a/b, standard error
    from the delta method), difference on the raw scale (Welch standard error). On skewed sides the BCa interval of a
    ratio of means covered 0.89-0.905 at n=30. None when it cannot be used."""
    (ma, mb), (ea, eb) = boots, errors
    if kind == "difference":
        se_star = torch.sqrt(ea ** 2 + eb ** 2)
        star, usable = ma - mb, torch.ones_like(ma, dtype=torch.bool)
        centre = float(drawn_stats[0] - drawn_stats[1])
        theta, se = stats[0] - stats[1], math.hypot(full_errors[0], full_errors[1])
    else:
        if not (stats[0] > 0 and stats[1] > 0 and float(drawn_stats[0]) > 0 and float(drawn_stats[1]) > 0):
            return None
        usable = (ma > 0) & (mb > 0)
        safe_a, safe_b = torch.where(usable, ma, torch.ones_like(ma)), torch.where(usable, mb, torch.ones_like(mb))
        se_star = torch.sqrt((ea / safe_a) ** 2 + (eb / safe_b) ** 2)
        star = torch.log(safe_a / safe_b)
        centre = math.log(float(drawn_stats[0]) / float(drawn_stats[1]))
        theta = math.log(stats[0] / stats[1])
        se = math.hypot(full_errors[0] / stats[0], full_errors[1] / stats[1])
    got = _student(star, se_star, centre, theta, se, None, usable, wide=True)
    if got is None:
        return None
    lo, hi, _, _ = got
    if kind == "ratio":
        return math.exp(lo), math.exp(hi)
    if kind == "pct_change":
        return 100.0 * math.expm1(lo), 100.0 * math.expm1(hi)
    return lo, hi


def _permute(a: torch.Tensor, b: torch.Tensor, n_perm: int, rng: np.random.Generator, statistic: str) -> torch.Tensor:
    """Difference in the statistic under `n_perm` random relabellings of the pooled rows."""
    pooled, na = torch.cat([a, b]), a.shape[0]
    n = pooled.shape[0]
    step = device.row_chunk(n, budget_bytes=BLOCK_BYTES)
    out = []
    for start in range(0, n_perm, step):
        rows = min(step, n_perm - start)
        order = torch.argsort(device.tensor(rng.random((rows, n))), dim=1)
        shuffled = pooled[order]
        out.append(_stat(shuffled[:, :na], statistic) - _stat(shuffled[:, na:], statistic))
    return torch.cat(out)


def _jackknife(x: torch.Tensor, statistic: str) -> torch.Tensor:
    """The statistic of one side with each row left out in turn, in closed form on the device.

    Mean and rate: (sum - x_i) / (n - 1). Median: from the sorted sample by rank (leaving out rank k
    shifts the ranks at or above k by one), so the multiset of leave-one-out medians is exact."""
    n = x.shape[0]
    if statistic == "median":
        s = torch.sort(x).values
        k = torch.arange(n, device=s.device)
        m = n - 1
        lower, upper = (m - 1) // 2, m // 2
        at = lambda j: s[j + (k <= j).long()]  # noqa: E731
        return (at(lower) + at(upper)) / 2
    return (x.sum() - x) / (n - 1)


def _acceleration(sides: list[torch.Tensor], stats: list[torch.Tensor], kind: str, statistic: str) -> float | None:
    """BCa acceleration from the jackknife, multi-sample form of scipy.stats.bootstrap: each side is
    jackknifed with the other side held at its full statistic. None when it cannot be computed."""
    num = den = 0.0
    for j, side in enumerate(sides):
        n = side.shape[0]
        if n < 2 or float(side.max() - side.min()) == 0.0:
            return None
        loo = _jackknife(side, statistic)
        if len(sides) == 2:
            theta = _effect(loo if j == 0 else stats[0], loo if j == 1 else stats[1], kind)
            theta = theta.expand(n) if theta.dim() == 0 else theta
        else:
            theta = loo
        if not bool(torch.isfinite(theta).all()):
            return None
        u = (n - 1) * (theta.mean() - theta)
        num += float((u ** 3).sum()) / n ** 3
        den += float((u ** 2).sum()) / n ** 2
    if not den > 0:
        return None
    a = num / (6.0 * den ** 1.5)
    return a if math.isfinite(a) else None


def _interval(values: torch.Tensor, theta: float | None = None, accel: float | None = None) -> tuple[float | None, float | None, float, bool]:
    """Bootstrap interval of resampled effects: BCa when `theta` (the observed effect) and `accel` are
    given and usable, else percentile. A bound is None when the effect is unbounded there (the base
    statistic reached zero in that tail). Also returns the share of undefined resamples and whether BCa was used."""
    defined = values[~torch.isnan(values)]
    undefined = 1.0 - defined.numel() / max(1, values.numel())
    if defined.numel() == 0:
        return None, None, 1.0, False
    big = 1e300
    clipped = torch.nan_to_num(defined, posinf=big, neginf=-big)
    tail = (1.0 - LEVEL) / 2
    levels, bca = device.tensor([tail, 1.0 - tail]), False
    if theta is not None and accel is not None and math.isfinite(theta) and abs(theta) < big:
        share = (float((clipped < theta).sum()) + float((clipped <= theta).sum())) / (2 * clipped.numel())
        z0 = torch.special.ndtri(device.tensor([share]))
        if bool(torch.isfinite(z0).all()):
            z = torch.special.ndtri(levels)
            shifted = z0 + z
            adjusted = torch.special.ndtr(z0 + shifted / (1 - accel * shifted))
            lv = [float(v) for v in adjusted]
            if all(math.isfinite(v) for v in lv) and 0.0 <= lv[0] < lv[1] <= 1.0:
                levels, bca = adjusted, True
    lo, hi = (float(v) for v in torch.quantile(clipped, levels))
    undefined += float((clipped.abs() >= big).double().mean()) * (1.0 - undefined)
    return (lo if abs(lo) < 1e200 else None), (hi if abs(hi) < 1e200 else None), undefined, bca


def _skewness(x: torch.Tensor) -> float | None:
    """Sample skewness g1 = m3 / m2^1.5 (biased moments, as scipy.stats.skew); None when undefined."""
    if x.shape[0] < 3 or float(x.max() - x.min()) == 0.0:
        return None
    centred = x - x.mean()
    m2 = float((centred ** 2).mean())
    if not m2 > 0:
        return None
    return float((centred ** 3).mean()) / m2 ** 1.5


def _shape_skewness(x: torch.Tensor) -> tuple[float | None, float | None, bool]:
    """The skewness of the population the sample seems to come from, for the warning, as
    (that skewness, the sample's own skewness, whether the first is implied by a lognormal-like shape).

    A small sample from a long-tailed population often holds none of the tail, so its own skewness looks mild exactly
    when its interval misses. When the values are positive, right-skewed and their logs look symmetric (|log skewness|
    within two standard errors of 0), the population reads as lognormal-like: its skewness follows from the spread of
    the logs, (e^s2 + 2) sqrt(e^s2 - 1), which a small sample estimates far more steadily. The larger of that and the
    sample skewness is returned; None when undefined. The implied value can exceed what any sample of n can
    show (at most (n - 2) / sqrt(n - 1)), so the warning must say it is implied, not measured."""
    g = _skewness(x)
    if g is None or g <= 0 or float(x.min()) <= 0:
        return g, g, False
    logs = torch.log(x)
    g_log = _skewness(logs)
    n = x.shape[0]
    if g_log is None or abs(g_log) > 2 * math.sqrt(6.0 / n):
        return g, g, False
    s2 = float(logs.var(unbiased=True))
    implied = (math.exp(s2) + 2) * math.sqrt(math.expm1(s2)) if s2 < 50 else math.inf
    return (implied, g, True) if implied > g else (g, g, False)


def _lognormal_upper(x: torch.Tensor) -> float | None:
    """Upper 95% bound of the mean of a lognormal-like sample (modified Cox: exp(ybar + s2/2 + t sqrt(s2/n + s2^2 /
    2(n-1))) over the logs y), or None when the sample does not look lognormal: a value at or below zero, no right skew,
    or logs whose skewness is more than two standard errors from 0.

    A sample of 20 from a long right tail rarely holds the tail, so the bootstrap-t interval of its mean stays short on
    that side (lognormal sigma 1, n=20: coverage 0.90-0.92). The spread of the logs carries the tail far more steadily.
    The bound only widens the upper arm, by at most REACH_CAP (gamma-like samples whose logs pass the check would
    otherwise get bounds several times wider): coverage 0.92 -> 0.95 there, about 0.95-0.97 on gamma and exponential."""
    n = x.shape[0]
    if n < 3 or float(x.min()) <= 0:
        return None
    g = _skewness(x)
    if g is None or g <= 0:
        return None
    logs = torch.log(x.double())
    g_log = _skewness(logs)
    if g_log is None or abs(g_log) > 2 * math.sqrt(6.0 / n):
        return None
    ybar, s2 = float(logs.mean()), float(logs.var(unbiased=True))
    top = ybar + s2 / 2 + float(special.stdtrit(n - 1, 1 - (1 - LEVEL) / 2)) * math.sqrt(s2 / n + s2 * s2 / (2 * (n - 1)))
    return math.exp(top) if top < 700 else None


def _pooled_sd(sides: list[torch.Tensor]) -> float | None:
    """Pooled standard deviation of two sides (one side: its own); None when undefined or zero."""
    if any(t.shape[0] < 2 for t in sides):
        return None
    if len(sides) == 1:
        sd = float(sides[0].std(unbiased=True))
    else:
        a, b = sides
        na, nb = a.shape[0], b.shape[0]
        sd = math.sqrt(float(((na - 1) * a.var(unbiased=True) + (nb - 1) * b.var(unbiased=True)) / (na + nb - 2)))
    return sd if sd > 0 else None


def _cohens_d(a: torch.Tensor, b: torch.Tensor) -> float | None:
    """Standardised mean difference with the pooled standard deviation."""
    pooled = _pooled_sd([a, b])
    return float(a.mean() - b.mean()) / pooled if pooled else None


def _group_codes(column: pd.Series) -> tuple[np.ndarray, list[str]]:
    """Each row's group as an integer code (-1 for missing) and the label of every code.

    CPU: hashing and string work. Only the distinct values are turned into labels, so there is no Python loop over rows.
    """
    try:
        codes, uniques = pd.factorize(column, use_na_sentinel=True)
    except TypeError:
        codes, uniques = pd.factorize(column.map(lambda v: None if v is None else str(v)), use_na_sentinel=True)
    names: list[str] = []
    index: dict[str, int] = {}
    remap = np.full(len(uniques) + 1, -1, dtype=np.int64)
    for i, value in enumerate(list(uniques)):
        label = _label(value)
        if label is None:
            continue
        if label not in index:
            index[label] = len(names)
            names.append(label)
        remap[i] = index[label]
    return remap[np.asarray(codes, dtype=np.int64)], names


def _numeric_columns(df: pd.DataFrame) -> list[str]:
    return [
        str(c) for c in df.columns
        if (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c])) and not pd.api.types.is_datetime64_any_dtype(df[c])
    ][:30]


def _values(df: pd.DataFrame, value_field: str | None) -> tuple[np.ndarray, str]:
    """The quantity under test as float64 (NaN for missing): a column, or an expression over columns."""
    example = "Use a numeric column, or an expression giving a number or true/false per row, e.g. value_field='quality == \"COMM_LOST\"' with statistic='rate'."
    if not value_field:
        value_field = roles(df).value
        if value_field is None:
            raise ToolFail("no value column found", hint=f"Set value_field. Numeric columns: {_numeric_columns(df)}. {example}")
    if value_field in df.columns:
        column = df[value_field]
        if pd.api.types.is_datetime64_any_dtype(column):
            raise ToolFail(f"value_field '{value_field}' is a time column", hint=f"Numeric columns: {_numeric_columns(df)}. {example}")
        x = pd.to_numeric(column, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if len(x) and np.isnan(x).all():
            codes, uniques = pd.factorize(column.map(lambda v: v.strip().lower() if isinstance(v, str) else None), use_na_sentinel=True)
            spelled = [str(u) for u in uniques]
            if spelled and all(u in _YES or u in _NO for u in spelled):
                flags = np.array([1.0 if u in _YES else 0.0 for u in spelled] + [np.nan])
                return flags[codes], value_field
            raise ToolFail(f"value_field '{value_field}' has no numeric values", hint=f"Numeric columns: {_numeric_columns(df)}. {example}")
        return x, value_field
    if re.search(r"[^\w.]", value_field):
        return expr.values(value_field, df), value_field
    require(df, value_field, "value_field")
    raise AssertionError("unreachable")


def _label(value: Any) -> str | None:
    """A group value as the text a caller would type (3.0 -> '3', True -> 'true'); None for missing."""
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (bool, np.bool_)):
        return "true" if value else "false"
    if isinstance(value, (float, np.floating)):
        if math.isnan(value):
            return None
        return str(int(value)) if float(value).is_integer() else str(float(value))
    return str(value).strip()


def _fmt(x: Any, kind: str = "", digits: int = 4, fine: bool = False) -> Any:
    """Round an effect for output: percentages to one decimal, everything else to `digits` significant figures.
    `fine` keeps three more digits, for the bounds of an interval too tight to tell apart otherwise."""
    if x is None:
        return None
    if kind == "pct_change":
        return sig(round(float(x), 4 if fine else 1), 9)
    return sig(x, digits + 3 if fine else digits)


def _tight(lo: float | None, hi: float | None, kind: str, digits: int) -> bool:
    """Do two different bounds round to the same text? (100 +- 0.003 would read '100 to 100'.)"""
    return lo is not None and hi is not None and lo != hi and _fmt(lo, kind, digits) == _fmt(hi, kind, digits)


def _span(lo: float | None, hi: float | None, kind: str, sep: str = "-") -> str:
    """An interval as text for the note and summary, e.g. '0.97-1.19'; an unbounded side is written as inf.
    A dash between bounds would read as a minus sign when one is negative, so those are joined with ' to '."""
    if lo is None or lo < 0 or (hi is not None and hi < 0):
        sep = " to "
    fine = _tight(lo, hi, kind, 3)
    return f"{_fmt(lo, kind, 3, fine) if lo is not None else '-inf'}{sep}{_fmt(hi, kind, 3, fine) if hi is not None else 'inf'}"


def _slack(kind: str, claimed: float, tolerance: float, unit: float) -> float:
    """How far from the claim still counts as the claim: tolerance x the size of the claimed change,
    never less than tolerance x NULL_FLOOR x the unit (so ratio r and pct_change 100(r-1) get the same band)."""
    null = _NULL.get(kind, 0.0)
    return tolerance * max(abs(claimed - null), NULL_FLOOR * unit)


def _side(direction: str, kind: str, claimed: float) -> str:
    """'beyond' read as at_least or at_most: at least this far from no change, in the claimed direction."""
    if direction == "beyond":
        return "at_least" if claimed > _NULL.get(kind, 0.0) else "at_most"
    return direction


def _claim_text(direction: str, claimed: float, short: bool = False) -> str:
    """The claim as written in the note ('at least 2') or the summary ('>=2')."""
    if direction == "at_least":
        return f"{'>=' if short else 'at least '}{sig(claimed)}"
    if direction == "at_most":
        return f"{'<=' if short else 'at most '}{sig(claimed)}"
    return f"{sig(claimed)}"


def _direction(kind: str, claimed: float, above: bool, low: float, high: float) -> str:
    """Which way a contradicted claim is off, read as a size of change, not as a number on the axis.

    For a change (ratio, pct_change, difference) a claim further from no change than the data, in the
    claimed direction, overstates: 'halved' (ratio 0.5) when the ratio is 0.4 understates the drop, and
    'halved' when the ratio is 0.9 overstates it. A claim of change in one direction when the whole
    interval shows change the other way is 'opposite'. A claim of no change understates. For a value,
    above the data overstates and below understates."""
    null = _NULL.get(kind)
    if null is None:
        return "overstates" if above else "understates"
    if claimed == null:
        return "understates"
    rise = claimed > null
    if (rise and high < null) or (not rise and low > null):
        return "opposite"
    return "overstates" if above == rise else "understates"


def _off(kind: str, direction: str, above: bool, where: str, slack: float) -> str:
    """The note for a contradicted claim, e.g. 'the claim overstates the change: it is above the interval by more than the slack 5'."""
    gap = f"it is {'above' if above else 'below'} {where} by more than the slack {sig(slack, 3)}"
    if direction == "opposite":
        return f"the data show a change the other way: {gap}"
    return f"the claim {direction} the {'value' if kind == 'value' else 'change'}: {gap}"


def _verdict(
    kind: str, claimed: float, lo: float | None, hi: float | None, slack: float, observed: float,
    n_min: int, direction: str = "about", single: bool = False, strict: float | None = None,
) -> tuple[str, str, str | None]:
    """supported | consistent | contradicted | inconclusive, why, and 'overstates' / 'understates' /
    'opposite' when contradicted (see `_direction`).

    `direction` is about, at_least or at_most ('beyond' is resolved by `_side` first). A single reading
    is judged as an interval of zero width at the reading. `strict` is tolerance x the claimed change with no floor:
    an 'about' claim of change is supported only when it lies within that distance of the interval."""
    if single:
        lo = hi = observed
    elif n_min < MIN_N:
        return "inconclusive", f"only {n_min} row{'' if n_min == 1 else 's'} on a side (need {MIN_N})", None
    if lo is None and hi is None:
        return "inconclusive", "the interval is unbounded", None
    low = -math.inf if lo is None else lo
    high = math.inf if hi is None else hi
    span = _span(lo, hi, kind)
    c = _fmt(claimed, kind, 3)
    prefix = "single reading: no interval; " if single else ""
    where = "the reading" if single else "the interval"
    obs = _fmt(observed, kind, 3)

    def off(above: bool) -> tuple[str, str, str]:
        way = _direction(kind, claimed, above, low, high)
        return "contradicted", prefix + _off(kind, way, above, where, slack), way

    if direction == "at_least":
        if high < claimed - slack:
            return off(above=True)
        if lo is not None and lo >= claimed:
            return "supported", prefix.rstrip("; "), None
        if lo is None:
            return "inconclusive", "the interval is unbounded below", None
        if single:
            return "consistent", f"{prefix}the reading {obs} is below {c}, but within the slack {sig(slack, 3)}", None
        return "consistent", f"at least {c} is not excluded, but the interval reaches down to {_fmt(lo, kind, 3)}", None
    if direction == "at_most":
        if low > claimed + slack:
            return off(above=False)
        if hi is not None and hi <= claimed:
            return "supported", prefix.rstrip("; "), None
        if hi is None:
            return "inconclusive", "the interval is unbounded above", None
        if single:
            return "consistent", f"{prefix}the reading {obs} is above {c}, but within the slack {sig(slack, 3)}", None
        return "consistent", f"at most {c} is not excluded, but the interval reaches up to {_fmt(hi, kind, 3)}", None

    if claimed < low - slack:
        return off(above=False)
    if claimed > high + slack:
        return off(above=True)
    if lo is None or hi is None:
        return "inconclusive", "the interval is unbounded on one side", None
    null = _NULL.get(kind)
    within = claimed - slack <= lo and hi <= claimed + slack
    if null is not None and not single:
        near = strict if strict is not None else slack
        within = within and claimed - near <= hi and lo <= claimed + near
        if claimed != null:
            within = within and (lo > null if claimed > null else hi < null)
    if within:
        return "supported", prefix.rstrip("; "), None
    outside = (claimed < lo and _fmt(claimed, kind, 3) != _fmt(lo, kind, 3)) or (claimed > hi and _fmt(claimed, kind, 3) != _fmt(hi, kind, 3))
    gap = f"is outside the interval but within the slack {sig(slack, 3)}"
    if null is not None and claimed == null:
        if outside:
            return "consistent", f"no change ({c}) {gap}: the data show a small change", None
        if claimed < lo or claimed > hi:
            end = f"{'lower' if claimed < lo else 'upper'} end {_fmt(lo if claimed < lo else hi, kind, 6)}"
            return "consistent", f"no change ({c}) is just outside the interval ({end}) but within the slack {sig(slack, 3)}: the data show a small change", None
        return "consistent", "the interval is too wide to confirm no change", None
    if null is not None and lo <= null <= hi and abs(claimed - null) <= slack:
        return "consistent", f"the interval also includes no change, so a change this small is not confirmed (the estimate is {obs})", None
    if outside:
        why = f"the claim {c} {gap}; the estimate is {obs}"
    elif abs(observed - claimed) <= slack:
        return "consistent", f"the estimate {obs} is near the claim, but the interval {span} is too wide to confirm it", None
    else:
        why = f"the data do not exclude it, but the estimate is {obs}"
    if null is not None and lo <= null <= hi:
        why += "; the interval also includes no change"
    return "consistent", why, None


@tool
def compare_values(
    data: Annotated[
        str | list[dict[str, Any]],
        Field(description='Table of measurements.'),
    ],
    value_field: Annotated[
        str | None,
        Field(description='Numeric column or expression to test, e.g. \'price_kwh\' or \'event_type == "LAST_GASP"\'. Default: the value column.'),
    ] = None,
    group_field: Annotated[
        str | None,
        Field(description='Column splitting rows into groups (use this or split_at).'),
    ] = None,
    groups: Annotated[
        list[str | int | float | bool] | None,
        Field(description='The two group values [a, b]; effect is a relative to b. Default: the two largest groups.'),
    ] = None,
    split_at: Annotated[
        str | None,
        Field(description='Time: rows at or after it vs before it (effect is after relative to before).'),
    ] = None,
    time_field: Annotated[str | None, Field(description='Time column for split_at.')] = None,
    where: Annotated[
        str | None,
        Field(description='Row filter applied first, e.g. \'kind == "amps"\'.'),
    ] = None,
    claimed: Annotated[
        float | None,
        Field(description="The number claimed, in claim_kind units: 3 for 'tripled' (ratio), 40 for 'up 40%' (pct_change). Omit to only measure."),
    ] = None,
    claim_kind: Annotated[
        Literal["value", "ratio", "pct_change", "difference"],
        Field(description='What claimed and ci measure: ratio a/b, pct_change 100*(a-b)/b, difference a-b, or value (statistic of the first side, or of all rows).'),
    ] = "ratio",
    statistic: Annotated[
        Literal["mean", "median", "rate"],
        Field(description='Per-side summary: mean, median, or rate (share of rows true or non-zero).'),
    ] = "mean",
    claim_direction: Annotated[
        Literal["about", "at_least", "at_most", "beyond"],
        Field(description="about (near it), at_least ('more than doubled' = 2), at_most, or beyond (at least that far from no change: 'at least halved' = ratio 0.5)."),
    ] = "about",
    tolerance: Annotated[
        float,
        Field(description='Slack on the claimed change: 0.1 = the interval must lie within 10% of it (at least 5% of the base) to be supported, and within that distance not to be contradicted.', ge=0, le=1),
    ] = 0.1,
    n_boot: Annotated[int, Field(description='Bootstrap and permutation resamples.', ge=200, le=20000)] = 2000,
    seed: Annotated[int, Field(description='Random seed.')] = 0,
) -> dict[str, Any]:
    """Test a quantitative claim against data: two groups, before versus after a time, or one sample ('rates tripled', 'outages up 40% since noon').

    Returns per-side statistic and n, effect (difference, ratio, pct_change), 95% bootstrap ci,
    permutation p, cohens_d and, given claimed, a verdict: supported (whole ci near the claim),
    consistent (not excluded, not confirmed), contradicted (overstates, understates or opposite)
    or inconclusive.
    Not for growth of counts over time (use forecast_trend).
    """
    df = resolve(data)
    warnings: list[str] = []
    if claimed is not None and not math.isfinite(claimed):
        raise ToolFail(f"claimed={claimed} is not a finite number", hint="Pass the claimed number, e.g. claimed=3 for 'tripled', or omit claimed to only measure.")
    if where:
        df = df.loc[expr.mask(where, df)].reset_index(drop=True)
        if df.empty:
            return ok("no rows match the where filter; nothing compared", n=0, hint="Loosen where, or check the column values with query_data.")
    if group_field and split_at:
        raise ToolFail(
            "group_field and split_at were both given",
            hint="Pass one. To compare before versus after inside one group, keep split_at and select the group with where, e.g. where='zone == \"A\"'.",
        )
    if groups and not group_field:
        raise ToolFail("groups needs group_field", hint="Set group_field to the column that holds those group values.")

    x, value_name = _values(df, value_field)
    used: dict[str, str] = {"value": value_name}
    has_x = np.isfinite(x)

    if group_field:
        column = require(df, group_field, "group_field")
        used["group"] = column
        codes, labels = _group_codes(df[column])
        tally = np.bincount(codes[has_x & (codes >= 0)], minlength=len(labels))
        sizes = {label: int(count) for label, count in zip(labels, tally) if count}
        order = sorted(sizes, key=lambda k: (-sizes[k], k))
        if groups is None:
            if len(order) < 2:
                raise ToolFail(
                    f"group_field '{column}' has {len(order)} group(s) with usable values; two are needed",
                    hint="Pick another group_field, or use split_at to compare before versus after.",
                )
            names = order[:2]
        else:
            names = [_label(g) or "" for g in groups]
            if len(names) != 2 or names[0] == names[1]:
                raise ToolFail("groups must name two different values", hint=f"Example: groups={order[:2]}. Values of '{column}': {order[:12]}")
            absent = [g for g in names if g not in sizes]
            if absent:
                raise ToolFail(f"group(s) {absent} have no usable rows in '{column}'", hint=f"Values of '{column}': {order[:12]}")
        in_scope = [codes == labels.index(name) for name in names]
        names = [snippet(name, 40) for name in names]
    elif split_at is not None:
        time_col = roles(df, time=time_field).time
        if time_col is None:
            raise ToolFail("split_at needs a time column and none was found", hint=f"Set time_field. Columns: {list(map(str, df.columns))[:40]}")
        used["time"] = time_col
        secs = seconds(df[time_col])
        is_time = pd.api.types.is_datetime64_any_dtype(df[time_col])
        try:
            cut = parse_time(split_at, "split_at").timestamp() if is_time else float(split_at)
        except ValueError:
            cut = parse_time(split_at, "split_at").timestamp()
        has_t = np.isfinite(secs)
        if int((has_x & ~has_t).sum()):
            warnings.append(f"{int((has_x & ~has_t).sum())} rows skipped: no usable {time_col}")
        names = ["after", "before"]
        in_scope = [has_t & (secs >= cut), has_t & (secs < cut)]
        for name, scope in zip(names, in_scope):
            if not (scope & has_x).any():
                span = secs[has_t & has_x]
                lo_t, hi_t = (span.min(), span.max()) if len(span) else (None, None)
                show = (lambda s: iso(pd.Timestamp(s, unit="s", tz="UTC"))) if is_time else (lambda s: sig(s, 10))
                raise ToolFail(
                    f"split_at={split_at} leaves no rows {name}",
                    hint=f"Rows with a value span {show(lo_t) if lo_t is not None else '?'} to {show(hi_t) if hi_t is not None else '?'}; pick a split_at inside that range.",
                )
    else:
        names = ["all"]
        in_scope = [np.ones(len(df), dtype=bool)]

    two = len(names) == 2
    if not two and claimed is not None and claim_kind != "value":
        raise ToolFail(
            f"claim_kind='{claim_kind}' compares two sides but only one was given",
            hint="Set group_field (optionally groups=[a, b]) or split_at to compare two sides, or claim_kind='value' to test claimed against the statistic of all rows.",
        )
    kind = claim_kind if two else "value"
    if claimed is not None and claim_direction == "beyond":
        if kind == "value":
            raise ToolFail(
                "claim_direction='beyond' needs a change (ratio, pct_change or difference), not a single value",
                hint="For a value use claim_direction='at_least' or 'at_most'; for a change set group_field or split_at and claim_kind='ratio'.",
            )
        if claimed == _NULL[kind]:
            raise ToolFail(
                f"claim_direction='beyond' with claimed={sig(claimed)} is 'no change' itself",
                hint="Pass the size of the claimed change, e.g. claimed=0.5 with claim_kind='ratio' for 'at least halved', or claim_direction='about' to test no change.",
            )

    no_value = int(sum((scope & ~has_x).sum() for scope in in_scope))
    if no_value:
        warnings.append(f"{no_value} rows skipped: no numeric {snippet(value_name, 40)}")
    samples = [x[scope & has_x] for scope in in_scope]
    if statistic == "rate":
        samples = [(s != 0).astype(np.float64) for s in samples]
    counts = [int(len(s)) for s in samples]
    if not counts[0]:
        return ok(f"no rows with a numeric {snippet(value_name, 40)}; nothing compared", n=0, used=used, warnings=warnings or None,
                  hint="Check value_field and where.")

    sides = [device.tensor(s) for s in samples]
    stats = [_stat(t, statistic) for t in sides]
    stat_values = [float(s) for s in stats]
    if two:
        observed_effects = {k: float(_effect(stats[0], stats[1], k)) for k in ("difference", "ratio", "pct_change")}
        observed_effects["value"] = stat_values[0]
        if stat_values[1] <= 0 and kind in ("ratio", "pct_change"):
            warnings.append(f"{names[1]} {statistic} is {sig(stat_values[1])}: ratio and pct_change are not meaningful against a base at or below zero; use claim_kind='difference'")
    else:
        observed_effects = {"value": stat_values[0]}
    target = observed_effects[kind]

    single = claimed is not None and ((kind == "value" and counts[0] == 1) or (kind != "value" and counts == [1, 1]))

    lo = hi = p = None
    p_null = None
    method = None
    n_min = min(counts)
    if n_min >= 2:
        rng = np.random.default_rng(seed)
        drawn, scale = sides, 1.0
        events = [int(s.sum()) for s in samples] if statistic == "rate" else [None] * len(samples)
        if sum(counts) > MAX_ROWS:
            share = MAX_ROWS / sum(counts)
            drawn = []
            for tensor, sample, n, k in zip(sides, samples, counts, events):
                if k is None:
                    keep = rng.choice(n, size=max(2, int(round(n * share))), replace=False)
                else:
                    hits, misses = np.flatnonzero(sample != 0), np.flatnonzero(sample == 0)
                    take = [max(1 if len(part) else 0, int(round(len(part) * share))) for part in (hits, misses)]
                    keep = np.concatenate([rng.choice(part, size=t, replace=False) for part, t in zip((hits, misses), take)])
                drawn.append(tensor[device.tensor(np.sort(keep), dtype=None)])
            scale = math.sqrt(share)
            warnings.append(f"resampling used a random {MAX_ROWS:,}-row subsample (interval rescaled to the full {sum(counts):,} rows; p is conservative)")
        boots, jeffreys = [], [False] * len(names)
        studentize = statistic == "mean"
        errors: list[torch.Tensor] = []
        for j, (name, tensor, n, k) in enumerate(zip(names, drawn, counts, events)):
            if k is not None and k in (0, n):
                draws = rng.beta(k + 0.5, n - k + 0.5, size=n_boot)
                if scale != 1.0:
                    draws = k / n + (draws - k / n) / scale
                boots.append(device.tensor(draws))
                warnings.append(f"{name} has {k} of {n} events: its interval uses the Jeffreys interval for that side")
                jeffreys[j] = True
            else:
                boots.append(_bootstrap(tensor, n_boot, rng, statistic, errors if studentize else None))
        resampled = _effect(boots[0], boots[1], kind) if two else boots[0]
        drawn_stats = [_stat(t, statistic) for t in drawn]
        centre = _effect(drawn_stats[0], drawn_stats[1], kind) if two else drawn_stats[0]
        if scale != 1.0:
            resampled = target + (resampled - centre) * scale
        accel = None if any(jeffreys) else _acceleration(drawn, drawn_stats, kind, statistic)
        if accel is not None:
            accel *= scale
        lo, hi, undefined, bca = _interval(resampled, target, accel)
        method = "BCa" if bca else "percentile"
        p_student = None
        if studentize and len(errors) == len(names):
            se_full = [float(t.std(unbiased=True)) / math.sqrt(n) for t, n in zip(sides, counts)]
            if kind == "value":
                reach = _lognormal_upper(sides[0])
                got = _student(boots[0], errors[0], float(drawn_stats[0]), target, se_full[0], None if two else claimed, reach=reach)
                if got is not None:
                    lo, hi, p_student, stretch = got
                    method = "bootstrap-t, upper end widened toward the lognormal bound" if stretch > 1.0 else "bootstrap-t"
                    if float(sides[0].min()) >= 0 and lo < 0:
                        lo = 0.0
            else:
                got2 = _student_two(boots, errors, drawn_stats, stat_values, se_full, kind)
                if got2 is not None:
                    lo, hi = got2
                    method = "bootstrap-t"
        if kind == "value" and jeffreys[0]:
            lo, hi = (0.0, hi) if events[0] == 0 else (lo, 1.0)
        if undefined > 0.001:
            why = f"{names[-1]} {statistic} reaches zero" if two else "the values are too large to average"
            warnings.append(f"{kind} undefined in {pct(undefined)}% of resamples ({why})")
        if two:
            null = _permute(drawn[0], drawn[1], n_boot, rng, statistic)
            gap = abs(float(_stat(drawn[0], statistic) - _stat(drawn[1], statistic)))
            edge = gap - 1e-9 * max(1.0, gap)
            p = (1 + int((null.abs() >= edge).sum())) / (n_boot + 1)
            p_null = "sides equal"
        elif claimed is not None:
            below = (1 + int((resampled <= claimed).sum())) / (n_boot + 1)
            above = (1 + int((resampled >= claimed).sum())) / (n_boot + 1)
            p = min(1.0, 2 * min(below, above)) if p_student is None else p_student
            if jeffreys[0] and claimed == (0.0 if events[0] == 0 else 1.0):
                p = 1.0
            p_null = "value equals claimed"
    elif not single:
        warnings.append("a side has fewer than 2 rows: no interval or p")
    if lo is not None or hi is not None:
        if statistic == "mean":
            for name, tensor, n in zip(names, sides, counts):
                g, own, implied = _shape_skewness(tensor)
                if g is not None and abs(g) > SKEW_LIMIT and n < 25 * g * g:
                    shown = "over 20" if abs(g) > 20 else f"~{sig(g, 2)}"
                    what = (f"{name} long-tailed: lognormal-like, implied skewness {shown}, sample skewness {sig(own, 2)}" if implied
                            else f"{name} skewness {shown.lstrip('~')}")
                    warnings.append(f"skewed sample ({what}, n={n}): the 95% interval is approximate and can cover less than 95%")
        elif statistic == "rate":
            for name, n, k, jeff in zip(names, counts, events, jeffreys):
                few = min(k, n - k) if k is not None else None
                if few is not None and 0 < few < 5 and not jeff:
                    warnings.append(f"{name} has {k} of {n} events: with so few {'events' if k < n - k else 'non-events'} the 95% interval is approximate")

    if two:
        cohens_d = _cohens_d(sides[0], sides[1])
    elif claimed is not None and counts[0] >= 2 and float(sides[0].std(unbiased=True)) > 0:
        cohens_d = float((stats[0] - claimed) / sides[0].std(unbiased=True))
    else:
        cohens_d = None

    defined = math.isfinite(target)
    has_ci = lo is not None or hi is not None
    verdict = note = direction = slack = None
    exact = False
    side_rule = _side(claim_direction, kind, float(claimed)) if claimed is not None else "about"
    if claimed is not None:
        if not defined:
            verdict = "inconclusive"
            note = f"{kind} is undefined because the {names[-1]} {statistic} is 0; claimed {sig(claimed)}"
        else:
            if kind == "difference":
                spread = _pooled_sd(sides)
                unit = abs(stat_values[-1]) if stat_values[-1] != 0 else (spread or abs(float(claimed)))
            elif kind == "value":
                unit = abs(float(claimed)) if claimed != 0 else (_pooled_sd(sides[:1]) or 0.0)
            else:
                unit = 100.0 if kind == "pct_change" else 1.0
            slack = _slack(kind, float(claimed), tolerance, unit)
            exact = statistic == "rate" and kind == "value" and claimed in (0, 1)
            if exact:
                slack = 0.0
            strict = tolerance * abs(float(claimed) - _NULL[kind]) if kind in _NULL and not exact else None
            verdict, why, direction = _verdict(kind, float(claimed), lo, hi, slack, target, n_min, side_rule, single, strict)
            if single:
                warnings.append("single reading: the verdict compares claimed with one reading, not an interval; confirm it with a second reading")
            bounds = f" ({_span(lo, hi, kind)})" if has_ci else ""
            note = f"observed {kind} {_fmt(target, kind, 3)}{bounds} vs claimed {_claim_text(side_rule, float(claimed))}" + (f"; {why}" if why else "")

    def present(**items: Any) -> dict[str, Any]:
        return {k: v for k, v in items.items() if v is not None}

    observed = [{"side": name, statistic: sig(value), "n": n} for name, value, n in zip(names, stat_values, counts)]
    effect = None
    if two:
        effect = present(
            of=f"{names[0]} vs {names[1]}",
            difference=sig(observed_effects["difference"]),
            ratio=sig(observed_effects["ratio"]),
            pct_change=_fmt(observed_effects["pct_change"], "pct_change") if math.isfinite(observed_effects["pct_change"]) else None,
        )
    fine = _tight(lo, hi, kind, 4)
    ci = present(of=kind, lo=_fmt(lo, kind, fine=fine), hi=_fmt(hi, kind, fine=fine), level=LEVEL) if has_ci else None

    what = f"{statistic} of {snippet(value_name, 36)}"
    interval = f" (95% CI {_span(lo, hi, kind, ' to ')})" if has_ci else ""
    if two:
        p_text = "" if p is None else (f", p<={sig(p, 2)}" if p <= 1.0 / n_boot else f", p {sig(p, 2)}")
        head = f"{what}: {snippet(names[0], 24)}={sig(stat_values[0], 3)} (n={counts[0]}) vs {snippet(names[1], 24)}={sig(stat_values[1], 3)} (n={counts[1]})"
        tail = f"; {kind} {_fmt(target, kind, 3) if defined else 'undefined'}{interval}{p_text}"
    else:
        head, tail = what, f" = {sig(stat_values[0])}{interval}, n={counts[0]}"
    if verdict:
        tail += f"; claimed {_claim_text(side_rule, float(claimed), short=True)}: {verdict}" + (f" ({direction})" if direction else "")
    summary = snippet(head, max(20, 160 - len(tail))) + tail

    assumptions = ["rows are treated as independent; repeated readings from one source or a trending series make ci and p too optimistic"]
    if has_ci:
        label = f"bootstrap-t (studentized{method[11:]})" if (method or "").startswith("bootstrap-t") else f"{method or 'percentile'} bootstrap"
        assumptions.append(f"ci is a {label} interval (approximate level)")
    if slack is not None:
        if single:
            rule = "single reading: the reading itself is compared with claimed and the slack, with no interval"
        elif side_rule == "about":
            change = ", claimed within tolerance x its change of the ci and the ci on the claimed side of no change" if kind in _NULL else ""
            rule = f"supported needs the whole ci within claimed +-slack{change}; contradicted needs claimed farther than slack outside the ci"
        else:
            rule = f"{side_rule}: supported needs the whole ci on the claimed side of claimed; contradicted needs all of it more than slack on the other side"
        if exact:
            assumptions.append(f"a rate of exactly {sig(claimed)} ('{'none' if claimed == 0 else 'all'} of them') gets no slack; {rule}")
        else:
            assumptions.append(f"tolerance {sig(tolerance)} (a judgement) gives slack {sig(slack, 3)} = tolerance x the claimed change (at least {NULL_FLOOR} x the unit); {rule}")
    hint = None
    if value_name in df.columns and "kind" in df.columns and group_field != "kind":
        kinds = [str(k) for k in df["kind"].dropna().unique()[:51]]
        if 1 < len(kinds) <= 50:
            hint = (f"'{value_name}' mixes {len(kinds)} kinds ({', '.join(snippet(k, 16) for k in kinds[:4])}{', …' if len(kinds) > 4 else ''}): "
                    f"narrow with where='kind == \"{snippet(kinds[0], 16)}\"' or set group_field='kind'.")
    return ok(
        snippet(summary, 160),
        observed=observed,
        effect=effect,
        ci=ci,
        p=sig(p, 3),
        p_null=p_null,
        cohens_d=sig(cohens_d, 3),
        verdict=verdict,
        direction=direction,
        slack=sig(slack, 3) if slack is not None else None,
        note=note,
        used=used,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
