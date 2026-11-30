"""Safe, vectorised expressions over table columns.

Tools take filters and rules as short strings such as

    severity >= 3 and source in ["911", "crew"]
    abs(p_in - p_out) > 0.05 * p_in
    contains(text, "downed line") and not isnull(lat)
    time >= ts("2026-11-13T14:00Z")

The string is parsed to a Python AST and walked against a whitelist; nothing is
ever passed to eval(). Numeric columns are torch tensors on the compute device,
so arithmetic and comparisons run on the GPU. Text columns are compared on the
CPU. Datetime columns are exposed as epoch seconds; `ts("...")` converts an ISO
constant to match. A column whose name is not an identifier is written in
backticks: `feeder load (MW)` > 4.
"""

from __future__ import annotations

import ast
import difflib
import math
import re
from typing import Any

import numpy as np
import pandas as pd
import torch

from . import device
from .data import seconds, snippet
from .result import ToolFail, warn

MAX_LEN = 600
_BACKTICK = re.compile(r"`([^`]+)`")
_STRINGS = re.compile(r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'")
_BARE_DATE = re.compile(r"(?<![\w.])\d{4}-\d{1,2}-\d{1,2}(?![\w])")
_NESTED_REPEAT = re.compile(r"\((?:[^()\\]|\\.)*[+*](?:[^()\\]|\\.)*\)\s*(?:[+*]|\{\d+,\d*\})")
_MATCH_CHARS = 20_000

HELP = (
    "Operators: + - * / // % **, comparisons, and/or/not, in [..], x if cond else y. "
    "Functions: abs sqrt log log10 exp floor ceil round sign min max clip where between isnull notnull "
    "contains startswith endswith matches lower upper len ts. Backtick-quote odd column names."
)


def _is_tensor(x: Any) -> bool:
    return isinstance(x, torch.Tensor)


def _is_text(x: Any) -> bool:
    return isinstance(x, np.ndarray) and x.dtype == object


def _bool_tensor(arr: np.ndarray) -> torch.Tensor:
    return device.tensor(np.asarray(arr, dtype=bool), dtype=None)


def _num(x: Any) -> Any:
    """Numbers and tensors pass; bool tensors become float for arithmetic."""
    if _is_tensor(x):
        return x.to(device.F64) if x.dtype == torch.bool else x
    if isinstance(x, bool):
        return float(x)
    if isinstance(x, (int, float)):
        return x
    if x is None:
        return float("nan")
    if isinstance(x, list):
        raise ToolFail("arithmetic on a list", hint='A list only goes on the right of in, e.g. source in ["911", "crew"]. ' + HELP)
    raise ToolFail("arithmetic on a text value", hint="Arithmetic needs numeric columns or numbers. " + HELP)


def _as_tensor(x: Any) -> torch.Tensor:
    x = _num(x)
    return x if _is_tensor(x) else torch.tensor(float(x), dtype=device.F64, device=device.get())


def _truth(x: Any) -> Any:
    """Coerce to a boolean (tensor or Python bool). NaN counts as False."""
    if _is_tensor(x):
        if x.dtype == torch.bool:
            return x
        return (x != 0) & ~torch.isnan(x)
    if _is_text(x):
        return _bool_tensor(np.array([bool(v) for v in x]))
    if x is None:
        return False
    if isinstance(x, float) and math.isnan(x):
        return False
    return bool(x)


def _text_map(arr: np.ndarray, fn) -> np.ndarray:
    return np.array([fn(v) if isinstance(v, str) else None for v in arr], dtype=object)


def _is_empty(x: Any) -> bool:
    """True for the tensor standing in for a column that is missing in every row."""
    return _is_tensor(x) and getattr(x, "_te_null", False)


def _text_test(arr: Any, fn) -> Any:
    if _is_empty(arr):
        return torch.zeros(arr.shape, dtype=torch.bool, device=arr.device)
    if _is_text(arr):
        return _bool_tensor(np.array([isinstance(v, str) and bool(fn(v)) for v in arr]))
    if isinstance(arr, str):
        return bool(fn(arr))
    raise ToolFail("text function applied to a non-text value", hint=HELP)


def _needle(x: Any, fname: str) -> str:
    if not isinstance(x, str):
        raise ToolFail(f"{fname}() needs a quoted string as its second argument", hint=f'Example: {fname}(text, "flood")')
    return x


def _f_contains(a: Any, b: Any) -> Any:
    n = _needle(b, "contains").lower()
    return _text_test(a, lambda v: n in v.lower())


def _f_startswith(a: Any, b: Any) -> Any:
    n = _needle(b, "startswith").lower()
    return _text_test(a, lambda v: v.lower().startswith(n))


def _f_endswith(a: Any, b: Any) -> Any:
    n = _needle(b, "endswith").lower()
    return _text_test(a, lambda v: v.lower().endswith(n))


def _f_matches(a: Any, b: Any) -> Any:
    pattern = _needle(b, "matches")
    if len(pattern) > 200:
        raise ToolFail("regex longer than 200 characters", hint='Shorten the pattern, or use contains(text, "word") for plain words.')
    if _NESTED_REPEAT.search(pattern):
        raise ToolFail(
            "regex repeats a group that already contains a repeat",
            hint='Rewrite without nesting + or * (for example "(ab)+" instead of "(a+b*)+"), or use contains().',
        )
    try:
        rx = re.compile(pattern, re.I)
    except re.error as exc:
        raise ToolFail(
            f"invalid regex: {exc}",
            hint='Fix the pattern (Python re syntax; escape ( ) [ ] . * + ? with a backslash), or use contains(text, "word").',
        ) from exc
    return _text_test(a, lambda v: rx.search(v[:_MATCH_CHARS]))


def _case(a: Any, fn, fname: str) -> Any:
    if _is_text(a):
        return _text_map(a, fn)
    if _is_empty(a):
        return np.array([None] * a.shape[0], dtype=object)
    if _is_tensor(a):
        raise ToolFail(
            f"{fname}() needs a text column; this one holds numbers or true/false",
            hint=f'Compare numbers directly (severity == 3), or use {fname}() on a text column, e.g. {_ARITY[fname][2]}.',
        )
    if a is None:
        return None
    return fn(str(a))


def _f_lower(a: Any) -> Any:
    return _case(a, str.lower, "lower")


def _f_upper(a: Any) -> Any:
    return _case(a, str.upper, "upper")


def _f_len(a: Any) -> Any:
    if _is_text(a):
        return device.tensor(np.array([len(v) if isinstance(v, str) else np.nan for v in a], dtype=np.float64))
    if isinstance(a, str):
        return len(a)
    raise ToolFail("len() needs a text column or string", hint="Example: len(text) > 20. For a number use abs() or a comparison.")


def _f_isnull(a: Any) -> Any:
    if _is_tensor(a):
        return torch.isnan(a) if a.dtype.is_floating_point else torch.zeros_like(a, dtype=torch.bool)
    if _is_text(a):
        return _bool_tensor(np.array([v is None or (isinstance(v, float) and math.isnan(v)) for v in a]))
    return a is None or (isinstance(a, float) and math.isnan(a))


def _f_notnull(a: Any) -> Any:
    r = _f_isnull(a)
    return ~r if _is_tensor(r) else not r


def _f_minmax(fn):
    def run(*args: Any) -> Any:
        if len(args) < 2:
            raise ToolFail(
                "min()/max() take two or more arguments (they compare row by row)",
                hint="Example: max(p_in, p_out) > 5. To test one column, compare it directly (severity > 3).",
            )
        if not any(_is_tensor(a) for a in args):
            return (min if fn is torch.minimum else max)(_num(a) for a in args)
        out = _as_tensor(args[0])
        for a in args[1:]:
            out = fn(out, _as_tensor(a))
        return out

    return run


def _f_unary(tfn, pfn):
    def run(a: Any) -> Any:
        a = _num(a)
        if _is_tensor(a):
            return tfn(a)
        try:
            return pfn(a)
        except (ValueError, OverflowError):
            return float("nan")

    return run


def _f_round(a: Any, nd: Any = 0) -> Any:
    a = _num(a)
    if isinstance(nd, bool) or not isinstance(nd, (int, float)) or not math.isfinite(nd) or nd != int(nd) or abs(nd) > 15:
        raise ToolFail("round() needs a whole number of decimals (-15 to 15) as its second argument", hint="Example: round(load_mw, 2)")
    nd = int(nd)
    if _is_tensor(a):
        return torch.round(a, decimals=nd)
    return round(a, nd)


def _f_clip(a: Any, lo: Any, hi: Any) -> Any:
    return torch.minimum(torch.maximum(_as_tensor(a), _as_tensor(lo)), _as_tensor(hi))


def _f_where(c: Any, a: Any, b: Any) -> Any:
    c = _truth(c)
    if not _is_tensor(c):
        return a if c else b
    if _is_text(a) or _is_text(b) or isinstance(a, str) or isinstance(b, str):
        mask = device.numpy(c)
        n = len(mask)
        av = a if _is_text(a) else np.array([a] * n, dtype=object)
        bv = b if _is_text(b) else np.array([b] * n, dtype=object)
        return np.where(mask, av, bv).astype(object)
    return torch.where(c, _as_tensor(a), _as_tensor(b))


def _f_between(x: Any, lo: Any, hi: Any) -> Any:
    return _compare(ast.GtE(), x, lo) & _compare(ast.LtE(), x, hi) if _is_tensor(x) else (lo <= x <= hi)


def _f_ts(a: Any) -> float:
    if not isinstance(a, str):
        raise ToolFail('ts() needs an ISO time string, e.g. ts("2026-11-13T14:00Z")', hint='Quote the time: time >= ts("2026-11-13T14:00Z").')
    try:
        t = pd.Timestamp(a)
    except (ValueError, TypeError) as exc:
        raise ToolFail(f"ts() could not parse '{a}'", hint="Use ISO-8601, e.g. 2026-11-13T14:00Z") from exc
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.timestamp()


_FUNCS: dict[str, Any] = {
    "abs": _f_unary(torch.abs, abs),
    "sqrt": _f_unary(torch.sqrt, lambda v: math.sqrt(v) if v >= 0 else float("nan")),
    "log": _f_unary(torch.log, lambda v: math.log(v) if v > 0 else float("nan")),
    "log10": _f_unary(torch.log10, lambda v: math.log10(v) if v > 0 else float("nan")),
    "exp": _f_unary(torch.exp, math.exp),
    "floor": _f_unary(torch.floor, math.floor),
    "ceil": _f_unary(torch.ceil, math.ceil),
    "sign": _f_unary(torch.sign, lambda v: (v > 0) - (v < 0)),
    "round": _f_round,
    "min": _f_minmax(torch.minimum),
    "max": _f_minmax(torch.maximum),
    "clip": _f_clip,
    "where": _f_where,
    "between": _f_between,
    "isnull": _f_isnull,
    "notnull": _f_notnull,
    "contains": _f_contains,
    "startswith": _f_startswith,
    "endswith": _f_endswith,
    "matches": _f_matches,
    "lower": _f_lower,
    "upper": _f_upper,
    "len": _f_len,
    "ts": _f_ts,
}

_ARITY: dict[str, tuple[int, int | None, str]] = {
    "abs": (1, 1, "abs(p_in - p_out) > 0.05"),
    "sqrt": (1, 1, "sqrt(area) > 3"),
    "log": (1, 1, "log(customers) > 2"),
    "log10": (1, 1, "log10(customers) >= 3"),
    "exp": (1, 1, "exp(rate) > 2"),
    "floor": (1, 1, "floor(severity) == 3"),
    "ceil": (1, 1, "ceil(severity) == 4"),
    "sign": (1, 1, "sign(delta) < 0"),
    "round": (1, 2, "round(load_mw, 2) > 4.5"),
    "min": (2, None, "min(p_in, p_out) < 20"),
    "max": (2, None, "max(p_in, p_out) > 80"),
    "clip": (3, 3, "clip(severity, 1, 5) >= 3"),
    "where": (3, 3, "where(isnull(customers), 0, customers) > 100"),
    "between": (3, 3, "between(severity, 2, 4)"),
    "isnull": (1, 1, "isnull(hazard)"),
    "notnull": (1, 1, "notnull(lat)"),
    "contains": (2, 2, 'contains(text, "wire down")'),
    "startswith": (2, 2, 'startswith(feeder_id, "F1")'),
    "endswith": (2, 2, 'endswith(sender, ".gov")'),
    "matches": (2, 2, 'matches(text, "down(ed)? (wire|line)")'),
    "lower": (1, 1, 'lower(source) == "911"'),
    "upper": (1, 1, 'upper(zone) == "A"'),
    "len": (1, 1, "len(text) > 20"),
    "ts": (1, 1, 'time >= ts("2026-11-13T14:00Z")'),
}
assert set(_ARITY) == set(_FUNCS)


def _plural(n: int) -> str:
    return f"{n} argument" + ("" if n == 1 else "s")


def _check_arity(name: str, got: int) -> None:
    lo, hi, example = _ARITY[name]
    if got >= lo and (hi is None or got <= hi):
        return
    if hi is None:
        want = f"at least {_plural(lo)}"
    elif lo == hi:
        want = _plural(lo)
    else:
        want = f"{lo} or {_plural(hi)}" if hi == lo + 1 else f"{lo} to {_plural(hi)}"
    raise ToolFail(f"{name}() takes {want} (got {got})", hint=f"Example: {example}")


def _kind(x: Any) -> str:
    """Plain-language type of an expression value, for messages (never a Python class name)."""
    if isinstance(x, bool):
        return "true/false"
    if isinstance(x, (int, float)):
        return "a number"
    if isinstance(x, str):
        return "text"
    if isinstance(x, list):
        return "a list"
    if x is None:
        return "null"
    return "a column"


_CONSTANTS: dict[str, Any] = {
    "true": True, "True": True, "false": False, "False": False,
    "null": None, "none": None, "None": None, "nan": float("nan"), "pi": math.pi,
}


def _is_time(x: Any) -> bool:
    """True for a tensor that came straight from a datetime column (epoch seconds)."""
    return _is_tensor(x) and getattr(x, "_te_time", False)


_EXACT_INT = 2**53
_I64 = (-(2**63), 2**63 - 1)


def _ints(x: Any) -> tuple[np.ndarray, np.ndarray] | None:
    """(int64 values, filled mask) of an integer column that holds numbers beyond 2**53, else None."""
    return getattr(x, "_te_int", None) if _is_tensor(x) else None


def _int_literal(x: Any) -> int | None:
    """A constant as an exact whole number within int64 (True/False are not numbers here), else None."""
    if isinstance(x, bool):
        return None
    if isinstance(x, int):
        return x if _I64[0] <= x <= _I64[1] else None
    if isinstance(x, float) and math.isfinite(x) and x.is_integer() and _I64[0] <= x <= _I64[1]:
        return int(x)
    return None


_NP_OPS = {ast.Eq: np.equal, ast.NotEq: np.not_equal, ast.Lt: np.less, ast.LtE: np.less_equal, ast.Gt: np.greater, ast.GtE: np.greater_equal}


def _exact_compare(op: ast.cmpop, left: Any, right: Any) -> Any:
    """Compare whole numbers exactly when an integer column holds values beyond 2**53.

    float64 rounds 12345678901234567 and 12345678901234568 to one number, so 'acct == 12345678901234568' would match
    the wrong account. Such a column also carries its int64 values (see _Evaluator.column); against a whole-number
    constant, a list of them, or another such column, the test runs on those (a missing value matches nothing).
    None when the exact path does not apply."""
    li, ri = _ints(left), _ints(right)
    if li is None and ri is None:
        return None
    if isinstance(op, (ast.In, ast.NotIn)):
        if li is None or not isinstance(right, list):
            return None
        wanted = [_int_literal(v) for v in right if v is not None]
        if any(v is None for v in wanted):
            return None
        vals, filled = li
        hit = np.isin(vals, np.array(wanted, dtype=np.int64)) & filled
        if isinstance(op, ast.NotIn):
            hit = ~hit & filled
        if any(v is None for v in right) and isinstance(op, ast.In):
            hit = hit | ~filled
        return _bool_tensor(hit)
    fn = _NP_OPS.get(type(op))
    if fn is None:
        return None

    def side(x: Any, ints: Any) -> tuple[Any, Any] | None:
        if ints is not None:
            return ints
        lit = _int_literal(x)
        return None if lit is None else (np.int64(lit), True)

    a, b = side(left, li), side(right, ri)
    if a is None or b is None:
        return None
    return _bool_tensor(fn(a[0], b[0]) & a[1] & b[1])


def _warn_inexact(left: Any, right: Any) -> None:
    """A warning when a comparison runs in float64 on whole numbers beyond 2**53, where neighbours look equal."""
    for side, other in ((left, right), (right, left)):
        name = getattr(side, "_te_inexact", None) if _is_tensor(side) else None
        if name:
            warn(f"'{name}' holds whole numbers beyond 2**53 stored as decimals: comparisons on it are exact to about 16 digits, "
                 "so neighbouring values (ids, account numbers) can match; load such ids as text and compare quoted values")
            return
        lit = _int_literal(side)
        if lit is not None and abs(lit) >= _EXACT_INT and _is_tensor(other) and _ints(other) is None and not _is_time(other):
            warn(f"the number {lit} is beyond 2**53: it is compared as a decimal, exact to about 16 digits, so neighbouring "
                 "values can match; load such ids as text and compare quoted values")
            return


def _compare(op: ast.cmpop, left: Any, right: Any) -> Any:
    if isinstance(op, ast.Is):
        op = ast.Eq()
    elif isinstance(op, ast.IsNot):
        op = ast.NotEq()
    exact = _exact_compare(op, left, right)
    if exact is not None:
        return exact
    if isinstance(op, (ast.In, ast.NotIn)):
        if not isinstance(right, list):
            raise ToolFail("'in' needs a list of constants on the right", hint='Example: source in ["911", "crew"]')
        if _is_tensor(left):
            for v in right:
                _warn_inexact(left, v)
        if _is_empty(left):
            res: Any = torch.isnan(left) if any(v is None for v in right) else torch.zeros(left.shape, dtype=torch.bool, device=left.device)
        elif _is_text(left):
            odd = [v for v in right if v is not None and not isinstance(v, str)]
            if odd:
                raise ToolFail(
                    f"a text column is tested against the unquoted value {odd[0]!r}",
                    hint=f'Quote every value in the list, e.g. in ["{odd[0]}"].',
                )
            wanted = set(right)
            res = _bool_tensor(np.array([v in wanted for v in left]))
        elif _is_tensor(left):
            nums: list[float] = []
            has_null = False
            for v in right:
                if v is None:
                    has_null = True
                elif isinstance(v, str):
                    if not _is_time(left):
                        raise ToolFail(
                            f"a numeric column is tested against the text {v!r}",
                            hint="Remove the quotes around numbers, e.g. severity in [3, 4].",
                        )
                    nums.append(_f_ts(v))
                else:
                    nums.append(float(v))
            base = left.to(device.F64) if left.dtype == torch.bool else left
            res = torch.zeros(base.shape, dtype=torch.bool, device=base.device)
            if nums:
                res = torch.isin(base, torch.tensor(nums, dtype=base.dtype, device=base.device))
            if has_null and base.dtype.is_floating_point:
                res = res | torch.isnan(base)
        else:
            res = left in right
        if isinstance(op, ast.NotIn):
            res = ~res if _is_tensor(res) else not res
        return res

    textual = _is_text(left) or _is_text(right) or isinstance(left, str) or isinstance(right, str)
    if textual:
        if _is_empty(left) or _is_empty(right):
            empty = left if _is_empty(left) else right
            return torch.zeros(empty.shape, dtype=torch.bool, device=empty.device)
        if _is_tensor(left) or _is_tensor(right):
            if isinstance(right, str) and _is_time(left):
                return _compare(op, left, _f_ts(right))
            if isinstance(left, str) and _is_time(right):
                return _compare(op, _f_ts(left), right)
            raise ToolFail(
                "comparing a numeric column with text",
                hint='Remove the quotes around a number (severity >= 3). Compare a time with ts("2026-11-13T14:00Z").',
            )
        if not (_is_text(left) or _is_text(right)):
            return _py_compare(op, left, right)
        for side in (left, right):
            if not _is_text(side) and side is not None and not isinstance(side, str):
                raise ToolFail(
                    f"comparing a text column with the unquoted value {side!r}",
                    hint=f'Quote it, e.g. == "{side}".',
                )
        n = len(left) if _is_text(left) else len(right)
        lv = left if _is_text(left) else [left] * n
        rv = right if _is_text(right) else [right] * n
        out = np.zeros(n, dtype=bool)
        for i, (a, b) in enumerate(zip(lv, rv)):
            if isinstance(a, str) and isinstance(b, str):
                out[i] = _py_compare(op, a, b)
            elif isinstance(op, ast.NotEq):
                out[i] = a != b
            elif isinstance(op, ast.Eq):
                out[i] = a is None and b is None
        return _bool_tensor(out)

    if left is None or right is None:
        other = right if left is None else left
        isn = _f_isnull(other)
        if isinstance(op, ast.Eq):
            return isn
        if isinstance(op, ast.NotEq):
            return ~isn if _is_tensor(isn) else not isn
        raise ToolFail("null only supports == and !=", hint="Use isnull(x) / notnull(x).")

    if not (_is_tensor(left) or _is_tensor(right)):
        return _py_compare(op, left, right)
    _warn_inexact(left, right)
    a, b = _as_tensor(left), _as_tensor(right)
    if isinstance(op, ast.Eq):
        return a == b
    if isinstance(op, ast.NotEq):
        return (a != b) & ~(torch.isnan(a) | torch.isnan(b))
    if isinstance(op, ast.Lt):
        return a < b
    if isinstance(op, ast.LtE):
        return a <= b
    if isinstance(op, ast.Gt):
        return a > b
    if isinstance(op, ast.GtE):
        return a >= b
    raise ToolFail("unsupported comparison", hint=HELP)


def _py_compare(op: ast.cmpop, a: Any, b: Any) -> bool:
    try:
        if isinstance(op, ast.Eq):
            return a == b
        if isinstance(op, ast.NotEq):
            return a != b
        if isinstance(op, ast.Lt):
            return a < b
        if isinstance(op, ast.LtE):
            return a <= b
        if isinstance(op, ast.Gt):
            return a > b
        if isinstance(op, ast.GtE):
            return a >= b
    except TypeError as exc:
        raise ToolFail(
            f"cannot compare {_kind(a)} with {_kind(b)}",
            hint='Compare numbers with numbers and quoted text with quoted text, e.g. severity >= 3 or source == "911".',
        ) from exc
    raise ToolFail("unsupported comparison", hint=HELP)


class _Evaluator:
    def __init__(self, df: pd.DataFrame, aliases: dict[str, str]) -> None:
        self.df = df
        self.aliases = aliases
        self.cache: dict[str, Any] = {}
        self.columns_used: list[str] = []

    def column(self, name: str) -> Any:
        if name in self.cache:
            return self.cache[name]
        s = self.df[name]
        if len(s) and not pd.api.types.is_datetime64_any_dtype(s) and bool(s.isna().all()):
            val: Any = device.tensor(np.full(len(s), np.nan, dtype=np.float64))
            val._te_null = True
        elif pd.api.types.is_datetime64_any_dtype(s):
            val = device.tensor(seconds(s))
            val._te_time = True
        elif pd.api.types.is_bool_dtype(s) and not s.isna().any():
            val = device.tensor(s.to_numpy(dtype=bool), dtype=None)
        elif pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s):
            floats = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            val = device.tensor(floats)
            with np.errstate(invalid="ignore"):
                big = bool(np.isfinite(floats).any()) and float(np.nanmax(np.abs(floats))) >= _EXACT_INT
            exact = None
            if big and pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
                filled = s.notna().to_numpy(dtype=bool)
                ints = np.zeros(len(s), dtype=np.int64)
                try:
                    picked = [int(v) for v in s[filled].tolist()]
                    if all(_I64[0] <= v <= _I64[1] for v in picked):
                        ints[filled] = np.array(picked, dtype=np.int64)
                        exact = (ints, filled)
                except (TypeError, ValueError, OverflowError):
                    exact = None
            if exact is not None:
                val._te_int = exact
            elif big:
                val._te_inexact = str(name)
        elif s.dtype == object and pd.api.types.infer_dtype(s, skipna=True) == "boolean":
            val = device.tensor(np.array([np.nan if pd.isna(v) else float(bool(v)) for v in s.tolist()], dtype=np.float64))
        else:
            val = np.array([None if (v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NA or v is pd.NaT) else (v if isinstance(v, str) else str(v)) for v in s.tolist()], dtype=object)
        self.cache[name] = val
        self.columns_used.append(name)
        return val

    def ev(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return self.ev(node.body)
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float, str, bool)) or node.value is None:
                return node.value
            raise ToolFail("unsupported constant", hint=HELP)
        if isinstance(node, ast.Name):
            name = self.aliases.get(node.id, node.id)
            if name in self.df.columns:
                return self.column(name)
            if node.id in _CONSTANTS:
                return _CONSTANTS[node.id]
            close = difflib.get_close_matches(node.id, [str(c) for c in self.df.columns], n=3, cutoff=0.5)
            raise ToolFail(
                f"unknown name '{node.id}' in expression",
                hint=f"{'Did you mean ' + ', '.join(close) + '? ' if close else ''}Columns: {list(map(str, self.df.columns))[:40]}. Quote text constants.",
            )
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            vals = [self.ev(e) for e in node.elts]
            if any(_is_tensor(v) or _is_text(v) or isinstance(v, list) for v in vals):
                raise ToolFail("lists may only hold constants", hint='Example: status in ["open", "new"]')
            return vals
        if isinstance(node, ast.UnaryOp):
            v = self.ev(node.operand)
            if isinstance(node.op, ast.Not):
                t = _truth(v)
                return ~t if _is_tensor(t) else not t
            if isinstance(node.op, ast.USub):
                return -_num(v)
            if isinstance(node.op, ast.UAdd):
                return _num(v)
            raise ToolFail("unsupported unary operator", hint=HELP)
        if isinstance(node, ast.BinOp):
            return self.binop(node.op, self.ev(node.left), self.ev(node.right))
        if isinstance(node, ast.BoolOp):
            vals = [_truth(self.ev(v)) for v in node.values]
            out = vals[0]
            for v in vals[1:]:
                if _is_tensor(out) or _is_tensor(v):
                    a = out if _is_tensor(out) else torch.tensor(bool(out), device=device.get())
                    b = v if _is_tensor(v) else torch.tensor(bool(v), device=device.get())
                    out = (a & b) if isinstance(node.op, ast.And) else (a | b)
                else:
                    out = (out and v) if isinstance(node.op, ast.And) else (out or v)
            return out
        if isinstance(node, ast.Compare):
            left = self.ev(node.left)
            result: Any = None
            for op, comp in zip(node.ops, node.comparators):
                right = self.ev(comp)
                part = _compare(op, left, right)
                if result is None:
                    result = part
                elif _is_tensor(result) or _is_tensor(part):
                    a = result if _is_tensor(result) else torch.tensor(bool(result), device=device.get())
                    b = part if _is_tensor(part) else torch.tensor(bool(part), device=device.get())
                    result = a & b
                else:
                    result = result and part
                left = right
            return result
        if isinstance(node, ast.IfExp):
            return _f_where(self.ev(node.test), self.ev(node.body), self.ev(node.orelse))
        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                try:
                    text = ast.unparse(node.func)
                except Exception:  # noqa: BLE001
                    text = type(node.func).__name__
                raise ToolFail(f"'{snippet(text, 40)}' is not a function you can call", hint=HELP)
            fname = self.aliases.get(node.func.id, node.func.id)
            if fname not in _FUNCS:
                close = difflib.get_close_matches(fname, list(_FUNCS), n=1, cutoff=0.6)
                raise ToolFail(f"unknown function '{snippet(fname, 40)}'", hint=(f"Did you mean {close[0]}()? " if close else "") + HELP)
            if node.keywords:
                raise ToolFail(f"keyword arguments are not supported in {fname}()", hint=f"Pass arguments by position. Example: {_ARITY[fname][2]}")
            if any(isinstance(a, ast.Starred) for a in node.args):
                raise ToolFail(f"*arguments are not supported in {fname}()", hint=f"List the arguments one by one. Example: {_ARITY[fname][2]}")
            _check_arity(fname, len(node.args))
            args = [self.ev(a) for a in node.args]
            try:
                return _FUNCS[fname](*args)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ToolFail(
                    f"{fname}() cannot use these arguments ({', '.join(_kind(a) for a in args)})",
                    hint=f"Example: {_ARITY[fname][2]}. {HELP}",
                ) from exc
        raise ToolFail(f"unsupported syntax: {type(node).__name__}", hint=HELP)

    def binop(self, op: ast.operator, a: Any, b: Any) -> Any:
        if isinstance(op, ast.Add) and (isinstance(a, str) and isinstance(b, str)):
            return a + b
        a, b = _num(a), _num(b)
        tens = _is_tensor(a) or _is_tensor(b)
        try:
            if isinstance(op, ast.Add):
                return a + b
            if isinstance(op, ast.Sub):
                return a - b
            if isinstance(op, ast.Mult):
                return a * b
            if isinstance(op, ast.Div):
                if tens:
                    return _as_tensor(a) / _as_tensor(b)
                return a / b if b != 0 else float("nan")
            if isinstance(op, ast.FloorDiv):
                if tens:
                    return torch.floor(_as_tensor(a) / _as_tensor(b))
                return a // b if b != 0 else float("nan")
            if isinstance(op, ast.Mod):
                if tens:
                    return torch.remainder(_as_tensor(a), _as_tensor(b))
                return a % b if b != 0 else float("nan")
            if isinstance(op, ast.Pow):
                if not tens:
                    if abs(b) > 64 or abs(a) > 1e6:
                        raise ToolFail("exponent too large", hint="Keep constant powers small.")
                    return a**b
                return torch.pow(_as_tensor(a), _as_tensor(b))
        except (OverflowError, ZeroDivisionError):
            return float("nan")
        raise ToolFail("unsupported operator", hint=HELP)


def _parse(expr: str) -> tuple[ast.Expression, dict[str, str]]:
    if not isinstance(expr, str) or not expr.strip():
        raise ToolFail("empty expression", hint=HELP)
    if len(expr) > MAX_LEN:
        raise ToolFail(f"expression longer than {MAX_LEN} characters", hint="Split it into several rules.")
    aliases: dict[str, str] = {}

    def sub(match: re.Match[str]) -> str:
        key = f"__col{len(aliases)}__"
        aliases[key] = match.group(1)
        return key

    text = _BACKTICK.sub(sub, expr.strip())
    bare = _BARE_DATE.search(_STRINGS.sub('""', text))
    if bare:
        raise ToolFail(
            f"unquoted date {bare.group(0)} would be read as a subtraction",
            hint=f'Write ts("{bare.group(0)}"), e.g. time >= ts("{bare.group(0)}T00:00Z").',
        )
    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise ToolFail(f"expression does not parse: {exc.msg}", hint=HELP) from exc
    except (ValueError, RecursionError, MemoryError) as exc:
        raise ToolFail(
            "expression does not parse: it holds a broken character or is nested too deeply",
            hint="Remove odd characters (a cut emoji) and keep nesting shallow. " + HELP,
        ) from exc
    return tree, aliases


def evaluate(expr: str, df: pd.DataFrame) -> torch.Tensor:
    """Evaluate `expr` per row. Returns a length-len(df) tensor on the compute device (float64 or bool)."""
    tree, aliases = _parse(expr)
    try:
        out = _Evaluator(df, aliases).ev(tree)
    except OverflowError as exc:
        raise ToolFail("a number in the expression is too large", hint="Use numbers below 1e308, e.g. load_mw > 1e9.") from exc
    except RecursionError as exc:
        raise ToolFail("expression is nested too deeply", hint="Split it into simpler rules. " + HELP) from exc
    n = len(df)
    if _is_text(out) or isinstance(out, (str, list)):
        raise ToolFail("expression yields text; a number or true/false per row is required", hint=HELP)
    if _is_tensor(out):
        if out.ndim == 0:
            return out.expand(n).clone()
        if out.shape[0] != n:
            raise ToolFail(
                "expression result has the wrong length",
                hint="Build the expression from whole columns and constants, e.g. severity >= 3 and contains(text, \"wire\").",
            )
        return out
    device.mark()
    if isinstance(out, bool):
        return torch.full((n,), out, dtype=torch.bool, device=device.get())
    val = float("nan") if out is None else float(out)
    return torch.full((n,), val, dtype=device.F64, device=device.get())


def mask(expr: str, df: pd.DataFrame) -> np.ndarray:
    """Evaluate `expr` as a row filter: numpy bool array, True where the row matches (missing counts as False)."""
    return device.numpy(_truth(evaluate(expr, df))).astype(bool)


def values(expr: str, df: pd.DataFrame) -> np.ndarray:
    """Evaluate `expr` as a number per row: numpy float64 array (true/false become 1/0)."""
    return device.numpy(_num(evaluate(expr, df)).to(device.F64))


def columns_in(expr: str, df: pd.DataFrame) -> list[str]:
    """Column names an expression refers to (for validating a rule before running it)."""
    tree, aliases = _parse(expr)
    names = {aliases.get(n.id, n.id) for n in ast.walk(tree) if isinstance(n, ast.Name)}
    return sorted(n for n in names if n in df.columns)
