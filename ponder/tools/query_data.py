"""query_data: read a table back, or build a derived one (filter, group, join, pivot), one page at a time."""

from __future__ import annotations

import ast
import datetime as _dt
import hashlib
import itertools
import json
import math
import os
import re
import warnings as _warnings
import weakref
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pandas.tseries.frequencies import to_offset
from pydantic import Field

from ..core import ToolFail, clean, device, dumps, expr, geo, get_store, iso, ok, require, resolve, roles, save, seconds, sig, snippet, tool
from ..core.data import arrival_column, cut_as_of, guard_save
from ..core.paths import as_input_file, output_path
from ..core.safety import FLAG_COLUMNS, HAZARD_COLUMNS, NO as _NO_WORDS, flag_state, hazard_is_life_safety, life_safety, text_cue
from ..core.store import _to_jsonl, handle_name

AGG_FNS = ("count", "sum", "mean", "median", "min", "max", "std", "nunique", "first", "last")
AGG_ALIASES = {"avg": "mean", "average": "mean", "stddev": "std", "distinct": "nunique", "count_distinct": "nunique"}
AGG_HINT = (
    "Use 'count' or '<fn>:<column>' with fn in " + ", ".join(AGG_FNS) + ". "
    "Example: {'n': 'count', 'customers': 'sum:customers'}"
)
EXPORT_EXT = (".csv", ".jsonl", ".geojson")
TEXT_WIDTH = 120
SHOW_COLS = 20
LIST_COLS = 40
PAGE_CHARS = 3950
BIG_PAGE_CHARS = 7600
MAX_PIVOT_COLS = 500
MAX_CELLS = 20_000_000
MAX_JOIN_ROWS = 5_000_000
MAX_VARIANTS = 20
I64 = torch.int64
KIND = "query"
class _Shown(float):
    """A number already rounded for a page row. `__exact__` asks core.result.clean (which rounds every other float
    in a result to 6 significant digits on the way to the client) to send it as it is."""

    __exact__ = True


def _client_digits() -> int:
    """Significant digits of a page-row number that reach the client: 10 when the result writer keeps a _Shown
    number as it is, else the writer's own 6 (rows then honestly say 6)."""
    probe = 0.1234567891
    return 10 if clean(_Shown(probe)) == probe else 6


CLIENT_DIGITS = _client_digits()
SHOWN_DIGITS = CLIENT_DIGITS
SAFETY_COLUMNS = FLAG_COLUMNS + HAZARD_COLUMNS + ("tier",)

_clock = itertools.count(1)
_written: dict[str, int] = {}


def _table(source: Any, what: str) -> pd.DataFrame:
    """core.resolve, plus the two inputs it cannot take.

    A JSON string longer than a file name can be (core.resolve probes the text
    as a path first and the operating system refuses it), and any other long
    string that is neither a handle nor a file. Both would otherwise surface as
    an internal OSError instead of a failure the caller can fix.
    """
    if isinstance(source, str) and source.strip()[:1] in ("[", "{"):
        try:
            parsed = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"{what} looks like JSON but does not parse: {exc.msg} at character {exc.pos}",
                hint=f'Pass {what} as a handle, a file path, or a list of objects such as [{{"id": "r1", "value": 2}}].',
            ) from exc
        if isinstance(parsed, list) and parsed and not all(isinstance(r, dict) for r in parsed):
            parsed = [{"value": v} for v in parsed]
        return resolve(parsed, what=what)
    try:
        return resolve(source, what=what)
    except OSError as exc:
        raise ToolFail(
            f"{what} is not a handle, a file path or records",
            hint=f"{get_store().suggest(str(source)[:64])} Pass a handle, an absolute file path, or a list of objects.",
        ) from exc


def _is_time(s: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(s)


def _is_num(s: pd.Series) -> bool:
    return (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s)) and not _is_time(s)


def _missing(v: Any) -> bool:
    return v is None or v is pd.NA or v is pd.NaT or (isinstance(v, float) and math.isnan(v))


def _floats(s: pd.Series) -> np.ndarray:
    """A column as float64 with NaN for anything that is not a number (true/false become 1/0)."""
    return pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _number_column(s: pd.Series, what: str, df: pd.DataFrame) -> np.ndarray:
    x = _floats(s) if not _is_time(s) else np.full(len(s), np.nan)
    if len(x) and bool(s.notna().any()) and bool(np.isnan(x).all()):
        nums = [str(c) for c in df.columns if _is_num(df[c])][:20]
        raise ToolFail(
            f"{what} needs a numeric column; '{s.name}' holds none",
            hint=f"Numeric columns: {nums or 'none'}. Text and time columns support count, nunique, first, last, min, max.",
        )
    return x


def _micros(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A datetime column as exact int64 microseconds since the epoch (UTC), plus its missing mask."""
    t = pd.to_datetime(s, utc=True, errors="coerce")
    miss = t.isna().to_numpy()
    vals = t.dt.as_unit("us").astype("int64").to_numpy()
    return np.where(miss, 0, vals), miss


def _from_micros(vals: np.ndarray, miss: np.ndarray) -> pd.Series:
    out = pd.Series(np.asarray(vals, dtype=np.int64).astype("datetime64[us]")).dt.tz_localize("UTC")
    return out.mask(np.asarray(miss, dtype=bool))


def _text_codes(s: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Sorted integer codes for a text column (-1 for missing) and the distinct values.

    Hashing and ordering strings cannot run on the GPU: this stays on the CPU and
    only the integer codes go to the device.
    """
    arr = s.to_numpy(dtype=object)
    try:
        codes, uniq = pd.factorize(arr, sort=True)
    except TypeError:
        arr = np.array(
            [None if _missing(v) else (json.dumps(clean(v), sort_keys=True) if isinstance(v, (list, dict)) else str(v)) for v in arr],
            dtype=object,
        )
        codes, uniq = pd.factorize(arr, sort=True)
    return codes.astype(np.int64), np.asarray(uniq, dtype=object)


def _values(s: pd.Series) -> tuple[torch.Tensor, torch.Tensor]:
    """A numeric or time column on the device with its missing mask: exact int64 for times and whole-number columns, float64 otherwise."""
    if _is_time(s):
        vals, miss = _micros(s)
        return device.tensor(vals, dtype=None), device.tensor(miss, dtype=None)
    if pd.api.types.is_integer_dtype(s) and not pd.api.types.is_unsigned_integer_dtype(s):
        miss = s.isna().to_numpy()
        vals = (s.fillna(0) if miss.any() else s).to_numpy(dtype=np.int64)
        return device.tensor(vals, dtype=None), device.tensor(miss, dtype=None)
    v = device.tensor(_floats(s))
    return v, torch.isnan(v)


def _codes(s: pd.Series) -> tuple[torch.Tensor, int, torch.Tensor]:
    """Device codes 0..k-1 in sorted value order, k, and the missing mask. Missing rows get code k (they sort last)."""
    if _is_time(s) or _is_num(s):
        v, null = _values(s)
        uniq, inverse = torch.unique(v[~null], sorted=True, return_inverse=True)
        k = int(uniq.numel())
        codes = torch.full((len(s),), k, dtype=I64, device=v.device)
        codes[~null] = inverse
        return codes, k, null
    raw, uniq = _text_codes(s)
    k = len(uniq)
    codes = device.tensor(np.where(raw < 0, k, raw), dtype=None)
    return codes, k, codes == k


TEXT_SCAN_MAX = 20_000


def _state(df: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, int, int]:
    """(life-safety state of the `rows` (core.safety: 1 / 0 / -1), rows raised by danger words, rows left unread).

    A row whose flag says false while its text names a danger ('generator in the garage, family dizzy') is
    life safety for verify_claims, triage, decide and crosscheck_reports (the shared rule overrides an explicit
    false). query_data reads the text of such rows too, but only of rows that a flag or hazard marks as explicitly
    not life safety, and of every row of a table that has a text column but no life-safety column at all (raw
    reports: a row there is unknown, and 'trapped in her car, water rising' must not leave quietly either), at most
    TEXT_SCAN_MAX of them per check, and not in tables made from extract_signals output (they record a lexicon;
    their flags read the text already)."""
    key = (id(df), len(df), hashlib.blake2b(np.packbits(np.asarray(rows, dtype=bool)).tobytes(), digest_size=16).digest())
    if key in _STATE_MEMO and _STATE_MEMO[key][0]() is df:
        return _STATE_MEMO[key][1]
    found = _state_uncached(df, rows)
    _STATE_MEMO.clear()
    _STATE_MEMO[key] = (weakref.ref(df), found)
    return found


_STATE_MEMO: dict[tuple, tuple[Any, tuple[np.ndarray, int, int]]] = {}


def _state_uncached(df: pd.DataFrame, rows: np.ndarray) -> tuple[np.ndarray, int, int]:
    sub = df.loc[rows]
    state = life_safety(sub).state.copy()
    text_col = roles(df).text
    if not text_col or not len(state) or df.attrs.get("lexicon"):
        return state, 0, 0
    calm = np.flatnonzero((state == 0) | ((state == -1) & (not _flag_columns(df))))
    left = max(0, len(calm) - TEXT_SCAN_MAX)
    calm = calm[:TEXT_SCAN_MAX]
    if not len(calm):
        return state, 0, 0
    hit = text_cue(sub[text_col].iloc[calm].tolist())
    state[calm[hit]] = 1
    return state, int(hit.sum()), left


def _flag_columns(df: pd.DataFrame) -> bool:
    return bool(set(FLAG_COLUMNS) & set(map(str, df.columns)))


def _reads_safety(df: pd.DataFrame) -> bool:
    """True when life safety can be read from this table: a column later tools read it from, or a text column (its
    danger words, see _state). Telemetry and asset tables have neither and stay quiet."""
    if (set(SAFETY_COLUMNS) | {"status"}) & set(map(str, df.columns)):
        return True
    return bool(roles(df).text) and not df.attrs.get("lexicon")


def _guarded(df: pd.DataFrame, rows: np.ndarray | None = None) -> np.ndarray:
    """Rows that must never leave a result quietly: life safety (1) by the one shared rule (core.safety.life_safety;
    danger words in the text raise a row flagged false or not flagged at all, see _state), and unknown (-1) when
    the table carries a life-safety flag column. In tables without flags (raw reports) every row is unknown, so
    there only 1 counts: rows whose text names a danger; telemetry and assets (no text) stay quiet."""
    n = len(df)
    out = np.zeros(n, dtype=bool)
    if not n or not _reads_safety(df):
        return out
    rows = np.ones(n, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    if not rows.any():
        return out
    state, _by_text, _left = _state(df, rows)
    out[np.flatnonzero(rows)] = (state == 1) | ((state == -1) & _flag_columns(df))
    return out


def _safety(df: pd.DataFrame, skipped: np.ndarray) -> str:
    """Words to add to a warning when rows a step left out include life-safety items: those are never dropped quietly.

    Counts the life-safety rows (those raised by danger words in their text are said so) and, when the table
    carries a flag column, the rows whose status is unknown (core.safety.life_safety: unknown is protected like
    life safety).
    """
    skipped = np.asarray(skipped, dtype=bool)
    if not skipped.any() or not _reads_safety(df):
        return ""
    state, by_text, left = _state(df, skipped)
    k = int((state == 1).sum())
    flagged = _flag_columns(df)
    u = int((state == -1).sum()) if flagged else 0
    marked = "marked not life-safety" if flagged else "with no life-safety flag"
    unread = f"; the text of {left:,} rows {marked} was not read for danger words" if left else ""
    if not (k or u):
        return unread
    why = "though flagged false" if flagged else "the table has no life-safety flag"
    parts = [f"{k:,} of them are life_safety" + (f" ({by_text:,} by danger words in the text, {why})" if by_text else "")] if k else []
    if u:
        parts.append(f"{u:,} have unknown life-safety status" if k else f"{u:,} of them have unknown life-safety status")
    return "; " + " and ".join(parts) + ": handle those separately" + unread


KEEP_NAMES = 40
KEEP_IDS = 30


def _keep_clause(df: pd.DataFrame, lost: np.ndarray) -> str | None:
    """A filter clause that, added with 'or', keeps the life-safety and unknown rows a where= removed.

    Built from the columns this table really has (life_safety or sig_life_safety, else hazard, tier, status), each
    piece checked against the table so the suggestion always runs; a piece is added only when it keeps rows the
    earlier pieces do not. Every hazard name among the lost rows is listed, however many there
    are. Rows that no column test keeps (danger words in a text flagged false) are listed by id. None
    when no piece runs.
    """
    lost = np.asarray(lost, dtype=bool)
    if not lost.any():
        return None
    cols = set(map(str, df.columns))
    pieces: list[str] = []
    flag = next((c for c in ("life_safety", "sig_life_safety", "life_safety_status") if c in cols), None)
    if flag is not None:
        s = df[flag]
        if not s.notna().any():
            pieces.append(f"isnull({flag})")
        elif _is_num(s) or _only_bools(s):
            pieces += [flag, f"isnull({flag})"]
        else:
            no = sorted({str(v) for v in s.dropna().unique().tolist() if str(v).strip().lower() in _NO_WORDS})[:6]
            if no:
                pieces.append(f"{flag} not in {json.dumps(no, ensure_ascii=False)}")
    for col in HAZARD_COLUMNS:
        if col in cols and not _is_num(df[col]) and not _is_time(df[col]):
            hit = hazard_is_life_safety(df[col]) & lost
            names = sorted({str(v) for v in df.loc[hit, col].tolist()})
            if names and len(names) <= KEEP_NAMES:
                pieces.append(f"{col} in {json.dumps(names, ensure_ascii=False)}")
    if "tier" in cols and flag is None and _is_num(df["tier"]):
        pieces.append("tier == 0")
    if "status" in cols and not _is_num(df["status"]):
        pieces.append('status == "unverified_treat_as_live"')
    covered = np.zeros(len(df), dtype=bool)
    chosen: list[str] = []

    def take(piece: str) -> None:
        nonlocal covered
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                hit = np.asarray(_where_mask(piece, df)[0], dtype=bool)
        except (ToolFail, ValueError, TypeError):
            return
        if (hit & lost & ~covered).any():
            chosen.append(piece)
            covered |= hit

    for piece in pieces:
        take(piece)
        if not (lost & ~covered).any():
            break
    rest = lost & ~covered
    id_col = roles(df).id
    if rest.any() and id_col and int(rest.sum()) <= KEEP_IDS:
        ids = df.loc[rest, id_col].tolist()
        if all(isinstance(v, str) for v in ids):
            take(f"{_name(id_col)} in {json.dumps(sorted(set(ids)), ensure_ascii=False)}")
        elif all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in ids):
            take(f"{_name(id_col)} in {json.dumps(sorted({int(v) for v in ids}))}")
    if not chosen:
        return None
    return "or " + " or ".join(chosen)


def _name(col: str) -> str:
    """A column as an expression names it: bare when it is an identifier, else in backticks."""
    return col if str(col).isidentifier() else f"`{col}`"


def _select_warning(df: pd.DataFrame, chosen: list[str]) -> str | None:
    """A warning when select= leaves out the columns later tools read life safety from, while some row needs them.

    Said when a row that reads as life safety would no longer read so, when every flag column is left out while
    some row's status is unknown (even if tier is kept: a tier never makes a row safe), or when all of
    life_safety, sig_life_safety, tier, hazard and sig_hazard (and a status that marks rows live) are left out while
    some row is life safety or unknown.
    """
    if not len(df) or not (set(SAFETY_COLUMNS) | {"status"}) & set(map(str, df.columns)):
        return None
    reading = life_safety(df)
    present = [c for c in SAFETY_COLUMNS + ("status",) if c in df.columns and (c != "status" or "status" in reading.cols)]
    dropped = [c for c in present if c not in chosen]
    if not dropped:
        return None
    before = reading.state
    after = life_safety(df[chosen]).state
    lost = bool(((before == 1) & (after != 1)).any())
    flags = [c for c in FLAG_COLUMNS if c in df.columns]
    flags_gone = bool(flags) and not any(c in chosen for c in flags)
    unknown = bool((before == -1).any())
    all_gone = not any(c in chosen for c in present)
    if lost or (flags_gone and unknown) or (all_gone and bool((before != 0).any())):
        return (
            f"select left out the life-safety columns ({', '.join(dropped)}): later tools will treat these rows "
            f"as unknown or not life-safety; add {(flags_gone and flags[0]) or dropped[0]} to select"
        )
    return None


def _scatter_sum(codes: torch.Tensor, values: torch.Tensor, groups: int) -> torch.Tensor:
    """Per-group sum by scatter. Exact for counts and whole numbers; for real values use _group_sum."""
    return torch.zeros(groups, dtype=values.dtype, device=values.device).index_add_(0, codes, values)


def _group_sum(codes: torch.Tensor, values: torch.Tensor, groups: int, order: torch.Tensor | None = None) -> torch.Tensor:
    """Per-group sum of real values that is bit-identical on CPU and GPU and from run to run.

    A scatter-add on CUDA adds in whatever order its threads arrive, so two runs
    of the same query differ in the last bits. Here rows are ordered by group
    (stable sort; pass `order` to reuse one) and neighbours inside a group are
    added pairwise, level by level. Every step is an elementwise add or exact
    integer bookkeeping, so the order of additions is fixed by the data alone;
    pairwise summation is also more accurate than a running sum. It takes about
    log2(largest group) passes over a list that halves each time.
    """
    out = torch.zeros(groups, dtype=values.dtype, device=values.device)
    n = int(values.numel())
    if not n:
        return out
    if order is None:
        order = torch.argsort(codes, stable=True)
    c, v = codes[order], values[order]
    idx = torch.arange(n, device=c.device)
    first = torch.ones(n, dtype=torch.bool, device=c.device)
    first[1:] = c[1:] != c[:-1]
    pos = idx - torch.cummax(torch.where(first, idx, torch.zeros_like(idx)), 0).values
    owners = c[first]
    while True:
        odd = (pos & 1).bool()
        if not bool(odd.any()):
            break
        partner = torch.zeros_like(v)
        partner[:-1] = torch.where(odd[1:], v[1:], torch.zeros_like(v[1:]))
        keep = ~odd
        v, pos = (v + partner)[keep], pos[keep] >> 1
    out[owners] = v
    return out


def _scatter_pick(codes: torch.Tensor, values: torch.Tensor, groups: int, empty: Any, smallest: bool) -> torch.Tensor:
    """Per-group minimum (or maximum) of `values`; groups that receive nothing keep `empty`."""
    out = torch.full((groups,), empty, dtype=values.dtype, device=values.device)
    return out.scatter_reduce_(0, codes, values, reduce="amin" if smallest else "amax", include_self=True)


_STRING = r"""\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'"""
_STRINGS = re.compile(_STRING)
_QUOTED = re.compile(_STRING + r"|`[^`]*`")
_ISO_CONSTANT = re.compile(r"""^["']\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2}(:\d{2}(\.\d+)?)?)?(Z|[+-]\d{2}:?\d{2})?["']$""")
_NAME = r"(`[^`]+`|\b[A-Za-z_]\w*)"


def _sub_code(pattern: str, repl: Any, text: str, flags: int = 0) -> str:
    """re.sub over the code of an expression only: text constants and backtick-quoted names are left alone."""
    spans = [m.span() for m in _QUOTED.finditer(text)]

    def swap(m: re.Match[str]) -> str:
        at = m.start()
        if any(a < at < b or (a == at and text[a] != "`") for a, b in spans):
            return m.group(0)
        return m.expand(repl) if isinstance(repl, str) else repl(m)

    return re.sub(pattern, swap, text, flags=flags)


def _plain_sql(text: str) -> str:
    """The SQL spellings that have exactly one meaning, written the way core.expr reads them."""
    text = _sub_code(r"<>", "!=", text)
    text = _sub_code(r"\s*&&\s*", " and ", text)
    text = _sub_code(r"\s*\|\|\s*", " or ", text)
    text = _sub_code(r"(?<![=!<>])=(?!=)", "==", text)
    return _sub_code(r"\b(AND|OR|NOT|IN|TRUE|FALSE|NULL)\b", lambda m: m.group(1).lower(), text)


def _inside_call(text: str, at: int) -> str:
    """Name of the function whose argument list holds position `at` ('' when it is not inside a call)."""
    depth = 0
    for i in range(at - 1, -1, -1):
        if text[i] == ")":
            depth += 1
        elif text[i] == "(":
            if depth:
                depth -= 1
                continue
            name = re.search(r"([A-Za-z_]\w*)\s*$", text[:i])
            if name and name.group(1).lower() not in ("and", "or", "not", "in", "if", "else"):
                return name.group(1).lower()
    return ""


def _iso_to_ts(text: str, df: pd.DataFrame) -> str:
    """Wrap quoted ISO times in ts(...) where they are compared (next to a comparison operator, or inside between()).

    A date that is the argument of a text function, as in contains(text, "2026-11-13"),
    or that is compared with a text column, stays text.
    """
    compare = r"(?:==|!=|<=|>=|<|>)"
    name = r"(`[^`]+`|[A-Za-z_]\w*)"

    def wrap(m: re.Match[str]) -> str:
        if not _ISO_CONSTANT.match(m.group(0)):
            return m.group(0)
        before, after = text[: m.start()].rstrip(), text[m.end() :].lstrip()
        call = _inside_call(text, m.start())
        if call == "between":
            return m.group(0) if before.endswith("ts(") else f"ts({m.group(0)})"
        left, right = re.search(name + r"\s*" + compare + "$", before), re.match(compare + r"\s*" + name, after)
        if not (re.search(compare + "$", before) or re.match(compare, after)) or call not in ("", "where", "min", "max", "clip"):
            return m.group(0)
        other = (left or right).group(1).strip("`") if (left or right) else None
        if other in df.columns and not (_is_time(df[other]) or _is_num(df[other])):
            return m.group(0)
        return f"ts({m.group(0)})"

    return _STRINGS.sub(wrap, text)


def _only_bools(s: pd.Series) -> bool:
    values = s.dropna()
    return bool(len(values)) and all(isinstance(v, (bool, np.bool_)) for v in values)


_BARE_DATE = r"(?<![\w.])(?:19|20)\d{2}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12]\d|3[01])"
_TRUE_FALSE = ("true", "false", "True", "False")


def _type_clash(expression: str, df: pd.DataFrame) -> None:
    """Refuse the comparisons core.expr answers with "no row" instead of an error.

    A text column compared with a number (source_type == 911 where the values
    are the text "911"), a number or time column tested `in` a list of text, and
    `in` with a list holding true or false all evaluate to False for every row,
    which reads as "nothing matched". The expression is parsed, never evaluated.
    """
    aliases: dict[str, str] = {}

    def alias(m: re.Match[str]) -> str:
        aliases[f"__c{len(aliases)}__"] = m.group(1)
        return f"__c{len(aliases) - 1}__"

    try:
        tree = ast.parse(re.sub(r"`([^`]+)`", alias, expression.strip()), mode="eval")
    except SyntaxError:
        return

    def column(node: ast.AST) -> str | None:
        name = aliases.get(node.id, node.id) if isinstance(node, ast.Name) else None
        return name if name in df.columns else None

    def kind(node: ast.AST) -> str | None:
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            node = node.operand
        if isinstance(node, ast.Name) and node.id in _TRUE_FALSE and node.id not in df.columns:
            return "flag"
        if not isinstance(node, ast.Constant):
            return None
        return "flag" if isinstance(node.value, bool) else "number" if isinstance(node.value, (int, float)) else "text" if isinstance(node.value, str) else None

    def is_text(col: str) -> bool:
        s = df[col]
        return not (_is_num(s) or _is_time(s) or (s.dtype == object and _only_bools(s))) and bool(s.notna().any())

    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare):
            continue
        left = node.left
        for op, right in zip(node.ops, node.comparators):
            if isinstance(op, (ast.In, ast.NotIn)) and isinstance(right, (ast.List, ast.Tuple, ast.Set)):
                kinds, col = {kind(e) for e in right.elts}, column(left)
                ref = col if col is None or col.isidentifier() else f"`{col}`"
                if "flag" in kinds:
                    raise ToolFail("where tests 'in' against a list holding true or false, which this filter does not support", hint="Compare the flag directly. Example: life_safety == true")
                if col and "number" in kinds and is_text(col):
                    raise ToolFail(f"where tests the text column '{col}' against numbers, which never match text", hint=f'Quote the values. Example: {ref} in ["911", "crew"]')
                if col and "text" in kinds and not is_text(col) and bool(df[col].notna().any()):
                    what = "time" if _is_time(df[col]) else "number"
                    fix = f'{ref} == ts("2026-11-13T14:00Z") or between({ref}, ts("..."), ts("..."))' if what == "time" else f"{ref} in [1, 2]"
                    raise ToolFail(f"where tests the {what} column '{col}' against text, which never matches", hint=f"Example: {fix}")
            else:
                for a, b in ((left, right), (right, left)):
                    col = column(a)
                    if col and kind(b) == "number" and is_text(col):
                        ref = col if col.isidentifier() else f"`{col}`"
                        raise ToolFail(f"where compares the text column '{col}' with a number, which never matches text", hint=f'Quote the value. Example: {ref} == "{ast.unparse(b)}"')
            left = right


def _text_compared(expression: str, col: str) -> bool:
    """True when the filter compares column `col` with quoted text (== "x", != 'x', in ["a", "b"])."""
    name = re.escape(col)
    return bool(re.search(rf"(?<![\w`])`?{name}`?\s*(?:==|!=|not\s+in|in)\s*[\[(]?\s*[\"']", expression))


def _where_mask(where: str, df: pd.DataFrame) -> tuple[np.ndarray, str]:
    """Row mask for a filter, and the expression as it was evaluated.

    The filter runs through core.expr (numeric comparisons on the device). What
    is settled here, so a filter never quietly matches the wrong rows:
    `x is null` is spelled isnull(x) (core.expr answers False for `is` on text);
    true/false columns that also hold missing values are compared as 1/0, not as
    the words "True"/"False"; a date that is not quoted is refused (core.expr
    would read 2026-11-13 as the subtraction 2002 and match every row); `in`
    with a list of true/false is refused (core.expr matches nothing for it);
    and, only when the expression fails as written, unambiguous SQL spellings
    (=, <>, AND, TRUE, a quoted ISO time against a time column) are rewritten
    and the rewritten filter is echoed to the caller.
    """
    text = _sub_code(_NAME + r"\s+is\s+not\s+(?:null|none)\b", r"notnull(\1)", where.strip(), re.I)
    text = _sub_code(_NAME + r"\s+is\s+(?:null|none)\b", r"isnull(\1)", text, re.I)
    text = _sub_code(_NAME + r"\s+is\s+(true|false)\b", lambda m: f"{m.group(1)} == {m.group(2).lower()}", text, re.I)
    if _sub_code(r"\bis\b", "\x00", text, re.I) != text:
        raise ToolFail("where uses 'is', which this filter does not support", hint='Write x == value, x != value, isnull(x) or notnull(x). Example: source_type == "911" and notnull(lat)')
    if _sub_code(_BARE_DATE, "\x00", text) != text:
        raise ToolFail("where holds a date that is not quoted; it would be read as a subtraction", hint='Write a time as ts("2026-11-13T14:00Z"). Example: time >= ts("2026-11-13T14:00Z")')

    def run(expression: str) -> np.ndarray:
        _type_clash(expression, df)
        flags ={c: _floats(df[c]) for c in expr.columns_in(expression, df) if df[c].dtype == object and _only_bools(df[c])}
        for c in expr.columns_in(expression, df):
            if c in FLAG_COLUMNS and c not in flags and df[c].dtype == object and not _text_compared(expression, c):
                state, _odd = flag_state(df[c])
                flags[c] = np.where(state < 0, np.nan, state.astype(np.float64))
        return expr.mask(expression, df.assign(**flags) if flags else df)

    for _attempt in range(3):
        try:
            return run(text), text
        except ToolFail as exc:
            if "does not parse" in exc.error:
                if _sub_code(r"\blike\b", "\x00", text, re.I) != text:
                    raise ToolFail("where uses LIKE, which this filter does not support", hint='Write contains(col, "text"), startswith(col, "text"), endswith(col, "text") or matches(col, "regex").') from exc
                fixed = _plain_sql(text)
            elif "numeric column with text" in exc.error:
                fixed = _iso_to_ts(text, df)
                if fixed == text:
                    raise ToolFail(exc.error, hint='Compare numbers with numbers and text with text; write a time as ts("2026-11-13T14:00Z").') from exc
            elif exc.error.startswith("unknown name"):
                fixed = _sub_code(r"\b(true|false|null|none)\b", lambda m: m.group(1) if m.group(1) in df.columns else m.group(1).lower(), text, re.I)
            else:
                raise
            if fixed == text:
                raise
            text = fixed
    return run(text), text


def _kept_missing(expression: str, df: pd.DataFrame, mask: np.ndarray) -> str | None:
    """A warning when a filter that negates kept rows whose tested column is missing.

    core.expr reads a missing value as "not true", so `not flag`, `x != "a"` and
    `x not in [...]` match rows where the column is empty: a caller filtering on
    `not life_safety` would otherwise take unknowns for a no without being told.
    """
    if not mask.any() or _sub_code(r"\bnot\b|!=", "\x00", expression, re.I) == expression:
        return None

    def missing(col: str) -> np.ndarray:
        """Missing values; for a life-safety flag read by the filter as a flag, also 'unknown' and the like."""
        if col in FLAG_COLUMNS and df[col].dtype == object and not _text_compared(expression, col):
            return flag_state(df[col])[0] < 0
        return df[col].isna().to_numpy()

    parts = []
    for col in expr.columns_in(expression, df):
        name = re.escape(col)
        asked = rf"null\(\s*`?{name}`?\s*\)|(?<![\w`]){name}`?\s*[!=]=\s*(?:null|none)\b"
        if re.search(asked, expression, re.I):
            continue
        kept = int(missing(col)[mask].sum())
        if kept:
            parts.append((kept, col))
    if not parts:
        return None
    for k, col in list(parts):
        if col not in FLAG_COLUMNS:
            continue
        unknown = missing(col)
        gaps = unknown & mask
        probe = df.copy()
        probe[col] = probe[col].astype(object).where(~unknown, True)
        try:
            with _warnings.catch_warnings():
                _warnings.simplefilter("ignore")
                again = np.asarray(_where_mask(expression, probe)[0], dtype=bool)
        except (ToolFail, ValueError, TypeError):
            continue
        if again[gaps].all():
            parts.remove((k, col))
    if not parts:
        return None
    kept, col = max(parts)
    others = f" (also {', '.join(c for _k, c in sorted(parts, reverse=True)[1:4])})" if len(parts) > 1 else ""
    if col in FLAG_COLUMNS:
        return f"{kept:,} matched rows have unknown {col}{others} (missing or unreadable): not / != keeps them, but they are not known to be safe; add 'and notnull({col})' to leave them out"
    return f"{kept:,} matched rows have no {col}{others}: a missing value counts as not true, so not / != can keep it; add 'and notnull({col})' to leave them out"


def _key_text(s: pd.Series) -> np.ndarray:
    """Join keys as text so 7, 7.0 and '7' meet when one side is numeric and the other is not (string work: CPU)."""
    if _is_num(s) and not pd.api.types.is_bool_dtype(s):
        return np.array([None if math.isnan(v) else (str(int(v)) if v.is_integer() else repr(v)) for v in _floats(s).tolist()], dtype=object)
    return np.array([None if _missing(v) else (v if isinstance(v, str) else str(v)) for v in s.tolist()], dtype=object)


def _pick_join_on(left: pd.DataFrame, right: pd.DataFrame) -> str:
    shared = [str(c) for c in left.columns if c in right.columns]
    if not shared:
        raise ToolFail(
            "the two tables share no column name",
            hint=f"Set join_on='left_col=right_col'. data columns: {list(map(str, left.columns))[:20]}; join columns: {list(map(str, right.columns))[:20]}",
        )
    right_id = roles(right).id
    if right_id in shared:
        return str(right_id)
    if len(shared) == 1:
        return shared[0]
    id_like = [c for c in shared if c.lower() == "id" or c.lower().endswith("_id")]
    if len(id_like) == 1:
        return id_like[0]
    raise ToolFail("join_on is needed: the tables share several columns", hint=f"Shared columns: {shared[:20]}. Set join_on to one of them, or 'left_col=right_col'.")


def _join(left: pd.DataFrame, right: pd.DataFrame, lkey: str, rkey: str, how: str) -> tuple[pd.DataFrame, np.ndarray]:
    """Sort-merge join on the device over shared integer key codes. Returns (table, mask of left rows that found a match)."""
    a, b = left[lkey], right[rkey]
    if _is_time(a) and _is_time(b):
        both = pd.concat([pd.to_datetime(a, utc=True), pd.to_datetime(b, utc=True)], ignore_index=True)
    elif pd.api.types.is_integer_dtype(a) and pd.api.types.is_integer_dtype(b):
        both = pd.concat([a, b], ignore_index=True)
    elif _is_num(a) and _is_num(b):
        both = pd.Series(np.concatenate([_floats(a), _floats(b)]))
    else:
        both = pd.Series(np.concatenate([_key_text(a), _key_text(b)]), dtype=object)
    codes, _k, null = _codes(both)
    nl, nr = len(left), len(right)
    cl, cr = codes[:nl].clone(), codes[nl:].clone()
    cl[null[:nl]], cr[null[nl:]] = -1, -2

    sorted_r, order = torch.sort(cr, stable=True)
    lo = torch.searchsorted(sorted_r, cl, right=False)
    count = torch.searchsorted(sorted_r, cl, right=True) - lo
    out_count = count if how == "inner" else count.clamp(min=1)
    total = int(out_count.sum())
    if total > MAX_JOIN_ROWS:
        raise ToolFail(
            f"join would produce {total:,} rows (limit {MAX_JOIN_ROWS:,})",
            hint=f"'{rkey}' repeats in both tables. Aggregate one side to one row per key first (group_by), or filter with where=.",
        )
    li = torch.repeat_interleave(torch.arange(nl, device=cl.device), out_count)
    within = torch.arange(total, device=cl.device) - (torch.cumsum(out_count, 0) - out_count)[li]
    has = count[li] > 0
    if nr:
        ri = torch.where(has, order[(lo[li] + within).clamp(max=nr - 1)], torch.full_like(li, -1))
    else:
        ri = torch.full_like(li, -1)

    out = left.iloc[device.numpy(li)].reset_index(drop=True)
    taken = {str(c) for c in left.columns}
    names: dict[str, str] = {}
    for col in right.columns:
        if col == rkey:
            continue
        name = str(col)
        while name in taken:
            name += "_r"
        names[col] = name
        taken.add(name)
    part = right[list(names)].reset_index(drop=True).reindex(device.numpy(ri)).reset_index(drop=True).rename(columns=names)
    return pd.concat([out, part], axis=1), device.numpy(count > 0)


_UNITS = {
    "ms": "ms", "s": "s", "sec": "s", "secs": "s", "second": "s", "seconds": "s",
    "min": "min", "mins": "min", "minute": "min", "minutes": "min", "t": "min",
    "h": "h", "hr": "h", "hrs": "h", "hour": "h", "hours": "h",
    "d": "D", "day": "D", "days": "D", "w": "W", "week": "W", "weeks": "W",
}


def _width(text: str) -> pd.Timedelta:
    raw = str(text).strip()
    width = None
    simple = re.fullmatch(r"(\d+(?:\.\d+)?)?\s*([A-Za-z]+)", raw)
    calendar = bool(simple) and simple.group(2) in ("M", "MS", "ME", "Q", "QS", "QE", "Y", "YS", "YE", "A")
    if simple and not calendar:
        unit = "min" if simple.group(2) == "m" else _UNITS.get(simple.group(2).lower())
        if unit:
            width = pd.Timedelta(float(simple.group(1) or 1), unit=unit)
    if width is None and not calendar and raw and not re.fullmatch(r"[-+]?\d+(\.\d+)?", raw):
        with _warnings.catch_warnings():
            _warnings.simplefilter("ignore")
            for parse in (pd.Timedelta, lambda v: pd.Timedelta(to_offset(v))):
                try:
                    width = parse(raw)
                    break
                except (ValueError, TypeError):
                    continue
    if width is None or width is pd.NaT or width < pd.Timedelta(microseconds=1):
        raise ToolFail(
            f"time_bucket='{text}' is not a fixed width",
            hint="Use a number and a unit: '5min', '15min', '1h', '6h', '1D'. Months and years are not fixed widths.",
        )
    return width


def _bucket(s: pd.Series, width: pd.Timedelta) -> tuple[pd.Series, np.ndarray, int]:
    """Floor a time column to `width` on the device: (bucket column, missing mask, empty buckets inside the range)."""
    if _is_num(s):
        v = device.tensor(_floats(s))
        null = torch.isnan(v)
        w: float | int = width.total_seconds()
        b = torch.floor(v / w) * w
        col = pd.Series(device.numpy(b))
    else:
        if _is_time(s):
            vals, miss = _micros(s)
        else:
            secs = seconds(s)
            miss = np.isnan(secs)
            vals = np.where(miss, 0, np.round(secs * 1e6)).astype(np.int64)
        v, null = device.tensor(vals, dtype=None), device.tensor(miss, dtype=None)
        w = int(round(width.total_seconds() * 1e6))
        b = torch.div(v, w, rounding_mode="floor") * w
        col = _from_micros(device.numpy(b), miss)
    good = b[~null]
    gaps = 0
    if good.numel():
        span = int(round(float(good.max() - good.min()) / w)) + 1
        gaps = max(0, span - int(torch.unique(good).numel()))
    return col, device.numpy(null), gaps


def _parse_agg(agg: Any, df: pd.DataFrame, keys: list[str]) -> dict[str, tuple[str, str | None]]:
    if agg is None:
        return {("rows" if "n" in keys else "n"): ("count", None)}
    if not isinstance(agg, dict) or not agg:
        raise ToolFail("agg must be an object of output_name -> aggregate", hint=AGG_HINT)
    out: dict[str, tuple[str, str | None]] = {}
    for raw_name, spec in agg.items():
        name, text = str(raw_name).strip(), str(spec).strip()
        call = re.fullmatch(r"(\w+)\s*\((.*)\)", text)
        fn, _sep, col = (call.group(1), ":", call.group(2)) if call else text.partition(":")
        fn, col = fn.strip().lower(), col.strip().strip("`")
        fn = AGG_ALIASES.get(fn, fn)
        if fn == "count" and col == "*":
            col = ""
        if not name or fn not in AGG_FNS or (fn != "count" and not col):
            raise ToolFail(f"agg '{name}': '{text}' is not an aggregate", hint=AGG_HINT)
        if name in keys:
            raise ToolFail(f"agg output '{name}' has the name of a group column", hint=f"Rename the output, e.g. 'n_{name}'.")
        out[name] = (fn, require(df, col, f"agg '{name}' column") if col else None)
    return out


def _group_codes(df: pd.DataFrame, keys: list[str]) -> tuple[torch.Tensor, int, np.ndarray]:
    """Dense group code per row (groups ordered by key, missing keys last), group count, first row of each group."""
    n = len(df)
    if not keys:
        return torch.zeros(n, dtype=I64, device=device.get()), 1, np.zeros(1, dtype=np.int64)
    combined: torch.Tensor | None = None
    for key in keys:
        codes, k, _null = _codes(df[key])
        combined = codes if combined is None else combined * (k + 1) + codes
        uniq, combined = torch.unique(combined, sorted=True, return_inverse=True)
    assert combined is not None
    groups = int(uniq.numel())
    first = _scatter_pick(combined, torch.arange(n, device=combined.device), groups, n, smallest=True)
    return combined, groups, device.numpy(first)


def _whole(values: np.ndarray, s: pd.Series) -> np.ndarray:
    """Give integer (or true/false) columns integer sums, minima and maxima back."""
    is_int = pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s)
    if is_int and len(values) and bool(np.isfinite(values).all()) and bool((np.abs(values) < 2**53).all()):
        return values.astype(np.int64)
    return values


def _aggregate(fn: str, s: pd.Series | None, codes: torch.Tensor, groups: int, df: pd.DataFrame, order: torch.Tensor | None = None) -> Any:
    """One aggregate per group, computed with scatter operations over the group codes on the device.

    `order` is a stable sort of the rows by group code, shared by the aggregates of one call that add real values.
    """
    dev, n = codes.device, int(codes.numel())
    if s is None:
        return device.numpy(_scatter_sum(codes, torch.ones(n, dtype=I64, device=dev), groups))
    if fn == "count":
        valid = device.tensor(s.notna().to_numpy(), dtype=None)
        return device.numpy(_scatter_sum(codes, valid.to(I64), groups))
    if fn == "nunique":
        vcodes, k, null = _codes(s)
        pairs = torch.unique(codes[~null] * (k + 1) + vcodes[~null])
        owner = torch.div(pairs, k + 1, rounding_mode="floor")
        return device.numpy(_scatter_sum(owner, torch.ones_like(owner), groups))
    if fn in ("first", "last"):
        valid = device.tensor(s.notna().to_numpy(), dtype=None)
        empty = n if fn == "first" else -1
        rows = torch.where(valid, torch.arange(n, device=dev), torch.full((n,), empty, dtype=I64, device=dev))
        pick = device.numpy(_scatter_pick(codes, rows, groups, empty, smallest=fn == "first"))
        has = pick != empty
        if not has.any():
            return pd.Series([None] * groups, dtype=object)
        out = s.iloc[np.where(has, pick, 0)].reset_index(drop=True)
        return out if has.all() else out.where(has)
    if fn in ("min", "max") and _is_time(s):
        vals, miss = _micros(s)
        empty = torch.iinfo(I64).max if fn == "min" else torch.iinfo(I64).min
        v = torch.where(device.tensor(miss, dtype=None), torch.full((n,), empty, dtype=I64, device=dev), device.tensor(vals, dtype=None))
        pick = device.numpy(_scatter_pick(codes, v, groups, empty, smallest=fn == "min"))
        return _from_micros(np.where(pick == empty, 0, pick), pick == empty)
    if fn in ("min", "max") and not _is_num(s):
        raw, uniq = _text_codes(s)
        empty = len(uniq) if fn == "min" else -1
        v = device.tensor(np.where(raw < 0, empty, raw), dtype=None)
        pick = device.numpy(_scatter_pick(codes, v, groups, empty, smallest=fn == "min"))
        out = np.full(groups, None, dtype=object)
        out[pick != empty] = uniq[pick[pick != empty]]
        return pd.Series(out)

    x = device.tensor(_number_column(s, fn, df))
    valid = ~torch.isnan(x)
    count = _scatter_sum(codes, valid.to(device.F64), groups)
    nan = torch.full((groups,), float("nan"), dtype=device.F64, device=dev)
    if fn in ("min", "max"):
        empty = float("inf") if fn == "min" else float("-inf")
        pick = _scatter_pick(codes, torch.where(valid, x, torch.full_like(x, empty)), groups, empty, smallest=fn == "min")
        return _whole(device.numpy(torch.where(count > 0, pick, nan)), s)
    if fn == "median":
        xv, cv = x[valid], codes[valid]
        if not xv.numel():
            return device.numpy(nan)
        by_value = torch.argsort(xv, stable=True)
        by_group = torch.argsort(cv[by_value], stable=True)
        ordered = xv[by_value][by_group]
        size = count.to(I64)
        start = torch.cumsum(size, 0) - size
        last = ordered.numel() - 1
        lo = (start + torch.div(size - 1, 2, rounding_mode="floor")).clamp(0, last)
        hi = (start + torch.div(size, 2, rounding_mode="floor")).clamp(0, last)
        return device.numpy(torch.where(size > 0, (ordered[lo] + ordered[hi]) / 2, nan))
    filled = torch.where(valid, x, torch.zeros_like(x))
    whole = (pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s)) and (n == 0 or float(filled.abs().max()) * n < 2**53)
    total = _scatter_sum(codes, filled, groups) if whole else _group_sum(codes, filled, groups, order)
    if fn == "sum":
        return _whole(device.numpy(torch.where(count > 0, total, nan)), s)
    mean = torch.where(count > 0, total / count.clamp(min=1), nan)
    if fn == "mean":
        return device.numpy(mean)
    gap = torch.where(valid, x - mean[codes], torch.zeros_like(x))
    dev2 = gap * gap
    variance = device.numpy(torch.where(count > 1, _group_sum(codes, dev2, groups, order) / (count - 1).clamp(min=1), nan))
    return np.sqrt(variance)


def _label(v: Any) -> str:
    if isinstance(v, str):
        return v or "(blank)"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v)).lower()
    if isinstance(v, (float, np.floating)) and float(v).is_integer():
        return str(int(v))
    if isinstance(v, (pd.Timestamp, _dt.datetime, np.datetime64)):
        return iso(v, exact=True) or str(v)
    return str(v)


def _pivot(df: pd.DataFrame, index: str, columns: str, values: str, zero_fill: bool, add: bool = False) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Long to wide on the device: one row per `index` value, one column per `columns` value.

    Rows that share a cell are averaged; with `add` they are summed (counts and
    sums of groups, where a mean of the parts would not be a count).
    """
    keep = (df[index].notna() & df[columns].notna()).to_numpy()
    sub = df.loc[keep].reset_index(drop=True)
    info: dict[str, Any] = {"skipped": int((~keep).sum()), "safety": _safety(df, ~keep), "rows": 0, "cols": 0, "empty": 0, "shared": 0}
    x = _number_column(sub[values], "pivot_values", df)
    if not len(sub):
        return pd.DataFrame({index: sub[index]}), info
    ri, r, _ = _codes(sub[index])
    ci, c, _ = _codes(sub[columns])
    if c > MAX_PIVOT_COLS:
        raise ToolFail(
            f"pivot would create {c:,} columns (limit {MAX_PIVOT_COLS})",
            hint=f"'{columns}' has {c:,} distinct values. Filter with where= first, or pivot on a column with fewer values.",
        )
    if r * c > MAX_CELLS:
        raise ToolFail(f"pivot would hold {r * c:,} cells (limit {MAX_CELLS:,})", hint="Filter with where=, or use a wider time_bucket first.")
    xt = device.tensor(x)
    valid = ~torch.isnan(xt)
    cell = (ri * c + ci)[valid]
    count = _scatter_sum(cell, torch.ones_like(cell), r * c)
    mean = _group_sum(cell, xt[valid], r * c)
    if not add:
        mean = mean / count.clamp(min=1)
    fill = 0.0 if zero_fill else float("nan")
    mean = torch.where(count > 0, mean, torch.full_like(mean, fill))
    rows = torch.arange(len(sub), device=ri.device)
    first_r = device.numpy(_scatter_pick(ri, rows, r, len(sub), smallest=True))
    first_c = device.numpy(_scatter_pick(ci, rows, c, len(sub), smallest=True))

    labels: list[str] = []
    taken = {index}
    for v in sub[columns].iloc[first_c].tolist():
        base = label = _label(v)
        i = 2
        while label in taken:
            label, i = f"{base}_{i}", i + 1
        taken.add(label)
        labels.append(label)
    grid = device.numpy(mean.reshape(r, c))
    if zero_fill and bool((grid == np.round(grid)).all()):
        grid = grid.astype(np.int64)
    wide = pd.DataFrame(grid, columns=labels)
    wide.insert(0, index, sub[index].iloc[first_r].reset_index(drop=True))
    info.update(rows=r, cols=c, empty=int((count == 0).sum()), shared=int((count > 1).sum()))
    return wide, info


def _order(s: pd.Series, descending: bool) -> np.ndarray:
    """Row order that sorts by one column, stable, missing values last."""
    if _is_time(s) or _is_num(s):
        v, null = _values(s)
    else:
        v, _k, null = _codes(s)
    order = torch.argsort(v, descending=descending, stable=True)
    order = order[torch.argsort(null[order].to(torch.int8), stable=True)]
    return device.numpy(order)


def _cell(v: Any, width: int = TEXT_WIDTH, rounded: list[int] | None = None) -> Any:
    """One value as shown in a page row. Integers (also Int64 and 64-bit ids) are exact, whole-number floats
    below 1e18 print as integers, other real numbers keep SHOWN_DIGITS significant digits (counted in
    `rounded` when that changed the value), text is clipped to `width`. A rounded number goes out as _Shown,
    so the result writer does not round it again."""
    if v is None or v is pd.NA or v is pd.NaT:
        return None
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, str):
        return snippet(v, width)
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        f = float(v)
        if math.isnan(f):
            return None
        if math.isinf(f):
            return "inf" if f > 0 else "-inf"
        if f.is_integer() and abs(f) < 1e18:
            return int(f)
        shown = int(round(f)) if SHOWN_DIGITS < 10 and 1e5 <= abs(f) < 1e18 else sig(f, SHOWN_DIGITS)
        if rounded is not None and shown != f:
            rounded[0] += 1
        return _Shown(shown) if isinstance(shown, float) else shown
    if isinstance(v, (list, tuple, dict, set, np.ndarray)):
        c = clean(v)
        text = dumps(c)
        return c if len(text) <= width else snippet(text, width)
    c = clean(v)
    return snippet(c, width) if isinstance(c, str) else c


def _rows(page: pd.DataFrame, width: int = TEXT_WIDTH, rounded: list[int] | None = None) -> list[dict[str, Any]]:
    out = []
    for record in page.to_dict("records"):
        row = {}
        for key, value in record.items():
            cell = _cell(value, width, rounded)
            if cell is not None and cell != "":
                row[str(key)] = cell
        out.append(row)
    return out


def _columns(df: pd.DataFrame, value: Any, what: str) -> list[str]:
    """A list of column names from a list, one name, or 'a, b'. Each must exist."""
    if value is None:
        return []
    if isinstance(value, str):
        items = [value] if value in df.columns else value.split(",")
    else:
        items = [str(v) for v in value]
    out: list[str] = []
    for item in (i.strip() if i not in df.columns else i for i in items):
        if item and item not in out:
            out.append(require(df, item, what))
    return out


def _source_name(source: Any) -> str:
    if isinstance(source, str):
        name = handle_name(source)
        if get_store().has(name):
            return name
        if source.strip()[:1] not in "[{":
            return Path(source.strip()).name[:40] or "data"
    return "inline records"


def _content_tag(table: pd.DataFrame) -> str:
    """A short tag naming the content of inline records, so the same query on two different inline tables gives two results (hashing is CPU work)."""
    try:
        payload = table.to_json(orient="records", date_format="iso")
    except Exception:
        payload = f"{table.shape}{[str(c) for c in table.columns]}"
    return hashlib.blake2b(payload.encode("utf-8", "replace"), digest_size=4).hexdigest()


def _source_note(source: Any, table: pd.DataFrame) -> str:
    """How the input is named in a saved result's note; the note identifies the query, so it must identify the input too."""
    if isinstance(source, str) and get_store().has(handle_name(source)):
        return f"from {handle_name(source)}"
    path = as_input_file(source)
    if path is not None:
        text = str(path)
        return "from " + (text if len(text) <= 60 else "…" + text[-59:])
    return "from inline records #" + _content_tag(table)


def _derived_name(source: Any, note: str) -> tuple[str, bool]:
    """Handle for a derived table, and whether an older result had to be replaced to make room.

    `<input>.query` for the first query on a handle (`query_1` for a file or
    inline input), reused whenever the same query runs again. A different query
    on the same input gets `.query_2`, `.query_3`, ... so one result never
    silently replaces another that a caller may still hold. After MAX_VARIANTS
    distinct queries the one written longest ago is replaced (and the caller is
    told), so a polling loop cannot fill the disk.
    """
    store = get_store()
    base = handle_name(source) if isinstance(source, str) else None
    if base is not None and store.has(base):
        tails = [".query"] + [f".query_{i}" for i in range(2, MAX_VARIANTS + 1)]
        names = [base[: 64 - len(tail)] + tail for tail in tails]
    else:
        names = [f"query_{i}" for i in range(1, MAX_VARIANTS + 1)]
    for name in names:
        if store.has(name) and store.meta(name).get("note") == note:
            return name, False
    for name in names:
        if not store.has(name):
            return name, False
    return min(names, key=lambda name: _written.get(name, 0)), True


def _export_path(export_to: str, inputs: tuple[Any, ...] = ()) -> Path:
    """Where an export goes. Only the three table formats are written; the location rules are core.paths.output_path.

    A bare name lands in `<workspace>/exports/`, a relative path never leaves that folder (writing elsewhere
    takes an absolute path, which is explicit), and a file that is being read is never written over.
    """
    ext = Path(str(export_to).strip()).suffix.lower()
    if ext not in EXPORT_EXT:
        raise ToolFail(
            f"export_to must end in .csv, .jsonl or .geojson (got '{ext or 'no extension'}')",
            hint="Example: export_to='status.csv'. geojson needs lat and lon columns.",
        )
    return output_path(export_to, folder="exports", what="export_to", example="status.csv", inputs=inputs)


def _iso_times(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in out.columns:
        if _is_time(out[col]):
            t = pd.to_datetime(out[col], utc=True)
            whole = bool((t.dropna().dt.microsecond == 0).all())
            out[col] = t.dt.strftime("%Y-%m-%dT%H:%M:%SZ" if whole else "%Y-%m-%dT%H:%M:%S.%fZ")
    return out


def _export(df: pd.DataFrame, path: Path, used: dict[str, str], warnings: list[str]) -> int:
    """Write the full result. Building and writing a file is CPU work. Returns the rows written."""
    ext = path.suffix.lower()
    lat = lon = None
    if ext == ".geojson":
        found = roles(df)
        lat, lon = found.lat, found.lon
        if not (lat and lon):
            raise ToolFail(
                "geojson export needs lat and lon columns in the result",
                hint=f"Result columns: {list(map(str, df.columns))[:30]}. Keep lat and lon in select=, join a table that has them, or export .csv / .jsonl.",
            )
        used.update(lat=lat, lon=lon)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        if ext == ".csv":
            flat = _iso_times(df)
            for col in flat.columns:
                if flat[col].dtype == object and any(isinstance(v, (list, dict)) for v in flat[col].head(200)):
                    flat[col] = flat[col].map(lambda v: json.dumps(clean(v), ensure_ascii=False) if isinstance(v, (list, dict)) else v)
            flat.to_csv(path, index=False)
            return len(df)
        if ext == ".jsonl":
            _to_jsonl(df, path)
            return len(df)
        la, lo = _floats(df[lat]), _floats(df[lon])
        good = np.flatnonzero(geo.valid(la, lo))
        props = json.loads(_iso_times(df.drop(columns=[lat, lon])).to_json(orient="records", force_ascii=False, double_precision=15)) if len(df.columns) > 2 else [{}] * len(df)
        features = [
            {"type": "Feature", "geometry": {"type": "Point", "coordinates": [float(lo[i]), float(la[i])]}, "properties": {k: v for k, v in props[i].items() if v is not None}}
            for i in good.tolist()
        ]
        path.write_text(json.dumps({"type": "FeatureCollection", "features": features}, ensure_ascii=False, separators=(",", ":")))
        if len(good) < len(df):
            lost = np.ones(len(df), dtype=bool)
            lost[good] = False
            warnings.append(f"{len(df) - len(good):,} rows without usable lat/lon are not in the geojson" + _safety(df.reset_index(drop=True), lost))
        return len(features)
    except OSError as exc:
        raise ToolFail(f"cannot write {path}: {exc}", hint="Pass a bare file name (written under the workspace exports folder) or a writable path.") from exc


@tool
def query_data(
    data: Annotated[
        str | list[dict[str, Any]],
        Field(description='Table to read.'),
    ],
    where: Annotated[
        str | None,
        Field(description="Row filter: == != < >= and/or/not, in [..], contains(text, \"wire\"), isnull(lat), notnull(lat), ts(\"2026-11-13T14:00Z\"); quote text. Example: 'severity >= 3 and source_type in [\"911\", \"crew\"]'"),
    ] = None,
    select: Annotated[
        list[str] | str | None,
        Field(description='Columns to keep, in order.'),
    ] = None,
    sort_by: Annotated[
        str | None,
        Field(description='Sort column; missing values go last.'),
    ] = None,
    descending: Annotated[
        bool,
        Field(description="Direction for sort_by. Default: true (largest or latest first); false = smallest or earliest first. Example: false"),
    ] = True,
    group_by: Annotated[
        list[str] | str | None,
        Field(description='Group columns: one row per group, ordered by key.'),
    ] = None,
    agg: Annotated[
        dict[str, str] | None,
        Field(description="Aggregates per group: output_name -> 'count' or '<fn>:<column>', fn in count, sum, mean, median, min, max, std, nunique, first, last. Example: {'n': 'count', 'customers': 'sum:customers'}"),
    ] = None,
    time_bucket: Annotated[
        str | None,
        Field(description="Fixed time width, e.g. '5min': adds column `bucket` (the time floored to it) and groups by it."),
    ] = None,
    join: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Second table whose columns are added to matching rows.'),
    ] = None,
    join_on: Annotated[
        str | None,
        Field(description="Join key: a column in both tables, or 'left_col=right_col'. Default: the shared id."),
    ] = None,
    how: Annotated[
        Literal["left", "inner"],
        Field(description='left keeps every row of data; inner only rows with a match.'),
    ] = "left",
    pivot_index: Annotated[
        str | None,
        Field(description='Pivot row key. Default: bucket, else the other group_by column, else the time column.'),
    ] = None,
    pivot_columns: Annotated[
        str | None,
        Field(description='Pivot long to wide: column whose values become columns (also a group key when grouping).'),
    ] = None,
    pivot_values: Annotated[
        str | None,
        Field(description='Pivot cell values: a numeric column (shared cells: mean; counts and sums are added). Default: the first aggregate.'),
    ] = None,
    offset: Annotated[int, Field(description='Result rows to skip before the page.', ge=0)] = 0,
    limit: Annotated[int, Field(description='Rows in the page.', ge=1, le=200)] = 10,
    save_as: Annotated[
        str | None,
        Field(description="Handle for the full result (never an input). Without it, '<data>.query' is saved only for grouped, joined or pivoted results."),
    ] = None,
    export_to: Annotated[
        str | None,
        Field(description='Also write all result rows to a .csv, .jsonl or .geojson file (bare name: workspace exports folder; geojson needs lat, lon).'),
    ] = None,
    time_field: Annotated[
        str | None,
        Field(description='Time column for time_bucket.'),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Replay: first keep only data rows known by this time.'),
    ] = None,
) -> dict[str, Any]:
    """Filter, select, sort, group, aggregate, join, pivot and page any table: read rows back, or build derived
    tables such as counts per time bucket.

    Returns `rows` (one page, text clipped), `total`, `more`, `columns`; a `handle` holds grouped, joined or
    pivoted results, or any result with save_as. Order: join, where, group, pivot, select, sort, page. Not for
    loading or profiling a file (use load_data).
    """
    try:
        offset, limit = int(offset), int(limit)
    except (TypeError, ValueError) as exc:
        raise ToolFail("offset and limit must be whole numbers", hint="Example: offset=0, limit=10.") from exc
    if not 1 <= limit <= 200:
        raise ToolFail(f"limit={limit} is out of range", hint="Use limit from 1 to 200 and page on with offset.")
    if offset < 0:
        raise ToolFail(f"offset={offset} is negative", hint="Use offset=0 for the first page.")
    if how not in ("left", "inner"):
        raise ToolFail(f"how='{how}' is not a join type", hint="Use how='left' or how='inner'.")
    if join is None and join_on:
        raise ToolFail("join_on was given without join", hint="Set join= to the second table (a handle, path or records).")
    if not pivot_columns and (pivot_index or pivot_values):
        raise ToolFail("pivot needs pivot_columns", hint="Set pivot_columns to the column whose values become new columns, e.g. 'point_id'.")
    if pivot_columns and pivot_columns in (pivot_index, pivot_values) or (pivot_index and pivot_index == pivot_values):
        raise ToolFail("pivot_index, pivot_columns and pivot_values must be three different columns", hint="Example: pivot_index='time', pivot_columns='point_id', pivot_values='value'.")
    if save_as:
        save_as = guard_save(save_as, kind=KIND, source=data, reader="its own query")
    export_path = _export_path(export_to, (data, join)) if export_to else None
    agg = agg or None
    where = where.strip() if isinstance(where, str) and where.strip() else None

    source_table = _table(data, "data")
    df = source_table.reset_index(drop=True)
    source_roles = dict(df.attrs.get("roles") or {})
    used: dict[str, Any] = {}
    warnings: list[str] = []
    said: list[str] = []
    note = [f"from {_source_name(data)}"]

    if as_of:
        arrival = arrival_column(df, roles(df, time=time_field).time)
        if arrival is None:
            warnings.append("as_of not applied: data has no known_at, received_time or time column")
        else:
            before = len(df)
            cut = cut_as_of(df, as_of, roles(df, time=time_field).time)
            cut.attrs = dict(df.attrs)
            df = cut
            used["as_of"] = arrival
            if len(df) < before:
                said.append(f"{before - len(df):,} rows after as_of left out")
            note.append(f"as_of {as_of}")

    if join is not None:
        right = _table(join, "join")
        if join_on:
            text = join_on.strip()
            lkey, _sep, rkey = (text, "", text) if text in df.columns and text in right.columns else text.partition("=")
            lkey, rkey = lkey.strip(), (rkey.strip() or lkey.strip())
        else:
            lkey = rkey = used["join_on"] = _pick_join_on(df, right)
        lkey, rkey = require(df, lkey, "join_on (data side)"), require(right, rkey, "join_on (join side)")
        left = df
        df, found = _join(left, right, lkey, rkey, how)
        said.append(f"{how} join on {lkey} matched {int(found.sum()):,} of {len(left):,} rows")
        right_name = _source_name(join)
        if right_name == "inline records":
            right_name += " #" + _content_tag(right)
        note.append(f"{how} join {right_name} on {lkey}={rkey}")
        if how == "inner" and not found.all():
            warnings.append(f"{int((~found).sum()):,} rows of data had no match on {lkey} and were dropped (how='inner')" + _safety(left, ~found))
        kept_rows = len(left) if how == "left" else int(found.sum())
        if len(df) > kept_rows:
            warnings.append(f"{rkey} repeats in the join table: {kept_rows:,} rows of data became {len(df):,}, so counts and sums of data columns count a row once per match")
    if time_field:
        require(df, time_field, "time_field")

    if where:
        before = len(df)
        mask, evaluated = _where_mask(where, df)
        if evaluated != where:
            used["where"] = evaluated
        kept_missing = _kept_missing(evaluated, df, mask)
        if kept_missing:
            warnings.append(kept_missing)
        removed = ~np.asarray(mask, dtype=bool)
        flagged = _safety(df, removed)
        if flagged:
            clause = _keep_clause(df, _guarded(df, removed))
            keep = f"; to keep them add '{clause}' to the filter" if clause else ""
            if not clause and not (set(SAFETY_COLUMNS) | {"status"}) & set(map(str, df.columns)):
                keep = "; run extract_signals on this table first, then add 'or sig_life_safety or isnull(sig_life_safety)' to the filter on its result"
            warnings.append(f"where removed {int(removed.sum()):,} rows" + flagged + keep)
        df = df.loc[mask].reset_index(drop=True)
        said.append(f"{len(df):,} of {before:,} rows match")
        note.append(f"where {evaluated}")

    keys = _columns(df, group_by, "group_by")
    grouped = bool(keys or agg or time_bucket)
    specs: dict[str, tuple[str, str | None]] = {}
    if time_bucket:
        time_col = roles(df, time=time_field).time
        if not time_col:
            raise ToolFail("time_bucket needs a time column and none was detected", hint=f"Set time_field to a time column. Columns: {list(map(str, df.columns))[:30]}")
        used["time"] = time_col
        width = _width(time_bucket)
        if "bucket" in df.columns and time_col != "bucket":
            warnings.append("the existing column 'bucket' was replaced by the new time bucket")
        col, no_time, gaps = _bucket(df[time_col], width)
        if no_time.any():
            warnings.append(f"{int(no_time.sum()):,} rows have no usable {time_col} and are in no bucket" + _safety(df, no_time))
        df = df.assign(bucket=col).loc[~no_time].reset_index(drop=True)
        if gaps:
            warnings.append(f"{gaps:,} empty {time_bucket} buckets inside the time range have no row")
        keys = ["bucket"] + [k for k in keys if k != "bucket"]
        note.append(f"bucket {time_col} {time_bucket.strip()}")
        if pivot_index == time_col and time_col != "bucket":
            pivot_index = used["pivot_index"] = "bucket"
    if grouped and pivot_columns:
        for column, what in ((pivot_columns, "pivot_columns"), (pivot_index, "pivot_index")):
            if column and column not in df.columns and column not in (agg or {}):
                require(df, column, what)
        added = [c for c in (pivot_index, pivot_columns) if c and c in df.columns and c not in keys]
        if added:
            keys = keys + added
            used["group_by"] = list(keys)
        if agg is None and pivot_values and pivot_values in df.columns and pivot_values not in keys:
            agg = used["agg"] = {pivot_values: f"mean:{pivot_values}"}
    if grouped:
        specs = _parse_agg(agg, df, keys)
        for key in keys:
            blank = int(df[key].isna().sum())
            if blank:
                warnings.append(f"{blank:,} rows have no {key}: they form one group with that key missing")
        codes, groups, first = _group_codes(df, keys)
        table = df[keys].iloc[first].reset_index(drop=True) if keys else pd.DataFrame(index=range(groups))
        order = None
        for name, (fn, column) in specs.items():
            if order is None and column is not None and fn in ("sum", "mean", "std"):
                order = torch.argsort(codes, stable=True)
            table[name] = _aggregate(fn, None if column is None else df[column], codes, groups, df, order)
        df = table
        said.append(f"{len(df):,} groups by {', '.join(keys)}" if keys else "1 aggregate row")
        if keys:
            note.append(f"by {', '.join(keys)}")
        note.append("agg " + ", ".join(f"{k}={fn}{':' + c if c else ''}" for k, (fn, c) in specs.items()))

    if pivot_columns:
        p_cols = require(df, pivot_columns, "pivot_columns")
        if pivot_index:
            p_index = require(df, pivot_index, "pivot_index")
        else:
            other_keys = [k for k in keys if k != p_cols]
            if time_bucket and "bucket" in df.columns:
                p_index = "bucket"
            elif grouped and len(other_keys) == 1:
                p_index = other_keys[0]
            else:
                p_index = roles(df, time=time_field if time_field in df.columns else None).time
            if not p_index or p_index == p_cols:
                raise ToolFail("pivot_index is needed: no time column to use as the row key", hint=f"Set pivot_index. Columns: {list(map(str, df.columns))[:30]}")
            used["pivot_index"] = p_index
        if pivot_values:
            p_values = require(df, pivot_values, "pivot_values")
        else:
            p_values = next(iter(specs), None) if grouped else roles(df).value
            if not p_values or p_values in (p_index, p_cols):
                nums = [str(c) for c in df.columns if _is_num(df[c]) and c not in (p_index, p_cols)][:20]
                raise ToolFail(
                    "pivot_values is needed: no value column was detected",
                    hint=f"Set pivot_values to a numeric column: {nums or 'none found'}. To count rows per cell instead, add group_by=['{p_cols}'] (or time_bucket).",
                )
            used["pivot_values"] = p_values
        made_by = specs[p_values][0] if p_values in specs else None
        is_count = made_by in ("count", "nunique")
        add = made_by in ("count", "sum")
        df, info = _pivot(df, p_index, p_cols, p_values, zero_fill=is_count, add=add)
        said.append(f"pivot {info['rows']:,} rows x {info['cols']:,} {p_cols} columns")
        note.append(f"pivot {p_index} x {p_cols} -> {p_values}")
        if info["skipped"]:
            warnings.append(f"{info['skipped']:,} rows with no {p_index} or {p_cols} are not in the pivot" + info["safety"])
        if info["empty"]:
            cells = info["rows"] * info["cols"]
            warnings.append(f"{info['empty']:,} of {cells:,} cells have no rows: " + ("set to 0 (counts)" if is_count else "left empty"))
        if info["shared"] and add:
            warnings.append(f"{info['shared']:,} cells hold more than one group: their {made_by}s were added")
        elif info["shared"] and made_by:
            warnings.append(f"{info['shared']:,} cells average the {made_by} of more than one group: group by only {p_index} and {p_cols} for exact cells")
        elif info["shared"]:
            warnings.append(f"{info['shared']:,} cells average more than one row")

    if sort_by:
        sort_col = require(df, sort_by, "sort_by")
        df = df.iloc[_order(df[sort_col], bool(descending))].reset_index(drop=True)
        note.append(f"sort {sort_col} {'desc' if descending else 'asc'}")
        said.insert(0, f"sorted by {sort_col}, {'largest/latest first' if descending else 'smallest/earliest first'}")
    chosen = _columns(df, select, "select")
    if chosen:
        dropped_safety = _select_warning(df, chosen)
        if dropped_safety:
            warnings.append(dropped_safety)
        df = df[chosen]
        note.append(f"select {', '.join(chosen)}")

    total = len(df)
    structural = bool(join is not None or grouped or pivot_columns)
    role_map = {k: v for k, v in source_roles.items() if v in df.columns and not (structural and k == "id")}
    if time_bucket:
        source_time = {c for c in (used.get("time"), source_roles.get("time")) if c}

        def is_event_time(c: Any) -> bool:
            if not c or c == "bucket" or c not in df.columns:
                return False
            if c in specs:
                fn, column = specs[c]
                return fn in ("min", "max", "first", "last", "median", "mean") and column in source_time
            return _is_time(df[c]) or c in source_time

        kept_time = next((c for c in (used.get("time"), source_roles.get("time"), "time") if is_event_time(c)), None)
        if kept_time:
            role_map["time"] = used["time_role"] = kept_time
        elif "bucket" in df.columns:
            role_map["time"] = "bucket"
    df.attrs = {"roles": role_map} if role_map else {}

    path = rows_written = None
    if export_path is not None:
        rows_written = _export(df, export_path, used, warnings)
        path = str(export_path)
    handle = None

    def keep() -> None:
        """Save the full result under save_as, or under an automatic '<data>.query' name."""
        nonlocal handle
        note[0] = _source_note(data, source_table)
        text = " | ".join(note)
        store = get_store()
        if save_as and store.has(save_as):
            old = store.meta(save_as)
            old_note = str(old.get("note") or "")
            if old.get("kind") == KIND and old_note != note[0] and not old_note.startswith(note[0] + " |"):
                warnings.append(f"save_as replaced the existing handle '{save_as}' ({int(old.get('rows') or 0):,} rows, {KIND}{', ' + snippet(old_note, 50) if old_note else ''})")
        auto, replaced = (None, False) if save_as else _derived_name(data, text)
        handle = save(df, save_as=save_as or auto, source=data, suffix="query", kind=KIND, note=text, roles_map=role_map or None)
        _written[handle] = next(_clock)
        if replaced:
            warnings.append(f"{MAX_VARIANTS} saved queries on this input already: the oldest, {handle}, was replaced. Pass save_as= to keep a result.")

    filtered = bool(where or chosen)
    if save_as or structural:
        keep()

    names = [str(c) for c in df.columns]
    shown_cols = names if chosen else names[:SHOW_COLS]
    page = df.iloc[offset : offset + limit][shown_cols]
    rounded = [0]
    rows = _rows(page, TEXT_WIDTH, rounded)
    listed = names[:LIST_COLS]
    width = TEXT_WIDTH
    assumptions = [f"numbers in rows are shown to {SHOWN_DIGITS} significant digits; export_to writes them exactly"] if rounded[0] else None

    def build(kept: list[dict[str, Any]]) -> dict[str, Any]:
        more = max(0, total - offset - len(kept))
        hints: list[str] = []
        if total == 0:
            hints.append("No rows in the result: loosen where=, or inspect the table with list_data.")
        elif offset >= total:
            hints.append(f"offset={offset} is past the last row; the result has {total:,} rows.")
        if len(kept) < len(rows):
            hints.append(f"Page cut to {len(kept)} rows to fit; continue with offset={offset + len(kept)} or pass select= with fewer columns.")
        if handle is None and filtered and offset + len(kept) < total:
            hints.append(f"To pass all {total:,} rows to another tool, run this again with save_as='<name>'.")
        if width < TEXT_WIDTH:
            hints.append(f"Text clipped to {width} characters to fit; select fewer columns for more.")
        if len(shown_cols) < len(names):
            hints.append(f"Rows show {len(shown_cols)} of {len(names)} columns; name the ones you need in select=.")
        if kept:
            position = f"rows {offset + 1:,}-{offset + len(kept):,} of {total:,}"
        else:
            position = f"no rows shown of {total:,}" if total else "0 rows"
        summary = "; ".join(said + [position]) if said else f"{_source_name(data)}: {position}, {len(names)} columns"
        if handle:
            summary += f"; saved as {handle}"
        if path:
            summary += f"; wrote {rows_written:,} rows to {export_path.name}"
        return ok(
            snippet(summary, 160),
            rows=kept,
            total=total,
            more=more,
            next_offset=(offset + len(kept)) if more else None,
            columns=listed,
            more_columns=(len(names) - len(listed)) or None,
            handle=handle,
            path=path,
            used=used or None,
            warnings=warnings or None,
            assumptions=assumptions,
            hint=snippet(" ".join(hints), 220) if hints else None,
        )

    budget = (PAGE_CHARS if limit <= 10 else BIG_PAGE_CHARS) - 40
    try:
        budget = min(budget, int(os.environ.get("PONDER_MAX_CHARS", "8000")) - 400)
    except ValueError:
        pass
    sizes = [len(dumps(row)) + 1 for row in rows]

    def fit() -> tuple[dict[str, Any], list[dict[str, Any]]]:
        nonlocal width
        width = TEXT_WIDTH
        kept = rows
        out = build(kept)
        while len(kept) > 1 and len(dumps(out)) > budget:
            need = len(dumps(out)) - budget + (140 if len(kept) == len(rows) else 0)
            cut = freed = 0
            while len(kept) - cut > 1 and freed < need:
                cut += 1
                freed += sizes[len(kept) - cut]
            kept = kept[: len(kept) - cut]
            out = build(kept)
        while kept and len(dumps(out)) > budget and width > 30:
            width //= 2
            kept = _rows(page.iloc[: len(kept)], width)
            out = build(kept)
        return out, kept

    out, _ = fit()
    return out
