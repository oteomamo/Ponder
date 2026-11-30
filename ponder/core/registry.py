"""Which official statements are in force at a moment: one rule for every tool that reads a registry.

A registry (or any table of statements, orders or notices) may carry a `supersedes` column (the id of
the statement a row replaces) and an `expires_at` column. This module turns those into a status per row
at a reference moment `at`:

- not_yet_issued: the row's own time is after `at`;
- superseded: an issued row replaces it;
- expired: its expiry time is strictly before `at` (a statement is still in force at exactly expires_at);
- current: none of the above.

Link rules: a link i -> j is used only when the target id exists on a row other than i (a row naming its
own id replaces the other rows carrying that id, a re-issue; with no other such row the link is ignored
as 'itself'), the target was not issued after the row that would replace it (an earlier notice cannot
replace a later one), the replacing row is at least as trusted as every row it would replace (when trust levels
are given: a signed row that verifies > a row whose key is missing > an unsigned row > a row whose signature does
not verify), and the replacing row is issued by `at`. Ignored links are reported with a reason. When two rows
replace the same statement, the latest (by time, then row order) is its replacer. The end of each
replacement chain is found by pointer jumping on the compute device.

Times are epoch seconds (NaN = unknown). A row with an unknown time is taken as issued (its time cannot
be compared); `at` NaN means "no reference moment": every row is issued and nothing expires. `at` +inf
is after everything (every expiry has passed); -inf is before everything.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from . import device
from .result import ToolFail

CURRENT, SUPERSEDED, EXPIRED, NOT_ISSUED = 0, 1, 2, 3
STATUS_NAMES = ("current", "superseded", "expired", "not_yet_issued")

IGNORED_UNKNOWN = "unknown id"
IGNORED_SELF = "itself"
IGNORED_BACKWARD = "issued after the statement it would replace"
IGNORED_TRUST = "less trusted than the statement it would replace"

TRUST_VALID, TRUST_UNCHECKED, TRUST_UNSIGNED, TRUST_INVALID = 2, 1, 0, -1

EXPIRY_EPS = 1e-6
MAX_PASSES = 64

_ID_COLUMNS = ("statement_id", "event_id", "notice_id", "id")
_TIME_COLUMNS = ("time", "issued_at", "issued", "timestamp", "valid_from")
_SUPERSEDES_COLUMNS = ("supersedes", "replaces")
_EXPIRES_COLUMNS = ("expires_at", "expires", "valid_until")
_TOPIC_COLUMNS = ("topic", "subject")
_AREA_COLUMNS = ("area", "zone", "region")
_KIND_COLUMNS = ("kind", "level")
_SENDER_COLUMNS = ("sender", "issuer", "from")


@dataclass
class Currency:
    """Per-row currency of a statement table at one moment.

    status: int8, one of CURRENT, SUPERSEDED, EXPIRED, NOT_ISSUED.
    final: int64, the row in force at the end of this row's replacement chain (itself when current), -1 when
        the chain ends in a statement that is not current (expired, or a cycle).
    replaced_by: int64, the latest issued row that replaces this one, -1 when none.
    valid_until: float64 epoch seconds: the earliest replacer's time, or expires + 1e-6, whichever is first;
        +inf when neither; NaN when the row was replaced at an unknown time and has no expiry.
    ignored: (row, target id, reason) for every supersedes link that was not used for a malformed reason.
    """

    status: np.ndarray
    final: np.ndarray
    replaced_by: np.ndarray
    valid_until: np.ndarray
    ignored: list[tuple[int, str, str]] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.status)

    def names(self) -> list[str]:
        """The status of each row as a word (STATUS_NAMES)."""
        return [STATUS_NAMES[int(s)] for s in self.status]


def _s(value: Any) -> str:
    """A cell as a stripped string; '' for None, NaN, NaT. Whole floats lose their '.0' (an id read as a number)."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _missing(value: Any) -> bool:
    try:
        return value is None or bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _floats(values: Any, n: int) -> np.ndarray:
    """Epoch seconds as float64; None, NaN and pandas NA (also inside nullable arrays) become NaN."""
    if values is None:
        return np.full(n, np.nan)
    try:
        arr = np.asarray(values, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError):
        arr = np.array([np.nan if _missing(v) else float(v) for v in list(values)], dtype=np.float64)
    if len(arr) != n:
        raise ValueError(f"expected {n} values, got {len(arr)}")
    return arr


_AT_HINT = "Pass at= as an ISO-8601 UTC time such as 2026-11-13T14:00:00Z, epoch seconds, or leave it out for no reference moment."


def _at_seconds(at: Any) -> float:
    """The reference moment as epoch seconds: a string or Timestamp is parsed as UTC; None/NaN/NaT = no moment.

    +inf means after everything (all issued, every expiry passed), -inf before everything.
    """
    if at is None:
        return float("nan")
    if isinstance(at, (bool, np.bool_)):
        raise ToolFail(f"at={at!r} is not a time", hint=_AT_HINT)
    if isinstance(at, (int, float, np.integer, np.floating)):
        return float(at)
    if isinstance(at, str) and not at.strip():
        return float("nan")
    if isinstance(at, str):
        from .data import parse_time

        return float(parse_time(at, "at").timestamp())
    try:
        t = pd.Timestamp(at)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ToolFail(f"at={str(at)[:40]!r} is not a time", hint=_AT_HINT) from exc
    if t is pd.NaT:
        return float("nan")
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return float(t.timestamp())


def currency(ids: Sequence[Any], times: Any, supersedes: Sequence[Any] | None, expires: Any, at: Any, trust: Any = None) -> Currency:
    """Status, end of chain, replacer and end of validity per statement at moment `at` (see the module docstring).

    ids and supersedes are sequences of ids (None/'' = no link); times and expires are epoch seconds (NaN
    unknown); at is epoch seconds (NaN = no reference moment) or anything _at_seconds reads. trust (optional):
    an integer level per row (TRUST_*); a link from a row less trusted than a row it would replace is ignored.
    """
    id_list = [_s(v) for v in ids]
    m = len(id_list)
    t = _floats(times, m)
    exp = _floats(expires, m)
    sup = [_s(v) for v in supersedes] if supersedes is not None else [""] * m
    if len(sup) != m:
        raise ValueError(f"expected {m} supersedes values, got {len(sup)}")
    level = None
    if trust is not None:
        level = np.asarray(trust, dtype=np.int64).reshape(-1)
        if len(level) != m:
            raise ValueError(f"expected {m} trust values, got {len(level)}")
    now = _at_seconds(at)
    has_now = not np.isnan(now)

    issued = ~(np.isfinite(t) & (t > now)) if has_now else np.ones(m, dtype=bool)
    rows_of: dict[str, list[int]] = {}
    for i, sid in enumerate(id_list):
        if sid:
            rows_of.setdefault(sid, []).append(i)

    ignored: list[tuple[int, str, str]] = []
    links: list[tuple[int, int]] = []
    for i, target in enumerate(sup):
        if not target:
            continue
        rows = [j for j in rows_of.get(target, []) if j != i]
        if not rows:
            ignored.append((i, target, IGNORED_SELF if target == id_list[i] else IGNORED_UNKNOWN))
            continue
        if level is not None and any(level[j] > level[i] for j in rows):
            ignored.append((i, target, IGNORED_TRUST))
            continue
        later = [j for j in rows if np.isfinite(t[i]) and np.isfinite(t[j]) and t[j] > t[i]]
        if later and len(later) == len(rows):
            ignored.append((i, target, IGNORED_BACKWARD))
            continue
        if later:
            ignored.append((i, target, IGNORED_BACKWARD))
        if not issued[i]:
            continue
        links.extend((i, j) for j in rows if j not in later)

    replaced_by = np.full(m, -1, dtype=np.int64)
    first_end = np.full(m, np.inf)
    key = np.nan_to_num(t, nan=-np.inf)
    for i, j in links:
        r = replaced_by[j]
        if r < 0 or (key[i], i) > (key[r], r):
            replaced_by[j] = i
        end = t[i] if np.isfinite(t[i]) else t[j]
        if np.isnan(end):
            first_end[j] = np.nan if not np.isfinite(first_end[j]) else first_end[j]
        elif np.isnan(first_end[j]) or end < first_end[j]:
            first_end[j] = end

    lapsed = np.isfinite(exp) & (exp < now) if has_now else np.zeros(m, dtype=bool)
    status = np.where(~issued, NOT_ISSUED, np.where(replaced_by >= 0, SUPERSEDED, np.where(lapsed, EXPIRED, CURRENT))).astype(np.int8)

    final = np.full(m, -1, dtype=np.int64)
    if m:
        step = device.tensor(replaced_by, dtype=None)
        end = torch.where(step >= 0, step, torch.arange(m, device=step.device, dtype=step.dtype))
        for _ in range(MAX_PASSES):
            nxt = end[end]
            if torch.equal(nxt, end):
                break
            end = nxt
        end_np = device.numpy(end).astype(np.int64)
        final = np.where(status[end_np] == CURRENT, end_np, -1).astype(np.int64)

    expiry_end = np.where(np.isfinite(exp), exp + EXPIRY_EPS, np.inf)
    valid_until = np.where(np.isnan(first_end), np.where(np.isfinite(exp), expiry_end, np.nan), np.minimum(first_end, expiry_end))
    return Currency(status=status, final=final, replaced_by=replaced_by, valid_until=valid_until.astype(np.float64), ignored=ignored)


def _first(df: pd.DataFrame, names: Sequence[str]) -> str | None:
    cols = {str(c): c for c in df.columns}
    for name in names:
        if name in cols:
            return cols[name]
    lower = {str(c).lower(): c for c in df.columns}
    for name in names:
        if name in lower:
            return lower[name]
    return None


def _columns(df: pd.DataFrame) -> dict[str, str | None]:
    """Detected statement columns (None when absent). Named columns first, then the auto-detected roles."""
    out: dict[str, str | None] = {
        "id": _first(df, _ID_COLUMNS),
        "time": _first(df, _TIME_COLUMNS),
        "supersedes": _first(df, _SUPERSEDES_COLUMNS),
        "expires": _first(df, _EXPIRES_COLUMNS),
        "topic": _first(df, _TOPIC_COLUMNS),
        "area": _first(df, _AREA_COLUMNS),
        "kind": _first(df, _KIND_COLUMNS),
        "sender": _first(df, _SENDER_COLUMNS),
    }
    if out["id"] is None or out["time"] is None or out["sender"] is None:
        try:
            from .data import roles

            found = roles(df)
        except Exception:  # noqa: BLE001
            found = None
        if found is not None:
            taken = {v for v in out.values() if v is not None}
            if out["id"] is None and found.id and found.id not in taken:
                out["id"] = found.id
            if out["time"] is None and found.time and found.time not in taken:
                out["time"] = found.time
            if out["sender"] is None and found.source and found.source not in taken:
                out["sender"] = found.source
    return out


def statement_columns(df: pd.DataFrame) -> dict[str, str | None] | None:
    """The columns of a statement table: dict(id, time, supersedes, expires, topic, area, kind, sender), each a
    column name or None. None when the table is not a statement table (no supersedes or expires column)."""
    cols = _columns(df)
    return cols if cols["supersedes"] is not None or cols["expires"] is not None else None


def is_statement_table(df: pd.DataFrame) -> bool:
    """True when the table carries a supersedes or expires_at column (so rows can stop being in force)."""
    return statement_columns(df) is not None


def _secs(df: pd.DataFrame, col: str | None) -> np.ndarray:
    if not col:
        return np.full(len(df), np.nan)
    from .data import seconds

    return seconds(df[col])


def table_trust(df: pd.DataFrame) -> np.ndarray | None:
    """Trust level per row (TRUST_*) from a 'signature' column, checked with this workspace's keys
    (core.signing.row_state over text, channel, sender and time); None when the table has no signature column."""
    sig_col = _first(df, ("signature",))
    if sig_col is None or not len(df):
        return None
    from . import signing

    cols = _columns(df)
    text_col = _first(df, ("text", "message", "body"))
    chan_col, key_col, code_col = _first(df, ("channel",)), _first(df, ("key_id",)), _first(df, ("verify_code",))
    secs = _secs(df, cols["time"])
    n = len(df)

    def cells(col: str | None) -> list[Any]:
        return df[col].tolist() if col is not None else [""] * n

    texts, chans, senders, sigs, keys, codes = (cells(c) for c in (text_col, chan_col, cols["sender"], sig_col, key_col, code_col))
    level = {signing.VALID: TRUST_VALID, signing.UNCHECKED: TRUST_UNCHECKED, signing.UNSIGNED: TRUST_UNSIGNED}
    out = np.empty(n, dtype=np.int64)
    for i in range(n):
        state = signing.row_state(texts[i], _s(chans[i]), _s(senders[i]), float(secs[i]), sigs[i], _s(keys[i]) or "default", _s(codes[i]))
        out[i] = level.get(state, TRUST_INVALID)
    return out


def _table_inputs(df: pd.DataFrame) -> tuple[list[str], np.ndarray, list[str] | None, np.ndarray]:
    cols = _columns(df)
    ids = [_s(v) for v in df[cols["id"]].tolist()] if cols["id"] else [f"r{i + 1}" for i in range(len(df))]
    sup = [_s(v) for v in df[cols["supersedes"]].tolist()] if cols["supersedes"] else None
    return ids, _secs(df, cols["time"]), sup, _secs(df, cols["expires"])


def table_currency(df: pd.DataFrame, at: Any) -> Currency:
    """currency() over a table, with its columns auto-detected (statement_columns). `at` may be an ISO string,
    a Timestamp, epoch seconds, or None/NaN for no reference moment. With a signature column, a row may only
    replace rows it is at least as trusted as (table_trust)."""
    ids, times, sup, exp = _table_inputs(df)
    return currency(ids, times, sup, exp, at, trust=table_trust(df) if sup is not None else None)


def in_force_mask(df: pd.DataFrame, at: Any) -> np.ndarray:
    """Rows in force at `at` (status CURRENT). For a table without supersedes or expiry columns: rows issued by at."""
    return table_currency(df, at).status == CURRENT


def validity(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(valid_from, valid_until) epoch seconds per row, computed with every valid link (no reference moment).

    A row is in force at T when valid_from <= T < valid_until (NaN valid_from: unknown issue time).
    """
    ids, times, sup, exp = _table_inputs(df)
    cur = currency(ids, times, sup, exp, float("nan"), trust=table_trust(df) if sup is not None else None)
    return times.astype(np.float64), cur.valid_until


def _key(value: Any) -> str:
    return " ".join(_s(value).lower().replace("_", " ").replace("-", " ").split())


def scope_key(topic: Any, area: Any, kind: Any) -> tuple[str, str, str]:
    """(topic, area, KIND) of one statement in the form scopes() gives: lower case, '_' and '-' as spaces, KIND upper."""
    return _key(topic), _key(area), _key(kind).upper()


def scopes(df: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(topic, area, KIND) per row, lower-cased ('' where the table has no such column or the cell is empty).

    The structural part of 'are these two statements about the same thing': two statements with different topics
    or different areas are not; see same_scope."""
    cols = _columns(df)
    n = len(df)

    def col(name: str) -> list[str]:
        c = cols[name]
        return [_key(v) for v in df[c].tolist()] if c is not None else [""] * n

    return list(zip(col("topic"), col("area"), [k.upper() for k in col("kind")]))


def same_scope(a: tuple[str, str, str] | None, b: tuple[str, str, str] | None) -> bool:
    """False when two statements are known to be about different things: both name a topic and the topics differ,
    or both name an area and the areas differ. Unknown scope (None, or empty cells) never rules a pair out."""
    if not a or not b:
        return True
    for x, y in ((a[0], b[0]), (a[1], b[1])):
        if x and y and x != y:
            return False
    return True


def conflict_pairs(current: Any, scope: Sequence[tuple[str, str, str]]) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of rows marked current that are about the same thing (the same topic and area cells,
    see scopes) and of different kinds. Rows with no kind, or with neither a topic nor an area, are not compared.
    The grouping step of conflicts(), for callers that worked out currency themselves."""
    groups: dict[tuple[str, str], list[int]] = {}
    for i in np.flatnonzero(np.asarray(current, dtype=bool)).tolist():
        topic, area, kind = scope[i]
        if not kind or not (topic or area):
            continue
        groups.setdefault((topic, area), []).append(i)
    out: list[tuple[int, int]] = []
    for rows in groups.values():
        for x in range(len(rows)):
            for y in range(x + 1, len(rows)):
                i, j = rows[x], rows[y]
                if scope[i][2] != scope[j][2]:
                    out.append((min(i, j), max(i, j)))
    return sorted(out)


def conflicts(df: pd.DataFrame, at: Any) -> list[tuple[int, int]]:
    """Pairs (i, j), i < j, of statements both CURRENT at `at` that are about the same thing (the same topic and
    area cells) and of different kinds (ORDER against WARNING, ROAD_CLOSED against
    ROAD_OPEN): they cannot both hold, and no supersedes link says which one does. Rows with no kind, or with
    neither a topic nor an area, are not compared. The rule build_timeline applies per entity."""
    if not len(df):
        return []
    return conflict_pairs(table_currency(df, at).status == CURRENT, scopes(df))


_RELEASE = re.compile(r"\b(?:lift|all[ _-]?clear|clear|cancel|ended?\b|expire|resum|reopen|rescind|levantad|cancelad|finaliz|terminad|reabiert)", re.I)
_LEVELS = (
    re.compile(r"\b(?:order|mandatory|emergency|closure|closed|orden|obligatori|emergencia|cierre|cerrad)", re.I),
    re.compile(r"\b(?:warning|alerta|advertencia)", re.I),
    re.compile(r"\b(?:watch|vigilancia)", re.I),
)
_ADVISORY = re.compile(r"\b(?:advisory|notice|statement|update|info|aviso|comunicado|informe)", re.I)
_SUBJECT = re.compile(r"\b(?:evacua|shelter|boil|refugi|hervir)", re.I)
RELEASED = 5


def restrictive(kind: Any) -> int:
    """0 (an order) .. 5 (released, all clear): how restrictive a statement kind reads. Lower is more protective.

    0 order, mandatory, closure (or only a subject: 'Shelter in Place', 'Boil Water'); 1 warning; 2 watch; 3 a kind
    with no level word ('SHELTER_FULL'); 4 advisory, notice, update; 5 lifted, all clear, cancelled, reopened."""
    k = _s(kind).replace("_", " ").replace("-", " ")
    if _RELEASE.search(k):
        return RELEASED
    for level, rx in enumerate(_LEVELS):
        if rx.search(k):
            return level
    if _ADVISORY.search(k):
        return 4
    return 0 if _SUBJECT.search(k) else 3


def reads_as_level(kind: Any) -> bool:
    """True when a kind names a level of an official statement (order, warning, watch, advisory, all clear, a
    closure or a subject such as evacuation or shelter), not an event (LAST_GASP, TRIP)."""
    k = _s(kind).replace("_", " ").replace("-", " ")
    return bool(k) and bool(_RELEASE.search(k) or any(rx.search(k) for rx in _LEVELS) or _ADVISORY.search(k) or _SUBJECT.search(k))


def looks_like_statements(df: pd.DataFrame, kind_col: str | None = None) -> bool:
    """True for a table of statements loaded without supersedes or expiry columns: it has a prose text column and a
    kind column (kind_col, or 'kind' / 'level') whose every value names a statement level (reads_as_level). Such
    rows stay in force until something replaces them, so two of them that disagree are a conflict, not a sequence."""
    if not len(df):
        return False
    col = kind_col if kind_col in df.columns else _first(df, _KIND_COLUMNS)
    text = _first(df, ("text", "message", "body"))
    if col is None or text is None:
        return False
    distinct = pd.unique(df[col].dropna())
    if len(distinct) > 200:
        return False
    values = [v for v in dict.fromkeys(_s(x) for x in distinct) if v]
    if not values or not all(reads_as_level(v) for v in values):
        return False
    sample = df[text].head(1000).map(_s)
    return bool(len(sample)) and float(sample.str.contains(" ", regex=False).mean()) >= 0.5
