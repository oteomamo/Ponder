"""Turning whatever a caller passes as `data` into a typed table.

Every tool accepts the same three forms for a data argument:

    "reports"                 a handle saved in the workspace (a leading @ is allowed)
    "/path/to/file.csv"       a local file: csv, tsv, json, jsonl/ndjson, txt, md, log
    [{"id": 1, "text": ...}]  inline records

`resolve()` returns a pandas DataFrame for any of them. `roles()` finds the
columns that play the standard parts (id, text, time, lat, lon, source) so a
call with only `data` does the right thing; every tool lets the caller override
a role by naming the field.
"""

from __future__ import annotations

import csv
import difflib
import json
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

from .frames import frame_from_records
from .paths import allowed_roots, check_read_path
from .result import ToolFail, call_inputs, call_outputs, call_reads, clean, current_call, note_read, warn
from .store import Store, get_store, handle_name

Source = str | list[dict[str, Any]]

DATA_EXT = {".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".txt", ".md", ".log"}

_TIME_NAME = re.compile(
    r"(^|_)(time|timestamp|ts|datetime|date|created|updated|posted|reported|received|observed|sent|start|end)($|_)|_at$",
    re.I,
)
_ISO_LIKE = re.compile(r"^\d{4}-\d{2}-\d{2}([T ]\d{2}:\d{2})?")

_ROLE_NAMES: dict[str, tuple[str, ...]] = {
    "id": ("id", "_id", "uid", "uuid", "report_id", "claim_id", "post_id", "event_id", "message_id", "msg_id",
           "statement_id", "incident_id", "ticket_id", "ticket", "alert_id", "task_id", "record_id", "key"),
    "text": ("text", "message", "body", "content", "description", "desc", "post", "report", "summary",
             "note", "notes", "narrative", "transcript", "statement", "claim", "comment", "title", "headline"),
    "time": ("time", "timestamp", "ts", "datetime", "date", "event_time", "created_at", "reported_at",
             "posted_at", "issued_at", "observed_at", "sent_at", "received_time", "received_at", "t"),
    "lat": ("lat", "latitude", "lat_deg", "y_lat"),
    "lon": ("lon", "lng", "long", "longitude", "lon_deg", "x_lon"),
    "source": ("source", "source_id", "author", "account", "user", "username", "user_id", "handle",
               "reporter", "sender", "caller"),
    "source_type": ("source_type", "channel", "platform", "class_of_service", "feed"),
    "entity": ("asset_id", "entity", "entity_id", "point_id", "sensor_id", "sensor", "device_id", "device",
               "meter_id", "station_id", "station", "node", "node_id", "facility_id", "transformer_id", "feeder_id"),
    "value": ("value", "reading", "measurement", "val"),
    "label": ("label", "is_true", "truth", "correct", "actual", "target"),
}


@dataclass(frozen=True)
class Roles:
    """Column names playing each standard part; None when the table has no such column."""

    id: str | None = None
    text: str | None = None
    time: str | None = None
    lat: str | None = None
    lon: str | None = None
    source: str | None = None
    source_type: str | None = None
    entity: str | None = None
    value: str | None = None
    label: str | None = None

    def as_dict(self) -> dict[str, str]:
        return {k: v for k, v in self.__dict__.items() if v}


def _allowed_roots() -> list[Path]:
    """PONDER_DATA_ROOTS (kept for older imports; see core.paths.allowed_roots)."""
    return allowed_roots()


def _check_path(path: str, fmt: str | None, loader: bool = True) -> tuple[Path, str]:
    resolved = check_read_path(path, "file")
    p = Path(path).expanduser()
    if not p.exists():
        raise ToolFail(f"file not found: {path}", hint="Pass an absolute path to an existing file, or a handle.")
    if not p.is_file():
        raise ToolFail(f"not a file: {path}", hint="Pass a file, not a directory.")
    ext = f".{fmt.lower().lstrip('.')}" if fmt else p.suffix.lower()
    if ext not in DATA_EXT:
        raise ToolFail(
            f"unsupported file type '{ext or '(none)'}'",
            hint=(
                f"Supported: {', '.join(sorted(e.lstrip('.') for e in DATA_EXT))}. Only data files are read: "
                + ("if this really is a data file with a wrong extension, set format=." if loader else
                   "if this really is a data file with a wrong extension, load it with load_data(source=..., format=...) "
                   "and pass the handle it returns, or rename the file.")
            ),
        )
    limit_mb = float(os.environ.get("PONDER_MAX_FILE_MB", "512"))
    if resolved.stat().st_size > limit_mb * 2**20:
        raise ToolFail(f"file larger than {limit_mb:.0f} MB", hint="Raise PONDER_MAX_FILE_MB or split the file.")
    return resolved, ext


def passages(text: str, source: str, chunk_chars: int = 700) -> list[dict[str, Any]]:
    """Split prose into retrievable passages: paragraphs merged up to `chunk_chars`, tracking the nearest heading."""
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
    out: list[dict[str, Any]] = []
    heading, buf = "", ""

    def flush() -> None:
        nonlocal buf
        if buf.strip():
            rec = {"id": f"{source}#{len(out) + 1}", "text": buf.strip(), "source": source, "pos": len(out) + 1}
            if heading:
                rec["heading"] = heading
            out.append(rec)
        buf = ""

    for block in blocks:
        first = block.splitlines()[0].strip()
        if first.startswith("#"):
            flush()
            heading = first.lstrip("# ").strip()
            block = "\n".join(block.splitlines()[1:]).strip()
            if not block:
                continue
        while len(block) > chunk_chars * 1.5:
            cut = block.rfind(". ", 0, chunk_chars)
            cut = cut + 1 if cut > chunk_chars // 3 else chunk_chars
            flush()
            buf = block[:cut]
            flush()
            block = block[cut:].strip()
        if buf and len(buf) + len(block) + 1 > chunk_chars:
            flush()
        buf = f"{buf}\n{block}" if buf else block
    flush()
    return out


EMPTY_FILE_HINT = "The file is empty: check the path; for a quiet interval in a feed, pass append_to= (an empty batch is then a no-op)."
JSON_SHAPES = (
    'Accepted JSON shapes: a list of objects [{"id": "r1", "text": "..."}], an object of equal-length '
    'arrays {"id": ["r1", "r2"], "text": ["...", "..."]}, or an object holding a list {"records": [...]}.'
)


def _first_text(p: Path, size: int = 4096) -> str:
    with p.open("rb") as fh:
        return fh.read(size).decode("utf-8", errors="replace").removeprefix("\ufeff")


def _csv_header(p: Path, sep: str) -> list[str]:
    """The header names of a CSV/TSV file as the csv module reads them ([] when unreadable)."""
    try:
        with p.open(newline="", encoding="utf-8-sig", errors="replace") as fh:
            return [str(c) for c in next(csv.reader(fh, delimiter=sep), [])]
    except (OSError, csv.Error):
        return []


def _warn_duplicate_header(header: list[str]) -> None:
    seen: dict[str, int] = {}
    for name in header:
        seen[name] = seen.get(name, 0) + 1
    dups = [name for name, n in seen.items() if n > 1]
    if dups:
        warn(f"duplicate column names {dups[:10]}: pandas renamed the copies (e.g. '{dups[0]}.1')")


_EXACT_INT = 2**53
_I64_MAX = 2**63 - 1
_INT_TEXT = re.compile(r"^\s*[+-]?\d+\s*$")


def _id_named(col: str) -> bool:
    low = str(col).lower()
    return low in _ROLE_NAMES["id"] or low.endswith("_id") or low in _ROLE_NAMES["entity"]


def _exact_big_integers(p: Path, sep: str, df: pd.DataFrame) -> pd.DataFrame:
    """CSV columns of big integers with gaps, read again from the text so no digit is lost.

    pandas reads an integer column with an empty cell as float64, which rounds every value above 2**53
    (64-bit ids, meter serials, account numbers). Such a column, when every filled cell is an integer
    written in digits, becomes nullable Int64 (as core.frames does for JSON records); an id-named column
    whose values do not fit in 64 bits is kept as text. Smaller integers with gaps stay float64.
    """
    cols = []
    for col in df.columns:
        s = df[col]
        if s.dtype != np.float64 or not s.isna().any() or not s.notna().any():
            continue
        with np.errstate(invalid="ignore"):
            if float(np.nanmax(np.abs(s.to_numpy(dtype=np.float64)))) > _EXACT_INT:
                cols.append(col)
    if not cols:
        return df
    try:
        raw = pd.read_csv(p, sep=sep, dtype={c: str for c in cols})
    except Exception:  # noqa: BLE001
        return df
    if list(raw.columns) != list(df.columns) or len(raw) != len(df):
        return df
    out = df.copy()
    for col in cols:
        text = raw[col]
        filled = text.dropna()
        if not len(filled) or not all(_INT_TEXT.match(str(v)) for v in filled):
            continue
        values = [None if pd.isna(v) else int(str(v).strip()) for v in text.tolist()]
        if all(v is None or abs(v) <= _I64_MAX for v in values):
            out[col] = pd.array(values, dtype="Int64")
        elif _id_named(col):
            out[col] = pd.Series([None if pd.isna(v) else str(v).strip() for v in text.tolist()], index=out.index, dtype=object)
    return out


EMPTY_DATA_HINT = "The file is empty: check the path, or pass a file, handle or records that hold rows."


def read_file(path: str, fmt: str | None = None, *, empty_ok: bool = False, loader: bool = True) -> pd.DataFrame:
    """Read a local data file into a table. Prose files become one record per passage (id, text, source, pos).

    An empty file, or a CSV with only a header row, fails unless `empty_ok` (then an empty table,
    header columns kept). A .csv / .tsv that holds JSON fails with a hint to pass format="json".
    Repeated CSV header names are reported through the call's warnings. `loader=False` (a data argument of
    any tool, read through resolve) words the hints for tools that have no format= or append_to=: load the
    file with load_data first, or rename it.
    """
    p, ext = _check_path(path, fmt, loader)
    empty_hint = EMPTY_FILE_HINT if loader else EMPTY_DATA_HINT
    if p.stat().st_size == 0 or not _first_text(p).strip():
        if empty_ok:
            return pd.DataFrame()
        raise ToolFail(f"{p.name} contains no records", hint=empty_hint)
    try:
        if ext in (".csv", ".tsv"):
            head = _first_text(p).lstrip("\ufeff \t\r\n")
            if head[:1] in ("[", "{"):
                lines = [ln.strip() for ln in head.splitlines() if ln.strip()]
                kind = "jsonl" if head[:1] == "{" and len(lines) > 1 and lines[0].endswith("}") and lines[1].startswith("{") else "json"
                raise ToolFail(
                    f"{p.name} holds {'JSON Lines' if kind == 'jsonl' else 'JSON'}, not CSV",
                    hint=f'Pass format="{kind}".' if loader else (
                        f'Load it first with load_data(source="{snippet(str(path), 120)}", format="{kind}") and pass the '
                        f'handle it returns here, or rename the file to .{kind}.'
                    ),
                )
            sep = "\t" if ext == ".tsv" else ","
            header = _csv_header(p, sep)
            try:
                df = pd.read_csv(p, sep=sep)
            except pd.errors.EmptyDataError:
                if empty_ok:
                    return pd.DataFrame()
                raise ToolFail(f"{p.name} contains no records", hint=empty_hint) from None
            _warn_duplicate_header(header)
            df = _exact_big_integers(p, sep, df)
            if df.empty and len(df.columns):
                if empty_ok:
                    return normalize(df)
                cols = [str(c) for c in df.columns]
                raise ToolFail(f"{p.name} has only a header row ({cols[:10]})", hint="Add data rows; nothing was loaded.")
        elif ext == ".json":
            df = _frame_from_json(json.loads(p.read_text(encoding="utf-8-sig")))
        elif ext in (".jsonl", ".ndjson"):
            with p.open(encoding="utf-8-sig") as fh:
                df = frame_from_records([json.loads(line) for line in fh if line.strip()])
        elif ext == ".log":
            lines = [ln.rstrip("\n") for ln in p.read_text(encoding="utf-8-sig", errors="replace").splitlines() if ln.strip()]
            df = pd.DataFrame(
                [{"id": f"{p.name}#{i + 1}", "text": ln, "source": p.name, "pos": i + 1} for i, ln in enumerate(lines)]
            )
        else:
            df = pd.DataFrame(passages(p.read_text(encoding="utf-8-sig", errors="replace"), p.name))
    except ToolFail:
        raise
    except Exception as exc:
        raise ToolFail(
            f"could not parse {p.name}: {exc}"[:300],
            hint="Check the file format or pass format=." if loader else
            "Check the file format; to read it as another format, load it with load_data(source=..., format=...) and pass the handle.",
        ) from exc
    if df.empty:
        if empty_ok:
            return normalize(df)
        raise ToolFail(f"{p.name} contains no records", hint=empty_hint)
    return normalize(df)


def _frame_from_json(obj: Any) -> pd.DataFrame:
    if isinstance(obj, list):
        if obj and not all(isinstance(r, dict) for r in obj):
            return pd.DataFrame({"value": obj})
        return frame_from_records(obj)
    if isinstance(obj, dict):
        lists = {k: v for k, v in obj.items() if isinstance(v, list)}
        if len(lists) == 1 and all(isinstance(r, dict) for r in next(iter(lists.values()))):
            return frame_from_records(next(iter(lists.values())))
        if lists and len(lists) == len(obj) and len({len(v) for v in lists.values()}) == 1:
            keys = list(lists)
            return frame_from_records([dict(zip(keys, row)) for row in zip(*lists.values())], columns=keys)
        for key in ("records", "data", "items", "rows", "results", "features"):
            if isinstance(obj.get(key), list):
                inner = obj[key]
                return frame_from_records(inner) if all(isinstance(r, dict) for r in inner) else pd.DataFrame(inner)
        return frame_from_records([obj])
    raise ToolFail(
        "JSON must be a list of objects, an object of equal-length arrays, or an object holding a list",
        hint=JSON_SHAPES,
    )


def normalize(df: pd.DataFrame) -> pd.DataFrame:
    """Give a freshly read table clean string column names and real datetime columns (UTC)."""
    df = df.copy()
    names, seen = [], {}
    for col in df.columns:
        base = str(col).strip() or "col"
        seen[base] = seen.get(base, 0) + 1
        names.append(base if seen[base] == 1 else f"{base}_{seen[base]}")
    df.columns = names
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_datetime64_any_dtype(s):
            df[col] = pd.to_datetime(s, utc=True, errors="coerce")
            continue
        if pd.api.types.is_bool_dtype(s):
            continue
        if pd.api.types.is_numeric_dtype(s):
            if _TIME_NAME.search(col) and len(s.dropna()):
                stamps = _epoch_times(s, col)
                if stamps is not None:
                    df[col] = stamps
            continue
        sample = s.dropna()
        if sample.empty:
            continue
        sample = sample.head(200)
        if not all(isinstance(v, str) for v in sample):
            continue
        if col.lower() in _ROLE_NAMES["lat"] + _ROLE_NAMES["lon"]:
            stripped = s.astype("string").str.strip()
            filled = stripped.notna() & (stripped != "")
            number = pd.to_numeric(stripped.where(filled), errors="coerce")
            if filled.any() and int(number.notna().sum()) == int(filled.sum()):
                df[col] = number.astype("float64")
            continue
        looks_iso = sample.map(lambda v: bool(_ISO_LIKE.match(v.strip()))).mean() >= 0.8
        if looks_iso or _TIME_NAME.search(col):
            parsed = _parse_times(s)
            if parsed.notna().sum() >= 0.8 * s.notna().sum():
                df[col] = parsed
    return df


_EPOCH_UNITS = (("s", 1e8, 1.0), ("ms", 1e11, 1e-3), ("us", 1e14, 1e-6), ("ns", 1e17, 1e-9))
_ISO_LOW_S = -62135596800.0
_ISO_HIGH_S = 253402300800.0


def _epoch_times(s: pd.Series, col: str) -> pd.Series | None:
    """A numeric time-named column read as epoch times (UTC), or None when its numbers are not epoch times.

    The unit is chosen by vote: each value's size says which unit it is written in (see _EPOCH_UNITS), and the
    unit most values agree on wins (ties: the smaller unit). A median would let one outlier decide: two rows
    [253402300800, 1794585600] have a median in the milliseconds range, which would read the real 2026 time as 1970.
    Values on another scale than the vote, and values that land outside the years 1-9999 (a year-10000
    placeholder, -99999999999), are named in a warning; the latter are read as missing, since no ISO time can be
    written for them. Most values below 1e8 (counts, durations): not epoch times, None.
    """
    values = s.to_numpy(dtype=np.float64, na_value=np.nan)
    finite = np.isfinite(values)
    if not finite.any():
        return None
    size = np.abs(values[finite])
    votes = {u: int(((size >= lo) & (size < (_EPOCH_UNITS[i + 1][1] if i + 1 < len(_EPOCH_UNITS) else np.inf))).sum())
             for i, (u, lo, _f) in enumerate(_EPOCH_UNITS)}
    small = int((size < _EPOCH_UNITS[0][1]).sum())
    unit = max(votes, key=lambda u: (votes[u], -[x[0] for x in _EPOCH_UNITS].index(u)))
    if votes[unit] == 0 or small > votes[unit]:
        return None
    factor = dict((u, f) for u, _lo, f in _EPOCH_UNITS)[unit]
    with np.errstate(invalid="ignore", over="ignore"):
        secs = values * factor
        outside = finite & ~((secs >= _ISO_LOW_S) & (secs < _ISO_HIGH_S))
    other = int(finite.sum()) - votes[unit] - int(outside.sum())
    if other > 0:
        warn(f"'{col}': {other:,} of {int(finite.sum()):,} epoch numbers are on another scale than the rest (read as epoch {unit}): check those rows")
    if outside.any():
        k = int(outside.sum())
        example = values[outside][0]
        warn(f"'{col}': {k:,} epoch {unit} value{'s' if k > 1 else ''} (e.g. {example:.15g}) fall outside the years 1-9999 and "
             f"{'are' if k > 1 else 'is'} read as missing: correct {'them' if k > 1 else 'it'} and load again")
    good = finite & ~outside
    whole = values[good]
    per_us = {"s": 1_000_000, "ms": 1_000, "us": 1, "ns": None}[unit]
    micros = np.zeros(len(values), dtype=np.int64)
    if len(whole) and bool(np.all(whole == np.floor(whole))) and per_us is not None:
        micros[good] = whole.astype(np.int64) * per_us
    else:
        micros[good] = np.round(secs[good] * 1e6).astype(np.int64)
    stamps = pd.Series(micros.astype("datetime64[us]"), index=s.index).dt.tz_localize("UTC")
    return stamps.where(pd.Series(finite & ~outside, index=s.index))


def _parse_times(s: pd.Series) -> pd.Series:
    try:
        return pd.to_datetime(s, utc=True, errors="coerce", format="ISO8601")
    except (ValueError, TypeError):
        pass
    try:
        return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")
    except (ValueError, TypeError):
        return pd.to_datetime(s, utc=True, errors="coerce")


def looks_like_path(text: str) -> bool:
    return "/" in text or "\\" in text or Path(text).suffix.lower() in DATA_EXT


STALE_DEPTH = 12


def _lineage(store: Store, name: str) -> dict[str, int]:
    try:
        derived = store.meta(name).get("derived_from") or {}
    except ToolFail:
        return {}
    out: dict[str, int] = {}
    for src, old in (derived.items() if isinstance(derived, dict) else ()):
        try:
            out[str(src)] = int(old or 0)
        except (TypeError, ValueError):
            out[str(src)] = 0
    return out


def _changed(store: Store, src: str, old: int) -> bool:
    return not store.has(src) or store.version(src) != old


def _stale_upstream(store: Store, name: str, memo: dict[str, bool], depth: int = 0) -> bool:
    """True when some handle further up `name`'s lineage changed since the step below it read it (loops cut)."""
    if name in memo:
        return memo[name]
    memo[name] = False
    found = False
    if depth < STALE_DEPTH:
        for src, old in _lineage(store, name).items():
            if src == name:
                continue
            if _changed(store, src, old) or _stale_upstream(store, src, memo, depth + 1):
                found = True
                break
    memo[name] = found
    return found


def _warn_if_stale(store: Store, name: str) -> None:
    """Warn (through the call's warnings) when a stored handle was made from a table that has changed since.

    A source that is unchanged but was itself made from data that changed since (feed -> signals -> claims after
    an append to feed) is reported too, in list_data's wording; lineage loops in a damaged meta are cut.
    """
    derived = _lineage(store, name)
    memo: dict[str, bool] = {name: False}
    for src, old in derived.items():
        if src == name:
            continue
        if not store.has(src):
            warn(f"'{name}' was made from '{src}' v{old}, which no longer exists")
            continue
        now = store.version(src)
        if now != old:
            warn(f"'{name}' was made from '{src}' v{old}, which has changed since (now v{now}): re-run the step that made it")
        elif _stale_upstream(store, src, memo, 1):
            warn(f"'{name}' was made from '{src}', which is itself stale (made from data that has changed since): re-run the steps that made both")


def _no_records(what: str, empty_ok: bool) -> pd.DataFrame:
    if empty_ok:
        return pd.DataFrame()
    raise ToolFail(f"{what} has no records", hint=f"Pass at least one record, or leave {what} out where it is optional.")


def resolve(source: Source, *, what: str = "data", empty_ok: bool = False) -> pd.DataFrame:
    """Return the table behind a handle, a file path, or inline records.

    Raises ToolFail naming the closest handles when a string matches neither. With `empty_ok`, an
    empty list, '[]', an empty file or a header-only CSV gives an empty table instead of failing.
    A stored handle made from a table that has changed since adds a warning to the running call.
    The returned frame may be the stored object: do not mutate it in place.
    """
    if isinstance(source, pd.DataFrame):
        return source
    if isinstance(source, str):
        text = source.strip()
        if not text:
            raise ToolFail(f"{what} is empty", hint="Pass a handle, a file path, or a list of records.")
        store = get_store()
        name = handle_name(text)
        if store.has(name):
            frame = store.get(name)
            _warn_if_stale(store, name)
            return frame
        if text.startswith(("@", "ds:")):
            return store.get(name)
        if text[:1] in "[{":
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ToolFail(
                    f"{what} looks like JSON but does not parse: {exc}"[:200],
                    hint="Send valid JSON records, or pass the records as a list instead of a string.",
                ) from exc
            frame = _frame_from_json(parsed)
            if frame.empty and not len(frame.columns):
                return _no_records(what, empty_ok)
            return normalize(frame)
        if len(text) <= 1024 and "\n" not in text:
            try:
                is_file = Path(text).expanduser().exists()
            except OSError:
                is_file = False
            if is_file or looks_like_path(text):
                ctx = current_call()
                return read_file(text, empty_ok=empty_ok, loader=ctx is not None and ctx.tool == "load_data")
        raise ToolFail(
            f"{what}='{snippet(text, 80)}' is not a stored handle or an existing file",
            hint=f"{store.suggest(name)} Load a file with load_data, or pass inline records.",
        )
    if isinstance(source, dict):
        return normalize(_frame_from_json(source))
    if isinstance(source, (list, tuple)):
        if not source:
            return _no_records(what, empty_ok)
        if not all(isinstance(r, dict) for r in source):
            raise ToolFail(f"{what} must be a list of objects", hint='Example: [{"id": "r1", "text": "..."}]')
        return normalize(frame_from_records(list(source)))
    raise ToolFail(f"{what} has unsupported type {type(source).__name__}", hint="Pass a handle, a path, or records.")


def require(df: pd.DataFrame, field: str, what: str = "field") -> str:
    """Return `field` if it is a column, else fail with the closest column names."""
    if field in df.columns:
        return field
    close = difflib.get_close_matches(str(field)[:200], [str(c) for c in df.columns], n=3, cutoff=0.5)
    raise ToolFail(
        f"{what} '{snippet(field, 60)}' is not a column",
        hint=f"{'Did you mean ' + ', '.join(close) + '? ' if close else ''}Columns: {list(map(str, df.columns))[:40]}",
    )


def _is_texty(s: pd.Series) -> bool:
    return (
        not pd.api.types.is_numeric_dtype(s)
        and not pd.api.types.is_datetime64_any_dtype(s)
        and not pd.api.types.is_bool_dtype(s)
    )


def roles(df: pd.DataFrame, **overrides: str | None) -> Roles:
    """Find the column playing each standard role (see `Roles`).

    Order of precedence per role: an explicit override (a column name, which must
    exist), then the role map saved with the handle by load_data, then detection
    from column names and types. Echo `roles(...).as_dict()` back as `used=` so a
    wrong guess is visible to the caller.
    """
    cols = [str(c) for c in df.columns]
    lower = {c.lower(): c for c in cols}
    saved = df.attrs.get("roles") or {}
    found: dict[str, str | None] = {}
    for role, names in _ROLE_NAMES.items():
        if overrides.get(role):
            found[role] = require(df, str(overrides[role]), f"{role}_field")
            continue
        if saved.get(role) in df.columns:
            found[role] = saved[role]
            continue
        pick = next((lower[n] for n in names if n in lower), None)
        if role == "id":
            if pick is not None and df[pick].nunique(dropna=True) != len(df):
                pick = None
            if pick is None:
                pick = next(
                    (c for c in cols if c.lower().endswith("_id") and df[c].nunique(dropna=True) == len(df) and len(df)),
                    None,
                )
        elif role == "time":
            if pick is not None and not (
                pd.api.types.is_datetime64_any_dtype(df[pick]) or pd.api.types.is_numeric_dtype(df[pick])
            ):
                pick = None
            if pick is None:
                pick = next((c for c in cols if pd.api.types.is_datetime64_any_dtype(df[c])), None)
        elif role in ("lat", "lon", "value"):
            if pick is not None and not pd.api.types.is_numeric_dtype(df[pick]):
                pick = None
        elif role == "entity":
            if pick is not None and pick == found.get("id"):
                pick = next((lower[n] for n in names if n in lower and lower[n] != found.get("id")), None)
        elif role == "text":
            if pick is not None and not _is_texty(df[pick]):
                pick = None
            if pick is None:
                best, best_len = None, 20.0
                for c in cols:
                    if _is_texty(df[c]):
                        sample = df[c].dropna().head(200)
                        if len(sample) and all(isinstance(v, str) for v in sample):
                            mean_len = float(sample.str.len().mean())
                            if mean_len > best_len and float(sample.str.contains(" ", regex=False).mean()) >= 0.5:
                                best, best_len = c, mean_len
                pick = best
        found[role] = pick
    return Roles(**found)


_NO_ID = frozenset({"", "nan", "none", "null", "<na>", "nat"})


def _missing_ids(s: pd.Series) -> np.ndarray:
    miss = s.isna().to_numpy(dtype=bool)
    if s.dtype == object or pd.api.types.is_string_dtype(s):
        blank = np.array([isinstance(v, str) and v.strip().lower() in _NO_ID for v in s.tolist()], dtype=bool)
        miss = miss | blank
    return miss


def _adopt_id_column(df: pd.DataFrame) -> str | None:
    """An id-named column whose filled values are unique and cover at least half the rows."""
    if not len(df):
        return None
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in _ROLE_NAMES["id"]:
        col = lower.get(name)
        if col is None:
            continue
        s = df[col]
        filled = ~_missing_ids(s)
        k = int(filled.sum())
        if k * 2 >= len(df) and k and s[filled].nunique(dropna=True) == k:
            return col
    return None


def _id_value(v: Any) -> Any:
    if isinstance(v, (float, np.floating)) and math.isfinite(float(v)) and float(v).is_integer():
        return int(v)
    if isinstance(v, np.integer):
        return int(v)
    return v


def ensure_id(df: pd.DataFrame, id_field: str | None = None) -> tuple[pd.DataFrame, str]:
    """Guarantee a row-id column. Returns (frame, id column).

    The id column is the explicit `id_field`, else the detected (or saved) id role, else an
    id-named column (report_id, claim_id, ...) whose filled values are unique and cover at least
    half the rows, else a new `_id` = r1..rN. Rows with no id are filled as 'r<row number>'
    ('_r<row number>' when that is already taken) in a copy, with a warning on the running call.
    The input frame is never modified.
    """
    if id_field:
        col = require(df, id_field, "id_field")
    else:
        col = roles(df).id or _adopt_id_column(df)
        if col is None:
            if "_id" in df.columns:
                col = "_id"
            else:
                out = df.copy()
                out.insert(0, "_id", [f"r{i + 1}" for i in range(len(out))])
                return out, "_id"
    miss = _missing_ids(df[col])
    if not miss.any():
        return df, col
    taken = {str(v) for v in df[col][~miss].tolist()}
    values = [_id_value(v) for v in df[col].tolist()]
    filled: list[str] = []
    for pos in np.flatnonzero(miss).tolist():
        new = f"r{pos + 1}"
        if new in taken:
            new = f"_r{pos + 1}"
        values[pos] = new
        taken.add(new)
        filled.append(new)
    out = df.copy()
    out[col] = pd.Series(values, index=out.index, dtype=object)
    shown = ", ".join(filled[:3]) + (", ..." if len(filled) > 3 else "")
    warn(f"{len(filled)} rows had no {col}; numbered {shown}")
    return out, col


_DATE_PART = re.compile(
    r"\d{4}-\d{1,2}-\d{1,2}"
    r"|\d{1,4}[/.\-]\d{1,2}[/.\-]\d{1,4}"
    r"|^\s*\d{8}(?:[T\s]|$)"
    r"|\b(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec|january|february|march|april|june|july|august"
    r"|september|october|november|december|ene|abr|ago|dic|enero|febrero|marzo|abril|mayo|junio|julio|agosto"
    r"|septiembre|setiembre|octubre|noviembre|diciembre)\b"
    r"|^\s*(?:now|today|yesterday|tomorrow)\s*$",
    re.I,
)
_EPOCH = re.compile(r"^\s*[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?\s*$")

TIME_MIN = pd.Timestamp.min.ceil("s").tz_localize("UTC")
TIME_MAX = pd.Timestamp.max.floor("s").tz_localize("UTC")
_TIME_MIN_S = float(TIME_MIN.value) / 1e9
_TIME_MAX_S = float(TIME_MAX.value) / 1e9


def in_time_range(secs: Any) -> np.ndarray:
    """True where an epoch-seconds value is finite and inside the range pandas can hold (1677-2262)."""
    arr = np.asarray(secs, dtype=np.float64)
    with np.errstate(invalid="ignore"):
        return np.isfinite(arr) & (arr >= _TIME_MIN_S) & (arr <= _TIME_MAX_S)


def parse_time(value: Any, what: str = "time", lo: pd.Timestamp | None = None, hi: pd.Timestamp | None = None) -> pd.Timestamp:
    """An ISO-8601 string (or timestamp) as a UTC Timestamp in nanoseconds; naive values are taken as UTC.

    A string with no date in it ('8:30 PM') is refused rather than read as today's date; so is a time
    before `lo` / after `hi` (default: the range pandas can hold, 1677-2262).
    """
    if isinstance(value, str) and not (_DATE_PART.search(value) or _EPOCH.match(value)):
        if value.strip():
            raise ToolFail(f"{what}='{snippet(value, 60)}' has no date", hint="Give a full ISO-8601 time with a date, such as 2026-08-14T20:30:00Z.")
    try:
        t = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ToolFail(f"{what}='{snippet(value, 60)}' is not a time", hint="Use ISO-8601 UTC, e.g. 2026-11-13T14:00:00Z.") from exc
    if t is pd.NaT:
        raise ToolFail(f"{what} is empty", hint="Use ISO-8601 UTC, e.g. 2026-11-13T14:00:00Z.")
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    low = TIME_MIN if lo is None else (pd.Timestamp(lo).tz_localize("UTC") if pd.Timestamp(lo).tzinfo is None else pd.Timestamp(lo).tz_convert("UTC"))
    high = TIME_MAX if hi is None else (pd.Timestamp(hi).tz_localize("UTC") if pd.Timestamp(hi).tzinfo is None else pd.Timestamp(hi).tz_convert("UTC"))
    if t < low or t > high:
        raise ToolFail(
            f"{what}='{snippet(value, 60)}' is outside the supported range {low:%Y-%m-%d} to {high:%Y-%m-%d}",
            hint="Pass a time inside the data window, e.g. 2026-11-13T14:00:00Z.",
        )
    return t.as_unit("ns")


def arrival_column(df: pd.DataFrame, time_field: str | None) -> str | None:
    """The column saying when a row became known: known_at, else received_time, else `time_field` (None when absent)."""
    for col in ("known_at", "received_time"):
        if col in df.columns:
            return col
    return time_field if time_field and time_field in df.columns else None


def arrival_seconds(df: pd.DataFrame, time_field: str | None) -> np.ndarray:
    """Arrival time of each row as epoch seconds (NaN when unknown); see arrival_column.

    A row whose known_at is empty falls back to its received_time, then to `time_field`; a row whose
    received_time is empty (when that is the arrival column) falls back to `time_field`. When that is the arrival
    column itself, or names no column, the saved time role and then a datetime column of a standard time name
    ('time', 'timestamp', ...) are used. So a partly
    filled arrival column (a batch appended without received_time) never lets a row with a later
    time slip into a replay: NaN is left only where no column gives the row a time.
    """
    col = arrival_column(df, time_field)
    if col is None:
        return np.full(len(df), np.nan, dtype=np.float64)
    secs = np.asarray(seconds(df[col]), dtype=np.float64).copy()
    chain = {"known_at": ("received_time", time_field), "received_time": (time_field,)}.get(col, ())
    if col in ("known_at", "received_time"):
        saved = (df.attrs.get("roles") or {}).get("time") if isinstance(df.attrs.get("roles"), dict) else None
        named = [c for c in _ROLE_NAMES["time"] if c in df.columns and pd.api.types.is_datetime64_any_dtype(df[c])]
        chain = tuple(dict.fromkeys([*chain, saved, *named]))
    used = {col}
    for other in chain:
        gap = np.isnan(secs)
        if not gap.any():
            break
        if other and other not in used and other in df.columns and list(df.columns).count(other) == 1:
            used.add(other)
            try:
                secs[gap] = np.asarray(seconds(df[other]), dtype=np.float64)[gap]
            except ToolFail:
                continue
    return secs


def cut_as_of(df: pd.DataFrame, as_of: str | None, time_field: str | None) -> pd.DataFrame:
    """Rows known at `as_of`: keeps rows whose arrival time is <= as_of (replaying a feed at a past moment).

    Arrival time is the `known_at` column when the table has one, else `received_time`, else
    `time_field`. With `as_of=None`, or no such column, the frame is returned unchanged.
    """
    if not as_of:
        return df
    col = arrival_column(df, time_field)
    if col is None:
        return df
    cutoff = parse_time(as_of, "as_of")
    secs = arrival_seconds(df, time_field)
    keep = ~(secs > cutoff.timestamp())
    return df.loc[keep].reset_index(drop=True)


PROTECTED_KINDS = frozenset({"scenario", "truth", "official"})


def guard_save(name: str, *, kind: str, source: Any = None, reader: str = "the tool reading it", update: bool = False) -> str:
    """The checked handle name a tool may save `save_as` under, or ToolFail.

    Refused: an existing handle that is one of this call's inputs (or the handle passed as
    `source`), and replacing a scenario / truth / official table with another kind of table.
    Replacing another existing handle of a different kind adds a warning; so does replacing one of the
    same kind that was made from other handles (this call read a handle outside its derived_from;
    query tables are left to query_data, which compares the query itself). Otherwise the same kind is silent.
    `update=True` (a tool extending its own table), and kind 'official' over an existing official
    table, skip the checks. A name that does not exist yet is never refused.
    """
    store = get_store()
    name = Store.check_name(name)
    if update or not store.has(name):
        return name
    old = store.meta(name)
    old_kind = str(old.get("kind") or "records")
    if kind == "official" and old_kind == "official":
        return name
    inputs = set(call_inputs())
    if isinstance(source, str) and len(source) <= 70:
        inputs.add(handle_name(source))
    if name in inputs:
        raise ToolFail(
            f"save_as='{name}' is one of this call's inputs",
            hint=f"Pick another name, e.g. '{name[:55]}.out': an input table is never replaced by {reader}.",
        )
    rows = int(old.get("rows") or 0)
    if old_kind in PROTECTED_KINDS and old_kind != kind:
        raise ToolFail(
            f"save_as='{name}' would replace a {old_kind} table ({rows} rows)",
            hint=f"Pick another name, or remove it first with list_data(drop='{name}').",
        )
    if old_kind != kind:
        warn(f"save_as replaced the existing handle '{name}' ({rows:,} rows, {old_kind})")
    elif kind != "query":
        outputs = call_outputs()
        before = sorted(s for s in (old.get("derived_from") or {}) if s != name and s not in outputs)
        now = sorted(s for s in call_reads() if s != name and s not in outputs)
        if before and now and not set(now) <= set(before):
            made = ", ".join(f"'{snippet(s, 40)}'" for s in before[:3]) + (f" +{len(before) - 3}" if len(before) > 3 else "")
            warn(f"save_as replaced the existing handle '{name}' ({rows:,} rows, {old_kind}, made from {made}) with a table made from other data")
    return name


NAME_MAX = 64


def chain_name(source_handle: str, suffix: str) -> str:
    """'<source>.<suffix>', kept within 64 characters by leaving out the oldest middle parts of the source name.

    A default chain adds one part per step ('q.reports.signals.clusters.assets.evidence...'); cutting the text at 64
    characters would make names that end in '.' and, worse, names equal to the step's own input. Here the first part
    (the prefix) and the newest parts are kept whole: 'q.reports.signals...tasks.storm' + 'plan' ->
    'q.signals.clusters...tasks.storm.plan'. Only a single part too long by itself is cut.
    """
    suffix = re.sub(r"[^A-Za-z0-9_.-]", "_", str(suffix or "out")).strip(".")[:40] or "out"
    parts = [p for p in str(source_handle).split(".") if p]
    if not parts:
        return suffix
    head, tail = parts[0], parts[1:]
    while tail and len(".".join([head, *tail, suffix])) > NAME_MAX:
        tail.pop(0)
    name = ".".join([head, *tail, suffix])
    if len(name) > NAME_MAX:
        name = f"{head[: NAME_MAX - len(suffix) - 1]}.{suffix}"
    return name


def default_name(source_handle: str, suffix: str, *, kind: str = "records") -> str:
    """The handle a tool saves its result under when the caller gave no save_as (see chain_name).

    A re-run of the same step replaces its earlier result (same name, same kind, made from this source). The name is
    never one of the call's inputs, an existing table of another kind (a scenario, truth or official table, or
    another step's result), a table made from another source, or a loaded table: then '<name>_2', '<name>_3', ... is
    used and a warning names both.
    """
    store = get_store()
    base = chain_name(source_handle, suffix)
    source = handle_name(source_handle)
    inputs = set(call_inputs()) | {source}

    def other_step(name: str) -> str | None:
        """Why `name` holds another step's result (not a re-run of this one), or None when it may be replaced."""
        meta = store.meta(name)
        old_kind = str(meta.get("kind") or "records")
        if old_kind != kind:
            return f"holds a {old_kind} table"
        lineage = meta.get("derived_from") or {}
        if source not in lineage:
            return "holds a result made from another table" if lineage else "holds a table that was loaded, not made from it"
        return None

    name, n, why = base, 1, None
    while True:
        if name in inputs:
            reason = "is one of this call's inputs"
        else:
            reason = other_step(name) if store.has(name) else None
        if reason is None:
            break
        why = why or reason
        n += 1
        tag = f"_{n}"
        name = base[: NAME_MAX - len(tag)] + tag
    if name != base:
        warn(f"default name '{base}' {why}, so the result was saved as '{name}'; pass save_as= to choose")
    return name


def save(
    df: pd.DataFrame,
    *,
    save_as: str | None,
    source: Any = None,
    suffix: str = "out",
    kind: str = "records",
    note: str = "",
    roles_map: dict[str, str] | None = None,
    update: bool = False,
    inherit: Sequence[pd.DataFrame] = (),
) -> str:
    """Store a result table and return its handle.

    Name: `save_as` if given (checked by guard_save); else `<input handle>.<suffix>` when the input
    was a handle; else `<suffix>_<n>`. Every tool that produces rows saves them this way and
    returns the handle, so the full result is always one reference away. The lexicon a table was
    read with (`df.attrs['lexicon']`) is kept; when `df` has none it is taken from the first frame
    in `inherit` that has one, else from the source handle.
    """
    store = get_store()
    name = guard_save(save_as, kind=kind, source=source, update=update) if save_as else None
    source_handle = handle_name(source) if isinstance(source, str) and len(source) <= 70 else None
    if source_handle is not None and not store.has(source_handle):
        source_handle = None
    if source_handle is not None:
        note_read(source_handle, int(store.meta(source_handle).get("version") or 0))
    if not name and source_handle is not None:
        name = default_name(source_handle, suffix, kind=kind)
    lexicon = df.attrs.get("lexicon")
    if not (isinstance(lexicon, str) and lexicon):
        lexicon = next((f.attrs.get("lexicon") for f in inherit if isinstance(getattr(f, "attrs", None), dict) and f.attrs.get("lexicon")), None)
    if not lexicon and source_handle is not None:
        lexicon = (store.meta(source_handle).get("attrs") or {}).get("lexicon")
    frame = df.reset_index(drop=True)
    frame.attrs = dict(df.attrs)
    if roles_map:
        frame.attrs["roles"] = {k: v for k, v in roles_map.items() if v in frame.columns}
    if isinstance(lexicon, str) and lexicon:
        frame.attrs["lexicon"] = lexicon
    return store.put(frame, name, prefix=suffix, kind=kind, note=note)


def numeric(df: pd.DataFrame, columns: Sequence[str] | None = None) -> tuple[np.ndarray, list[str]]:
    """A float64 [rows, cols] matrix (NaN for missing) and its column names.

    With `columns=None` every numeric and boolean column is used. Named columns
    are coerced; one with no numeric values at all fails.
    """
    if columns is None:
        names = [
            str(c)
            for c in df.columns
            if (pd.api.types.is_numeric_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
            and not pd.api.types.is_datetime64_any_dtype(df[c])
        ]
    else:
        names = [require(df, c, "column") for c in columns]
    if not names:
        raise ToolFail("no numeric columns", hint=f"Columns: {list(map(str, df.columns))[:40]}")
    mats = []
    for c in names:
        col = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if columns is not None and len(col) and np.isnan(col).all():
            raise ToolFail(
                f"column '{c}' has no numeric values",
                hint=f"Pick a column that holds numbers. Numeric columns: {[str(x) for x in df.columns if pd.api.types.is_numeric_dtype(df[x])][:20]}",
            )
        mats.append(col)
    return np.column_stack(mats) if mats else np.empty((len(df), 0)), names


def seconds(series: pd.Series) -> np.ndarray:
    """Time as float seconds: epoch seconds for datetimes (NaN for NaT); numeric columns are taken as seconds already."""
    if pd.api.types.is_datetime64_any_dtype(series):
        s = pd.to_datetime(series, utc=True, errors="coerce")
        delta = (s - pd.Timestamp("1970-01-01", tz="UTC")) / pd.Timedelta(seconds=1)
        return delta.to_numpy(dtype=np.float64, na_value=np.nan)
    if pd.api.types.is_numeric_dtype(series):
        return series.to_numpy(dtype=np.float64, na_value=np.nan)
    parsed = _parse_times(series)
    if parsed.notna().sum() == 0 and series.notna().sum() > 0:
        numbers = pd.to_numeric(series, errors="coerce").notna()
        if bool(numbers.any()) and not bool(numbers[series.notna()].all()):
            raise ToolFail(
                f"column '{series.name}' mixes numeric times ({int(numbers.sum()):,} rows, e.g. epoch seconds or ms) with text times",
                hint="Give every row the same kind of time: convert the batch to the handle's numeric times before appending, "
                     "or reload the whole table with ISO-8601 times under a new name.",
            )
        raise ToolFail(f"column '{series.name}' is not a time", hint="Use ISO-8601 timestamps or numeric seconds.")
    return seconds(parsed)


def texts(df: pd.DataFrame, field: str) -> list[str]:
    """A column as a list of strings ('' for missing)."""
    return ["" if v is None or (isinstance(v, float) and np.isnan(v)) else str(v) for v in df[field].tolist()]


def to_records(df: pd.DataFrame, columns: Iterable[str] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    """Rows as plain JSON-ready dicts (missing values dropped, timestamps as ISO strings)."""
    sub = df if columns is None else df[list(columns)]
    if limit is not None:
        sub = sub.head(limit)
    return clean(sub.to_dict("records"))


def snippet(text: Any, width: int = 160) -> str:
    """One line of at most `width` characters, cut at a word boundary."""
    s = re.sub(r"\s+", " ", "" if text is None else str(text)).strip()
    if len(s) <= width:
        return s
    cut = s.rfind(" ", 0, width - 1)
    return s[: cut if cut > width // 2 else width - 1].rstrip() + "…"
