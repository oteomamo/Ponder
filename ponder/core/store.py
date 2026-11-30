"""Workspace store: named tables ("handles") that tools pass to each other by reference.

A tool that produces a large table saves it here and returns only the handle,
so the next step reads the full data without it ever passing through a model's
context. Handles persist to disk as JSON Lines, so they survive a server restart
and can be read by other programs (a dashboard, a notebook).

    PONDER_HOME      directory for the workspace (default ~/.ponder)
    PONDER_PERSIST   set to 0 to keep handles in memory only
    PONDER_CACHE_MB  host memory kept for cached tables of a persisted workspace (default 2048)

Several server processes may share one workspace (POSIX / Linux only):

- every write takes an exclusive advisory lock on `<root>/.locks/<handle>.lock` (fcntl.flock) and
  replaces the JSONL and then the meta file atomically (`<file>.tmp-<pid>` + os.replace);
- every (re)load takes a shared lock, so the rows and the meta always belong together;
- `get()` stats the JSONL and reloads when another process changed it; `has()`, `names()` and
  `list()` see handles another process created and forget handles it dropped;
- `update(name, fn)` is the one read-modify-write path: under the exclusive lock it reloads the
  handle fresh from disk, applies `fn` and writes the result, so concurrent appends lose no rows.

Each meta records `version` (1 for the first write, +1 per write that changes the table: writing the
same rows, columns and roles again keeps the version, so nothing made from it goes stale), `saved_at`
(UTC wall clock, meta only, so the JSONL stays byte-identical between runs) and `derived_from`
({handle: version} of the handles read in the same tool call, except the tables that call was told to
write: an append_to target is an output, not a source), which core.data.resolve uses to warn about a
derived table whose source has changed since.

Numbers: tables written by load_data and query_data (the caller's own numbers) are saved as given;
tables an analysis tool computed are saved with floats at 10 significant digits and at least 6 decimal
places (round_computed), so GPU and CPU runs write identical files. Whole-number columns with gaps are
written as integers. A large handle also gets a columnar .npz copy that reloads about 10x faster
(FAST_BYTES); both copies hold every float bit for bit. The memory cache counts text columns at their real size (PONDER_CACHE_MB).
"""

from __future__ import annotations

import contextlib
import datetime as _dt
import difflib
import json
import math
import os
import re
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
import pandas as pd

from .frames import frame_from_records
from .result import ToolFail, call_outputs, call_reads, exact_numbers, known_version, note_read, note_write, warn

try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None  # type: ignore[assignment]

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
KEPT_ATTRS = ("roles", "lexicon")
_SUGGEST_CHARS = 600


def _is_time(series: pd.Series) -> bool:
    return pd.api.types.is_datetime64_any_dtype(series)


def handle_name(name: str) -> str:
    """A handle as stored: surrounding space and an optional '@' or 'ds:' prefix removed."""
    name = name.strip()
    if name.startswith("ds:"):
        name = name[3:]
    return name.lstrip("@")


def _stamp(path: Path) -> tuple[int, int, int] | None:
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_ino, st.st_mtime_ns, st.st_size)


def _now() -> str:
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _kept_attrs(df: pd.DataFrame, columns: Any) -> dict[str, Any]:
    attrs: dict[str, Any] = {}
    role_map = {k: v for k, v in (df.attrs.get("roles") or {}).items() if v in columns}
    if role_map:
        attrs["roles"] = role_map
    lexicon = df.attrs.get("lexicon")
    if isinstance(lexicon, str) and lexicon:
        attrs["lexicon"] = lexicon
    return attrs


def _cache_bytes() -> int:
    try:
        mb = float(os.environ.get("PONDER_CACHE_MB", "2048"))
    except ValueError:
        mb = 2048.0
    return int(max(0.0, mb) * 2**20)


_JSON_KW = dict(orient="records", lines=True, date_format="iso", date_unit="us", double_precision=15)
_TINY = 1e-4


def _tiny_float_columns(frame: pd.DataFrame) -> list[Any]:
    """Float columns holding a non-zero value smaller than 1e-4 in magnitude (p-values, rates)."""
    out: list[Any] = []
    for col in frame.columns:
        s = frame[col]
        if not isinstance(s, pd.Series) or getattr(s.dtype, "kind", "") != "f":
            continue
        a = np.abs(s.to_numpy(dtype=np.float64, na_value=np.nan))
        with np.errstate(invalid="ignore"):
            if bool(((a > 0) & (a < _TINY)).any()):
                out.append(col)
    return out


def _lossy_float_columns(frame: pd.DataFrame) -> list[Any]:
    """Float columns that pandas' writer (15 decimal places; 15 significant digits in exponent form) would not
    read back bit for bit: tiny values, values below 10 that need a 16th or 17th digit (0.30000000000000004,
    1.0000000000000002) and values of 1e15 or more. Such a column is written with repr, which always round-trips;
    otherwise a query that matched before a restart would not match after it."""
    out: list[Any] = []
    tiny = set(_tiny_float_columns(frame))
    for col in frame.columns:
        s = frame[col]
        if not isinstance(s, pd.Series) or getattr(s.dtype, "kind", "") != "f":
            continue
        if col in tiny:
            out.append(col)
            continue
        a = s.to_numpy(dtype=np.float64, na_value=np.nan)
        a = a[np.isfinite(a)]
        if not a.size:
            continue
        m = np.abs(a)
        with np.errstate(invalid="ignore", over="ignore"):
            small = a[m < 10]
            if bool((m >= 1e15).any()) or (small.size and bool((np.round(small, 15) != small).any())):
                out.append(col)
    return out


def _whole_with_gaps(frame: pd.DataFrame) -> pd.DataFrame:
    """`frame` with float columns that hold only whole numbers and gaps given as nullable integers, so the file
    reads 3 / null, not 3.0 (an integer column with an empty cell is float64 in pandas). Reading the file back
    gives float64 again: values and dtype are unchanged by the round trip."""
    out = frame
    for col in frame.columns:
        s = frame[col]
        if not isinstance(s, pd.Series) or s.dtype != np.float64:
            continue
        a = s.to_numpy(dtype=np.float64, na_value=np.nan)
        gap = np.isnan(a)
        if not gap.any() or gap.all():
            continue
        v = a[~gap]
        if not (np.isfinite(v).all() and (np.abs(v) <= 2**53).all() and (v == np.floor(v)).all()):
            continue
        if out is frame:
            out = frame.copy(deep=False)
        out[col] = s.astype("Int64")
    return out


COMPUTED_DIGITS = 10
_MAX_DIGITS = 15


def round_computed(frame: pd.DataFrame) -> pd.DataFrame:
    """Float columns rounded to COMPUTED_DIGITS significant digits, and never to fewer than 6 decimal places
    while the value fits in 15 significant digits (whole numbers, NaN and infinities are left alone). GPU and CPU kernels differ in the last bits of a result
    (97.10000000000001 against 97.1); saving at this precision writes the same table on either device, and a
    relative error below 1e-10 is far below anything measured. Rounding twice changes nothing."""
    out = frame
    for col in frame.columns:
        s = frame[col]
        if not isinstance(s, pd.Series) or s.dtype != np.float64:
            continue
        a = s.to_numpy(dtype=np.float64, na_value=np.nan)
        with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
            m = np.isfinite(a) & (a != 0) & (a != np.floor(a))
            if not m.any():
                continue
            x = a[m]
            e = np.floor(np.log10(np.abs(x)))
            digits = np.minimum(np.maximum(COMPUTED_DIGITS, e + 1 + 6), _MAX_DIGITS)
            k = (digits - 1 - e).astype(np.int64)
            r = x.copy()
            for kk in np.unique(k).tolist():
                if kk > 300 or kk < -300:
                    continue
                sel = k == kk
                if kk >= 0:
                    sc = 10.0 ** kk
                    r[sel] = np.round(x[sel] * sc) / sc
                else:
                    sc = 10.0 ** (-kk)
                    r[sel] = np.round(x[sel] / sc) * sc
        r = np.where(np.isfinite(r), r, x)
        if np.array_equal(r, x):
            continue
        new = a.copy()
        new[m] = r
        if out is frame:
            out = frame.copy(deep=False)
        out[col] = pd.Series(new, index=frame.index, dtype=np.float64)
    if out is not frame:
        out.attrs = dict(frame.attrs)
    return out


def _to_jsonl(frame: pd.DataFrame, target: Path) -> None:
    """Write `frame` as JSON Lines: pandas' writer at 15 decimal places, except that float columns it would
    not write exactly (tiny values, a 16th or 17th digit, 1e15 or more: _lossy_float_columns) are written with
    repr, and whole-number columns with gaps are written as integers. Every float reads back bit for bit."""
    frame = _whole_with_gaps(frame)
    tiny = _lossy_float_columns(frame)
    if not tiny:
        frame.to_json(target, **_JSON_KW)
        return
    rest = [c for c in frame.columns if c not in tiny]
    n = len(frame)
    if rest:
        lines = [ln for ln in frame[rest].to_json(**_JSON_KW).split("\n") if ln.strip()]
    else:
        lines = ["{}"] * n
    if len(lines) != n:
        lines = [json.dumps({str(k): v for k, v in row.items()}, separators=(",", ":")) for row in json.loads(frame[rest].to_json(orient="records"))] if rest else ["{}"] * n
    parts = []
    for c in tiny:
        key = json.dumps(str(c))
        arr = frame[c].to_numpy(dtype=np.float64, na_value=np.nan).tolist()
        parts.append([f"{key}:{repr(v) if math.isfinite(v) else 'null'}" for v in arr])
    with open(target, "w", encoding="utf-8") as fh:
        for i, line in enumerate(lines):
            extra = ",".join(col[i] for col in parts)
            body = line.rstrip()[:-1]
            fh.write(body + ("," if body.strip() != "{" else "") + extra + "}\n")


_TRIM_BYTES = 64 * 2**20


def _trim() -> None:
    """Return freed heap memory to the operating system (glibc malloc_trim; a no-op elsewhere). Parsing a large
    JSONL file builds millions of short-lived Python objects; without this the process keeps their pages."""
    global _LIBC
    try:
        if _LIBC is None:
            import ctypes
            import ctypes.util

            _LIBC = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6")
        _LIBC.malloc_trim(0)
    except Exception:  # noqa: BLE001
        _LIBC = False


_LIBC: Any = None


_SIZE_SAMPLE = 2000


def _frame_bytes(frame: pd.DataFrame) -> int:
    """Host memory a cached frame holds, text and objects included (pandas' shallow count sees only the 8-byte
    pointers of a text column, about a fifth of its size). Columns of Python objects longer than
    _SIZE_SAMPLE rows are estimated from evenly spaced values, so sizing a large frame stays fast."""
    try:
        total = int(frame.index.memory_usage())
    except Exception:
        total = 0
    for i in range(frame.shape[1]):
        try:
            s = frame.iloc[:, i]
            n = len(s)
            if s.dtype == object or (pd.api.types.is_string_dtype(s) and not isinstance(s.dtype, np.dtype)):
                if n > _SIZE_SAMPLE:
                    pick = np.linspace(0, n - 1, _SIZE_SAMPLE).astype(np.int64)
                    part = int(s.iloc[pick].memory_usage(index=False, deep=True))
                    total += int(part * n / _SIZE_SAMPLE)
                else:
                    total += int(s.memory_usage(index=False, deep=True))
            else:
                total += int(s.memory_usage(index=False, deep=False))
        except Exception:
            continue
    return total


FAST_BYTES = 16 * 2**20


def _fast_path(path: Path) -> Path:
    return path.with_name(path.name[: -len(".jsonl")] + ".cols.npz")


def _bytes_of(text: str) -> np.ndarray:
    return np.frombuffer(text.encode("utf-8"), dtype=np.uint8)


def _columnar(frame: pd.DataFrame) -> tuple[dict[str, np.ndarray], list[str]] | None:
    """(arrays, kinds) for every column, or None when a column holds values the .npz cannot keep exactly."""
    arrays: dict[str, np.ndarray] = {}
    kinds: list[str] = []
    for i in range(frame.shape[1]):
        s = frame.iloc[:, i]
        dt = s.dtype
        if pd.api.types.is_datetime64_any_dtype(s):
            t = pd.to_datetime(s, utc=True)
            arrays[f"c{i}"] = t.dt.as_unit("us").to_numpy(dtype="datetime64[us]").view(np.int64)
            kinds.append("time")
        elif isinstance(dt, np.dtype) and dt.kind == "f" and s.isna().all():
            arrays[f"c{i}"] = _bytes_of(json.dumps([None] * len(s)))
            kinds.append("text")
        elif isinstance(dt, np.dtype) and dt.kind == "f":
            arrays[f"c{i}"] = s.to_numpy(dtype=np.float64)
            kinds.append("float")
        elif isinstance(dt, pd.Int64Dtype) and not s.isna().any():
            arrays[f"c{i}"] = s.to_numpy(dtype=np.int64)
            kinds.append("int")
        elif isinstance(dt, pd.Int64Dtype) and s.isna().all():
            arrays[f"c{i}"] = _bytes_of(json.dumps([None] * len(s)))
            kinds.append("text")
        elif isinstance(dt, pd.Int64Dtype) and int(s.abs().max()) <= 2**53:
            arrays[f"c{i}"] = s.to_numpy(dtype=np.float64, na_value=np.nan)
            kinds.append("float")
        elif isinstance(dt, np.dtype) and dt.kind in "iu":
            if dt.kind == "u" and len(s) and int(s.max()) > 2**63 - 1:
                return None
            arrays[f"c{i}"] = s.to_numpy(dtype=np.int64)
            kinds.append("int")
        elif isinstance(dt, np.dtype) and dt.kind == "b":
            arrays[f"c{i}"] = s.to_numpy(dtype=bool)
            kinds.append("bool")
        elif isinstance(dt, pd.Int64Dtype):
            mask = s.isna().to_numpy(dtype=bool)
            arrays[f"c{i}"] = s.fillna(0).to_numpy(dtype=np.int64)
            arrays[f"m{i}"] = mask
            kinds.append("Int64")
        elif dt == object or pd.api.types.is_string_dtype(s):
            values: list[Any] = []
            plain = True
            for v in s.tolist():
                if isinstance(v, str):
                    values.append(v)
                elif v is None or v is pd.NA or (isinstance(v, float) and math.isnan(v)):
                    values.append(None)
                else:
                    if not _json_exact(v):
                        return None
                    plain = False
                    values.append(v)
            try:
                arrays[f"c{i}"] = _bytes_of(json.dumps(values, ensure_ascii=False, allow_nan=False))
            except (UnicodeEncodeError, TypeError, ValueError):
                return None
            kinds.append("text" if plain else "json")
        else:
            return None
    return arrays, kinds


def _json_exact(v: Any, depth: int = 0) -> bool:
    """True when `v` (a cell of a column of objects) is plain JSON that pandas' JSONL writer keeps exactly: None,
    booleans, integers within int64, text, floats it writes without loss, and lists / dicts of those."""
    if v is None or isinstance(v, (bool, str)):
        return True
    if type(v) is int:
        return abs(v) <= 2**63 - 1
    if type(v) is float:
        if not math.isfinite(v):
            return False
        m = abs(v)
        return m < 1e15 and (m >= 10 or round(v, 15) == v) and (m == 0 or m >= _TINY)
    if depth > 20:
        return False
    if type(v) is list:
        return all(_json_exact(x, depth + 1) for x in v)
    if type(v) is dict:
        return all(isinstance(k, str) and _json_exact(x, depth + 1) for k, x in v.items())
    return False


def _from_columnar(arrays: Any, kinds: list[str], columns: list[str], rows: int) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for i, (col, kind) in enumerate(zip(columns, kinds)):
        a = arrays[f"c{i}"]
        if kind == "time":
            data[col] = pd.Series(a.view("datetime64[us]")).dt.tz_localize("UTC")
        elif kind == "Int64":
            data[col] = pd.Series(pd.arrays.IntegerArray(a.astype(np.int64), arrays[f"m{i}"].astype(bool)))
        elif kind == "text":
            data[col] = pd.Series(json.loads(bytes(a).decode("utf-8")), dtype=None)
        elif kind == "json":
            values = json.loads(bytes(a).decode("utf-8"))
            if all(v is None or type(v) in (list, dict) for v in values):
                data[col] = pd.Series(values, dtype=object)
            else:
                data[col] = frame_from_records([{col: v} for v in values], columns=[col])[col]
        else:
            data[col] = pd.Series(a)
        if len(data[col]) != rows:
            raise ValueError("column length differs")
    frame = pd.DataFrame(data, columns=columns)
    if len(frame) != rows:
        raise ValueError("row count differs")
    return frame


_SAME_KEYS = ("kind", "rows", "columns", "time_columns", "roles", "attrs")


def _same_table(previous: dict[str, Any], meta: dict[str, Any]) -> bool:
    """True when the shape, kind and saved roles of a new write match the handle's current meta."""
    return all(previous.get(k) == meta.get(k) for k in _SAME_KEYS)


def _same_file(new: Path, old: Path) -> bool:
    """Byte-for-byte equal files (read in chunks; filecmp is not used: its cache keys on size and mtime)."""
    try:
        if not old.is_file() or os.path.getsize(new) != os.path.getsize(old):
            return False
        with open(new, "rb") as a, open(old, "rb") as b:
            while True:
                x, y = a.read(1 << 20), b.read(1 << 20)
                if x != y:
                    return False
                if not x:
                    return True
    except OSError:
        return False


def _same_frame(old: pd.DataFrame, new: pd.DataFrame) -> bool:
    try:
        return (
            old.shape == new.shape
            and [str(c) for c in old.columns] == [str(c) for c in new.columns]
            and [str(t) for t in old.dtypes] == [str(t) for t in new.dtypes]
            and bool(old.equals(new))
        )
    except Exception:  # noqa: BLE001
        return False


class Store:
    def __init__(self, root: Path | None = None, persist: bool = True) -> None:
        self.root = root
        self.persist = persist and root is not None
        self._frames: OrderedDict[str, pd.DataFrame] = OrderedDict()
        self._sizes: dict[str, int] = {}
        self._meta: dict[str, dict[str, Any]] = {}
        self._stamp: dict[str, tuple[int, int, int] | None] = {}
        self._mstamp: dict[str, tuple[int, int, int] | None] = {}
        self._dropped: dict[str, int] = {}
        self._lock = threading.RLock()
        self._held = threading.local()
        if self.persist:
            assert self.root is not None
            self.root.mkdir(parents=True, exist_ok=True)
            self._rescan()

    @staticmethod
    def check_name(name: str) -> str:
        name = handle_name(name)
        if not _NAME.match(name):
            raise ToolFail(
                f"invalid handle name '{name}'",
                hint="Use 1-64 characters from letters, digits, '_', '-' and '.', starting with a letter or digit.",
            )
        return name

    def _auto_name(self, prefix: str) -> str:
        prefix = re.sub(r"[^A-Za-z0-9_]", "_", prefix) or "data"
        i = 1
        while self.has(f"{prefix}_{i}"):
            i += 1
        return f"{prefix}_{i}"

    def workspace_dir(self) -> Path | None:
        """The folder holding the handle files, or None for a memory-only workspace."""
        return self.root if self.persist else None

    def _files(self, handle: str) -> tuple[Path, Path]:
        assert self.root is not None
        return self.root / f"{handle}.jsonl", self.root / f"{handle}.meta.json"

    @contextlib.contextmanager
    def _flock(self, handle: str, exclusive: bool) -> Iterator[None]:
        """Cross-process advisory lock on one handle (re-entrant within a thread; no-op in memory)."""
        if not self.persist or _fcntl is None:
            yield
            return
        held: dict[str, list[Any]] = getattr(self._held, "locks", None) or {}
        self._held.locks = held
        entry = held.get(handle)
        if entry is not None and (entry[1] or not exclusive):
            entry[2] += 1
            try:
                yield
            finally:
                entry[2] -= 1
            return
        assert self.root is not None
        folder = self.root / ".locks"
        folder.mkdir(exist_ok=True)
        fd = os.open(folder / f"{handle}.lock", os.O_RDWR | os.O_CREAT, 0o644)
        try:
            _fcntl.flock(fd, _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH)
            previous = entry
            held[handle] = [fd, exclusive, 1]
            try:
                yield
            finally:
                if previous is not None:
                    held[handle] = previous
                else:
                    held.pop(handle, None)
                    _fcntl.flock(fd, _fcntl.LOCK_UN)
        finally:
            os.close(fd)

    def _read_meta_file(self, handle: str) -> dict[str, Any] | None:
        _, meta_path = self._files(handle)
        try:
            meta = json.loads(meta_path.read_text())
        except (OSError, ValueError):
            return None
        return meta if isinstance(meta, dict) and meta.get("name") == handle else None

    def _sync_meta(self, handle: str) -> bool:
        """Persisted store: make the cached meta match the meta file. False (and forgotten) when it is gone."""
        _, meta_path = self._files(handle)
        stamp = _stamp(meta_path)
        if stamp is None:
            self._forget(handle)
            return False
        if handle not in self._meta or self._mstamp.get(handle) != stamp:
            meta = self._read_meta_file(handle)
            if meta is None:
                return handle in self._meta
            self._meta[handle] = meta
            self._mstamp[handle] = stamp
        return True

    def _forget(self, handle: str) -> None:
        self._frames.pop(handle, None)
        self._sizes.pop(handle, None)
        self._meta.pop(handle, None)
        self._stamp.pop(handle, None)
        self._mstamp.pop(handle, None)

    def _rescan(self) -> None:
        assert self.root is not None
        on_disk = set()
        for meta_path in sorted(self.root.glob("*.meta.json")):
            handle = meta_path.name[: -len(".meta.json")]
            if not _NAME.match(handle):
                continue
            on_disk.add(handle)
            stamp = _stamp(meta_path)
            if handle in self._meta and self._mstamp.get(handle) == stamp:
                continue
            meta = self._read_meta_file(handle)
            if meta is not None:
                self._meta[handle] = meta
                self._mstamp[handle] = stamp
        for handle in [h for h in self._meta if h not in on_disk]:
            self._forget(handle)

    def _write_fast(self, handle: str, frame: pd.DataFrame, meta: dict[str, Any], *, keep: bool) -> None:
        """Write (or remove) the columnar copy of a large handle and record it in `meta` (see FAST_BYTES).
        Call with the exclusive handle lock held, after the JSONL is in place and before the meta is written."""
        path, _ = self._files(handle)
        fast = _fast_path(path)
        meta.pop("columnar", None)
        if keep and fast.is_file():
            meta["columnar"] = fast.name
            return
        try:
            if self._save_columnar(fast, frame, int(meta["version"]), os.stat(path)):
                meta["columnar"] = fast.name
                return
        except Exception:  # noqa: BLE001
            pass
        try:
            fast.unlink(missing_ok=True)
        except OSError:
            pass

    def _save_columnar(self, fast: Path, frame: pd.DataFrame, version: int, st: os.stat_result) -> bool:
        """Write `frame` as the columnar copy of a JSONL whose stat is `st` (see FAST_BYTES); False when it is too
        small or holds values the copy cannot keep."""
        columns = [str(c) for c in frame.columns]
        parts = _columnar(frame) if st.st_size >= FAST_BYTES and len(set(columns)) == len(columns) else None
        if parts is None:
            return False
        arrays, kinds = parts
        info = {"version": int(version), "rows": int(len(frame)), "columns": columns, "kinds": kinds,
                "jsonl": [int(st.st_size), int(st.st_mtime_ns)]}
        arrays["__info__"] = _bytes_of(json.dumps(info))

        def write(target: Path) -> None:
            with open(target, "wb") as fh:
                np.savez(fh, **arrays)

        self._atomic_write(fast, write)
        return True

    def _load_fast(self, handle: str, meta: dict[str, Any]) -> pd.DataFrame | None:
        """The frame from the handle's columnar copy, or None when there is none or it does not match the JSONL."""
        name = meta.get("columnar")
        path, _ = self._files(handle)
        fast = _fast_path(path)
        if name is not None and (not isinstance(name, str) or path.with_name(name) != fast):
            return None
        if not fast.is_file():
            return None
        try:
            st = os.stat(path)
            with np.load(fast, allow_pickle=False) as arrays:
                info = json.loads(bytes(arrays["__info__"]).decode("utf-8"))
                columns = [str(c) for c in (meta.get("columns") or [])]
                if (
                    int(info.get("version", -1)) != int(meta.get("version") or 0)
                    or list(info.get("jsonl") or []) != [int(st.st_size), int(st.st_mtime_ns)]
                    or list(info.get("columns") or []) != columns
                ):
                    return None
                return _from_columnar(arrays, list(info["kinds"]), columns, int(info["rows"]))
        except Exception:  # noqa: BLE001
            return None

    @staticmethod
    def _atomic_write(path: Path, writer: Callable[[Path], None]) -> None:
        tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}")
        try:
            writer(tmp)
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    def _cache(self, handle: str, frame: pd.DataFrame) -> None:
        self._frames[handle] = frame
        self._frames.move_to_end(handle)
        self._sizes[handle] = _frame_bytes(frame)
        self._evict(keep=handle)

    def _evict(self, keep: str) -> None:
        """Drop least recently used frames above PONDER_CACHE_MB (persisted stores only; they reload
        from disk). Frames read or written by the running tool call are never dropped."""
        if not self.persist:
            return
        budget = _cache_bytes()
        total = sum(self._sizes.values())
        if total <= budget:
            return
        busy = set(call_reads()) | {keep}
        dropped = False
        for handle in list(self._frames):
            if total <= budget:
                break
            if handle in busy:
                continue
            total -= self._sizes.pop(handle, 0)
            self._frames.pop(handle, None)
            self._stamp.pop(handle, None)
            dropped = True
        if dropped:
            _trim()

    def _disk_meta(self, handle: str) -> dict[str, Any] | None:
        """The current meta of `handle` (from disk when persisted; call under the handle lock)."""
        if self.persist:
            return self._read_meta_file(handle)
        return self._meta.get(handle)

    def _tomb_path(self, handle: str) -> Path:
        assert self.root is not None
        return self.root / ".locks" / f"{handle}.lock"

    def _dropped_version(self, handle: str) -> int:
        """The last version of a dropped handle (kept so a re-created handle never reuses a version number)."""
        if not self.persist:
            return int(self._dropped.get(handle, 0))
        try:
            text = self._tomb_path(handle).read_text().strip()
            return int(text) if text.isdigit() else 0
        except (OSError, ValueError):
            return 0

    def _write(
        self, df: pd.DataFrame, handle: str, *, kind: str, note: str, derived: dict[str, int], check_others: bool = True
    ) -> str:
        """Write `df` as `handle`; the caller holds self._lock and the exclusive handle lock.

        `check_others=False` (update(), which merged the latest rows) skips the 'changed by another
        client' warning that a plain overwrite gives.
        """
        frame = df.reset_index(drop=True)
        if not exact_numbers():
            frame = round_computed(frame)
        attrs = _kept_attrs(df, frame.columns)
        frame.attrs = dict(attrs)
        previous = self._disk_meta(handle)
        old_version = int((previous or {}).get("version") or 0) if previous is not None else self._dropped_version(handle)
        known = known_version(handle)
        if check_others and previous is not None and known is not None and old_version > known:
            warn(f"'{handle}' was changed by another client while this call ran; it has been overwritten")
        outputs = call_outputs()
        meta = {
            "name": handle,
            "kind": kind,
            "note": note,
            "rows": int(len(frame)),
            "columns": [str(c) for c in frame.columns],
            "time_columns": [str(c) for c in frame.columns if _is_time(frame[c])],
            "roles": dict(attrs.get("roles") or {}),
            "attrs": {k: v for k, v in attrs.items() if k != "roles"},
            "version": old_version + 1,
            "saved_at": _now(),
            "derived_from": {k: int(max(int(v), known_version(k) or 0)) for k, v in derived.items() if k != handle and k not in outputs},
        }
        if self.persist:
            path, meta_path = self._files(handle)
            tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
            try:
                try:
                    _to_jsonl(frame, tmp)
                except UnicodeEncodeError:
                    frame = frame.map(lambda v: v.encode("utf-8", "replace").decode("utf-8") if isinstance(v, str) else v)
                    frame.attrs = dict(attrs)
                    _to_jsonl(frame, tmp)
                same = previous is not None and _same_table(previous, meta) and _same_file(tmp, path)
                if same:
                    tmp.unlink()
                    meta["version"] = old_version
                else:
                    os.replace(tmp, path)
            except BaseException:
                try:
                    tmp.unlink()
                except OSError:
                    pass
                raise
            self._write_fast(handle, frame, meta, keep=same and bool((previous or {}).get("columnar")))
            self._atomic_write(meta_path, lambda target: target.write_text(json.dumps(meta)))
            self._stamp[handle] = _stamp(path)
            self._mstamp[handle] = _stamp(meta_path)
        else:
            old = self._frames.get(handle)
            if previous is not None and old is not None and _same_table(previous, meta) and _same_frame(old, frame):
                meta["version"] = old_version
        version = int(meta["version"])
        self._meta[handle] = meta
        self._cache(handle, frame)
        note_write(handle, version)
        return handle

    def put(
        self,
        df: pd.DataFrame,
        name: str | None = None,
        *,
        prefix: str = "data",
        kind: str = "records",
        note: str = "",
    ) -> str:
        """Save a table and return its handle. An explicit `name` overwrites; otherwise `<prefix>_<n>` is allocated.

        A role map in `df.attrs["roles"]` and a lexicon name in `df.attrs["lexicon"]` are kept with the
        handle and restored on load. `derived_from` records the handles this tool call has read.
        """
        with self._lock:
            if name:
                handle = self.check_name(name)
                with self._flock(handle, exclusive=True):
                    return self._write(df, handle, kind=kind, note=note, derived=call_reads())
            prefix = re.sub(r"[^A-Za-z0-9_]", "_", prefix) or "data"
            handle = self._auto_name(prefix)
            i = int(handle.rsplit("_", 1)[1])
            while True:
                with self._flock(handle, exclusive=True):
                    if self._disk_meta(handle) is None:
                        return self._write(df, handle, kind=kind, note=note, derived=call_reads())
                i += 1
                handle = f"{prefix}_{i}"

    def update(
        self,
        name: str,
        fn: Callable[[pd.DataFrame], pd.DataFrame],
        *,
        kind: str = "records",
        note: str = "",
        create: bool = True,
    ) -> str:
        """Read-modify-write one handle safely against other clients; returns the handle.

        Under the exclusive lock the handle is reloaded fresh from disk (an empty DataFrame when it is
        missing and `create` is true), `fn(current)` builds the new table (an exception from `fn`
        aborts and nothing is written; `fn` must not modify `current` in place), and the result is
        written as put() writes it. `derived_from` keeps the previous lineage plus this call's reads.
        """
        with self._lock:
            handle = self.check_name(name)
            with self._flock(handle, exclusive=True):
                previous = self._disk_meta(handle)
                if previous is None:
                    if not create:
                        raise ToolFail(f"no handle named '{handle}'", hint=self._missing_hint(handle))
                    current = pd.DataFrame()
                elif self.persist:
                    self._meta[handle] = previous
                    current = self._load(handle)
                else:
                    current = self._frames[handle].copy(deep=False)
                    current.attrs = dict(self._frames[handle].attrs)
                if previous is not None:
                    note_read(handle, int(previous.get("version") or 0))
                kept = dict(current.attrs)
                new = fn(current)
                if not isinstance(new, pd.DataFrame):
                    raise ToolFail(
                        f"updating '{handle}' produced {type(new).__name__}, not a table",
                        hint="This is a defect in the tool: its update function must return a DataFrame. Report it.",
                    )
                if any(new.attrs.get(k) is None and kept.get(k) for k in KEPT_ATTRS):
                    new = new.copy(deep=False)
                    for key in KEPT_ATTRS:
                        if new.attrs.get(key) is None and kept.get(key):
                            new.attrs[key] = kept[key]
                derived = dict((previous or {}).get("derived_from") or {})
                derived.update(call_reads())
                return self._write(new, handle, kind=kind, note=note, derived=derived, check_others=False)

    def has(self, name: str) -> bool:
        handle = handle_name(name)
        if not _NAME.match(handle):
            return False
        with self._lock:
            if not self.persist:
                return handle in self._meta
            return self._sync_meta(handle)

    def version(self, name: str) -> int:
        """The handle's write counter (1 after the first write); 0 when unknown or written before versions existed."""
        handle = handle_name(name)
        if not self.has(handle):
            return 0
        return int(self._meta[handle].get("version") or 0)

    def get(self, name: str) -> pd.DataFrame:
        handle = handle_name(name)
        with self._lock:
            if not self.persist:
                if handle in self._frames:
                    note_read(handle, int(self._meta[handle].get("version") or 0))
                    return self._frames[handle]
            elif _NAME.match(handle):
                path, _ = self._files(handle)
                current = _stamp(path)
                if handle in self._frames and handle in self._meta and current is not None and current == self._stamp.get(handle):
                    self._frames.move_to_end(handle)
                    note_read(handle, int(self._meta[handle].get("version") or 0))
                    return self._frames[handle]
                with self._flock(handle, exclusive=False):
                    if self._sync_meta(handle):
                        stamp = _stamp(path)
                        frame = self._load(handle)
                        self._stamp[handle] = stamp
                        self._cache(handle, frame)
                        note_read(handle, int(self._meta[handle].get("version") or 0))
                        return frame
        raise ToolFail(f"no handle named '{handle}'", hint=self._missing_hint(handle))

    def _missing_hint(self, handle: str) -> str:
        text = self.suggest(handle)
        return text if text.endswith("create one with load_data.") else f"{text} Create one with load_data."

    def _load(self, handle: str) -> pd.DataFrame:
        """Rows of `handle` read from disk (call with the handle lock held and the meta synced)."""
        path, _ = self._files(handle)
        meta = self._meta[handle]
        columns = meta.get("columns") or None
        frame = self._load_fast(handle, meta)
        if frame is None:
            try:
                before = os.stat(path)
            except OSError:
                before = None
            rows: list[Any] = []
            try:
                raw = path.read_text()
            except FileNotFoundError:
                raw = ""
            lines = [line for line in raw.splitlines() if line.strip()]
            del raw
            if lines:
                rows = json.loads("[" + ",".join(lines) + "]")
            del lines
            frame = frame_from_records(rows, columns=columns)
            del rows
            try:
                big = path.stat().st_size >= _TRIM_BYTES
            except OSError:
                big = False
            if big:
                _trim()
            for col in meta.get("time_columns", []):
                if col in frame.columns:
                    frame[col] = pd.to_datetime(frame[col], utc=True, errors="coerce")
            if before is not None and before.st_size >= FAST_BYTES:
                try:
                    if _stamp(path) == (before.st_ino, before.st_mtime_ns, before.st_size):
                        self._save_columnar(_fast_path(path), frame, int(meta.get("version") or 0), before)
                except Exception:  # noqa: BLE001
                    pass
        attrs: dict[str, Any] = {}
        if meta.get("roles"):
            attrs["roles"] = dict(meta["roles"])
        for key in KEPT_ATTRS:
            value = (meta.get("attrs") or {}).get(key)
            if key != "roles" and value:
                attrs[key] = value
        frame.attrs = attrs
        return frame

    def meta(self, name: str) -> dict[str, Any]:
        handle = handle_name(name)
        if not self.has(handle):
            raise ToolFail(f"no handle named '{handle}'", hint=self._missing_hint(handle))
        return dict(self._meta[handle])

    def names(self) -> list[str]:
        with self._lock:
            if self.persist:
                self._rescan()
            return sorted(self._meta)

    def list(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {"handle": m["name"], "kind": m["kind"], "rows": m["rows"], "cols": len(m["columns"]), "note": m["note"]}
                for m in (self._meta[n] for n in self.names())
            ]

    def suggest(self, name: str, n: int = 5) -> str:
        """A short hint naming the handles closest to `name` (about 600 characters at most)."""
        names = self.names()
        if not names:
            return "Existing handles: none yet; create one with load_data."
        target = handle_name(str(name))[:64]
        close = difflib.get_close_matches(target, names, n=max(1, int(n)), cutoff=0.4)
        if not close and target:
            low = target.lower()
            close = [h for h in names if h.lower().startswith(low)][: max(1, int(n))]
            close = close or [h for h in names if low in h.lower()][: max(1, int(n))]
        if close:
            head = f"Existing handles closest to '{target}': "
            shown = close
        else:
            head = "Existing handles: "
            shown = names[:10]
        parts: list[str] = []
        used = len(head)
        for item in shown:
            item = item[:64]
            if used + len(item) + 2 > _SUGGEST_CHARS - 60:
                break
            parts.append(item)
            used += len(item) + 2
        left = len(names) - len(parts)
        if close:
            tail = f" ({len(names)} in all; list them with list_data)."
        elif left > 0:
            tail = f" (+{left} more; list them with list_data)."
        else:
            tail = " (list them with list_data)."
        return head + ", ".join(parts) + tail

    def path(self, name: str) -> str | None:
        """Absolute path of the handle's JSON Lines file, or None when the workspace is memory-only."""
        handle = handle_name(name)
        if not self.persist or self.root is None or not self.has(handle):
            return None
        return str((self.root / f"{handle}.jsonl").resolve())

    def drop(self, name: str) -> bool:
        handle = handle_name(name)
        if not _NAME.match(handle):
            return False
        with self._lock:
            if not self.persist:
                existed = handle in self._meta
                if existed:
                    self._dropped[handle] = int(self._meta[handle].get("version") or 0)
                self._forget(handle)
                return existed
            with self._flock(handle, exclusive=True):
                path, meta_path = self._files(handle)
                existed = meta_path.exists() or handle in self._meta
                last = int((self._read_meta_file(handle) or self._meta.get(handle) or {}).get("version") or 0)
                if last:
                    try:
                        self._tomb_path(handle).write_text(str(last))
                    except OSError:
                        pass
                self._forget(handle)
                for target in (meta_path, path, _fast_path(path)):
                    target.unlink(missing_ok=True)
                return existed


_store: Store | None = None
_store_lock = threading.Lock()


def get_store() -> Store:
    """The process-wide workspace, created on first use from the environment."""
    global _store
    if _store is None:
        with _store_lock:
            if _store is None:
                root = Path(os.environ.get("PONDER_HOME", "~/.ponder")).expanduser()
                persist = os.environ.get("PONDER_PERSIST", "1").strip() not in ("0", "false", "no")
                _store = Store(root if persist else None, persist=persist)
    return _store


def reset_store(store: Store | None = None) -> None:
    """Replace the workspace (tests use an in-memory one)."""
    global _store
    with _store_lock:
        _store = store
