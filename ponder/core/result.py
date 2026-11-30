"""Result envelope shared by every tool.

A tool function returns `ok(summary, **payload)`: a small dict whose first two
keys are always `ok` and a one-line `summary` a downstream agent can act on
without reading the rest. Anything a caller can fix raises `ToolFail(error, hint)`.
"""

from __future__ import annotations

import contextvars
import datetime as _dt
import functools
import inspect
import json
import math
import re
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence, TypeVar

import numpy as np
import pandas as pd
import torch

from . import device

F = TypeVar("F", bound=Callable[..., Any])


class ToolFail(Exception):
    """A failure the caller can correct. `hint` says exactly what to change in the call."""

    def __init__(self, error: str, hint: str | None = None, **extra: Any) -> None:
        super().__init__(error)
        self.error = error
        self.hint = hint
        self.extra = extra

    def payload(self) -> dict[str, Any]:
        out: dict[str, Any] = {"ok": False, "error": self.error}
        if self.hint:
            out["hint"] = self.hint
        out.update(self.extra)
        return out


def sig(x: Any, n: int = 4) -> float | int | None:
    """Round to `n` significant digits. None for missing, NaN or infinite. Integral values come back as int."""
    if x is None:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    if f == 0:
        return 0
    r = float(f"{f:.{n}g}")
    if r == int(r) and abs(r) < 1e15:
        return int(r)
    return r


def pct(x: Any, n: int = 1) -> float | int | None:
    """A fraction as a percentage rounded to `n` decimals (0.1234 -> 12.3)."""
    if x is None:
        return None
    try:
        f = float(x) * 100.0
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    r = round(f, n)
    return int(r) if r == int(r) else r


def iso(ts: Any, exact: bool = False) -> str | None:
    """A timestamp as compact UTC ISO-8601 with a trailing Z: '2026-11-13T14:00:00Z' (seconds precision).

    exact=True keeps a fraction of a second when there is one, in milliseconds, microseconds or nanoseconds as
    needed ('2026-11-13T14:00:00.250Z'), so two events 500 ms apart never read as one; clean() shows every
    time in a result this way. The default stays at whole seconds: core.signing signs that text, and summaries
    read it. Written field by field, not with strftime, so every year pandas holds comes out with four digits
    (year 1 is '0001') and a year the standard library cannot format (10000) does not crash.
    """
    if ts is None:
        return None
    try:
        t = pd.Timestamp(ts)
    except (TypeError, ValueError, OverflowError):
        return None
    if t is pd.NaT:
        return None
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    text = f"{t.year:04d}-{t.month:02d}-{t.day:02d}T{t.hour:02d}:{t.minute:02d}:{t.second:02d}"
    ns = int(t.microsecond) * 1000 + int(getattr(t, "nanosecond", 0) or 0)
    if ns and exact:
        digits = f"{ns:09d}"
        text += "." + (digits[:3] if ns % 1_000_000 == 0 else digits[:6] if ns % 1000 == 0 else digits)
    return text + "Z"


_EXACT_INT = 2**53


class Shown(float):
    """A number a tool has already rounded for display (a row cell): core.result.clean, which rounds every other
    float in a result to 6 significant digits on the way to the client, sends it as it is."""

    __exact__ = True


ROW_DIGITS = 10


def row_value(v: Any, digits: int = ROW_DIGITS) -> Any:
    """A cell of a table row ready for a result: real numbers at `digits` significant digits (kept by clean),
    whole numbers exact; anything else unchanged (clean handles it)."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (float, np.floating)):
        return v
    f = float(v)
    if not math.isfinite(f):
        return None
    if f.is_integer() and abs(f) <= _EXACT_INT:
        return int(f)
    return Shown(float(f"{f:.{int(digits)}g}"))


def clean(obj: Any, digits: int = 6) -> Any:
    """Make `obj` JSON-ready and small.

    numpy/torch/pandas values become plain Python, floats are rounded to
    `digits` significant figures (a whole number up to 2**53 is kept exact), NaN/inf/NaT become None,
    timestamps become ISO strings (with their fraction of a second, when they have one), and None values are
    dropped from dicts.

    A float whose type sets `__exact__ = True` (a number a tool has already rounded for display, such as
    query_data's page cells) goes out as float(obj), unrounded; non-finite still becomes None.
    """
    if obj is None or isinstance(obj, (bool, str)):
        return obj
    if isinstance(obj, (int, np.integer)) and not isinstance(obj, (bool, np.bool_)):
        return int(obj)
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, (float, np.floating)):
        f = float(obj)
        if getattr(type(obj), "__exact__", False) is True:
            return f if math.isfinite(f) else None
        if math.isfinite(f) and f.is_integer() and abs(f) <= _EXACT_INT:
            return int(f)
        return sig(obj, digits)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            cv = clean(v, digits)
            if cv is not None:
                out[str(k)] = cv
        return out
    if isinstance(obj, (list, tuple)):
        return [clean(v, digits) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return [clean(v, digits) for v in sorted(obj, key=str)]
    if isinstance(obj, torch.Tensor):
        return clean(obj.detach().cpu().tolist(), digits)
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist(), digits)
    if isinstance(obj, (pd.Timestamp, _dt.datetime, np.datetime64)):
        return iso(obj, exact=True)
    if isinstance(obj, _dt.date):
        return obj.isoformat()
    if isinstance(obj, (pd.Timedelta, _dt.timedelta, np.timedelta64)):
        td = pd.Timedelta(obj)
        return None if td is pd.NaT else sig(td.total_seconds(), digits)
    if isinstance(obj, pd.Series):
        return clean(obj.tolist(), digits)
    if isinstance(obj, pd.DataFrame):
        return clean(obj.to_dict("records"), digits)
    try:
        if pd.isna(obj):
            return None
    except (TypeError, ValueError):
        pass
    return str(obj)


def dumps(obj: Any) -> str:
    """Compact JSON text: no whitespace, non-ASCII kept as-is."""
    return json.dumps(clean(obj), separators=(",", ":"), ensure_ascii=False)


def ok(summary: str, **payload: Any) -> dict[str, Any]:
    """Build a success result. Keys whose value is None are dropped; `more=0` is dropped."""
    out: dict[str, Any] = {"ok": True, "summary": summary}
    for key, value in payload.items():
        if value is None:
            continue
        if key == "more" and not value:
            continue
        out[key] = value
    return out


def cap(items: list[Any], limit: int) -> tuple[list[Any], int]:
    """First `limit` items and the count left out. Report the count as `more=` so truncation is never silent."""
    limit = max(0, int(limit))
    return items[:limit], max(0, len(items) - limit)


_BARE_NUMBER = re.compile(r"^[~<>≈+\-−]?[\d.,%]+[%x]?$")


def _cut_words(text: str, width: int) -> str:
    """`text` cut to at most `width` characters, with a trailing ellipsis.

    Whole ', '-separated items are kept first ('853 texts: 310 damage, 259 hazard, 125 outage' -> '853 texts:
    310 damage…', never '... 259…'). When even the first item does not fit, the cut is at a word boundary, and
    a bare number left at the end (its label cut off) is dropped too.
    """
    s = re.sub(r"\s+", " ", text).strip()
    if len(s) <= width:
        return s
    items = split_top(s, ", ")
    if len(items) > 1 and len(items[0].rstrip(" ,;:")) + 1 <= width:
        kept = items[0]
        for item in items[1:]:
            candidate = f"{kept}, {item}"
            if len(candidate.rstrip(" ,;:")) + 1 > width:
                break
            kept = candidate
        return kept.rstrip(" ,;:") + "…"
    cut = s.rfind(" ", 0, width - 1)
    head = s[: cut if cut > width // 2 else width - 1].rstrip()
    words = head.split(" ")
    while len(words) > 1 and _BARE_NUMBER.match(words[-1].rstrip(" ,;:")):
        words.pop()
    head = " ".join(words).rstrip(" ,;:")
    depth, opened = 0, -1
    for i, ch in enumerate(head):
        if ch in _OPEN:
            if depth == 0:
                opened = i
            depth += 1
        elif ch in _CLOSE and depth:
            depth -= 1
    if depth and opened > width // 3:
        head = head[:opened].rstrip(" ,;:")
    return head + "…"


def fit_summary(head: str, clauses: Sequence[str] = (), limit: int = 160, sep: str = "; ") -> str:
    """A summary line of at most `limit` characters that never cuts inside a clause.

    The head comes first (cut at a word boundary with an ellipsis only when it alone is too long),
    then whole clauses in order while they fit. At the first clause that does not fit the line
    stops and ends with `sep + '+N more'` (N clauses left out); when that marker does not fit,
    trailing clauses are given up to make room for it (the head is always kept). Empty clauses
    are skipped.

        fit_summary('A: 20 of 20 ok', ['reports in 853', 'distinct incidents 213', 'x' * 150])
        == 'A: 20 of 20 ok; reports in 853; distinct incidents 213; +1 more'
    """
    limit = max(1, int(limit))
    out = str(head or "").strip()
    if len(out) > limit:
        return _cut_words(out, limit)
    if isinstance(clauses, str):
        clauses = [clauses]
    items = [str(c).strip() for c in clauses if c is not None and str(c).strip()]
    kept: list[str] = []
    for clause in items:
        candidate = sep.join(([out] if out else []) + kept + [clause])
        if len(candidate) > limit:
            break
        kept.append(clause)
    if len(kept) == len(items):
        return sep.join(([out] if out else []) + kept)
    head = [out] if out else []
    for n in range(len(kept), -1, -1):
        line = sep.join(head + kept[:n] + [f"+{len(items) - n} more"])
        if len(line) <= limit:
            return line
    return sep.join(head + kept)


_OPEN, _CLOSE = "([{", ")]}"


def split_top(text: str, sep: str = "; ") -> list[str]:
    """`text` split on `sep` only where no bracket is open: 'a (1; 2); b' -> ['a (1; 2)', 'b'].

    An unbalanced closing bracket is ignored (depth never goes below 0), so a stray ')' cannot hide a later split.
    """
    text = str(text or "")
    if not sep:
        return [text]
    parts: list[str] = []
    depth, start, i = 0, 0, 0
    while i < len(text):
        ch = text[i]
        if ch in _OPEN:
            depth += 1
        elif ch in _CLOSE:
            depth = max(0, depth - 1)
        elif depth == 0 and text.startswith(sep, i):
            parts.append(text[start:i])
            i += len(sep)
            start = i
            continue
        i += 1
    parts.append(text[start:])
    return parts


def refit(text: str, limit: int = 160) -> str:
    """`text` split on '; ' (never inside brackets) into a head and clauses, then fitted with fit_summary.

        refit('recall 0.75 (65 of 87; 22 undecided); x', 40) keeps '(65 of 87; 22 undecided)' whole or drops it whole.
    """
    parts = split_top(text, "; ")
    return fit_summary(parts[0], parts[1:], limit=limit)


OUTPUT_PARAMS = frozenset({"save_as", "name", "append_to", "out_path", "export_to", "registry"})
_HANDLE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


def _handle_name(text: str) -> str:
    """Same rule as core.store.handle_name (kept here: store imports this module)."""
    text = text.strip()
    if text.startswith("ds:"):
        text = text[3:]
    return text.lstrip("@")


@dataclass
class CallContext:
    """What one running @tool call has seen and done.

    inputs    handle-shaped strings passed to the call (not through an output parameter)
    warnings  warnings raised by core helpers during the call; merged into the ok result
    reads     {handle: version} of every stored handle read (first version seen wins)
    writes    store writes made by the call (and by the tool calls nested inside it)
    own       {handle: version} last written by the call (or nested calls)
    tool      name of the tool function running
    outputs   handle names passed to append_to: tables the call appends to, never sources of its other outputs
    private   names and values read from a file the caller pointed a pack argument at: never echoed (see redact)
    """

    inputs: set[str] = field(default_factory=set)
    warnings: list[str] = field(default_factory=list)
    reads: dict[str, int] = field(default_factory=dict)
    writes: int = 0
    own: dict[str, int] = field(default_factory=dict)
    tool: str = ""
    outputs: set[str] = field(default_factory=set)
    private: set[str] = field(default_factory=set)


_CALL: contextvars.ContextVar[CallContext | None] = contextvars.ContextVar("ponder_call", default=None)


def current_call() -> CallContext | None:
    """The innermost running tool call, or None outside one."""
    return _CALL.get()


def warn(message: str) -> None:
    """Add a warning to the innermost running tool call (once; order kept). Ignored outside a call."""
    ctx = _CALL.get()
    if ctx is None or not message:
        return
    message = str(message)
    if message not in ctx.warnings:
        ctx.warnings.append(message)


PRIVATE_MIN = 4
PRIVATE_MAX = 2000


def note_private(values: Any) -> None:
    """Remember strings the running call read from a caller's file (keys and values of a pack read by path) so that
    no error or warning repeats them (for example an 'api_key' value in a config file passed as a pack). Numbers of
    5 or more digits count as strings. Ignored outside a call."""
    ctx = _CALL.get()
    if ctx is None:
        return
    for v in values:
        if len(ctx.private) >= PRIVATE_MAX:
            break
        if isinstance(v, bool) or v is None:
            continue
        text = str(v).strip()
        if isinstance(v, (int, float)) and len(re.sub(r"\D", "", text)) < 5:
            continue
        if len(text) >= PRIVATE_MIN:
            ctx.private.add(text)


REDACTED = "<from your file>"


def redact(text: Any, private: set[str] | frozenset[str] | None = None) -> Any:
    """`text` with every remembered private string (note_private) replaced by '<from your file>' where it stands as
    a whole token (not inside a longer word); longest first, so a value that contains a shorter one is hidden whole.
    Non-strings come back unchanged."""
    if not isinstance(text, str):
        return text
    if private is None:
        ctx = _CALL.get()
        private = ctx.private if ctx is not None else set()
    if not private:
        return text
    for item in sorted(private, key=len, reverse=True):
        if item in text:
            text = re.sub(r"(?<![A-Za-z0-9_])" + re.escape(item) + r"(?![A-Za-z0-9_])", REDACTED, text)
    return text


def _redact_fail(exc: ToolFail, private: set[str]) -> None:
    if not private:
        return
    error, hint = redact(exc.error, private), redact(exc.hint, private)
    if error != exc.error or hint != exc.hint:
        exc.error = error
        exc.hint = (hint or "") + (" " if hint else "") + (
            "Names and values from the pack file are not repeated here; pass the pack inline to see them."
        )
        exc.args = (error,)
    for key, value in list(exc.extra.items()):
        exc.extra[key] = redact(value, private) if isinstance(value, str) else value


def call_inputs() -> frozenset[str]:
    """Handle names passed to the innermost call as a value (or a list item) of a non-output parameter."""
    ctx = _CALL.get()
    return frozenset(ctx.inputs) if ctx is not None else frozenset()


def note_read(handle: str, version: int) -> None:
    """Record that the running call read `handle` at `version` (the first version seen is kept)."""
    ctx = _CALL.get()
    if ctx is not None and handle not in ctx.reads:
        ctx.reads[handle] = int(version or 0)


def call_reads() -> dict[str, int]:
    """{handle: version} read by the innermost call so far (a copy)."""
    ctx = _CALL.get()
    return dict(ctx.reads) if ctx is not None else {}


def call_outputs() -> frozenset[str]:
    """Handles the innermost call was told to append to (append_to). Such a table is one of the call's outputs,
    not a source of its other outputs, so it is left out of their lineage."""
    ctx = _CALL.get()
    return frozenset(ctx.outputs) if ctx is not None else frozenset()


EXACT_TOOLS = frozenset({"load_data", "query_data"})


def exact_numbers() -> bool:
    """True when the running call saves numbers as given (load_data, query_data, or no tool call at all);
    False inside an analysis tool, whose computed numbers core.store saves at a fixed precision."""
    ctx = _CALL.get()
    return ctx is None or not ctx.tool or ctx.tool in EXACT_TOOLS


def note_write(handle: str | None = None, version: int | None = None) -> None:
    """Record a store write by the running call (and, when given, the version it wrote for `handle`)."""
    ctx = _CALL.get()
    if ctx is None:
        return
    ctx.writes += 1
    if handle is not None and version is not None:
        ctx.own[handle] = int(version)


def call_writes() -> int:
    """Store writes made by the innermost call so far."""
    ctx = _CALL.get()
    return ctx.writes if ctx is not None else 0


def known_version(handle: str) -> int | None:
    """The newest version of `handle` this call has seen: max(first read, its own last write); None when neither."""
    ctx = _CALL.get()
    if ctx is None:
        return None
    seen = [v for v in (ctx.reads.get(handle), ctx.own.get(handle)) if v is not None]
    return max(seen) if seen else None


def _inputs(signature: inspect.Signature | None, args: tuple, kwargs: dict) -> set[str]:
    if signature is None:
        return set()
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return set()
    out: set[str] = set()

    def take(value: Any) -> None:
        if isinstance(value, str) and len(value) <= 70:
            name = _handle_name(value)
            if _HANDLE.match(name):
                out.add(name)

    for pname, value in bound.arguments.items():
        if pname in OUTPUT_PARAMS:
            continue
        param = signature.parameters.get(pname)
        if param is not None and param.kind is inspect.Parameter.VAR_KEYWORD and isinstance(value, dict):
            for key, inner in value.items():
                if key not in OUTPUT_PARAMS:
                    take(inner)
                    if isinstance(inner, (list, tuple)):
                        for item in inner:
                            take(item)
            continue
        take(value)
        if isinstance(value, (list, tuple)):
            for item in value:
                take(item)
    return out


WRITE_PARAMS = frozenset({"append_to"})


def _outputs(signature: inspect.Signature | None, args: tuple, kwargs: dict) -> set[str]:
    if signature is None:
        return set()
    try:
        bound = signature.bind_partial(*args, **kwargs)
    except TypeError:
        return set()
    out: set[str] = set()
    for pname, value in bound.arguments.items():
        if pname in WRITE_PARAMS and isinstance(value, str) and len(value) <= 70:
            name = _handle_name(value)
            if _HANDLE.match(name):
                out.add(name)
    return out


def _merge_warnings(out: dict[str, Any], extra: list[str]) -> None:
    if not extra:
        return
    have = out.get("warnings")
    if have is None:
        have = []
    elif not isinstance(have, list):
        have = [have]
    out["warnings"] = have + [w for w in extra if w not in have]


def _oom_fail(wrote: bool, exc: BaseException) -> ToolFail:
    hint = device.OOM_HINT + (" Part of the result may already be saved; call again." if wrote else "")
    fail = ToolFail("GPU ran out of memory", hint=hint)
    fail.__cause__ = exc
    return fail


REFUSE_REPAIRED = frozenset({"sign_message"})
_REPAIRED: contextvars.ContextVar[tuple[str, ...] | None] = contextvars.ContextVar("ponder_repaired", default=None)


def mark_repaired(arguments: Sequence[str]) -> contextvars.Token:
    """Mark the running request as repaired (the named arguments held a lone surrogate); returns a token for
    unmark_repaired."""
    return _REPAIRED.set(tuple(str(a) for a in arguments) or ("arguments",))


def unmark_repaired(token: contextvars.Token) -> None:
    _REPAIRED.reset(token)


def repaired_arguments() -> tuple[str, ...] | None:
    """Argument names of the running request that held a lone surrogate, or None."""
    return _REPAIRED.get()


def refuse_repaired(names: Sequence[str]) -> ToolFail:
    return ToolFail(
        f"{', '.join(names)} held half of a character (a lone surrogate, e.g. text cut mid-emoji); nothing was signed",
        hint="Send the text again with the whole character, or without it: a signature binds exactly the text you send.",
    )


def tool(fn: F) -> F:
    """Mark `fn` as an MCP tool and give it the shared call behaviour.

    The decorated function still returns a plain dict and still raises `ToolFail`, so tests call it
    directly. The decorator:
      - opens a fresh call context (see CallContext) so core helpers can record inputs, reads, writes
        and warnings; warnings are merged into the ok result's `warnings` list;
      - adds `ms` (elapsed milliseconds) and `device` (the compute device, when a kernel ran on it);
      - on a GPU memory failure (device.is_oom) retries once on device.fallback() when the attempt
        saved nothing and no device override is active, adding the warning 'ran on <dev>: GPU memory
        was full'; otherwise raises ToolFail('GPU ran out of memory') with a remedy.
    """
    try:
        signature: inspect.Signature | None = inspect.signature(fn)
    except (TypeError, ValueError):
        signature = None
    name = getattr(fn, "__name__", "") or ""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        repaired = _REPAIRED.get()
        if repaired and name in REFUSE_REPAIRED:
            raise refuse_repaired(repaired)
        parent = _CALL.get()
        ctx = CallContext(inputs=_inputs(signature, args, kwargs), tool=name, outputs=_outputs(signature, args, kwargs))
        dev_token = device.begin_call()
        started = time.perf_counter()
        retried_on: str | None = None
        token = _CALL.set(ctx)
        private = ctx.private
        try:
            try:
                out = fn(*args, **kwargs)
            except ToolFail as exc:
                _redact_fail(exc, private)
                raise
            except Exception as exc:
                if not device.is_oom(exc):
                    hidden = redact(str(exc), private)
                    if private and hidden != str(exc):
                        raise RuntimeError(hidden) from exc
                    raise
                device.empty_cache()
                wrote = ctx.writes > 0
                alt = device.fallback() if not wrote and not device.overridden() else None
                if alt is None:
                    if wrote and not device.overridden():
                        device.repick()
                    raise _oom_fail(wrote, exc) from exc
                _CALL.reset(token)
                ctx = CallContext(inputs=set(ctx.inputs), tool=ctx.tool, outputs=set(ctx.outputs), private=private)
                token = _CALL.set(ctx)
                device.end_call(dev_token)
                dev_token = device.begin_call()
                try:
                    with device.use(alt):
                        out = fn(*args, **kwargs)
                except ToolFail as exc:
                    _redact_fail(exc, private)
                    raise
                except Exception as exc2:
                    if not device.is_oom(exc2):
                        raise
                    device.empty_cache()
                    raise _oom_fail(ctx.writes > 0, exc2) from exc2
                retried_on = str(alt)
                device.repick()
        finally:
            _CALL.reset(token)
            used = device.end_call(dev_token)
            if parent is not None:
                parent.writes += ctx.writes
                parent.own.update(ctx.own)
                parent.private.update(private)
            try:
                device.release_if_large()
            except Exception:
                pass
        if isinstance(out, dict) and out.get("ok"):
            extra = list(ctx.warnings)
            if retried_on:
                extra.append(f"ran on {retried_on}: GPU memory was full")
            _merge_warnings(out, extra)
            if private and isinstance(out.get("warnings"), list):
                out["warnings"] = [redact(w, private) for w in out["warnings"]]
            out["ms"] = int(round((time.perf_counter() - started) * 1000))
            if used:
                out["device"] = used
        return out

    wrapper.__ponder_tool__ = True  # type: ignore[attr-defined]
    return wrapper  # type: ignore[return-value]
