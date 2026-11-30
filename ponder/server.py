"""MCP server entry point.

    ponder            serve over stdio (what an MCP client launches)
    ponder setup      download the local models and report the compute device
    ponder tools      list the registered tools
    ponder demo ...   run a scenario end to end without any MCP client or LLM
"""

from __future__ import annotations

import argparse
import difflib
import functools
import inspect
import io
import json
import logging
import os
import re
import sys
from typing import Any, AsyncIterator, Callable

import anyio
from mcp import types as mcp_types
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.server.stdio import stdio_server
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import ValidationError

from . import __version__
from .core import ToolFail, device, dumps, models
from .core.result import REFUSE_REPAIRED as _REFUSE_IN_TOOLS, mark_repaired, unmark_repaired
from .tools import discover

log = logging.getLogger("ponder")

MAX_CHARS = int(os.environ.get("PONDER_MAX_CHARS", "8000"))

INSTRUCTIONS = """\
Ponder: sharp single-purpose tools for determining what is true during an extreme event \
(many noisy sources -> verification -> trusted action). Each tool does one job and returns a small JSON result.

DATA ARGUMENTS accept three forms everywhere: a handle name ("reports"), a file path \
(csv, tsv, json, jsonl, txt, md, log), or inline records ([{"id": "r1", "text": "..."}]).

ARGUMENT CONVENTIONS (parameter texts do not repeat these): `*_field` names a column and overrides the \
auto-detected one (detected columns are echoed in `used`). Times are ISO-8601 UTC ("2026-11-13T14:00:00Z"). \
`as_of` replays a moment: only rows known by then count (known_at, else received_time, else the row time), \
unless the parameter text says otherwise. `top_k` is how many rows the result lists; the rest stay in the \
handle and are counted in `more`. `save_as` names the handle for the full table. A pack argument (policy, \
lexicon, priors, checks, limits, ...) takes a pack name, a .json path or an inline object. `where` and rule \
conditions use the query_data expression syntax.

HANDLES: a tool that produces rows saves the full table in the workspace and returns `handle`. \
Pass that handle to the next tool instead of copying rows. Read any handle with query_data; list them with list_data.

RESULTS always start with `ok` and a one-line `summary` that carries the headline numbers. Lists are capped at \
`top_k`; `more` is how many items were left out (they are in the handle). `used` shows which columns were \
auto-detected for each role: check it, and pass the `*_field` argument to correct a wrong guess. \
A failed call returns `ok:false` with `error` and a `hint` that says exactly what to change.

TYPICAL CHAIN: load_data or generate_scenario -> extract_signals / cluster_reports -> crosscheck_reports and \
assess_stance (both write evidence rows) -> score_sources -> verify_claims -> triage -> allocate / compose_brief, \
with evaluate_predictions and assess_efficiency to measure the result. Call playbook for a chain tailored to a \
problem, or run_pipeline to execute a whole chain in one call.

No tool decides alone: verdicts carry the evidence behind them, life-safety reports are never dismissed \
automatically, and anything public is a draft that needs human approval."""


KEEP_KEYS = ("ok", "summary", "handle", "error", "hint", "more", "trimmed", "warnings")
_STRING_STEPS = (2000, 1000, 400, 160)


def _cut_strings(value: Any, limit: int, depth: int = 0) -> tuple[Any, int]:
    """(value with every string longer than `limit` cut to it with '…', how many strings were cut)."""
    if isinstance(value, str):
        return (value, 0) if len(value) <= limit else (value[: limit - 1].rstrip() + "…", 1)
    if depth >= 8:
        return value, 0
    if isinstance(value, dict):
        out, n = {}, 0
        for k, v in value.items():
            out[k], m = _cut_strings(v, limit, depth + 1)
            n += m
        return out, n
    if isinstance(value, (list, tuple)):
        items, n = [], 0
        for v in value:
            cv, m = _cut_strings(v, limit, depth + 1)
            items.append(cv)
            n += m
        return items, n
    return value, 0


def _shrink(out: Any) -> Any:
    """Keep a result under MAX_CHARS and valid JSON, saying what was cut (`trimmed`, `more`).

    In order, until it fits: the longest top-level lists are trimmed from the tail (their dropped items counted
    in `more`); then long text values anywhere in the result are cut at 2,000, 1,000, 400 and 160 characters;
    then the largest keys other than ok, summary, handle, error, hint, more, trimmed and warnings are left out
    and named in `trimmed`; last, those kept keys are cut too. The text is never cut mid-string, so the client
    always receives a parseable object and the full result stays one handle away.
    """
    if not isinstance(out, dict):
        return out
    text = dumps(out)
    if len(text) <= MAX_CHARS:
        return out
    out = dict(out)
    notes: list[str] = []
    lists = sorted((k for k, v in out.items() if isinstance(v, list) and v), key=lambda k: -len(dumps(out[k])))
    for key in lists:
        items = list(out[key])
        dropped = 0
        while len(items) > 1 and len(dumps({**out, key: items})) > MAX_CHARS:
            cut = max(1, len(items) // 5)
            items = items[:-cut]
            dropped += cut
        out[key] = items
        if dropped and key == "warnings":
            notes.append(f"warnings cut to the first {len(items)}")
        elif dropped:
            try:
                out["more"] = int(out.get("more") or 0) + dropped
            except (TypeError, ValueError):
                out["more_cut"] = dropped
            notes.append(f"{key} cut to fit")
        if len(dumps(out)) <= MAX_CHARS:
            break

    def note() -> None:
        if notes:
            out["trimmed"] = _cut("; ".join(notes) + "; full result is in the handle", 300)

    note()
    if len(dumps(out)) > MAX_CHARS:
        for limit in _STRING_STEPS:
            body = {k: v for k, v in out.items() if k != "trimmed"}
            cut_body, n = _cut_strings(body, limit)
            if n:
                out = {**cut_body, **({"trimmed": out["trimmed"]} if "trimmed" in out else {})}
                if f"texts cut to {limit} chars" not in notes:
                    notes[:] = [x for x in notes if not x.startswith("texts cut to")] + [f"texts cut to {limit} chars"]
                note()
            if len(dumps(out)) <= MAX_CHARS:
                break
    if len(dumps(out)) > MAX_CHARS:
        extras = sorted((k for k in out if k not in KEEP_KEYS), key=lambda k: -len(dumps({k: out[k]})))
        left_out: list[str] = []
        for key in extras:
            out.pop(key, None)
            left_out.append(str(key))
            notes[:] = [x for x in notes if not x.startswith("left out")] + [f"left out {', '.join(left_out)}"]
            note()
            if len(dumps(out)) <= MAX_CHARS:
                break
    if len(dumps(out)) > MAX_CHARS:
        share = max(80, MAX_CHARS // (2 * max(1, len(out))))
        out = {k: (_cut_strings(v, share)[0] if k != "trimmed" else v) for k, v in out.items()}
        if isinstance(out.get("warnings"), list) and len(dumps(out)) > MAX_CHARS:
            out["warnings"] = out["warnings"][:3]
        if len(dumps(out)) > MAX_CHARS:
            out = {k: out[k] for k in ("ok", "summary", "handle", "error", "hint") if k in out}
            out = {k: (_cut(v, 300) if isinstance(v, str) else v) for k, v in out.items()}
            out["trimmed"] = "result too large to show; read it from the handle"
    return out


ERROR_CHARS = 400
HINT_CHARS = 1000
GENERIC_HINT = "Check the argument named in the error and call again."


def _cut(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _cap_text(value: Any, depth: int = 0) -> Any:
    """Cut every string inside value (nested lists and dicts too) to HINT_CHARS."""
    if isinstance(value, str):
        return _cut(value, HINT_CHARS)
    if depth >= 6:
        return value if isinstance(value, (int, float, bool)) or value is None else "…"
    if isinstance(value, dict):
        return {k: _cap_text(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_cap_text(v, depth + 1) for v in value]
    return value


def _cap_error(payload: dict[str, Any]) -> dict[str, Any]:
    """Bound an error payload: error 400 characters, hint and other text 1,000, the whole text MAX_CHARS."""
    out = {}
    for key, value in payload.items():
        if key == "error" and isinstance(value, str):
            out[key] = _cut(value, ERROR_CHARS)
        else:
            out[key] = _cap_text(value)
    out = _shrink(out)
    if len(dumps(out)) > MAX_CHARS:
        kept = {k: out[k] for k in ("ok", "error", "hint") if k in out}
        dropped = [k for k in out if k not in kept]
        out = {**kept, "trimmed": _cut(f"left out to fit: {', '.join(map(str, dropped))}", 200)}
    return out


def _error(payload: dict[str, Any]) -> CallToolResult:
    """An MCP error result whose text is our compact JSON (capped), with no SDK prefix in front of it."""
    return CallToolResult(content=[TextContent(type="text", text=dumps(_cap_error(payload)))], is_error=True)


def _is_oom(exc: BaseException) -> bool:
    try:
        return bool(device.is_oom(exc))
    except Exception:  # noqa: BLE001
        return False


def _is_gpu_fault(exc: BaseException) -> bool:
    """A CUDA error that is not a memory failure (illegal memory access, device-side assert, launch failure)."""
    try:
        accel = getattr(device.torch, "AcceleratorError", None)
        if isinstance(accel, type) and isinstance(exc, accel):
            return True
        return isinstance(exc, RuntimeError) and "CUDA error" in str(exc)
    except Exception:  # noqa: BLE001
        return False


def as_mcp(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Adapt a tool function for MCP: compact JSON text out, `ToolFail` becomes an error result (isError)."""

    @functools.wraps(fn)
    def run(*args: Any, **kwargs: Any) -> Any:
        try:
            out = fn(*args, **kwargs)
        except ToolFail as exc:
            payload = exc.payload()
            if not payload.get("hint"):
                payload["hint"] = GENERIC_HINT
            return _error(payload)
        except ToolError:
            raise
        except Exception as exc:
            if _is_oom(exc):
                log.warning("tool %s: GPU ran out of memory (%s)", name, type(exc).__name__)
                try:
                    device.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                return _error({"ok": False, "error": "GPU ran out of memory", "hint": device.OOM_HINT})
            log.exception("tool %s crashed", name)
            hint = "Internal error, not a problem with your arguments. Try a smaller input or different options."
            if _is_gpu_fault(exc):
                hint = ("GPU error, not a problem with your arguments: the GPU may stay unusable until the server restarts. "
                        "A server operator can restart it, or pin PONDER_DEVICE=cpu (or another GPU) and restart.")
            return _error({"ok": False, "error": f"{name} failed: {type(exc).__name__}: {exc}"[:300], "hint": hint})
        return dumps(_shrink(out))

    return run


_LONE_ESCAPE = re.compile(r"\\u[dD][89a-fA-F][0-9a-fA-F]{2}")
_SURROGATE = re.compile("[\ud800-\udfff]")


def _scrub(value: Any) -> Any:
    """Replace every lone surrogate half in keys and strings with U+FFFD (a correct pair is already one code point)."""
    if isinstance(value, str):
        return _SURROGATE.sub("\ufffd", value)
    if isinstance(value, dict):
        return {_scrub(k): _scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_scrub(v) for v in value]
    return value


def _valid(line: str) -> bool:
    try:
        mcp_types.jsonrpc_message_adapter.validate_json(line, by_name=False)
        return True
    except Exception:  # noqa: BLE001
        return False


def _has_surrogate(value: Any, depth: int = 0) -> bool:
    if isinstance(value, str):
        return bool(_SURROGATE.search(value))
    if depth > 8:
        return False
    if isinstance(value, dict):
        return any(_has_surrogate(k, depth + 1) or _has_surrogate(v, depth + 1) for k, v in value.items())
    if isinstance(value, list):
        return any(_has_surrogate(v, depth + 1) for v in value)
    return False


_REPAIRED: dict[str, list[str]] = {}
_REPAIRED_MAX = 1000
REFUSE_REPAIRED = _REFUSE_IN_TOOLS


def _note_repaired(obj: Any) -> None:
    if not isinstance(obj, dict) or obj.get("method") != "tools/call" or isinstance(obj.get("id"), bool):
        return
    if not isinstance(obj.get("id"), (str, int)):
        return
    params = obj.get("params") if isinstance(obj.get("params"), dict) else {}
    args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
    changed = sorted(_SURROGATE.sub("�", str(k))[:60] for k, v in args.items() if _has_surrogate(k) or _has_surrogate(v))
    if not changed:
        return
    while len(_REPAIRED) >= _REPAIRED_MAX:
        _REPAIRED.pop(next(iter(_REPAIRED)))
    _REPAIRED[str(_scrub(obj["id"]))] = changed


def _repaired_args(context: Any) -> list[str] | None:
    """Argument names of this request that held a lone surrogate (replaced with U+FFFD), or None."""
    try:
        rid = context.request_id if context is not None else None
    except Exception:  # noqa: BLE001
        return None
    return _REPAIRED.pop(str(rid), None) if rid is not None else None


def _repair_line(line: str) -> str:
    """Make a JSON-RPC line holding a lone surrogate escape (text cut mid-emoji) acceptable to the SDK.

    The SDK's parser rejects '\\ud83d' without its partner and drops the request unanswered. Here the
    lone half becomes U+FFFD and the call runs (with a warning naming the changed arguments, or refused for
    a tool that signs the exact text: REFUSE_REPAIRED); when the message still cannot be read, a request
    with the same id and the method 'invalid/<method>' is returned so the client gets METHOD_NOT_FOUND
    instead of silence. Lines without such an escape, and lines that are not JSON, come back unchanged.
    """
    if not _LONE_ESCAPE.search(line) or _valid(line):
        return line
    try:
        obj = json.loads(line)
    except ValueError:
        return line
    fixed = json.dumps(_scrub(obj), ensure_ascii=False, separators=(",", ":"))
    if _valid(fixed):
        _note_repaired(obj)
        return fixed
    if isinstance(obj, dict) and isinstance(obj.get("method"), str) and isinstance(obj.get("id"), (str, int)) and not isinstance(obj.get("id"), bool):
        method = _SURROGATE.sub("\ufffd", obj["method"])[:100]
        return json.dumps({"jsonrpc": "2.0", "id": _scrub(obj["id"]), "method": "invalid/" + method}, ensure_ascii=False, separators=(",", ":"))
    return line


FULL_CHECK_CHARS = 1 << 20
_LEADING_ID = re.compile(r'^\s*\{(?:(?!"params"\s*:).)*?"id"\s*:\s*(-?\d{1,18}|"(?:[^"\\]|\\.){0,200}")', re.S)


def _unreadable(line: str) -> dict[str, Any] | None:
    """The JSON-RPC error answering a line the SDK would drop unanswered, or None when the line is fine.

    A line that is not JSON (cut off mid-request) gets -32700 'Parse error'; JSON that is not a JSON-RPC message gets
    -32600 'Invalid Request'. The id is the request's own when it can be read (for a cut-off line: an "id" that comes
    before "params"), else null, as JSON-RPC asks. Blank lines are ignored.
    """
    text = line.strip()
    if not text:
        return None
    if len(text) > FULL_CHECK_CHARS:
        if text.endswith("}"):
            return None
    elif _valid(text):
        return None
    rid: Any = None
    try:
        obj = json.loads(text)
        code, what = mcp_types.INVALID_REQUEST, "Invalid Request: the line is JSON but not a JSON-RPC 2.0 message"
        if isinstance(obj, dict) and isinstance(obj.get("id"), (str, int)) and not isinstance(obj.get("id"), bool):
            rid = _scrub(obj["id"])
    except ValueError as exc:
        code = mcp_types.PARSE_ERROR
        what = f"Parse error: the request is not valid JSON ({str(exc)[:80]}); it may have been cut off. Send each request whole, on one line"
        found = _LEADING_ID.match(text[:4096])
        if found:
            raw = found.group(1)
            try:
                rid = _scrub(json.loads(raw))
            except ValueError:
                rid = None
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": what}}


def _replier(write_stream: Any) -> Callable[[dict[str, Any]], Any]:
    """An async function sending one JSON-RPC message (a dict) through the SDK's stdio write stream."""
    from mcp.shared.message import SessionMessage

    async def send(message: dict[str, Any]) -> None:
        parsed = mcp_types.jsonrpc_message_adapter.validate_python(message)
        await write_stream.send(SessionMessage(parsed))

    return send


class _StdinText(io.TextIOWrapper):
    """UTF-8 text view of stdin whose close never closes the process's stdin buffer."""

    def close(self) -> None:
        try:
            self.detach()
        except ValueError:
            pass


class _RepairedStdin:
    """Async line source for stdio_server(stdin=...): stdin as UTF-8 with lone surrogate escapes repaired."""

    def __init__(self, source: Any = None) -> None:
        self._source = source
        self.reply: Callable[[dict[str, Any]], Any] | None = None

    def __aiter__(self) -> AsyncIterator[str]:
        return self._lines()

    async def _lines(self) -> AsyncIterator[str]:
        source = self._source
        if source is None:
            source = anyio.wrap_file(_StdinText(sys.stdin.buffer, encoding="utf-8", errors="replace"))
        async for line in source:
            fixed = _repair_line(line)
            if fixed != line:
                log.warning("a request held a lone surrogate escape (text cut mid-emoji); repaired with U+FFFD before parsing")
            if self.reply is not None:
                answer = _unreadable(fixed)
                if answer is not None:
                    log.warning("answered an unreadable request line (%s) with JSON-RPC error %s", answer["error"]["message"][:60], answer["error"]["code"])
                    try:
                        await self.reply(answer)
                    except Exception:  # noqa: BLE001
                        log.warning("could not send the JSON-RPC error")
                    continue
            yield fixed


def _claim_stdin() -> tuple[Any, Callable[[], None] | None]:
    """(binary buffer carrying the wire, release) with fd 0 diverted to the null device, as the SDK's own stdio does."""
    try:
        from mcp.server import stdio as sdk_stdio

        return sdk_stdio._claim_fd(0, sys.stdin, "rb", sdk_stdio._open_stdin_diversion)
    except (ImportError, AttributeError, TypeError):
        return sys.stdin.buffer, None


def _bad_arguments(name: str, exc: ValidationError, known: list[str]) -> dict[str, Any]:
    """Compact form of a pydantic rejection: which argument, why, and what the tool accepts."""
    problems = []
    for err in exc.errors()[:4]:
        field = ".".join(str(part) for part in err.get("loc", ())) or "arguments"
        problems.append(f"{field}: {err.get('msg', 'invalid')}"[:120])
    more = len(exc.errors()) - len(problems)
    return {
        "ok": False,
        "error": f"bad arguments for {name}: " + "; ".join(problems) + (f"; and {more} more" if more > 0 else ""),
        "hint": f"Arguments of {name}: {', '.join(known)}. Fix the ones named and call again.",
    }


CLOSE_CUTOFF = 0.75


def _one_edit(a: str, b: str) -> bool:
    """True when a and b differ by exactly one inserted, deleted or changed character, or two swapped neighbours."""
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        diff = [i for i, (x, y) in enumerate(zip(a, b)) if x != y]
        return len(diff) == 1 or (len(diff) == 2 and diff[1] == diff[0] + 1 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]])
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = next((j for j, (x, y) in enumerate(zip(short, long_)) if x != y), len(short))
    return short[i:] == long_[i + 1:]


def _close_name(key: str, known: list[str]) -> list[str]:
    """The known argument a misspelt one most likely meant ([] when none is convincing).

    Same letters once case, '-' and '_' are ignored ('asOf', 'as-of' -> as_of); else a known name one typing slip
    away (4+ letters: 'claimd' -> claimed); else a known name the key starts or is the start of (3+ letters:
    'top' -> top_k, 'thresholds' -> threshold); else difflib at CLOSE_CUTOFF.
    """
    squash = lambda s: re.sub(r"[-_\s]", "", s).lower()  # noqa: E731
    k = squash(key)
    if not k:
        return []
    same = [n for n in known if squash(n) == k]
    if same:
        return same[:1]
    if len(k) >= 4:
        typo = sorted((n for n in known if _one_edit(squash(n), k)), key=lambda n: (abs(len(squash(n)) - len(k)), n))
        if typo:
            return typo[:1]
    if len(k) >= 3:
        pre = sorted((n for n in known if squash(n).startswith(k) or (len(squash(n)) >= 3 and k.startswith(squash(n)))),
                     key=lambda n: (abs(len(squash(n)) - len(k)), n))
        if pre:
            return pre[:1]
    return difflib.get_close_matches(key, known, n=1, cutoff=CLOSE_CUTOFF)


def _unknown_arguments(name: str, arguments: dict[str, Any], known: list[str]) -> dict[str, Any] | None:
    """{ok:false,...} naming the argument names the tool does not have, or None when every name is known.

    The MCP SDK drops unknown names silently, so a misspelt `asof` would run the call without
    the cut-off the caller asked for and return a confident, wrong answer.
    """
    unknown = sorted(str(k) for k in arguments if k not in known)
    if not unknown:
        return None
    parts = []
    for key in unknown[:8]:
        close = _close_name(key[:80], known)
        if key == "where" and "where" not in known:
            parts.append(f"{name} has no where: filter rows first with query_data(where=...) and pass its handle.")
        elif close:
            parts.append(f"Did you mean {close[0]} (not {_cut(key, 40)})?")
    shown = [_cut(k, 40) for k in unknown[:10]]
    listed = repr(shown)[:-1] + (f", +{len(unknown) - len(shown)} more]" if len(unknown) > len(shown) else "]")
    if known:
        parts.append(f"Arguments of {name}: {', '.join(known)}. Remove or rename the unknown ones.")
    else:
        parts.append(f"{name} takes no arguments: call it with {{}}.")
    return {"ok": False, "error": f"unknown argument(s) {listed} for {name}", "hint": " ".join(parts)}


def _schema_types(spec: Any, depth: int = 0) -> set[str]:
    """The JSON types a property schema accepts ('number', 'boolean', ...), through anyOf / oneOf / allOf."""
    if not isinstance(spec, dict) or depth > 4:
        return set()
    out: set[str] = set()
    kind = spec.get("type")
    if isinstance(kind, str):
        out.add(kind)
    elif isinstance(kind, list):
        out.update(str(k) for k in kind)
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in spec.get(key) or []:
            out |= _schema_types(sub, depth + 1)
    if not out and ("$ref" in spec or not spec):
        out.add("any")
    return out


def _bool_as_number(name: str, arguments: dict[str, Any], properties: dict[str, Any]) -> dict[str, Any] | None:
    """{ok:false,...} when true/false was sent for a numeric argument that takes no boolean, else None.

    Over MCP, pydantic's lax mode would turn `arrival_per_hour=true` into 1.0 and the call would run on a
    number nobody sent (in-process the tools refuse True themselves). Lists of numbers are checked too.
    """
    bad: list[str] = []
    for key, value in arguments.items():
        spec = properties.get(key)
        types = _schema_types(spec)
        if not types or "any" in types or "boolean" in types:
            continue
        numeric = bool(types & {"number", "integer"})
        if isinstance(value, bool) and numeric:
            bad.append(f"{key}={str(value).lower()}")
            continue
        if isinstance(value, list) and "array" in types and any(isinstance(v, bool) for v in value):
            items = set()
            for sub in [spec] + list((spec or {}).get("anyOf") or []) + list((spec or {}).get("oneOf") or []):
                if isinstance(sub, dict) and sub.get("type") == "array":
                    items |= _schema_types(sub.get("items") or {})
            if items & {"number", "integer"} and not items & {"boolean", "any", "string"}:
                bad.append(f"{key} holds true/false")
                continue
        if isinstance(value, dict) and "object" in types and any(isinstance(v, bool) for v in value.values()):
            values = set()
            for sub in [spec] + list((spec or {}).get("anyOf") or []) + list((spec or {}).get("oneOf") or []):
                if isinstance(sub, dict) and sub.get("type") == "object" and isinstance(sub.get("additionalProperties"), dict):
                    values |= _schema_types(sub["additionalProperties"])
            if values & {"number", "integer"} and not values & {"boolean", "any", "string"}:
                named = next(str(k) for k, v in value.items() if isinstance(v, bool))
                bad.append(f"{key}.{named}={str(value[named]).lower()}")
    if not bad:
        return None
    shown = ", ".join(_cut(b, 60) for b in bad[:4]) + (f" and {len(bad) - 4} more" if len(bad) > 4 else "")
    return {
        "ok": False,
        "error": f"bad arguments for {name}: {shown}: a number is needed, not true/false",
        "hint": "Send the number itself (e.g. 1 or 0.5), or leave the argument out to use its default.",
    }


def _warn_repaired(result: Any, repaired: list[str]) -> Any:
    """`result` with a warning that the named arguments had lone surrogates replaced by U+FFFD."""
    note = f"{', '.join(repaired)}: half of a character (a lone surrogate) was replaced with U+FFFD before the call ran"
    try:
        content = getattr(result, "content", None)
        if not content or getattr(content[0], "type", None) != "text":
            return result
        payload = json.loads(content[0].text)
        if not isinstance(payload, dict):
            return result
        warnings = payload.get("warnings")
        payload["warnings"] = ([note] + list(warnings)) if isinstance(warnings, list) else [note]
        content[0].text = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    except Exception:  # noqa: BLE001
        return result
    return result


class PonderServer(MCPServer):
    """MCPServer whose every failure is the same compact JSON: {ok:false, error, hint}."""

    async def call_tool(self, name: str, arguments: dict[str, Any], context: Any = None) -> Any:
        tool = self._tool_manager.get_tool(name)
        if tool is not None and isinstance(arguments, dict):
            properties = (tool.parameters or {}).get("properties", {})
            known = list(properties)
            refused = _unknown_arguments(name, arguments, known)
            if refused is None:
                refused = _bool_as_number(name, arguments, properties)
            if refused is not None:
                return _error(refused)
        repaired = _repaired_args(context)
        if repaired and name in REFUSE_REPAIRED:
            return _error({
                "ok": False,
                "error": f"{', '.join(repaired)} held half of a character (a lone surrogate, e.g. text cut mid-emoji); nothing was signed",
                "hint": "Send the text again with the whole character, or without it: a signature binds exactly the text you send.",
            })
        mark = mark_repaired(repaired) if repaired else None
        try:
            result = await super().call_tool(name, arguments, context)
            return _warn_repaired(result, repaired) if repaired else result
        except ToolError as exc:
            cause = exc.__cause__
            if isinstance(cause, ValidationError):
                tool = self._tool_manager.get_tool(name)
                known = list((tool.parameters or {}).get("properties", {})) if tool else []
                return _error(_bad_arguments(name, cause, known))
            if str(exc).startswith("Unknown tool"):
                names = sorted(discover())
                close = difflib.get_close_matches(name, names, n=3, cutoff=0.5)
                hint = f"Did you mean: {', '.join(close)}?" if close else f"Tools: {', '.join(names)}."
                return _error({"ok": False, "error": f"unknown tool '{name}'", "hint": hint})
            raise
        finally:
            if mark is not None:
                unmark_repaired(mark)

    async def run_stdio_async(self) -> None:
        """Serve over stdio like the SDK, but repair lone surrogate escapes before the SDK parses a line.

        Passing our own stdin makes the SDK skip its claim of fd 0, so it is claimed here the same way
        (fd 0 points at the null device while serving, so a child process such as nvidia-smi can never
        read the wire); without that private helper the wire is read in place. Stdout is still claimed by
        the SDK (fd 1 points at stderr while serving). Written against the mcp 2.3 API (stdio_server(stdin=...),
        _claim_fd, _lowlevel_server).
        """
        buffer, release = _claim_stdin()
        try:
            lines = anyio.wrap_file(_StdinText(buffer, encoding="utf-8", errors="replace"))
            source = _RepairedStdin(lines)
            async with stdio_server(stdin=source) as (read_stream, write_stream):
                source.reply = _replier(write_stream)
                await self._lowlevel_server.run(read_stream, write_stream, self._lowlevel_server.create_initialization_options())
        finally:
            if release is not None:
                release()


def build() -> MCPServer:
    """Create the server and register every tool module found in ponder.tools."""
    server = PonderServer("ponder", instructions=INSTRUCTIONS, version=__version__)
    for name, (fn, read_only) in discover().items():
        server.add_tool(
            as_mcp(name, fn),
            name=name,
            description=inspect.getdoc(fn),
            annotations=ToolAnnotations(readOnlyHint=read_only, destructiveHint=False, openWorldHint=False),
            structured_output=False,
        )
        registered = server._tool_manager.get_tool(name)
        if registered is not None and isinstance(registered.parameters, dict):
            registered.parameters["additionalProperties"] = False
    try:
        from .playbooks import register_prompts

        register_prompts(server)
    except ImportError:
        pass
    return server


def _setup() -> int:
    info = device.info()
    print(json.dumps({"device": info, "models": models.warm()}, indent=2))
    return 0


def _tools() -> int:
    from .tools import FAILED

    found = discover()
    for name, (fn, read_only) in found.items():
        first = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
        print(f"{name:24s} {'(read-only) ' if read_only else ''}{first}")
    print(f"\n{len(found)} tools registered")
    for name, reason in FAILED.items():
        print(f"NOT LOADED {name}: {reason}")
    return 1 if FAILED else 0


def _offline_env() -> None:
    """No network at run time: the local models load from the cache only (ponder setup downloads them)."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ponder", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command")
    sub.add_parser("serve", help="serve over stdio (default)")
    sub.add_parser("setup", help="download local models and report the compute device")
    sub.add_parser("tools", help="list registered tools")
    demo = sub.add_parser("demo", help="run a scenario end to end, no MCP client needed")
    demo.add_argument("--scenario", default="hurricane_misinfo")
    demo.add_argument("--seed", type=int, default=42)
    demo.add_argument("--size", default="small")
    demo.add_argument("--board", default=None, help="write an HTML status board to this path")
    args = parser.parse_args(argv)

    if args.command == "setup":
        return _setup()
    _offline_env()
    if args.command == "tools":
        return _tools()
    if args.command == "demo":
        from .demo import run_demo

        return run_demo(args.scenario, seed=args.seed, size=args.size, board=args.board)
    build().run("stdio")
    return 0


if __name__ == "__main__":
    sys.exit(main())
