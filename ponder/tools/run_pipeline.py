"""run_pipeline: execute a whole chain of tools in one call."""

from __future__ import annotations

import ast
import difflib
import functools
import inspect
import math
import operator
import re
import typing
from typing import Annotated, Any

from pydantic import Field, TypeAdapter, ValidationError

import pandas as pd

from ..core import ToolFail, device, dumps, fit_summary, get_store, iso, ok, parse_time, sig, snippet, tool
from ..core import result as _result
from ..core.packs import available, pack
from ..core.result import REFUSE_REPAIRED, refuse_repaired, repaired_arguments, split_top
from ..playbooks import PARAM, RESERVED, book_kinds, book_needs, book_params, data_notes, default_prefix, fill_params, placeholders, plan_steps

MAX_STEPS = 30
MAX_FORMULA = 500
MAX_DEPTH = 32
STEP_CHARS = 120
RESULT_CHARS = 3900
KPI_CHARS = 300
_LABEL = re.compile(r"[A-Za-z_]\w{0,39}")
_WHOLE = re.compile(r"^\$([A-Za-z_]\w*)((?:\.[\w-]+)*)$")
_INLINE = re.compile(r"\$\{([A-Za-z_]\w*)((?:\.[\w-]+)*)\}")
_PARAM = PARAM
_CALC_REF = re.compile(r"\$([A-Za-z_]\w*)((?:\.\w+)*)")
_MISSING = re.compile(r"'([^']+)' is not a stored handle|no handle named '([^']+)'")

ROW_WISE = frozenset(
    {"extract_signals", "resolve_assets", "decide", "compose_brief", "assess_efficiency", "storm_context", "sign_message",
     "load_data", "list_data", "generate_scenario", "playbook"}
)
_AS_OF_ALIAS = {"retrieve": "until"}
_FEED_READERS = frozenset({"extract_signals", "resolve_assets", "load_data", "list_data", "generate_scenario"})
_OUTPUT_ARGS = frozenset({"save_as", "name", "append_to", "out_path", "export_to"})
_TABLE_ARGS = {"assess_efficiency": ("arrival_per_hour", "baseline", "proposed"), "storm_context": ("track",)}
MANIFEST = "playbook_runs"
_OUT = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,40}")
_STORE_WARNINGS = ("replaced the existing handle", "changed by another client", "has changed since", "is itself stale")
_BARE = re.compile(r"^[-+]?[\d.,:/%x]*\d[\d.,:/%x]*$")


def _reads_whole_table(name: str, args: dict[str, Any], values: dict[str, Any]) -> bool:
    for arg in _TABLE_ARGS.get(name, ()):
        raw = _fill_params_only(args.get(arg), values)
        if isinstance(raw, str) and raw.strip() and not raw.lstrip().startswith(("$", "=", "[", "{")):
            try:
                float(raw)
            except ValueError:
                return True
    return False

_CALC_HINT = "Use numbers, $label.key references to numbers, + - * / and min max abs round, e.g. =$v.actions.human_review / $c.total."
_ZERO_HINT = "Guard the divisor, e.g. =$a.x / max($b.total, 1)."
_TYPE_HINT = "Pass a value of the type the argument expects (see playbook(step=N) or the tool schema)."


def _registry() -> dict[str, Any]:
    from . import discover

    return {name: fn for name, (fn, _ro) in discover().items() if name != "run_pipeline"}


@functools.lru_cache(maxsize=128)
def _hints(fn: Any) -> dict[str, Any]:
    try:
        return typing.get_type_hints(inspect.unwrap(fn), include_extras=True)
    except Exception:
        return {}


@functools.lru_cache(maxsize=1024)
def _adapter(fn: Any, arg: str) -> TypeAdapter | None:
    hint = _hints(fn).get(arg)
    if hint is None:
        return None
    try:
        return TypeAdapter(hint)
    except Exception:
        return None


def _lookup(results: dict[str, Any], name: str, path: str, where: str) -> Any:
    if name not in results:
        raise ToolFail(
            f"{where}: '${name}' refers to a step that has not run",
            hint=f"Steps so far: {[k for k in results if k != 'prev'] or 'none'}. Name a step with \"as\" and refer to it as $name.handle.",
        )
    value: Any = results[name]
    for key in [k for k in path.split(".") if k]:
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and key.isdigit() and int(key) < len(value):
            value = value[int(key)]
        else:
            have = list(value)[:20] if isinstance(value, dict) else type(value).__name__
            raise ToolFail(f"{where}: '${name}{path}' not found", hint=f"'{key}' is missing; available: {have}")
    return value


_CALC_FUNCS = {"min": min, "max": max, "abs": abs, "round": round}
_CALC_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _parse_calc(text: str, formula: str, where: str, names: set[str]) -> ast.Expression:
    """Parse arithmetic and refuse anything but numbers, `names`, + - * / and min max abs round (nothing is run)."""
    if len(formula) > MAX_FORMULA:
        raise ToolFail(f"{where}: '={snippet(formula, 60)}' is longer than {MAX_FORMULA} characters", hint=_CALC_HINT)
    try:
        tree = ast.parse(text.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' is not valid arithmetic", hint=_CALC_HINT) from None
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            raise ToolFail(f"{where}: '={snippet(formula, 80)}' uses '**', which is not supported", hint=_CALC_HINT)
        allowed = (
            isinstance(node, (ast.Expression, ast.Load))
            or isinstance(node, tuple(_CALC_OPS))
            or isinstance(node, (ast.USub, ast.UAdd))
            or (isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool))
            or (isinstance(node, ast.Name) and (node.id in names or node.id in _CALC_FUNCS))
            or (isinstance(node, ast.BinOp) and type(node.op) in _CALC_OPS)
            or isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            or (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _CALC_FUNCS and not node.keywords)
        )
        if not allowed:
            raise ToolFail(f"{where}: '={snippet(formula, 80)}' uses something other than numbers, + - * / and min max abs round", hint=_CALC_HINT)
    return tree  # type: ignore[return-value]


def _check_formula(formula: str, where: str) -> None:
    """Static check of an '=' formula: references replaced by stand-ins, then parsed (dry_run)."""
    stand_ins: set[str] = set()

    def ref(_m: re.Match[str]) -> str:
        key = f"v{len(stand_ins)}_"
        stand_ins.add(key)
        return key

    _parse_calc(_CALC_REF.sub(ref, formula), formula, where, stand_ins)


def _calc(formula: str, results: dict[str, Any], where: str) -> float | int:
    """Arithmetic over earlier results: '$v.actions.human_review / $sig.total'. Numbers, + - * /, min max abs round."""
    values: dict[str, float] = {}

    def ref(match: re.Match[str]) -> str:
        got = _lookup(results, match.group(1), match.group(2), where)
        if isinstance(got, bool) or not isinstance(got, (int, float)):
            raise ToolFail(f"{where}: '${match.group(1)}{match.group(2)}' is not a number, so it cannot be used in '={snippet(formula, 80)}'", hint=_CALC_HINT)
        key = f"v{len(values)}_"
        values[key] = got
        return key

    tree = _parse_calc(_CALC_REF.sub(ref, formula), formula, where, set(values))

    def ev(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            return values[node.id]
        if isinstance(node, ast.BinOp):
            return _CALC_OPS[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp):
            return -ev(node.operand) if isinstance(node.op, ast.USub) else ev(node.operand)
        if isinstance(node, ast.Call):
            return _CALC_FUNCS[node.func.id](*[ev(a) for a in node.args])  # type: ignore[attr-defined]
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' uses something other than numbers, + - * / and min max abs round", hint=_CALC_HINT)

    try:
        out = ev(tree)
    except ZeroDivisionError:
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' divides by zero", hint=_ZERO_HINT) from None
    except (OverflowError, RecursionError):
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' is not a finite number", hint=_CALC_HINT) from None
    except (TypeError, ValueError, KeyError) as exc:
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' cannot be computed ({type(exc).__name__})", hint=_CALC_HINT) from None
    if isinstance(out, bool) or not isinstance(out, (int, float)) or (isinstance(out, float) and not math.isfinite(out)):
        raise ToolFail(f"{where}: '={snippet(formula, 80)}' is not a finite number", hint=_CALC_HINT)
    return round(out, 6) if isinstance(out, float) else out


def _sub_params(text: str, params: dict[str, Any]) -> str:
    return _PARAM.sub(lambda m: str(params[m.group(1)]) if m.group(1) in params else m.group(0), text)


def _fill(value: Any, results: dict[str, Any], params: dict[str, Any], where: str) -> Any:
    """Replace {param} placeholders, $step.key references and '=' arithmetic inside an argument value."""
    if isinstance(value, dict):
        return {k: _fill(v, results, params, where) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill(v, results, params, where) for v in value]
    if not isinstance(value, str):
        return value
    whole_param = _PARAM.fullmatch(value)
    if whole_param and whole_param.group(1) in params:
        return params[whole_param.group(1)]
    text = _sub_params(value, params)
    if text.startswith("=") and "$" in text:
        return _calc(text[1:], results, where)
    whole = _WHOLE.match(text)
    if whole:
        return _lookup(results, whole.group(1), whole.group(2), where)
    return _INLINE.sub(lambda m: str(_lookup(results, m.group(1), m.group(2), where)), text)


def _kpi(ref: Any, results: dict[str, Any], params: dict[str, Any], where: str) -> Any:
    """A KPI value: {param} filled; a text starting with '=' is always arithmetic; else a $reference."""
    if not isinstance(ref, str):
        return ref
    whole_param = _PARAM.fullmatch(ref)
    if whole_param and whole_param.group(1) in params:
        return params[whole_param.group(1)]
    text = _sub_params(ref, params)
    left = _PARAM.search(text)
    if left:
        raise ToolFail(f"{where}: placeholder {{{left.group(1)}}} has no value", hint=f"Pass params={{'{left.group(1)}': ...}}")
    if text.startswith("="):
        return _calc(text[1:], results, where)
    return _fill(text, results, params, where)


def _has_ref(value: Any, kpi: bool = False) -> bool:
    """True when a value depends on an earlier step ($label, ${label} or '=' arithmetic over them)."""
    if isinstance(value, dict):
        return any(_has_ref(v, kpi) for v in value.values())
    if isinstance(value, list):
        return any(_has_ref(v, kpi) for v in value)
    if not isinstance(value, str):
        return False
    if value.startswith("=") and ("$" in value or kpi):
        return True
    return bool(_WHOLE.match(value) or _INLINE.search(value))


def _labels_in(value: Any, kpi: bool = False) -> list[str]:
    """Step labels a value refers to."""
    out: list[str] = []
    if isinstance(value, dict):
        for v in value.values():
            out += _labels_in(v, kpi)
    elif isinstance(value, list):
        for v in value:
            out += _labels_in(v, kpi)
    elif isinstance(value, str):
        if value.startswith("=") and ("$" in value or kpi):
            out += [m.group(1) for m in _CALC_REF.finditer(value)]
        else:
            whole = _WHOLE.match(value)
            if whole:
                out.append(whole.group(1))
            out += [m.group(1) for m in _INLINE.finditer(value)]
    return out


def _formulas_in(value: Any, kpi: bool = False) -> list[str]:
    if isinstance(value, dict):
        return [f for v in value.values() for f in _formulas_in(v, kpi)]
    if isinstance(value, list):
        return [f for v in value for f in _formulas_in(v, kpi)]
    if isinstance(value, str) and value.startswith("=") and ("$" in value or kpi):
        return [value[1:]]
    return []


def _fill_params_only(value: Any, params: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        return {k: _fill_params_only(v, params) for k, v in value.items()}
    if isinstance(value, list):
        return [_fill_params_only(v, params) for v in value]
    if not isinstance(value, str):
        return value
    whole = _PARAM.fullmatch(value)
    if whole and whole.group(1) in params:
        return params[whole.group(1)]
    return _sub_params(value, params)


_REPLACED = "�"


def _holds_replaced(value: Any) -> bool:
    """True when a key or text anywhere inside `value` holds U+FFFD (where the server put a lone surrogate)."""
    stack = [value]
    while stack:
        item = stack.pop()
        if isinstance(item, str):
            if _REPLACED in item:
                return True
        elif isinstance(item, dict):
            stack.extend(item.keys())
            stack.extend(item.values())
        elif isinstance(item, (list, tuple)):
            stack.extend(item)
    return False


@functools.lru_cache(maxsize=128)
def _data_args(fn: Any) -> frozenset[str]:
    """Arguments that read a table (a handle, a path or inline records: typed as both text and a list of objects)."""
    out = set()
    for arg, hint in _hints(fn).items():
        text = str(hint).split("FieldInfo")[0]
        if arg != "return" and "list[dict" in text and "str" in text:
            out.add(arg)
    return frozenset(out)


def _repaired_steps(plan: list[tuple[str, dict[str, Any], str]], values: dict[str, Any], registry: dict[str, Any] | None = None) -> set[str]:
    """Labels of the steps a repaired request reaches: a step whose own arguments (params filled) hold the
    replacement character, every step that reads the result of such a step, and, once such a step has run,
    every step that reads a table by name (a handle or path): the earlier step may have written the replaced
    text there. Empty when the request was not repaired. Only these steps run marked as repaired, so a signing
    step with clean text of its own still signs, rather than the mark covering the whole 'steps' argument."""
    if not repaired_arguments():
        return set()
    registry = registry if registry is not None else _registry()
    marked: set[str] = set()
    before = None
    for name, args, label in plan:
        refs = {before if r == "prev" else r for r in _labels_in(args)}
        filled = _fill_params_only(args, values)
        by_name = marked and name in registry and any(
            isinstance(filled.get(a), str) and filled[a].strip() and not _has_ref(args.get(a)) for a in _data_args(registry[name])
        )
        if _holds_replaced(filled) or refs & marked or by_name:
            marked.add(label)
        before = label
    return marked


def _refusals(plan: list[tuple[str, dict[str, Any], str]], marked: set[str]) -> list[str]:
    """One line per signing step that a repaired text reaches: it is refused before anything runs."""
    return [
        f"step {i} ({name}): its arguments, a step result they read, or a table it reads after such a step, may hold "
        "half of a character (a lone surrogate, e.g. text cut mid-emoji); nothing was signed and no step was run"
        for i, (name, _args, label) in enumerate(plan, start=1)
        if name in REFUSE_REPAIRED and label in marked
    ]


_SUBS = (", ", ": ", " -> ")


def _clip(text: Any, limit: int) -> str:
    """A step summary in at most `limit` characters: whole '; ' clauses (fit_summary), and a head that is
    too long cut at its last ', ' / ': ' / ' -> ' outside brackets, so no number is left without its noun:
    '37 claims: 12 auto-confirmed, 0 auto-dismissed, ...' at 45 -> '37 claims: 12 auto-confirmed…'."""
    line = re.sub(r"\s+", " ", str(text or "")).strip()
    limit = max(8, int(limit))
    parts = split_top(line, "; ") or [line]
    if len(parts[0]) <= limit:
        return fit_summary(parts[0], parts[1:], limit)
    head, room = parts[0], limit - 1
    depth, best, quote, opened = 0, 0, None, -1
    for i, ch in enumerate(head[: room + 1]):
        if i == room:
            if quote is None and depth == 0 and any(head.startswith(sep, i) for sep in _SUBS):
                best = i
            break
        if quote is not None:
            if ch == quote and (i + 1 == len(head) or head[i + 1] in " ,;:)]}.…"):
                quote = None
        elif ch in "'\"" and (i == 0 or head[i - 1] in " ([{="):
            quote, opened = ch, i
        elif ch in "([{":
            depth += 1
        elif ch in ")]}" and depth:
            depth -= 1
        elif depth == 0 and i <= room and any(head.startswith(sep, i) for sep in _SUBS):
            best = i
    if best >= 6:
        return head[:best].rstrip(" ,;:") + "…"
    piece = head[:room] if head[room : room + 1] == " " else head[:room].rsplit(" ", 1)[0]
    if quote is not None and opened < len(piece):
        inner = piece if len(piece) <= room - 1 else piece[: room - 1].rsplit(" ", 1)[0]
        inner = inner.rstrip(" ,;:")
        if len(inner) > opened + 1:
            return inner + "…" + quote
        piece = head[:opened].rstrip()
    words = piece.split(" ")
    while len(words) > 1 and (_BARE.match(words[-1].rstrip(",;:")) or words[-1].count("(") > words[-1].count(")")):
        words.pop()
    cut = " ".join(words)
    if cut.count("(") > cut.count(")"):
        cut = cut[: cut.rfind("(")]
    return (cut.rstrip(" ,;:(") or head[:room]) + "…"


def _close_name(name: str, choices: list[str]) -> str | None:
    """The accepted name a misspelt one most likely meant ('asof' -> 'as_of'), or None."""
    def norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]", "", s.lower())

    same = [c for c in choices if norm(c) == norm(name)]
    if same:
        return same[0]
    near = difflib.get_close_matches(name, choices, n=1, cutoff=0.7)
    return near[0] if near else None


def _check_step(i: int, step: Any, registry: dict[str, Any]) -> tuple[str, dict[str, Any], str]:
    if not isinstance(step, dict) or "tool" not in step:
        raise ToolFail(f"step {i} must be an object with a 'tool' key", hint='Example: {"tool": "cluster_reports", "args": {"reports": "storm.reports"}, "as": "clusters"}')
    name = str(step["tool"])
    if name == "run_pipeline":
        raise ToolFail(f"step {i}: run_pipeline cannot call itself", hint="Put the steps of the inner pipeline in this one.")
    if name not in registry:
        raise ToolFail(f"step {i}: unknown tool '{snippet(name, 60)}'", hint=f"Tools: {sorted(registry)}")
    args = step.get("args") or {}
    if not isinstance(args, dict):
        raise ToolFail(
            f"step {i} ({name}): args must be an object",
            hint='Example: {"tool": "query_data", "args": {"data": "storm.reports", "limit": 5}, "as": "q"}',
        )
    accepted = list(inspect.signature(registry[name]).parameters)
    unknown = sorted(set(args) - set(accepted))
    if unknown:
        raise ToolFail(f"step {i} ({name}): unknown argument(s) {[snippet(str(u), 40) for u in unknown[:10]]}", hint=f"{name} accepts: {accepted}")
    if _depth(args) > MAX_DEPTH:
        raise ToolFail(f"step {i} ({name}): args are nested more than {MAX_DEPTH} levels deep", hint="Pass flat values: a handle, a list of records or a short object per argument.")
    label = step.get("as")
    label = f"s{i}" if label is None or label == "" else str(label)
    if not _LABEL.fullmatch(label) or label == "prev":
        raise ToolFail(
            f"step {i} ({name}): label 'as'={snippet(label, 40)!r} cannot be referred to",
            hint="Use a letter or _ then letters, digits or _ (at most 40), e.g. \"as\": \"clusters\"; 'prev' is reserved for the step before.",
        )
    return name, dict(args), label


def _depth(value: Any) -> int:
    """How deeply lists and objects nest inside `value` (iterative: never hits the recursion limit)."""
    deepest, stack = 0, [(value, 0)]
    while stack:
        item, level = stack.pop()
        if isinstance(item, (dict, list, tuple)):
            level += 1
            deepest = max(deepest, level)
            if deepest > MAX_DEPTH:
                return deepest
            stack.extend((v, level) for v in (item.values() if isinstance(item, dict) else item))
    return deepest


def _required(fn: Any) -> list[str]:
    return [p.name for p in inspect.signature(fn).parameters.values() if p.default is inspect.Parameter.empty and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)]


def _validate(i: int, name: str, fn: Any, args: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Arguments whose value is fully known before the run (literal or {param}) checked against the tool's types.

    Returns the args with those values in the form the tool expects (as the MCP server would pass them).
    """
    out = dict(args)
    for arg, raw in args.items():
        if _has_ref(raw):
            continue
        filled = _fill_params_only(raw, values)
        if placeholders(filled):
            continue
        adapter = _adapter(fn, arg)
        if adapter is None:
            continue
        try:
            out[arg] = adapter.validate_python(filled)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
            raise ToolFail(
                f"step {i} ({name}): {arg}={snippet(repr(filled), 60)} is not valid: {snippet(str(first.get('msg')), 120)}",
                hint=_TYPE_HINT,
            ) from None
    return out


def _validate_filled(i: int, name: str, fn: Any, raw: dict[str, Any], filled: dict[str, Any]) -> dict[str, Any]:
    """Arguments filled from earlier results checked against the tool's types, as the MCP server would."""
    out = dict(filled)
    for arg, value in filled.items():
        if not _has_ref(raw.get(arg)):
            continue
        adapter = _adapter(fn, arg)
        if adapter is None:
            continue
        try:
            out[arg] = adapter.validate_python(value)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {"msg": str(exc)}
            raise ToolFail(
                f"step {i} ({name}): {arg}={snippet(repr(value), 60)} (from {snippet(str(raw.get(arg)), 40)}) is not valid: {snippet(str(first.get('msg')), 120)}",
                hint="Refer to a result key of the type the argument expects (see playbook(step=N) or the tool schema).",
            ) from None
    return out


def _problems(plan: list[tuple[str, dict[str, Any], str]], kpis: dict[str, Any], values: dict[str, Any], registry: dict[str, Any]) -> list[str]:
    """Static problems: references to steps that come later or do not exist, placeholders without a value,
    '=' formulas that do not parse, required arguments not given."""
    problems: list[str] = []
    seen: list[str] = []
    for i, (name, args, label) in enumerate(plan, start=1):
        where = f"step {i} ({name})"
        for ref in dict.fromkeys(_labels_in(args)):
            if ref == "prev" and i > 1:
                continue
            if ref not in seen:
                problems.append(f"{where}: '${ref}' is not the label of an earlier step" + (" ($prev needs a step before it)" if ref == "prev" else ""))
        for p in placeholders(args):
            if p not in values:
                problems.append(f"{where}: placeholder {{{p}}} has no value")
        for formula in _formulas_in(args):
            try:
                _check_formula(_sub_params(formula, values), where)
            except ToolFail as exc:
                problems.append(exc.error)
        missing = [r for r in _required(registry[name]) if r not in args]
        if missing:
            problems.append(f"{where}: required argument(s) {missing} not given")
        seen.append(label)
    for kpi, ref in kpis.items():
        where = f"kpi '{kpi}'"
        for r in dict.fromkeys(_labels_in(ref, kpi=True)):
            if r not in seen and r != "prev":
                problems.append(f"{where}: '${r}' is not a step label")
        for p in placeholders(ref):
            if p not in values:
                problems.append(f"{where}: placeholder {{{p}}} has no value")
        for formula in _formulas_in(ref, kpi=True):
            try:
                _check_formula(_sub_params(formula, values), where)
            except ToolFail as exc:
                problems.append(exc.error)
    return problems


def _strings(value: Any) -> list[str]:
    if isinstance(value, dict):
        return [s for v in value.values() for s in _strings(v)]
    if isinstance(value, list):
        return [s for v in value for s in _strings(v)]
    return [value] if isinstance(value, str) else []


def _is_output(tool_name: Any, arg: str) -> bool:
    return arg in _OUTPUT_ARGS or (tool_name == "sign_message" and arg == "registry")


def _book_tables(steps: list[Any]) -> tuple[list[str], list[str]]:
    """Tables a book reads as '{prefix}.<table>' and does not write itself, and the tables it writes."""
    read: list[str] = []
    made: list[str] = []
    pattern = re.compile(r"^\{prefix\}\.([\w.-]+)$")
    for step in steps:
        if not isinstance(step, dict):
            continue
        uses = [(m.group(1), _is_output(step.get("tool"), arg)) for arg, value in (step.get("args") or {}).items() for s in _strings(value) for m in [pattern.match(s)] if m]
        for table, output in sorted(uses, key=lambda u: u[1]):
            if table in read or table in made:
                continue
            (made if output else read).append(table)
    return read, made


def _prefix_tables(steps: list[Any]) -> list[str]:
    """Tables a book reads as '{prefix}.<table>' and does not write itself (truth excluded: only for scoring)."""
    return [t for t in _book_tables(steps)[0] if t != "truth"]


def _route_outputs(value: Any, made: set[str]) -> Any:
    """'{prefix}.<table>' -> '{out}.<table>' for every table the book writes (where it is written and where it is read)."""
    if isinstance(value, dict):
        return {k: _route_outputs(v, made) for k, v in value.items()}
    if isinstance(value, list):
        return [_route_outputs(v, made) for v in value]
    if isinstance(value, str) and value.startswith("{prefix}.") and value[len("{prefix}.") :] in made:
        return "{out}." + value[len("{prefix}.") :]
    return value


def _outputs(plan: list[tuple[str, dict[str, Any], str]], values: dict[str, Any]) -> list[tuple[str, str]]:
    """(label, handle) of every handle the plan writes that is known before the run."""
    out: list[tuple[str, str]] = []
    for name, args, label in plan:
        for arg, raw in args.items():
            if not _is_output(name, arg) or arg in ("out_path", "export_to") or _has_ref(raw):
                continue
            value = _fill_params_only(raw, values)
            if isinstance(value, str) and value and not placeholders(value) and _OUT.fullmatch(value.lstrip("@")):
                out.append((label, value.lstrip("@")))
    return out


def _space(handle: str) -> str | None:
    return handle.rsplit(".", 1)[0] if "." in handle else None


def _spaces(handle: str) -> list[str]:
    """Every prefix a run log for `handle` may sit under: 'a.official.hits' -> ['a', 'a.official'] (runs now log
    under their out prefix; older runs logged under the handle minus its last part)."""
    parts = handle.split(".")
    return [".".join(parts[:n]) for n in range(1, len(parts))]


def _log_space(handle: str, out: str | None) -> str | None:
    """The prefix whose '<prefix>.playbook_runs' records `handle`: the run's out prefix when the handle is under it,
    else the handle's first part. One log per out prefix, never '<out>.<table>.playbook_runs' for a derived name."""
    if out and handle.startswith(out + "."):
        return out
    return handle.split(".", 1)[0] if "." in handle else None


def _manifest(space: str) -> dict[str, dict[str, Any]]:
    """{handle: {playbook, version, step}} recorded under '<space>.playbook_runs' (empty when there is none)."""
    store = get_store()
    name = f"{space}.{MANIFEST}"
    try:
        if not store.has(name):
            return {}
        frame = store.get(name)
    except (ToolFail, OSError, ValueError):
        return {}
    if not {"handle", "playbook", "version"} <= set(frame.columns):
        return {}
    return {str(r["handle"]): {"playbook": str(r["playbook"]), "version": int(r["version"]), "step": r.get("step")} for r in frame.to_dict("records")}


def _made_by(outputs: list[tuple[str, str]]) -> dict[str, str]:
    """{handle: playbook} for each output still holding what a playbook run wrote there (same version since)."""
    store = get_store()
    seen: dict[str, dict[str, dict[str, Any]]] = {}
    found: dict[str, str] = {}
    for _label, handle in outputs:
        if handle in found:
            continue
        for space in _spaces(handle):
            if space not in seen:
                seen[space] = _manifest(space)
            row = seen[space].get(handle)
            if row and store.has(handle) and store.version(handle) == row["version"]:
                found[handle] = row["playbook"]
                break
    return found


def _record(book: str, written: dict[str, str], out: str | None = None) -> None:
    """Note in '<out>.playbook_runs' which handles this playbook run wrote, and their versions now."""
    store = get_store()
    by_space: dict[str, list[dict[str, Any]]] = {}
    for label, handle in written.items():
        space = _log_space(handle, out)
        if space is None or handle.endswith("." + MANIFEST) or not store.has(handle):
            continue
        rows = by_space.setdefault(space, [])
        rows[:] = [r for r in rows if r["handle"] != handle]
        rows.append({"handle": handle, "playbook": book, "step": label, "version": store.version(handle)})
    for space, rows in sorted(by_space.items()):
        names = {r["handle"] for r in rows}

        def merge(current: pd.DataFrame, rows: list[dict[str, Any]] = rows, names: set[str] = names) -> pd.DataFrame:
            keep = current[~current["handle"].astype(str).isin(names)] if "handle" in current.columns else current.iloc[0:0]
            frame = pd.concat([keep, pd.DataFrame(rows)], ignore_index=True) if len(keep) else pd.DataFrame(rows)
            return frame.sort_values("handle", kind="stable").reset_index(drop=True)

        try:
            store.update(f"{space}.{MANIFEST}", merge, kind="records", note="handles written by run_pipeline playbooks")
        except ToolFail:
            pass


def _with_table_notes(hint: str | None, step: dict[str, Any], book: dict[str, Any], prefix: str) -> str | None:
    """`hint` plus the columns the book's data list gives for the '{prefix}.<table>' tables the step reads."""
    notes = data_notes(book)
    tables = [m.group(1) for v in _strings(step.get("args") or {}) for m in [re.match(r"^\{prefix\}\.([\w.-]+)$", v)] if m]
    said = [f"{prefix}.{t} should have {snippet(notes[t], 120)}" for t in dict.fromkeys(tables) if notes.get(t)]
    if not said:
        return hint
    return f"{(hint or '').rstrip('. ')}. The playbook's tables: {'; '.join(said)}."


def _missing_tables(book_name: str, book: dict[str, Any], steps: list[Any], prefix: str) -> tuple[list[str], str]:
    """Tables '<prefix>.<table>' the plan reads that do not exist, and one hint saying what to do."""
    store = get_store()
    reads = _book_tables(steps)[0]
    missing = [t for t in reads if not store.has(f"{prefix}.{t}")]
    if not missing:
        return [], ""
    needs = book_needs(book)
    notes = data_notes(book)
    first = next((t for t in missing if t != "truth"), missing[0])
    parts = []
    kind = str(book.get("generate") or "none")
    rehearse = None
    if len(missing) == len(reads) and kind != "none" and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", prefix):
        named = "" if prefix == default_prefix(book) else f", prefix='{prefix}'"
        rehearse = f"generate_scenario(kind='{kind}'{named})"
        parts.append(f"To rehearse on synthetic data: {rehearse}, then run again")
    if first == "truth":
        parts.append("truth is only for scoring a synthetic run")
    else:
        note = notes.get(first)
        load = f"load_data(source=..., name='{prefix}.{first}')" + (f" with {snippet(note, 120)}" if note else "")
        parts.append(f"or load your own data: {load}" if rehearse else f"Load it: {load}")
    have = [n for n in book_kinds(book) if n not in missing and (n in needs or store.has(f"{prefix}.{n}"))]
    if any(t in book_kinds(book) for t in missing) and have:
        parts.append(f"or skip the steps that need it: params={{'prefix': '{prefix}', 'have': {have}}}")
    holding = _prefixes_holding([t for t in reads if t != "truth"] or [first], store.names(), skip=prefix)
    if holding:
        parts.append(f"or use prefix {holding[0]}, which holds all its tables" + (f" ({holding[:5]})" if len(holding) > 1 else ""))
    return missing, snippet("; ".join(parts) + ".", 400)


def _prefixes_holding(tables: list[str], names: list[str], skip: str | None = None) -> list[str]:
    found: set[str] | None = None
    for table in tables:
        tail = "." + table
        have = {n[: -len(tail)] for n in names if n.endswith(tail) and len(n) > len(tail)}
        found = have if found is None else found & have
    return sorted(p for p in (found or set()) if p != skip)


def _prefix_hint(prefixes: list[str], tables: list[str]) -> str:
    shown = ", ".join(tables[:3]) + (", ..." if len(tables) > 3 else "")
    return f"pass params={{'prefix': '{prefixes[0]}'}} (prefixes holding {shown}: {prefixes[:10]})"


def _missing_prefix_hint(error: str, prefix: str) -> str | None:
    """For a step that failed on a missing '<prefix>.<table>' handle: where that table does exist."""
    for m in _MISSING.finditer(error):
        name = m.group(1) or m.group(2)
        if not name.startswith(prefix + "."):
            continue
        table = name[len(prefix) + 1 :]
        holding = _prefixes_holding([table], get_store().names(), skip=prefix)
        load = f"No table '{name}': load it with load_data(source=..., name='{name}')"
        if holding:
            return f"{load}, or {_prefix_hint(holding, [table])}."
        return f"{load} or generate_scenario, or pass params={{'prefix': ...}} naming tables that exist."
    return None


@tool
def run_pipeline(
    steps: Annotated[
        list[dict[str, Any]] | None,
        Field(description='Ordered steps {"tool", "args", "as": label}. An argument "$label.handle" (or "$label.any.key") takes that key of an earlier step\'s result; a value starting with "=" is arithmetic over such numbers. Example: [{"tool":"cluster_reports","args":{"reports":"storm.reports"},"as":"c"},{"tool":"triage","args":{"items":"$c.handle"}}]'),
    ] = None,
    scenario: Annotated[
        str | None,
        Field(description='Saved playbook to run instead of steps; playbook() lists them with their steps and params.'),
    ] = None,
    params: Annotated[
        dict[str, Any] | None,
        Field(description="Values for {name} placeholders, e.g. {'prefix': 'storm'}. Reserved: as_of (replays each step that accepts it), out (prefix for the tables a playbook writes), have (as in playbook)."),
    ] = None,
    kpis: Annotated[
        dict[str, str] | None,
        Field(description="Numbers to pull out of step results: label -> reference or '=' arithmetic, e.g. {'auto share': '=1 - $v.actions.human_review / $v.total'}."),
    ] = None,
    dry_run: Annotated[bool, Field(description='Only check the plan (tools, argument names and types, references, placeholders, formulas); run nothing.')] = False,
    stop_on_error: Annotated[bool, Field(description='Stop at the first failing step, or carry on with the rest.')] = True,
) -> dict[str, Any]:
    """Run a chain of ponder tools in one call, passing handles from step to step: a playbook or your own plan.

    Returns one line per step (tool, summary, ms), the handles by label, requested `kpis`, and with params.as_of a
    `replay` block naming the steps it cut. A failing step returns its error and hint plus everything done so far.
    Not for choosing which tools to run (use playbook).
    """
    registry = _registry()
    if not isinstance(params, (dict, type(None))) or _depth(params or {}) > MAX_DEPTH:
        raise ToolFail("params must be a flat object of names to values", hint="Example: params={'prefix': 'storm', 'as_of': '2026-11-13T14:30:00Z'}.")
    given = {str(k): v for k, v in (params or {}).items() if v is not None}
    wanted_kpis = dict(kpis or {})
    title = None
    book: dict[str, Any] | None = None
    declared: list[dict[str, Any]] = []
    have: Any = None
    if scenario:
        if steps:
            raise ToolFail("pass either steps or scenario, not both", hint="Drop one: scenario runs a saved playbook, steps runs your own list.")
        names = available("playbook")
        if str(scenario) not in names:
            raise ToolFail(f"no playbook named '{snippet(str(scenario), 60)}'", hint=f"Playbooks: {names or 'none'}. Or pass your own steps=[...].")
        book = pack("playbook", scenario)
        steps = book.get("steps") or []
        declared = book_params(book)
        book_kpis = dict(book.get("kpis") or {})
        title = book.get("title") or scenario
        have = given.pop("have", None)
        if have is not None:
            if isinstance(have, str):
                have = [have]
            if not isinstance(have, list) or not all(isinstance(h, str) and h.strip() for h in have):
                raise ToolFail("params.have must be a list of data kinds", hint=f"Example: params={{'have': {book_needs(book)[:3]}}}.")
            kept, skipped, book_kpis, _dropped = plan_steps(book, have)
            if not kept:
                raise ToolFail(f"no step of {scenario} can run with have={snippet(str(have), 80)}", hint=f"This playbook reads: {book_kinds(book)}; its steps need at least {book_needs(book)[:1]}.")
            steps = [{"tool": k["tool"], "as": k["as"], "args": k["args"]} for k in kept]
            odd = sorted({h.strip().lower() for h in have} - set(book_kinds(book)))
            notes = [f"step {x['step']} passes {x['passes_on']} on" for x in skipped if x.get("passes_on")]
            notes += [f"step {k['step']} runs without {', '.join(k['without'])}" for k in kept if k.get("without")]
            if skipped:
                lacking = list(dict.fromkeys(n for x in skipped for n in x.get("needs") or []))
                notes.insert(0, f"have: {len(skipped)} steps skipped (no {', '.join(lacking)}): {[x['step'] for x in skipped]}")
            elif notes:
                notes.insert(0, "have")
            skip_warning = snippet("; ".join(notes).replace("have; ", "have: ", 1), 300) if notes else None
        made = set(_book_tables(steps)[1])
        if "prefix" in {p["name"] for p in declared} and made:
            steps = [{**st, "args": _route_outputs(st.get("args") or {}, made)} if isinstance(st, dict) else st for st in steps]
        wanted_kpis = {**book_kpis, **wanted_kpis}
    if not steps:
        raise ToolFail("nothing to run", hint=f"Pass steps=[...] or scenario= one of {available('playbook') or 'none yet'}.")
    if len(steps) > MAX_STEPS:
        raise ToolFail(f"{len(steps)} steps is more than the limit of {MAX_STEPS}", hint="Split the chain into two calls.")

    checked = [_check_step(i + 1, step, registry) for i, step in enumerate(steps)]
    labels = [label for _n, _a, label in checked]
    dupes = sorted({x for x in labels if labels.count(x) > 1})
    if dupes:
        raise ToolFail(f"duplicate step label(s) {dupes}", hint='Give each step a unique "as" label.')

    board = (book or {}).get("board") or {}
    in_plan = placeholders([a for _n, a, _l in checked]) + placeholders(wanted_kpis) + placeholders(board)
    reserved = list(RESERVED) if book is not None else ["as_of"]
    valid_names = list(dict.fromkeys([p["name"] for p in declared] + in_plan + reserved))
    unknown = [k for k in given if k not in valid_names]
    if unknown:
        shown = [snippet(k, 40) for k in unknown[:10]] + ([f"+{len(unknown) - 10} more"] if len(unknown) > 10 else [])
        meant = [(k, _close_name(k, valid_names)) for k in unknown[:5]]
        guess = "; ".join(f"did you mean '{m}' for '{snippet(k, 40)}'" for k, m in meant if m)
        book_only = [k for k in unknown if k in RESERVED] if book is None else []
        note = f" Params {book_only} are only for a saved playbook (scenario=...)." if book_only else ""
        raise ToolFail(f"unknown param(s) {shown}", hint=(f"{guess[:1].upper()}{guess[1:]}? " if guess else "") + f"This plan uses: {valid_names}.{note}")
    raw_values = {p["name"]: p["default"] for p in declared}
    raw_values.update(given)
    warnings: list[str] = []
    if book is not None and have is not None:
        if odd:
            warnings.append(f"have values this playbook does not read: {odd}; it reads {book_kinds(book)}")
        if skip_warning:
            warnings.append(skip_warning)
    if book is not None and "prefix" in raw_values:
        raw_values.setdefault("out", "{prefix}")

    used = set(in_plan)
    for _ in range(3):
        used |= {x for p in list(used) for x in placeholders(raw_values.get(p)) if p in raw_values}
    idle = [p["name"] for p in declared if p["name"] not in used and p["name"] not in reserved]
    if idle:
        warnings.append(f"params not used by any step: {idle}")
    synthetic = [p for p in declared if p.get("synthetic_only") and p["name"] in used and p["name"] not in given]
    if len(synthetic) == 1:
        p = synthetic[0]
        warnings.append(f"{p['name']} defaulted to {snippet(str(p['default']), 40)} (synthetic data): pass params.{p['name']} on real data")
    elif synthetic:
        names = ", ".join(p["name"] for p in synthetic)
        warnings.append(snippet(f"synthetic defaults used for {names}: pass them in params on real data", 200))

    data_problems: list[str] = []
    carry_on = None
    if book is not None and "prefix" not in given and isinstance(raw_values.get("prefix"), str):
        default = raw_values["prefix"]
        tables = _prefix_tables(steps)
        store = get_store()
        if tables and not all(store.has(f"{default}.{t}") for t in tables):
            found = _prefixes_holding(tables, store.names(), skip=default)
            if len(found) == 1:
                raw_values["prefix"] = found[0]
                lacking = [t for t in tables if not store.has(f"{default}.{t}")]
                if len(lacking) == len(tables):
                    warnings.append(f"prefix {found[0]} used: the default {default} has no data")
                else:
                    warnings.append(snippet(f"prefix {found[0]} used: the default {default} has no {', '.join(lacking)}", 160))
            elif len(found) > 1:
                if not dry_run:
                    raise ToolFail(f"no data under prefix {default}", hint=_prefix_hint(found, tables))
                data_problems.append(snippet(f"no data under prefix {default}: {_prefix_hint(found, tables)}", 400))
    values = fill_params(raw_values)
    out_space = values.get("out") if book is not None else None
    if out_space is not None and (not isinstance(out_space, str) or not _OUT.fullmatch(out_space)):
        raise ToolFail(
            f"params.out={snippet(repr(out_space), 40)} is not a handle prefix",
            hint="Pass at most 41 letters, digits, '_', '-' or '.', starting with a letter or digit, e.g. params={'out': 'storm_comms'}.",
        )

    if book is not None and not data_problems and isinstance(values.get("prefix"), str):
        missing, missing_hint = _missing_tables(str(scenario), book, steps, values["prefix"])
        if missing:
            shown = ", ".join(f"{values['prefix']}.{t}" for t in missing[:4]) + (f" +{len(missing) - 4} more" if len(missing) > 4 else "")
            if stop_on_error and not dry_run:
                raise ToolFail(f"{title}: no table {shown}", hint=missing_hint)
            if stop_on_error:
                data_problems.append(snippet(f"no table {shown}, so a run stops before step 1. {missing_hint}", 400))
            else:
                carry_on = f"no table {shown}, so the steps reading it will fail"
                warnings.append(snippet(f"no table {shown}: the steps reading it will fail ({missing_hint})", 300))

    as_of = values.get("as_of")
    replay = None
    plan: list[tuple[str, dict[str, Any], str]] = []
    applied, not_cut = [], []
    cut_at = None
    if as_of is not None:
        if not isinstance(as_of, str):
            raise ToolFail(f"params.as_of={snippet(repr(as_of), 40)} is not an ISO time", hint="Pass a text time, e.g. params={'as_of': '2026-11-13T14:30:00Z'}.")
        cut_at = parse_time(as_of, "params.as_of")
        as_of = iso(cut_at)
        values["as_of"] = as_of
    for name, args, label in checked:
        args = dict(args)
        for arg, raw in list(args.items()):
            if raw == "{as_of}" and as_of is None:
                del args[arg]
        if as_of is not None:
            accepted = inspect.signature(registry[name]).parameters
            target = "as_of" if "as_of" in accepted else _AS_OF_ALIAS.get(name)
            if target and target in accepted:
                own = _fill_params_only(args.get(target), values)
                if own is None or own == as_of:
                    args[target] = as_of
                    applied.append(label)
                elif isinstance(own, str) and not _has_ref(own) and not placeholders(own):
                    try:
                        later = parse_time(own, f"step {len(plan) + 1} ({name}) {target}") > cut_at
                    except ToolFail:
                        later = False
                    if later:
                        args[target] = as_of
                    applied.append(label)
                else:
                    not_cut.append(label)
            elif name not in ROW_WISE or _reads_whole_table(name, args, values):
                not_cut.append(label)
        plan.append((name, args, label))
    if as_of is not None:
        uncut: set[str] = set(not_cut)
        cut: set[str] = set(applied)
        before = None
        for name, args, label in plan:
            if label not in cut and label not in uncut:
                refs = [before if r == "prev" else r for r in _labels_in(args)]
                if refs:
                    (cut if all(r in cut for r in refs) else uncut).add(label)
                else:
                    (uncut if name in _FEED_READERS else cut).add(label)
            before = label
        follows = [lab for _n, _a, lab in plan if lab in cut and lab not in applied]
        late_steps = [lab for _n, _a, lab in plan if lab in uncut]
        replay = {"as_of": as_of, "applied_to": applied, "inputs_cut": follows or None, "not_cut": late_steps or None}
        if late_steps:
            tools = sorted({n for n, _a, lab in plan if lab in uncut})
            warnings.append(snippet(f"as_of not applied to steps {late_steps} ({', '.join(tools)}): their numbers may include later data", 300))
        late = [k for k, ref in wanted_kpis.items() if set(_labels_in(ref, kpi=True)) & uncut]
        if late:
            replay["kpis_not_cut"] = late
            warnings.append(f"{len(late)} kpi{'s' if len(late) != 1 else ''} (replay.kpis_not_cut) come from steps that read data after as_of")

    outputs = _outputs(plan, values)
    owners_now = _made_by(outputs)
    others = {h: b for h, b in owners_now.items() if book is None or b != str(scenario)}
    own_tables = set(owners_now)
    if others:
        owners = sorted(set(others.values()))
        shown = ", ".join(list(others)[:4]) + (f" +{len(others) - 4} more" if len(others) > 4 else "")
        if book is not None and "out" not in given:
            space = out_space or _space(next(iter(others))) or "out"
            suggest = f"{space}_{str(scenario).split('_')[0]}"
            fail = ToolFail(
                f"{title} would replace {len(others)} table{'s' if len(others) != 1 else ''} that {', '.join(owners)} saved: {shown}",
                hint=f"Pass params={{'out': '{suggest}'}} to save this run's tables as {suggest}.<name> (it still reads {values.get('prefix')}.*), or params={{'out': '{space}'}} to replace them.",
            )
            if not dry_run:
                raise fail
            warnings.append(snippet(f"{fail.error}: {fail.hint}", 300))
        else:
            warnings.append(snippet(f"replaces {len(others)} table{'s' if len(others) != 1 else ''} that {', '.join(owners)} saved: {shown}", 200))

    plan = [(name, _validate(i, name, registry[name], args, values), label) for i, (name, args, label) in enumerate(plan, start=1)]
    problems = _problems(plan, wanted_kpis, values, registry)
    marked = _repaired_steps(plan, values, registry)
    refusals = _refusals(plan, marked)
    if refusals and not dry_run:
        raise ToolFail(
            refusals[0] + (f" (+{len(refusals) - 1} more signing steps)" if len(refusals) > 1 else ""),
            hint=refuse_repaired(()).hint,
        )
    problems = data_problems + refusals + problems
    if dry_run:
        chain = " > ".join(n for n, _a, _l in plan)
        lines = [
            {"step": i, "tool": n, "as": label, "args": sorted(a), "params": placeholders(steps[i - 1].get("args") or {}) or None}
            for i, (n, a, label) in enumerate(plan, start=1)
        ]
        if problems:
            head = f"plan has {len(problems)} problem{'s' if len(problems) != 1 else ''}: "
            summary = head + _clip(problems[0], 160 - len(head))
        elif carry_on:
            head = f"plan is valid with stop_on_error=false: {len(plan)} steps; "
            summary = head + _clip(carry_on, 160 - len(head))
        else:
            summary = fit_summary(f"plan is valid: {len(plan)} steps ({chain})", (), 160)
        shown_params = [{k: v for k, v in p.items() if k != "synthetic_only" or v} for p in declared] or None
        result = ok(
            summary,
            valid=not problems,
            problems=problems[:20] or None,
            more=max(0, len(problems) - 20),
            steps=lines,
            params=shown_params,
            replay=replay,
            warnings=warnings or None,
        )
        for shrink in ("step params", "meanings", "args"):
            if len(dumps(result)) <= RESULT_CHARS:
                break
            if shrink == "step params":
                for line in lines:
                    line.pop("params", None)
            elif shrink == "meanings" and shown_params:
                result["params"] = [{k: v for k, v in p.items() if k != "meaning"} for p in shown_params]
                result["hint"] = "playbook(scenario=...) gives each param's meaning and each step's arguments."
            elif shrink == "args":
                for line in lines:
                    line.pop("args", None)
        return result
    for i, (name, args, _label) in enumerate(plan, start=1):
        for p in placeholders(args):
            if p not in values:
                raise ToolFail(f"step {i} ({name}): placeholder {{{p}}} has no value", hint=f"Pass params={{'{p}': ...}}")

    prefix = values.get("prefix") if isinstance(values.get("prefix"), str) else None
    results: dict[str, Any] = {}
    lines: list[dict[str, Any]] = []
    handles: dict[str, str] = {}
    failures: list[dict[str, Any]] = []
    full_summaries: dict[int, str] = {}
    used_device = None
    broken: set[str] = set()
    not_run: list[str] = []
    store_notes: list[str] = []
    outside: list[str] = []
    for i, (name, args, label) in enumerate(plan, start=1):
        where = f"step {i} ({name})"
        after = sorted({x for x in _labels_in(args) if x in broken or (x == "prev" and lines and not lines[-1]["ok"])})
        if after:
            lines.append({"step": i, "tool": name, "as": label, "ok": False, "error": f"not run: uses {', '.join('$' + x for x in after)}"})
            not_run.append(label)
            broken.add(label)
            continue
        mark = _result._REPAIRED.set(_result._REPAIRED.get() if label in marked else None) if repaired_arguments() else None
        try:
            call_args = _validate_filled(i, name, registry[name], args, _fill(args, results, values, where))
            missing = [r for r in _required(registry[name]) if r not in call_args]
            if missing:
                raise ToolFail(f"{where}: required argument(s) {missing} not given", hint=f"{name} accepts: {list(inspect.signature(registry[name]).parameters)}")
            out = registry[name](**call_args)
        except Exception as exc:
            if isinstance(exc, ToolFail):
                error, hint = exc.error, exc.hint
                if prefix and "{prefix}" in str(steps[i - 1].get("args")):
                    hint = _missing_prefix_hint(error, prefix) or hint
                    if book is not None and "column" in error.lower():
                        hint = _with_table_notes(hint, steps[i - 1], book, prefix)
            else:
                error = f"{name} stopped with {type(exc).__name__}: {snippet(str(exc), 100)}"
                hint = f"Run {name} on its own with the same arguments to see the problem, or pass stop_on_error=false to carry on."
            failure = {"step": i, "tool": name, "as": label, "error": snippet(error, 200), "hint": snippet(hint, 200) if hint else None}
            failures.append(failure)
            broken.add(label)
            lines.append({"step": i, "tool": name, "as": label, "ok": False, "error": snippet(error, 60)})
            if stop_on_error:
                if book is not None:
                    _record(str(scenario), handles, out_space if isinstance(out_space, str) else None)
                completed = lines[:-1]
                if len(dumps(completed)) > RESULT_CHARS - 800:
                    completed = [{**c, "summary": _clip(full_summaries.get(c["step"], ""), 60)} if c.get("summary") else c for c in completed]
                raise ToolFail(
                    f"{where} failed: {error}",
                    hint=hint or f"Fix step {i}'s arguments and run again; completed steps are listed.",
                    completed=completed,
                    handles=handles,
                ) from None
            continue
        finally:
            if mark is not None:
                _result._REPAIRED.reset(mark)
        results[label] = out
        results["prev"] = out
        used_device = out.get("device") or used_device
        full_summaries[i] = str(out.get("summary") or "")
        lines.append({"step": i, "tool": name, "as": label, "ok": True, "summary": _clip(full_summaries[i], STEP_CHARS), "ms": out.get("ms")})
        if isinstance(out.get("handle"), str):
            handles[label] = out["handle"]
            if book is not None and isinstance(out_space, str) and not out["handle"].startswith(out_space + "."):
                outside.append(out["handle"])
        for w in out.get("warnings") or []:
            if isinstance(w, str) and any(p in w for p in _STORE_WARNINGS):
                named = re.search(r"replaced the existing handle '([^']+)'", w)
                if named and named.group(1) in own_tables:
                    continue
                store_notes.append(f"step {i} ({label}): {w}")

    if used_device:
        device.mark()
    if book is not None:
        _record(str(scenario), handles, out_space if isinstance(out_space, str) else None)
    if outside:
        warnings.append(snippet(f"saved outside out prefix '{out_space}': {sorted(set(outside))}; another run can replace them", 200))
    if store_notes:
        warnings += [snippet(n, 200) for n in store_notes[:3]] + ([f"+{len(store_notes) - 3} more store warnings from steps"] if len(store_notes) > 3 else [])
    scoreboard: dict[str, Any] = {}
    idle_kpis = []
    for kpi, ref in wanted_kpis.items():
        where = f"kpi '{kpi}'"
        if set(_labels_in(ref, kpi=True)) & broken:
            scoreboard[kpi] = None
            idle_kpis.append(kpi)
            continue
        try:
            value = _kpi(ref, results, values, where)
        except ToolFail as exc:
            scoreboard[kpi] = None
            warnings.append(snippet(f"{where} not computed: {exc.error.removeprefix(where + ': ')}", 160))
            continue
        if isinstance(value, (dict, list)) and len(dumps(value)) > KPI_CHARS:
            keys = list(value)[:8] if isinstance(value, dict) else f"a list of {len(value)}"
            scoreboard[kpi] = None
            warnings.append(snippet(f"{where} not computed: '{snippet(str(ref), 40)}' is an object, not a number; refer to one key of it ({keys})", 200))
            continue
        scoreboard[kpi] = snippet(value, KPI_CHARS) if isinstance(value, str) else value
    if idle_kpis:
        warnings.append(snippet(f"kpis not computed because their step failed: {idle_kpis}", 300))
    if replay is not None and handles:
        warnings.append(f"saved handles now hold the state as of {as_of}; rerun without as_of for the latest")

    done = sum(1 for line in lines if line["ok"])
    head = f"{title + ': ' if title else ''}{done} of {len(plan)} steps ok"
    order = list(wanted_kpis)
    headline = [k for k in ((book or {}).get("headline") or []) if k in scoreboard]
    order = headline + [k for k in order if k not in headline]
    clauses = []
    for k in order:
        v = scoreboard.get(k)
        if isinstance(v, bool) or not isinstance(v, (int, float, str)) or (isinstance(v, str) and len(v) > 40):
            continue
        clauses.append(f"{k} {sig(v, 4) if isinstance(v, float) else v}")
    result = ok(
        fit_summary(head, clauses, 160),
        steps=lines,
        handles=handles,
        kpis=scoreboard or None,
        failed=failures or None,
        not_run=not_run or None,
        replay=replay,
        warnings=warnings or None,
    )
    _fit_lines(result, full_summaries)
    return result


def _shared_space(handles: list[str]) -> str | None:
    """The longest dot-prefix every handle starts with ('a.b' for 'a.b.x' and 'a.b.y'), or None."""
    if not handles or not all(isinstance(h, str) and "." in h for h in handles):
        return None
    for space in reversed(_spaces(handles[0])):
        if all(h.startswith(space + ".") and len(h) > len(space) + 1 for h in handles):
            return space
    return None


def _fit_lines(result: dict[str, Any], full: dict[int, str]) -> None:
    """Shorten the result until it fits about 4,000 characters, the most useful text last to go: step summaries
    to 100 then 80 characters, per-step times, summaries down to 45, the tail of long failure and warning lists,
    the shared prefix of the handles (written once as handles_prefix), the tool names of ok steps, summaries down
    to 25, then whole summaries (first steps first). Summaries keep whole clauses (_clip)."""

    def fits() -> bool:
        return len(dumps(result)) <= RESULT_CHARS

    def clip_all(limit: int) -> None:
        for line in result["steps"]:
            if line.get("summary") and line["step"] in full:
                line["summary"] = _clip(full[line["step"]], limit)

    def longest(low: int, high: int) -> bool:
        """The longest summaries (between low and high characters) that fit; False when even `low` does not."""
        clip_all(low)
        if not fits():
            return False
        while low < high:
            mid = (low + high + 1) // 2
            clip_all(mid)
            if fits():
                low = mid
            else:
                high = mid - 1
        clip_all(low)
        return True

    for limit in (100, 80):
        if fits():
            return
        clip_all(limit)
    if fits():
        return
    for line in result["steps"]:
        line.pop("ms", None)
    if fits() or longest(45, 80):
        return
    failed = result.get("failed") or []
    if len(failed) > 3:
        result["failed"] = failed[:3] + [{k: v for k, v in f.items() if k != "hint"} for f in failed[3:]]
        if not fits() and len(failed) > 5:
            result["failed"] = result["failed"][:5]
            result["failed_more"] = len(failed) - 5
    warnings = result.get("warnings") or []
    if not fits() and len(warnings) > 6:
        result["warnings"] = warnings[:6] + [f"+{len(warnings) - 6} more warnings"]
    if not fits():
        for line in result["steps"]:
            if line.get("error"):
                line["error"] = snippet(line["error"], 40)
    if fits() or longest(45, 80):
        return
    handles = result.get("handles") or {}
    shared = _shared_space(list(handles.values()))
    if shared and len(handles) > 1:
        short = {k: v[len(shared) + 1 :] for k, v in handles.items()}
        rebuilt = {}
        for key, value in result.items():
            if key == "handles":
                rebuilt["handles_prefix"] = shared + "."
                rebuilt["handles_note"] = "full handle = handles_prefix + value"
                value = short
            rebuilt[key] = value
        result.clear()
        result.update(rebuilt)
        if fits() or longest(45, 80):
            return
    for line in result["steps"]:
        if line.get("ok"):
            line.pop("tool", None)
    result["tools_left_out"] = "ok steps show label and summary only; playbook(scenario=...) lists each step's tool"
    if fits() or longest(40, 80) or longest(25, 80):
        return
    result["summaries_left_out"] = 0
    for line in result["steps"]:
        if fits():
            break
        if line.get("ok") and line.pop("summary", None) is not None:
            result["summaries_left_out"] += 1
