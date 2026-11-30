"""Playbook packs: the shared reading of their format, and one MCP prompt per pack.

A playbook is a pack file `ponder/packs/playbook.<name>.json`:

    title     short name
    problem   the situation and the decision to be made
    keywords  optional words that help playbook(problem=...) pick this book
    data      the kinds of table the chain reads
    params    values for {name} placeholders in step arguments, either {name: default} or
              {name: {"default": ..., "meaning": "...", "synthetic_only": true}}; a default may
              itself hold a placeholder ('{prefix}.reports')
    steps     [{tool, as, args, why, needs, passes}]  in order; "$label.handle" passes an earlier result on;
              `passes` (optional) names the argument whose result later steps read when this step is
              skipped for lack of data (a step that only adds columns, such as resolve_assets)
    gates     points where a person must approve before anything goes further
    kpis      label -> "$label.key" references (or '=' arithmetic) pulled into a scoreboard
    headline  optional list of KPI names to put first in the run summary
    board     render_board arguments used by `ponder demo --board`

The same file drives the `playbook` tool, `run_pipeline(scenario=...)`, the demo and the prompt
below, so they can never disagree. The helpers here are the one reading of the params block
(tools import them from this module, never from each other).
"""

from __future__ import annotations

import copy
import json
import re
from typing import Any

from .core.packs import available, pack

PARAM = re.compile(r"\{([A-Za-z_]\w*)\}")
"""A {name} placeholder inside a step argument, a KPI or a param default."""

RESERVED = ("as_of", "out", "have")
"""Params every saved playbook accepts without declaring them (see run_pipeline)."""

_WHOLE = re.compile(r"^\$([A-Za-z_]\w*)((?:\.[\w-]+)*)$")
_INLINE = re.compile(r"\$\{([A-Za-z_]\w*)((?:\.[\w-]+)*)\}")
_CALC_REF = re.compile(r"\$([A-Za-z_]\w*)")

_KNOWN: dict[str, tuple[str, bool | str]] = {
    "prefix": ("handle prefix of the tables to read ('<prefix>.reports', ...); generate_scenario prints it", False),
    "arrival_per_hour": ("reports arriving per hour in the queue model; drives the efficiency KPIs", "number"),
    "burst_min": ("last-gasp messages per feeder in 5 minutes that count as a burst", False),
    "needle": ("the one report text to look for among the noise", False),
    "rumour": ("the rumour to find facts against, in plain words", False),
    "sender": ("who the signed statement is from; the default is the synthetic utility", True),
    "issue_time": ("ISO time the statement is issued; the default is a synthetic time", True),
    "as_of": ("replay time: every step that accepts as_of (retrieve: until) sees only data known by then", False),
    "out": ("handle prefix for the tables the run writes (default: prefix), to keep two playbooks' results apart", False),
    "have": ("kinds of data you have, as in playbook(have=...): steps needing anything else are skipped", False),
}


def book_params(book: dict[str, Any]) -> list[dict[str, Any]]:
    """The params block as [{name, default, meaning, synthetic_only}], accepting both pack forms."""
    out = []
    for name, spec in (book.get("params") or {}).items():
        meaning, flag = _KNOWN.get(str(name), ("", False))
        form = isinstance(spec, dict) and "default" in spec
        default = spec.get("default") if form else spec
        if flag == "number":
            flag = isinstance(default, (int, float)) and not isinstance(default, bool)
        row = {
            "name": str(name),
            "default": default,
            "meaning": (str(spec.get("meaning") or meaning) if form else meaning) or None,
            "synthetic_only": bool(spec.get("synthetic_only", flag)) if form else bool(flag),
        }
        out.append(row)
    return out


def param_defaults(book: dict[str, Any]) -> dict[str, Any]:
    """{name: default} from the params block (either form)."""
    return {p["name"]: p["default"] for p in book_params(book)}


def default_prefix(book: dict[str, Any]) -> str | None:
    value = param_defaults(book).get("prefix")
    return str(value) if isinstance(value, str) and value else None


def run_call(name: str, book: dict[str, Any], have: list[str] | None = None) -> str:
    """The one call that runs the whole book (or, with `have`, its steps for that data), with the prefix spelt out."""
    params = {"prefix": default_prefix(book)} if default_prefix(book) else {}
    if have is not None:
        params["have"] = list(have)
    return f"run_pipeline(scenario='{name}', params={params})" if params else f"run_pipeline(scenario='{name}')"


def placeholders(obj: Any) -> list[str]:
    """The {name} placeholders inside any JSON-like value, in order of first appearance."""
    seen: list[str] = []
    for found in PARAM.findall(json.dumps(obj, default=str)):
        if found not in seen:
            seen.append(found)
    return seen


def fill_params(values: dict[str, Any], rounds: int = 3) -> dict[str, Any]:
    """Param values with placeholders inside string defaults filled from the other values ('{prefix}.reports')."""
    out = dict(values)
    for _ in range(rounds):
        changed = False
        for key, value in out.items():
            if not isinstance(value, str) or not PARAM.search(value):
                continue
            whole = PARAM.fullmatch(value)
            if whole and whole.group(1) in out and whole.group(1) != key:
                new = out[whole.group(1)]
            else:
                new = PARAM.sub(lambda m: str(out[m.group(1)]) if m.group(1) in out and m.group(1) != key else m.group(0), value)
            if new != value:
                out[key] = new
                changed = True
        if not changed:
            break
    return out


def book_needs(book: dict[str, Any]) -> list[str]:
    """The kinds of data the steps of a book need ('reports', 'meters', ...), in order of first use."""
    out: list[str] = []
    for step in book.get("steps") or []:
        for need in (step.get("needs") or []) if isinstance(step, dict) else []:
            n = str(need).strip().lower()
            if n not in out:
                out.append(n)
    return out


def book_kinds(book: dict[str, Any]) -> list[str]:
    """Every kind of data a book names: what its steps need, then the other tables of its data list ('history')."""
    return list(dict.fromkeys(book_needs(book) + list(data_notes(book))))


def data_notes(book: dict[str, Any]) -> dict[str, str]:
    """{table: its note} from the book's data list: 'sensors (sensor_id, asset_id, state)' -> {'sensors': 'sensor_id, asset_id, state'}."""
    out: dict[str, str] = {}
    for entry in book.get("data") or []:
        text = str(entry).strip()
        name, _, rest = text.partition("(")
        out[name.strip().lower()] = rest.rsplit(")", 1)[0].strip()
    return out


def labels_in(value: Any) -> list[str]:
    """Step labels a step argument or KPI refers to ($label..., ${label...} or '=' arithmetic over them)."""
    if isinstance(value, dict):
        return [x for v in value.values() for x in labels_in(v)]
    if isinstance(value, list):
        return [x for v in value for x in labels_in(v)]
    if not isinstance(value, str):
        return []
    if value.startswith("="):
        return _CALC_REF.findall(value)
    whole = _WHOLE.match(value)
    return ([whole.group(1)] if whole else []) + [m[0] for m in _INLINE.findall(value)]


def _replace_whole(value: Any, old: str, new: str) -> Any:
    """Every whole-string reference '$<old>.handle' (or '$<old>') inside a value replaced by the literal `new`."""
    if isinstance(value, dict):
        return {k: _replace_whole(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_whole(v, old, new) for v in value]
    if isinstance(value, str):
        m = _WHOLE.match(value)
        if m and m.group(1) == old and m.group(2) in ("", ".handle"):
            return new
    return value


_OUTPUT_ARGS = frozenset({"save_as", "name", "append_to", "registry", "out_path", "export_to"})
_TABLE = re.compile(r"^\{prefix\}\.([\w.-]+)$")


def _replace_label(value: Any, old: str, new: str) -> Any:
    """'$<old>' and '$<old>.handle' (whole values) replaced by '$<new>.handle'."""
    if isinstance(value, dict):
        return {k: _replace_label(v, old, new) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace_label(v, old, new) for v in value]
    if isinstance(value, str):
        m = _WHOLE.match(value)
        if m and m.group(1) == old and m.group(2) in ("", ".handle"):
            return f"${new}.handle"
    return value


def plan_steps(book: dict[str, Any], have: list[str] | None) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any], list[str]]:
    """Steps kept for the data in `have`, steps skipped (and why), kpis kept, kpis dropped.

    A step needing data not in `have` is skipped, and so is every step that uses the result of a skipped
    step; a skipped step lists the data it lacks under `needs` (for one that uses a skipped step: the
    data that step lacked) and the results it lacks under `uses`. Two exceptions keep the chain going:
    the shared evidence table (when the step that creates it is skipped, the first surviving step that
    appends to it creates it instead, save_as '<prefix>.evidence', and later references name that handle),
    and a step marked `"passes": "<arg>"` (one that only adds columns, such as resolve_assets): when it is
    skipped, later steps read what it was given in that argument instead (listed as `passes_on`).
    A kept step's optional table argument for data not in `have` (extract_signals' gazetteer, score_sources'
    history) is left out and listed under `without`.
    """
    raw = [s for s in book.get("steps") or [] if isinstance(s, dict)]
    labels = [str(s.get("as") or f"s{i}") for i, s in enumerate(raw, start=1)]
    owned = {str(h).strip().lower() for h in have} if have is not None else None
    kinds = set(book_needs(book)) | set(data_notes(book))
    passed: dict[str, str] = {}
    roots: dict[str, str] = {}
    for s in raw:
        m = _WHOLE.match(str((s.get("args") or {}).get("append_to") or ""))
        if m and m.group(1) in labels:
            root = raw[labels.index(m.group(1))]
            save = (root.get("args") or {}).get("save_as")
            roots[m.group(1)] = save if isinstance(save, str) and "$" not in save else "{prefix}.evidence"
    kept, skipped = [], []
    gone: dict[str, list[str]] = {}
    lacked: dict[str, list[str]] = {}
    created: dict[str, bool] = {}
    for i, (s, label) in enumerate(zip(raw, labels), start=1):
        needs = [str(n).strip().lower() for n in s.get("needs") or []]
        missing = [n for n in needs if owned is not None and n not in owned]
        if missing:
            entry: dict[str, Any] = {"step": i, "tool": s.get("tool"), "needs": missing}
            through = _WHOLE.match(str((s.get("args") or {}).get(str(s.get("passes") or "")) or ""))
            source = passed.get(through.group(1), through.group(1)) if through and through.group(2) in ("", ".handle") else None
            if source and source in labels[: i - 1] and source not in gone:
                passed[label] = source
                lacked[label] = missing
                entry["passes_on"] = f"${source}"
            else:
                gone[label] = lacked[label] = missing
            skipped.append(entry)
            continue
        args = copy.deepcopy(s.get("args") or {})
        for old, new in passed.items():
            args = _replace_label(args, old, new)
        without = []
        if owned is not None:
            for arg, value in list(args.items()):
                m = _TABLE.match(value) if isinstance(value, str) else None
                if m and arg not in _OUTPUT_ARGS and m.group(1) in kinds and m.group(1) not in owned and m.group(1) not in needs:
                    del args[arg]
                    without.append(arg)
        m = _WHOLE.match(str(args.get("append_to") or ""))
        if m and m.group(1) in gone and m.group(1) in roots:
            if not created.get(m.group(1)):
                args.pop("append_to")
                args["save_as"] = roots[m.group(1)]
                created[m.group(1)] = True
            else:
                args["append_to"] = roots[m.group(1)]
        for root, handle in roots.items():
            if root in gone and created.get(root):
                args = _replace_whole(args, root, handle)
        uses = sorted({x for x in labels_in(args) if x in gone or x in passed})
        if uses:
            lacking = list(dict.fromkeys(n for u in uses for n in lacked[u]))
            skipped.append({"step": i, "tool": s.get("tool"), "uses": [f"${u}" for u in uses], "needs": lacking})
            gone[label] = lacked[label] = lacking
            continue
        row = {"step": i, "tool": s.get("tool"), "as": label, "args": args, "why": s.get("why"), "needs": needs or None}
        if without:
            row["without"] = without
        kept.append(row)
    kpis = {k: v for k, v in (book.get("kpis") or {}).items() if not set(labels_in(v)) & (set(gone) | set(passed))}
    dropped = [k for k in (book.get("kpis") or {}) if k not in kpis]
    return kept, skipped, kpis, dropped


def instructions(name: str) -> str:
    """The text an agent is given to work a scenario with the ponder tools."""
    book: dict[str, Any] = pack("playbook", name)
    lines = [
        f"Situation: {book.get('problem', name)}",
        "",
        "Work it with the ponder tools. Rules of the road:",
        "- Read only each result's `summary` and the few rows returned; pass `handle` values to the next tool instead of copying data.",
        "- Check `used` (auto-detected columns) on the first call against any new table and correct it with the `*_field` arguments.",
        "- If a call returns ok:false, apply its `hint` and retry once.",
        "- Never present an unverified item as fact. Life-safety reports are acted on before they are verified.",
        "",
        "Steps:",
    ]
    for i, step in enumerate(book.get("steps") or [], start=1):
        args = json.dumps(step.get("args") or {}, separators=(",", ":"))
        lines.append(f"{i}. {step['tool']}({args})  -> ${step.get('as') or f's{i}'}  {('# ' + step['why']) if step.get('why') else ''}".rstrip())
    params = book_params(book)
    if params:
        lines += ["", "Parameters ({name} in the steps; pass your own in params=):"]
        for p in params:
            note = f" - {p['meaning']}" if p.get("meaning") else ""
            flag = " (synthetic default: pass your own on real data)" if p.get("synthetic_only") else ""
            lines.append(f"- {p['name']} = {json.dumps(p['default'], default=str)}{note}{flag}")
        lines.append("- as_of (optional) = a replay time; it is applied to every step that accepts it.")
        lines.append("- out (optional) = handle prefix for the tables the run writes (default: prefix); keeps two playbooks on one prefix apart.")
        lines.append("- have (optional) = the kinds of data you have, e.g. ['reports', 'official']; steps needing other data are skipped.")
    if book.get("gates"):
        lines += ["", "A person must approve before:"] + [f"- {g}" for g in book["gates"]]
    if book.get("kpis"):
        lines += ["", "Report these numbers at the end: " + ", ".join(book["kpis"])]
    lines += ["", f"To run the whole chain in one call: {run_call(name, book)}."]
    return "\n".join(lines)


def register_prompts(server: Any) -> None:
    """Register one MCP prompt per playbook pack."""
    for name in available("playbook"):
        book = pack("playbook", name)

        def make(scenario: str):
            def prompt() -> str:
                return instructions(scenario)

            prompt.__name__ = f"solve_{scenario}"
            prompt.__doc__ = f"Instructions for working the {scenario} scenario with the ponder tools."
            return prompt

        server.prompt(
            name=f"solve_{name}",
            title=book.get("title", name),
            description=str(book.get("problem", name))[:300],
        )(make(name))
