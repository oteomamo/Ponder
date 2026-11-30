"""build_timeline: merge event tables into one ordered timeline per entity and check its logic.

Labels (entity names, ids, kinds) are matched on the CPU; ordering, gaps, the supersedes chain, order
rules and near-simultaneous pairs are tensor kernels on the compute device. Which rows a supersedes link
or an expiry time retires is decided by core.registry.currency, the one rule every registry reader uses
(a link to a later statement is ignored; a statement is still in force at exactly its expires_at).

A table with a supersedes or expiry column is a STATEMENT table: each of its rows stays in force until it
is replaced or expires, so two in-force statements of one entity that assert different kinds are a
conflict (state 'CONFLICT', or the most restrictive kind when `severity` ranks them). Other tables are
EVENT tables: the latest event is the state, and only events of different tables within skew_s can
contradict each other.

No event is dropped for want of an entity: it goes on the timeline '(none)' (kept, no state, not checked).
Life-safety events (a `life_safety` flag that is true or unknown, or a kind / hazard on the life-safety
list) are in addition kept when they have no time, never retired by a supersedes link or an expiry time,
and never ranked below other entities. This is not configurable.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, cut_as_of, device, dumps, get_store, iso, ok, parse_time, registry, require, resolve, roles, save, schema, seconds, sig, snippet, tool
from ..core.data import _ROLE_NAMES, looks_like_path
from ..core.safety import FLAG_COLUMNS, HAZARD_COLUMNS, UNKNOWN_STATUS
from ..core.safety import life_safety as safety_rule
from ..core.store import handle_name

_KIND_NAMES = ("event_type", "event", "kind", "level", "type", "state", "status", "action", "topic", "hazard", "claim_type", "label")
_SUBJECT_KINDS = frozenset({"topic", "hazard", "claim_type", "label"})
_POINT_TYPES = frozenset({"status", "analog", "digital", "amps", "amp", "kv", "kw", "mw", "mvar", "hz", "volts", "voltage", "current", "power", "temp", "temperature", "flow", "pressure", "level"})
_SUBJECT_NAMES = ("topic", "area", "subject", "thread", "category", "channel")
_RULE = re.compile(r"^\s*(.+?)\s+before\s+(.+?)\s*$", re.I)
_SHORT_ID = re.compile(r"^(?:[a-z]id|.+[_-]id|id)$")
_WITHIN = re.compile(r"^(.+?)\s+within\s+(.+)$", re.I)
_SPAN = re.compile(r"^(\d+(?:\.\d+)?)\s*([a-z]*)$", re.I)
_UNIT_S = {
    "": 1, "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
    "d": 86400, "day": 86400, "days": 86400,
}
_RULE_HINT = "Write 'A before B', optionally with a horizon: 'FAULT before TRIP' or 'LAST_GASP before POWER_RESTORE within 3600' (seconds; '30 min' and '2 h' also work)."
_TABLE_KEY_HINT = "Use a table name from tables (e.g. events, events_2) or its index."
_MAX_RULES = 16
_MAX_PAIRS = 5_000_000
_IDS_SHOWN = 5
_LIFE_SHOWN = 3
_VIOLATIONS_SHOWN = 1
_CONFLICTS_NAMED = 3
NO_ENTITY = "(all)"
UNASSIGNED = "(none)"
CONFLICT = "CONFLICT"
_LIFE_KINDS = frozenset(schema.LIFE_SAFETY_HAZARDS)


def _restrictive(kind: str) -> int:
    """0 (order) .. 5 (released): how restrictive a kind name reads, for ordering a suggested severity list
    (core.registry.restrictive, the rule check_authenticity uses to name the most protective statement)."""
    return registry.restrictive(kind)


def _first_present(df: pd.DataFrame, names: tuple[str, ...], exclude: set[str] | frozenset[str] = frozenset()) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower and lower[n] not in exclude), None)


def _is_json_text(ref: Any) -> bool:
    return isinstance(ref, str) and ref.lstrip()[:1] in ("[", "{")


def _table(source: Any, what: str) -> pd.DataFrame:
    """core.resolve with a guard for records passed as one JSON string.

    JSON text is parsed here, before anything probes it as a file path (the operating system refuses a path
    that long with an OSError), and a parse error names an example this tool accepts.
    """
    if _is_json_text(source):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"{what} looks like JSON but does not parse: {exc.msg} at character {exc.pos}",
                hint=f'Pass {what} as a handle, a file path, or a list of records such as [{{"id": "e1", "asset_id": "TX1", "event_type": "LAST_GASP", "time": "2026-11-13T14:00:00Z"}}].',
            ) from exc
    try:
        return resolve(source, what=what)
    except OSError as exc:
        raise ToolFail(
            f"{what} is not a handle, a file path or records",
            hint=f"{get_store().suggest(str(source)[:64])} Pass a handle, an absolute file path, or a list of records.",
        ) from exc


def _table_name(ref: Any, index: int, taken: set[str]) -> str:
    if isinstance(ref, str) and not _is_json_text(ref):
        text = ref.strip()
        name = handle_name(text) if get_store().has(text) else (Path(text).stem if looks_like_path(text) else text)
    else:
        name = "events" if index == 0 else f"events_{index + 1}"
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:40] or f"table_{index + 1}"
    base, k = name, 2
    while name in taken:
        name, k = f"{base}_{k}", k + 1
    taken.add(name)
    return name


def _per_table(value: Any, names: list[str], what: str) -> list[tuple[str | None, bool]]:
    """(column, named for this very table) per table. A string applies to every table; a dict maps a table
    name (as in `tables`) or its index to a column, and tables it leaves out are auto-detected."""
    if value is None or isinstance(value, str):
        field = value.strip() if isinstance(value, str) and value.strip() else None
        return [(field, False)] * len(names)
    if not isinstance(value, dict):
        raise ToolFail(f"{what} must be a column name or a {{table: column}} map", hint=f"Pass {what}='asset_id', or {what}={{'{names[0]}': 'asset_id'}}.")
    out: list[tuple[str | None, bool]] = [(None, False)] * len(names)
    unknown: list[str] = []
    for key, column in value.items():
        k = str(key).strip()
        if k in names:
            j = names.index(k)
        elif re.fullmatch(r"\d{1,4}", k) and int(k) < len(names):
            j = int(k)
        else:
            unknown.append(snippet(k, 40))
            continue
        if not isinstance(column, str) or not column.strip():
            raise ToolFail(f"{what}['{snippet(k, 40)}'] is not a column name", hint=f"Map each table to one column name, e.g. {what}={{'{names[j]}': 'asset_id'}}.")
        out[j] = (column.strip(), True)
    if unknown:
        raise ToolFail(f"{what} names tables that are not in this call: {unknown[:5]}; tables: {names[:10]}", hint=_TABLE_KEY_HINT)
    return out


def _as_ids(s: pd.Series) -> np.ndarray:
    """A column as id strings (None for missing); 12.0 becomes '12' so ids match across tables."""
    missing = s.isna().to_numpy()
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        num = pd.to_numeric(s, errors="coerce")
        whole = bool((num.dropna() % 1 == 0).all())
        text = (num.round().astype("Int64") if whole else num).astype(str).to_numpy(dtype=object)
    else:
        text = s.astype(str).str.strip().to_numpy(dtype=object)
        missing = missing | (text == "")
    text[missing] = None
    return text


def _filled(s: pd.Series) -> np.ndarray:
    """True where a cell holds a value (not missing, not blank text)."""
    return ~pd.isna(_as_ids(s))


def _lookup(keys: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Position of each wanted key in `keys` (its first occurrence), -1 when absent. A hash join on strings."""
    first = pd.Series(np.arange(len(keys), dtype=np.int64), index=pd.Index(keys, dtype=object))
    first = first[~first.index.duplicated()]
    return first.reindex(pd.Index(wanted, dtype=object)).fillna(-1).to_numpy(dtype=np.int64)


def _on_life_list(values: np.ndarray) -> np.ndarray:
    """True where a label, read loosely ('Wire Down', 'wire-down'), is on the schema's life-safety hazard list."""
    codes, labels = pd.factorize(values)
    if not len(labels):
        return np.zeros(len(values), dtype=bool)
    listed = np.array([re.sub(r"[^a-z0-9]+", "_", str(v).strip().lower()).strip("_") in _LIFE_KINDS for v in labels], dtype=bool)
    return (codes >= 0) & listed[codes]


def _life_safety(df: pd.DataFrame, kind: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(life, unknown flag, unknown status) per row, read with the one shared rule (core.safety.life_safety:
    flag columns, hazard columns, a 'treat as live' status, tier 0), plus a kind on the life-safety list.
    unknown flag: the table has a flag column but this row's flag is empty or unreadable, and nothing else
    marks it. unknown status: the row says so itself ('unverified_life_safety_unknown', crosscheck_reports).
    Both are protected like true. A table with no flag column at all (meter events, SCADA) is an event log,
    not a list of reports, so its rows are not unknown for want of one. Column names are matched
    case-insensitively."""
    wanted = (*FLAG_COLUMNS, *HAZARD_COLUMNS, "status", "tier")
    picked = [c for c in df.columns if str(c).lower() in wanted]
    view = df[picked].copy()
    view.columns = [str(c).lower() for c in picked]
    ls = safety_rule(view)
    life = _on_life_list(kind) | ls.life
    said_unknown = np.zeros(len(df), dtype=bool)
    for j, col in enumerate(view.columns):
        if col == "status":
            said_unknown |= (view.iloc[:, j].astype(str).str.strip().str.lower() == UNKNOWN_STATUS).to_numpy(dtype=bool)
    said_unknown &= ~life
    if not any(c in view.columns for c in FLAG_COLUMNS):
        return life, np.zeros(len(df), dtype=bool), said_unknown
    return life, ls.unknown & ~life & ~said_unknown, said_unknown


def _num(count: int, one: str, many: str | None = None) -> str:
    """'1 row' / '2 rows'."""
    return f"{count:,} {one if count == 1 else (many or one + 's')}"


def _fit(out: dict[str, Any], limit: int = 3900) -> dict[str, Any]:
    """Keep a default-sized result under `limit` characters: trailing rows move into `more` (they stay in the handle)."""
    rows = out.get("rows") or []
    while len(rows) > 1 and len(dumps(out)) > limit:
        rows.pop()
        out["more"] = int(out.get("more") or 0) + 1
    return out


def _parse_rules(order_rules: Any) -> list[tuple[str, str, str, float]]:
    """[(label, A, B, horizon seconds)] from 'A before B [within N [unit]]'."""
    if isinstance(order_rules, str):
        order_rules = [order_rules]
    out = []
    for raw in order_rules or []:
        shown = snippet(raw, 60)
        m = _RULE.match(str(raw))
        if not m:
            raise ToolFail(f"order rule '{shown}' is not 'A before B'", hint=_RULE_HINT)
        first, then = m.group(1).strip(), m.group(2).strip()
        if re.search(r"\sbefore\s", then, re.I):
            raise ToolFail(f"order rule '{shown}' chains more than two kinds", hint="Write one rule per pair: ['A before B', 'B before C'].")
        horizon = math.inf
        within = _WITHIN.match(then)
        if within:
            then, span = within.group(1).strip(), _SPAN.match(within.group(2).strip())
            unit = _UNIT_S.get(span.group(2).lower()) if span else None
            if unit is None or float(span.group(1)) <= 0:
                raise ToolFail(
                    f"order rule '{shown}': '{snippet(within.group(2), 30)}' is not a horizon",
                    hint="After 'within' give a positive duration: 'within 3600' (seconds), 'within 30 min' or 'within 2 h'.",
                )
            horizon = float(span.group(1)) * unit
        if first.upper() == then.upper():
            raise ToolFail(f"order rule '{shown}' names the same kind twice", hint=_RULE_HINT)
        out.append((f"{first} before {then}", first.upper(), then.upper(), horizon))
    if len(out) > _MAX_RULES:
        raise ToolFail(f"{len(out)} order rules given; at most {_MAX_RULES} per call", hint="Split the rules over several calls.")
    return out


def _severity(severity: Any) -> dict[str, int] | None:
    """{KIND: rank} from kinds listed most restrictive first; None when not given."""
    if severity is None:
        return None
    if isinstance(severity, str):
        severity = [p for p in re.split(r"[,>]", severity)]
    if not isinstance(severity, (list, tuple)) or not all(isinstance(v, str) for v in severity):
        raise ToolFail("severity must be a list of kinds", hint="List kinds most restrictive first, e.g. severity=['ORDER', 'WARNING', 'ALL_CLEAR'].")
    rank: dict[str, int] = {}
    for v in severity:
        key = v.strip().upper()
        if key and key not in rank:
            rank[key] = len(rank)
    return rank or None


def _and_list(parts: list[str]) -> str:
    return parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]


@tool
def build_timeline(
    events: Annotated[
        str | list[dict[str, Any]],
        Field(description='Main event table: an entity, a time and an event kind per row.'),
    ],
    more_events: Annotated[
        list[str | list[dict[str, Any]]] | None,
        Field(description="Further event tables to merge, e.g. ['scada_events', 'official']; each row keeps its source_table."),
    ] = None,
    entity_field: Annotated[
        str | dict[str, str] | None,
        Field(description="Entity column, e.g. 'asset_id' ('topic' for statements), or per table {'events': 'topic', 'events_2': 'road'}. A table with none goes on '(none)', or on one timeline '(all)' when no table has one."),
    ] = None,
    time_field: Annotated[str | None, Field(description='Event time column (detected per table).')] = None,
    kind_field: Annotated[
        str | dict[str, str] | None,
        Field(description="Event kind column, or per table {'events': 'kind'}; never the entity, time or id column. A table without one uses its own name as the kind."),
    ] = None,
    order_rules: Annotated[
        list[str] | None,
        Field(description="Orders that must hold per entity, e.g. ['FAULT before TRIP', 'LAST_GASP before POWER_RESTORE within 3600'] (seconds, or '30 min', '2 h'). Broken when a B has no earlier A and an A follows it; reported as ids [B, A] and the gap."),
    ] = None,
    skew_s: Annotated[
        float,
        Field(description='Clock skew tolerated between tables, seconds: closer cross-table events have untrusted order, and contradict if they assert different kinds of one vocabulary.', ge=0),
    ] = 60,
    supersedes_field: Annotated[
        str,
        Field(description='Column with the id of the event this one replaces. A table with it (or expires_field) holds statements, each in force until replaced or expired.'),
    ] = "supersedes",
    expires_field: Annotated[str, Field(description='Column with when an event stops applying (still in force at that time).')] = "expires_at",
    severity: Annotated[
        list[str] | None,
        Field(description="Statement kinds most restrictive first, e.g. ['ORDER', 'WARNING', 'ALL_CLEAR']: disagreeing in-force statements give the most restrictive (conflict: true) instead of 'CONFLICT'."),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Build the timeline as known at this time; expiry is judged then. Default: the latest event.'),
    ] = None,
    top_k: Annotated[int, Field(description='Entities to return; life-safety and problem entities first.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the merged timeline.')] = None,
) -> dict[str, Any]:
    """Merge event tables (meter events, SCADA, official statements) into one time-ordered timeline per entity and
    check its logic.

    Returns per entity: events, first and last time, state in force (CONFLICT when in-force statements disagree),
    superseded and expired statements, broken order rules, order-uncertain pairs and cross-table contradictions;
    saves the timeline. Kinds compare across tables only when both use the same names. Life-safety events are
    never retired. Not for anomalies in sensor readings (use detect_anomalies).
    """
    rules = _parse_rules(order_rules)
    if not (isinstance(skew_s, (int, float)) and not isinstance(skew_s, bool) and 0 <= skew_s < math.inf):
        raise ToolFail("skew_s must be zero or more seconds", hint="Use skew_s=60 for a one-minute clock tolerance.")
    rank = _severity(severity)
    top_k = max(1, min(int(top_k), 50))
    if isinstance(more_events, str) or (isinstance(more_events, (list, tuple)) and more_events and all(isinstance(r, dict) for r in more_events)):
        more_events = [more_events]
    refs = [events] + list(more_events or [])

    taken: set[str] = set()
    names = [_table_name(ref, i, taken) for i, ref in enumerate(refs)]
    entity_specs = _per_table(entity_field, names, "entity_field")
    kind_specs = _per_table(kind_field, names, "kind_field")
    time_specs = _per_table(time_field, names, "time_field")
    frames = [_table(ref, "events" if i == 0 else f"more_events[{i - 1}]") for i, ref in enumerate(refs)]
    lowered = [{str(c).lower(): str(c) for c in df.columns} for df in frames]
    shared_entity = next((n for n in _ROLE_NAMES["entity"] if all(n in low for low in lowered)), None)
    for field, default, what in ((supersedes_field, "supersedes", "supersedes_field"), (expires_field, "expires_at", "expires_field")):
        if field != default and not any(field in df.columns for df in frames):
            require(frames[0], field, what)

    used: dict[str, dict[str, str]] = {}
    warnings: list[str] = []
    assumptions: list[str] = []
    parts: list[pd.DataFrame] = []
    adrift: list[pd.DataFrame] = []
    clocks: dict[str, bool] = {}
    statement_tabs: set[int] = set()
    conflict_tabs: set[int] = set()
    no_entity_tabs: list[tuple[int, str, str | None]] = []
    any_links, any_expiry, any_entity, any_loose = False, False, False, False
    n_unknown_flag = n_unknown_status = 0
    thin: tuple[float, str, str] | None = None
    for i, (name, df) in enumerate(zip(names, frames)):

        def pick(spec: tuple[str | None, bool], what: str) -> tuple[str | None, str | None]:
            """(column, name asked for but missing). An explicit field must exist in the main table and in a table
            it was named for; other tables use it when they have it."""
            field, named = spec
            if not field:
                return None, None
            if field in df.columns:
                return field, None
            if named:
                return require(df, field, f"{what} for table '{name}'"), None
            if i == 0:
                return require(df, field, what), None
            return None, field

        found = roles(df)
        time_col, missing_time = pick(time_specs[i], "time_field")
        if missing_time:
            warnings.append(f"table '{name}' has no column '{missing_time}': auto-detected instead")
        time_col = time_col or found.time
        if not time_col:
            named = _first_present(df, _ROLE_NAMES["time"])
            if named:
                raise ToolFail(
                    f"table '{name}': column '{named}' holds no usable times",
                    hint=f"Use ISO-8601 times such as 2026-11-13T14:00:00Z, or set time_field to another column. Columns of '{name}': {list(map(str, df.columns))[:30]}",
                )
            raise ToolFail(f"table '{name}' has no time column", hint=f"Set time_field. Columns of '{name}': {list(map(str, df.columns))[:30]}")
        df = cut_as_of(df, as_of, time_col)
        entity_col, missing_entity = pick(entity_specs[i], "entity_field")
        entity_col = entity_col or (lowered[i][shared_entity] if shared_entity else found.entity)
        if missing_entity and entity_col:
            warnings.append(f"table '{name}' has no column '{missing_entity}': '{entity_col}' auto-detected instead")
        id_col = roles(df).id if len(df) else None
        if id_col == entity_col:
            id_col = None
        if not id_col and len(df):
            id_col = next(
                (
                    c for c in df.columns
                    if _SHORT_ID.match(str(c).lower()) and c not in (entity_col, time_col, supersedes_field)
                    and df[c].notna().all() and df[c].map(str).is_unique
                    and not (pd.api.types.is_float_dtype(df[c]) or pd.api.types.is_bool_dtype(df[c]))
                ),
                None,
            )
        if not id_col and len(df):
            named = next((lowered[i][n] for n in _ROLE_NAMES["id"] if n in lowered[i] and lowered[i][n] != entity_col), None)
            if named:
                warnings.append(f"'{named}' in '{name}' is not unique: ids generated as {name}#row")
        kind_col, missing_kind = pick(kind_specs[i], "kind_field")
        if missing_kind:
            warnings.append(f"table '{name}' has no column '{missing_kind}': auto-detected instead")
        kind_auto = kind_col is None
        taken_cols = {c for c in (entity_col, time_col, id_col) if c}
        clashed = False
        empty_kind: str | None = None
        if kind_auto:
            excluded = set(taken_cols)
            while True:
                kind_col = _first_present(df, _KIND_NAMES, exclude=excluded)
                if not kind_col or not len(df) or _filled(df[kind_col]).any():
                    break
                empty_kind = empty_kind or kind_col
                excluded.add(kind_col)
            clashed = any(lowered[i].get(k) in taken_cols for k in _KIND_NAMES)
        elif len(df) and not _filled(df[kind_col]).any():
            empty_kind, kind_col = kind_col, None
        elif kind_col == entity_col:
            warnings.append(f"kind_field '{kind_col}' of '{name}' is also its entity column: state shows the entity name; pass another kind_field")
        used[name] = {k: v for k, v in {"entity": entity_col, "time": time_col, "kind": kind_col, "id": id_col}.items() if v}
        n = len(df)
        has_links = supersedes_field in df.columns
        has_expiry = expires_field in df.columns
        if has_links or has_expiry:
            statement_tabs.add(i)
            if kind_col and not (kind_auto and kind_col.lower() in _SUBJECT_KINDS):
                conflict_tabs.add(i)
        elif kind_col and not (kind_auto and kind_col.lower() in _SUBJECT_KINDS) and registry.looks_like_statements(df, kind_col):
            statement_tabs.add(i)
            conflict_tabs.add(i)
            assumptions.append(
                f"'{name}' read as official statements (text and statement kinds, no {supersedes_field} column): each stays in force until "
                f"replaced; add {supersedes_field} to say which statement replaces which"
            )
        if n and not kind_col:
            if empty_kind:
                note = f"kind column '{empty_kind}' in {name} is empty: state shows the table name and in-force statements cannot be compared; fill it or pass kind_field"
            else:
                note = f"no kind column in {name}: state shows the table name; pass kind_field"
            (warnings if (has_links or has_expiry or clashed or empty_kind) else assumptions).append(note)
        elif n and i in conflict_tabs:
            n_blank = int((~_filled(df[kind_col])).sum())
            if n_blank:
                warnings.append(f"{_num(n_blank, 'row')} of '{name}' {'has' if n_blank == 1 else 'have'} no {kind_col}: not used as a state while another statement is in force, and not compared with other statements; fill {kind_col}")
        if n and kind_col and kind_auto:
            value_col = _first_present(df, ("value",))
            if value_col and pd.api.types.is_numeric_dtype(df[value_col]) and not pd.api.types.is_bool_dtype(df[value_col]):
                kinds_seen = sorted({str(v) for v in df[kind_col].dropna().unique()[:200]})
                if kinds_seen and (len(kinds_seen) <= 2 or all(v.strip().lower() in _POINT_TYPES for v in kinds_seen)):
                    warnings.append(f"table '{name}': kind column '{kind_col}' holds point types {kinds_seen[:5]}, not states: set kind_field, or derive a state column first")
        secs = seconds(df[time_col])
        if n:
            clocks[name] = bool(pd.api.types.is_datetime64_any_dtype(df[time_col]))
        any_entity = any_entity or bool(entity_col)
        if not entity_col:
            no_entity_tabs.append((i, name, missing_entity or (entity_specs[i][0])))
        entity = _as_ids(df[entity_col]) if entity_col else np.full(n, NO_ENTITY, dtype=object)
        kind = _as_ids(df[kind_col]) if kind_col else np.full(n, None, dtype=object)
        own_kind = ~pd.isna(kind)
        kind[~own_kind] = name
        generated = np.array([f"{name}#{k + 1}" for k in range(n)], dtype=object)
        ids = _as_ids(df[id_col]) if id_col else generated
        ids = np.where(pd.isna(ids), generated, ids)
        any_links, any_expiry = any_links or has_links, any_expiry or has_expiry
        life, unknown, said_unknown = _life_safety(df, np.where(own_kind, kind, None))
        n_unknown_flag += int(unknown.sum())
        n_unknown_status += int(said_unknown.sum())
        life = life | unknown | said_unknown
        no_time, no_entity = ~np.isfinite(secs), pd.isna(entity)
        entity[no_entity] = UNASSIGNED
        part = pd.DataFrame(
            {
                "entity": entity,
                "secs": secs,
                "kind": kind,
                "own_kind": own_kind,
                "table": i,
                "id": ids,
                "supersedes": _as_ids(df[supersedes_field]) if has_links else None,
                "expires": seconds(df[expires_field]) if has_expiry else np.nan,
                "life": life,
                "trust": trust if (trust := registry.table_trust(df)) is not None else registry.TRUST_UNSIGNED,
            }
        )
        n_loose = int((no_entity & ~no_time).sum())
        if n_loose:
            any_loose = True
            warnings.append(f"{_num(n_loose, 'row')} of '{name}' {'has' if n_loose == 1 else 'have'} no {entity_col}: kept on timeline '{UNASSIGNED}', not checked against each other")
            if 2 * n_loose > n and (thin is None or n_loose / n > thin[0]):
                thin = (n_loose / n, f"{n_loose:,} of {n:,} '{name}' rows have no {entity_col}", entity_col)
        lost = no_time & ~life
        if lost.any():
            warnings.append(f"{_num(int(lost.sum()), 'row')} of '{name}' skipped: no usable time")
        unordered = no_time & life
        if unordered.any():
            shown = ", ".join(str(v) for v in ids[unordered][:_IDS_SHOWN])
            warnings.append(f"{_num(int(unordered.sum()), 'life-safety row')} of '{name}' with no usable time cannot be ordered (ids {shown}): review directly")
            adrift.append(part[unordered])
        parts.append(part[~no_time])
    if any_entity and no_entity_tabs:
        moved = {i for i, _, _ in no_entity_tabs}
        parts = [p.assign(entity=UNASSIGNED) if j in moved else p for j, p in enumerate(parts)]
        adrift = [a.assign(entity=np.where(a["table"].isin(moved), UNASSIGNED, a["entity"])) for a in adrift]
        for _i, name, asked in no_entity_tabs:
            what = f"column '{asked}'" if asked else "entity column"
            warnings.append(
                f"table '{name}' has no {what}: its rows go on timeline '{UNASSIGNED}', not checked; "
                f"pass entity_field={{'{name}': '<column>'}} or load it with load_data(roles_map={{'entity': '<column>'}})"
            )
            any_loose = True
    if n_unknown_flag:
        warnings.append(f"{_num(n_unknown_flag, 'event')} with an empty or unreadable life_safety flag kept in force and ranked as life safety: set the flag where it is known")
    if n_unknown_status:
        warnings.append(f"{_num(n_unknown_status, 'event')} with status '{UNKNOWN_STATUS}' kept in force and ranked as life safety: only a person closes them")
    stamped = sorted(name for name, is_time in clocks.items() if is_time)
    plain = sorted(name for name, is_time in clocks.items() if not is_time)
    if stamped and plain:
        raise ToolFail(
            f"tables mix timestamps ({stamped[:3]}) with plain numbers ({plain[:3]}) as time",
            hint="Give every table the same kind of time: ISO-8601 timestamps, or numeric seconds on one shared clock. Set time_field, or convert the numeric column first.",
        )
    any_time = bool(stamped)
    merged = pd.concat(parts, ignore_index=True)
    n = len(merged)
    if not n:
        return ok(f"0 events known at as_of={as_of}" if as_of else "0 usable events", total=0, events=0, used=used, warnings=warnings or None, hint="Use a later as_of, or check the time and entity columns in `used`.")

    ent_code, ent_names = pd.factorize(merged["entity"])
    kind_code, kind_names = pd.factorize(merged["kind"].astype(str).str.strip().str.upper())
    n_ent, n_kind = len(ent_names), len(kind_names)
    names_str = np.array([str(v) for v in ent_names], dtype=object)

    c = device.tensor(ent_code, dtype=None).to(torch.int64)
    t = device.tensor(merged["secs"].to_numpy(dtype=np.float64))
    by_time = torch.argsort(t, stable=True)
    order = by_time[torch.argsort(c[by_time], stable=True)]
    c, t = c[order], t[order]
    order_np = device.numpy(order)
    tab = device.tensor(merged["table"].to_numpy(dtype=np.int64)[order_np], dtype=None)
    k = device.tensor(kind_code[order_np], dtype=None).to(torch.int64)
    life = device.tensor(merged["life"].to_numpy(dtype=bool)[order_np], dtype=None)
    own = device.tensor(merged["own_kind"].to_numpy(dtype=bool)[order_np], dtype=None)
    ids = merged["id"].to_numpy(dtype=object)[order_np]
    kinds = merged["kind"].to_numpy(dtype=object)[order_np]
    idx = torch.arange(n, device=c.device)
    count = torch.bincount(c, minlength=n_ent)
    start = torch.cumsum(count, 0) - count
    seq = idx - start[c] + 1
    now = parse_time(as_of, "as_of").timestamp() if as_of else float(t.max())
    loose = np.flatnonzero(names_str == UNASSIGNED) if any_loose else np.array([], dtype=np.int64)
    scoped = c != int(loose[0]) if len(loose) else torch.ones_like(c, dtype=torch.bool)
    c_np, tab_np, t_np, k_np = device.numpy(c), device.numpy(tab), device.numpy(t), device.numpy(k)
    own_np = device.numpy(own)

    status = np.full(n, registry.CURRENT, dtype=np.int8)
    replaced_by = np.full(n, -1, dtype=np.int64)
    if any_links or any_expiry:
        prefix = tab_np.astype(str).astype(object) + "\x1f"
        keys = prefix + ids
        links = None
        if any_links:
            sup = merged["supersedes"].to_numpy(dtype=object)[order_np]
            by = np.flatnonzero(~pd.isna(sup))
            links = np.full(n, None, dtype=object)
            if len(by):
                target = _lookup(keys, prefix[by] + sup[by])
                elsewhere = target < 0
                if elsewhere.any():
                    target[elsewhere] = _lookup(ids, sup[by[elsewhere]])
                links[by] = np.where(target >= 0, keys[np.maximum(target, 0)], "\x1e" + sup[by].astype(str))
        expires_np = merged["expires"].to_numpy(dtype=np.float64)[order_np]
        cur = registry.currency(keys, t_np, links, expires_np, now, trust=merged["trust"].to_numpy(dtype=np.int64)[order_np])
        status, replaced_by = cur.status, cur.replaced_by
        reasons = Counter(reason for _row, _target, reason in cur.ignored)
        if reasons[registry.IGNORED_UNKNOWN]:
            warnings.append(f"{reasons[registry.IGNORED_UNKNOWN]} {supersedes_field} references name ids that are not in the tables")
        if reasons[registry.IGNORED_TRUST]:
            warnings.append(f"{_num(reasons[registry.IGNORED_TRUST], f'{supersedes_field} reference')} ignored: an unsigned or unverified row cannot replace a signed one (issue replacements with sign_message)")
        if reasons[registry.IGNORED_BACKWARD]:
            warnings.append(f"{_num(reasons[registry.IGNORED_BACKWARD], f'{supersedes_field} reference')} to a later event ignored: an earlier event cannot replace a later one")
    superseded_np = status == registry.SUPERSEDED
    expired_np = status == registry.EXPIRED
    rb = device.tensor(replaced_by, dtype=None).to(torch.int64)
    final = torch.where(rb >= 0, rb, idx)
    for _ in range(max(1, math.ceil(math.log2(max(n, 2))) + 1)):
        final = final[final]
    superseded = device.tensor(superseded_np, dtype=None)
    looped = superseded & (rb[final] >= 0)
    if bool(looped.any()):
        warnings.append(f"{int(looped.sum())} events sit in a {supersedes_field} loop; none of them is in force")
    if any_links:
        placed = (names_str[c_np] != UNASSIGNED) & (names_str[c_np] != NO_ENTITY)
        rows_ = np.flatnonzero(superseded_np & (replaced_by >= 0) & placed)
        cross = rows_[(c_np[replaced_by[rows_]] != c_np[rows_]) & placed[replaced_by[rows_]]]
        if len(cross):
            j = int(cross[0])
            r_ = int(replaced_by[j])
            warnings.append(
                f"{_num(len(cross), f'{supersedes_field} link')} {'crosses' if len(cross) == 1 else 'cross'} entities, e.g. {ids[r_]} ({names_str[c_np[r_]]}) "
                f"replaces {ids[j]} ({names_str[c_np[j]]}): check that it is meant"
            )
    retired = device.tensor(superseded_np | expired_np, dtype=None)
    held_open = retired & life
    if bool(held_open.any()):
        warnings.append(f"{_num(int(held_open.sum()), 'life-safety event')} superseded or expired on paper but kept in force: only a person closes them")
    in_force = device.tensor(status == registry.CURRENT, dtype=None) | life

    n_tab = len(names)
    conflict_tab = np.array([j in conflict_tabs for j in range(n_tab)], dtype=bool)
    statement_tab = np.array([j in statement_tabs for j in range(n_tab)], dtype=bool)
    last_any = torch.full((n_ent,), -1, dtype=torch.int64, device=c.device)
    last_any.scatter_reduce_(0, c, torch.where(in_force, idx, torch.full_like(idx, -1)), reduce="amax", include_self=True)
    says = in_force & (own | ~device.tensor(conflict_tab, dtype=None)[tab])
    last_live = torch.full((n_ent,), -1, dtype=torch.int64, device=c.device)
    last_live.scatter_reduce_(0, c, torch.where(says, idx, torch.full_like(idx, -1)), reduce="amax", include_self=True)
    last_live = torch.where(last_live >= 0, last_live, last_any)
    n_retired = torch.bincount(c, weights=(~in_force).to(device.F64), minlength=n_ent)
    n_life = torch.bincount(c, weights=life.to(device.F64), minlength=n_ent)
    uncertain = torch.zeros(n_ent, dtype=device.F64, device=c.device)
    if n > 1:
        close = (c[1:] == c[:-1]) & (tab[1:] != tab[:-1]) & ((t[1:] - t[:-1]) <= skew_s) & scoped[1:]
        uncertain = torch.bincount(c[:-1], weights=close.to(device.F64), minlength=n_ent)

    contradictions = torch.zeros(n_ent, dtype=device.F64, device=c.device)
    rule_codes = []
    kind_upper = np.array([str(v) for v in kind_names], dtype=object)
    for label, first, then, horizon in rules:
        a_codes, b_codes = np.flatnonzero(kind_upper == first), np.flatnonzero(kind_upper == then)
        rule_codes.append((a_codes, b_codes))
        absent = [name_ for name_, codes in ((first, a_codes), (then, b_codes)) if not len(codes)]
        if absent:
            warnings.append(f"rule '{label}': no event of kind {absent}; kinds seen: {sorted(kind_upper)[:8]}")
    if n_tab > 1 and n > 1:
        speaks = torch.zeros((n_tab, n_kind), dtype=torch.bool, device=c.device)
        speaks[tab[own], k[own]] = True
        narrow = speaks.sum(1) <= 1
        could = speaks | narrow[:, None]
        judged = device.tensor(conflict_tab, dtype=None)
        ms = torch.round((t - t.min()) * 1000).to(torch.int64)
        reach = int(round(skew_s * 1000))
        span = int(ms.max()) + reach + 1
        if n_ent * span < 2**62:
            key = c * span + ms
            n_after = torch.searchsorted(key, key + reach, right=True) - idx - 1
        else:
            n_after = torch.zeros_like(idx)
            n_after[:-1] = ((c[1:] == c[:-1]) & ((t[1:] - t[:-1]) <= skew_s)).to(torch.int64)
        total = int(n_after.sum())
        if total > _MAX_PAIRS:
            warnings.append(f"{total:,} event pairs within skew_s; contradictions counted between neighbours only")
            n_after = n_after.clamp(max=1)
            total = int(n_after.sum())
        if total:
            first_i = torch.repeat_interleave(idx, n_after)
            offset = torch.arange(total, device=c.device) - torch.repeat_interleave(torch.cumsum(n_after, 0) - n_after, n_after)
            second_i = first_i + 1 + offset
            clash = in_force[first_i] & in_force[second_i] & (tab[first_i] != tab[second_i]) & (k[first_i] != k[second_i])
            clash &= own[first_i] & own[second_i] & scoped[first_i]
            clash &= could[tab[first_i], k[second_i]] & could[tab[second_i], k[first_i]]
            clash &= ~(judged[tab[first_i]] & judged[tab[second_i]])
            linked = [a * n_kind + b for a_codes, b_codes in rule_codes for a in a_codes for b in b_codes]
            if linked:
                both = torch.tensor(linked + [(v % n_kind) * n_kind + v // n_kind for v in linked], dtype=torch.int64, device=c.device)
                clash &= ~torch.isin(k[first_i] * n_kind + k[second_i], both)
            contradictions = torch.bincount(c[first_i], weights=clash.to(device.F64), minlength=n_ent)
            guessed = clash & ~(speaks[tab[first_i], k[second_i]] & speaks[tab[second_i], k[first_i]])
            if bool(guessed.any()):
                single = [names[j] for j in torch.nonzero(narrow & speaks.any(1), as_tuple=True)[0].tolist()]
                assumptions.append(f"{_num(int(guessed.sum()), 'contradiction')} assumed: one-kind tables {single[:3]} are taken to share the other tables' vocabulary; link stages of one sequence with order_rules")

    candidate = device.numpy(in_force) & conflict_tab[tab_np] & own_np & (names_str[c_np] != UNASSIGNED)
    n_distinct = np.zeros(n_ent, dtype=np.int64)
    if candidate.any():
        pairs = np.unique(c_np[candidate].astype(np.int64) * max(n_kind, 1) + k_np[candidate].astype(np.int64))
        n_distinct = np.bincount(pairs // max(n_kind, 1), minlength=n_ent).astype(np.int64)
    in_conflict = n_distinct > 1
    if in_conflict.any():
        contradictions = contradictions + device.tensor(np.maximum(n_distinct - 1, 0).astype(np.float64))

    n_viol = torch.zeros(n_ent, dtype=device.F64, device=c.device)
    found_viol: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]] = []
    breaks = np.full(n, None, dtype=object)
    breaks_with = np.full(n, None, dtype=object)
    end = start[c] + count[c]
    for (label, _first, _then, horizon), (a_codes, b_codes) in zip(rules, rule_codes):
        if not len(a_codes) or not len(b_codes):
            continue
        is_a = torch.isin(k, device.tensor(a_codes, dtype=None))
        is_b = torch.isin(k, device.tensor(b_codes, dtype=None))
        prev_a = torch.cummax(torch.where(is_a, idx, torch.full_like(idx, -1)), 0).values
        next_a = torch.flip(torch.cummin(torch.flip(torch.where(is_a, idx, torch.full_like(idx, n)), [0]), 0).values, [0])
        caused = (prev_a >= start[c]) & ((t - t[prev_a.clamp(min=0)]) <= horizon)
        follows = next_a < end
        gap = t[next_a.clamp(max=n - 1)] - t
        offending = is_b & ~caused & follows & (gap > 0) & (gap <= horizon) & scoped
        within_skew = (tab != tab[next_a.clamp(max=n - 1)]) & (gap <= skew_s)
        hit = torch.nonzero(offending & ~within_skew, as_tuple=True)[0]
        if hit.numel():
            n_viol += torch.bincount(c[hit], minlength=n_ent).to(device.F64)
            b_np, a_np = device.numpy(hit), device.numpy(next_a[hit])
            found_viol.append((device.numpy(c[hit]), b_np, a_np, device.numpy(gap[hit]), label))
            new = pd.isna(breaks[b_np])
            breaks[b_np[new]], breaks_with[b_np[new]] = label, ids[a_np[new]]

    count_np, start_np = device.numpy(count), device.numpy(start)
    in_force_np, life_np = device.numpy(in_force), device.numpy(life)
    viol_np, clash_np = device.numpy(n_viol).astype(np.int64), np.rint(device.numpy(contradictions)).astype(np.int64)
    unsure_np, retired_np = np.rint(device.numpy(uncertain)).astype(np.int64), np.rint(device.numpy(n_retired)).astype(np.int64)
    n_life_np = np.rint(device.numpy(n_life)).astype(np.int64)
    last_live_np = device.numpy(last_live)
    ranking = np.lexsort((names_str.astype(str), -count_np, -retired_np, -unsure_np, -clash_np, -viol_np, -(n_life_np > 0).astype(np.int64)))
    stamp = (lambda s: iso(pd.Timestamp(float(s), unit="s", tz="UTC"))) if any_time else sig

    def conflict_of(e: int) -> list[tuple[str, str, str, float, bool]]:
        """[(KIND, kind as written, id, time, held open)] of the newest in-force statement of each kind, oldest
        first; held open: a life-safety statement that a link or its expiry retired on paper."""
        lo, hi = int(start_np[e]), int(start_np[e] + count_np[e])
        rows_ = (np.flatnonzero(candidate[lo:hi]) + lo)[::-1]
        _codes, first = np.unique(k_np[rows_], return_index=True)
        found_ = [(str(kind_upper[k_np[j]]), str(kinds[j]), str(ids[j]), float(t_np[j]), bool(status[j] != registry.CURRENT)) for j in rows_[first]]
        return sorted(found_, key=lambda v: (v[3], v[2]))

    conflicted = [e for e in ranking.tolist() if in_conflict[e]]
    clashing: Counter[str] = Counter()
    for e in conflicted[:200]:
        clashing.update(written for _u, written, *_r in conflict_of(e))
    for e in conflicted[:_CONFLICTS_NAMED]:
        found_kinds = conflict_of(e)
        listed = _and_list([f"{written} ({sid})" for _u, written, sid, _t, _h in found_kinds])
        held = [sid for *_x, sid, _t, h in found_kinds if h]
        why = f"life-safety {_and_list(held)} stays in force until a person closes it" if held else "no supersedes link between them"
        warnings.append(f"{names_str[e]}: {listed} are {'both' if len(found_kinds) == 2 else 'all'} in force ({why})" if held else f"{names_str[e]}: {listed} are {'both' if len(found_kinds) == 2 else 'all'} in force with {why}")
    if len(conflicted) > _CONFLICTS_NAMED:
        warnings.append(f"{len(conflicted) - _CONFLICTS_NAMED} more entities have statements in force that disagree (state {CONFLICT} in the rows)")
    unranked: set[str] = set()
    if rank is not None and conflicted:
        unranked = {str(v) for v in np.unique(kind_upper[k_np[candidate & in_conflict[c_np]]])} - set(rank)
    if unranked:
        warnings.append(f"severity does not rank {sorted(unranked)[:5]}: those entities keep state {CONFLICT}; add the kinds to severity")

    shown, more = cap(ranking.tolist(), top_k)
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ent, b_pos, a_pos, gaps, label in found_viol:
        shown_here = np.isin(ent, shown)
        for e, b, a, g in zip(ent[shown_here], b_pos[shown_here], a_pos[shown_here], gaps[shown_here]):
            by_entity.setdefault(int(e), []).append({"rule": label, "ids": [ids[b], ids[a]], "gap_s": sig(g)})

    rows = []
    for e in shown:
        lo, hi = int(start_np[e]), int(start_np[e] + count_np[e])
        out_ids = ids[lo:hi][~in_force_np[lo:hi]]
        superseded_ids = out_ids[superseded_np[lo:hi][~in_force_np[lo:hi]]].tolist()
        expired_ids = out_ids[expired_np[lo:hi][~in_force_np[lo:hi]]].tolist()
        life_ids = ids[lo:hi][life_np[lo:hi]].tolist()
        broken = sorted(by_entity.get(int(e), []), key=lambda v: -(v["gap_s"] or 0))
        placed = names_str[e] != UNASSIGNED
        state = kinds[last_live_np[e]] if placed and last_live_np[e] >= 0 else None
        state_id = ids[last_live_np[e]] if placed and last_live_np[e] >= 0 else None
        conflict = None
        if placed and in_conflict[e]:
            found_kinds = conflict_of(e)
            conflict = True
            if rank is not None and all(upper in rank for upper, *_ in found_kinds):
                upper, written, sid, _time, _held = min(found_kinds, key=lambda v: rank[v[0]])
                state, state_id = written, sid
            else:
                state, state_id = CONFLICT, None
        statements = None
        n_statements = None
        if placed:
            standing = (np.flatnonzero(in_force_np[lo:hi] & statement_tab[tab_np[lo:hi]]) + lo)[::-1].tolist()
            if standing:
                statements = [{"id": ids[j], "kind": kinds[j]} for j in standing[:_IDS_SHOWN]]
                n_statements = len(standing) if len(standing) > _IDS_SHOWN else None
        row = {
            "entity": names_str[e],
            "n_events": int(count_np[e]),
            "first": stamp(t_np[lo]),
            "last": stamp(t_np[hi - 1]),
            "state": state,
            "state_id": state_id,
            "conflict": conflict,
            "in_force": statements,
            "n_in_force": n_statements,
            "life_safety": life_ids[:_LIFE_SHOWN] or None,
            "n_life_safety": len(life_ids) if len(life_ids) > _LIFE_SHOWN else None,
            "superseded": superseded_ids[:_IDS_SHOWN] or None,
            "n_superseded": len(superseded_ids) if len(superseded_ids) > _IDS_SHOWN else None,
            "expired": expired_ids[:_IDS_SHOWN] or None,
            "n_expired": len(expired_ids) if len(expired_ids) > _IDS_SHOWN else None,
            "violations": broken[:_VIOLATIONS_SHOWN] or None,
            "n_violations": len(broken) if len(broken) > _VIOLATIONS_SHOWN else None,
            "order_uncertain": int(unsure_np[e]),
            "contradictions": int(clash_np[e]),
        }
        rows.append({key: value for key, value in row.items() if value is not None})

    final_np, replaced = device.numpy(final), device.numpy(superseded & ~looped)
    table_names = np.array(names, dtype=object)
    timeline = pd.DataFrame(
        {
            "entity": names_str[c_np],
            "time": pd.to_datetime(t_np, unit="s", utc=True) if any_time else t_np,
            "kind": kinds,
            "source_table": table_names[tab_np],
            "id": ids,
            "seq": device.numpy(seq),
            "in_force": in_force_np,
        }
    )
    if any_links:
        timeline["replaced_by"] = np.where(replaced, ids[final_np], None)
    if rules:
        timeline["breaks"], timeline["breaks_with"] = breaks, breaks_with
    n_adrift = 0
    if bool(life_np.any()) or adrift:
        timeline["life_safety"] = life_np
    if adrift:
        late = pd.concat(adrift, ignore_index=True)
        n_adrift = len(late)
        tail = pd.DataFrame(
            {
                "entity": late["entity"].to_numpy(dtype=object),
                "time": pd.Series(pd.NaT, index=late.index, dtype="datetime64[ns, UTC]") if any_time else np.nan,
                "kind": late["kind"].to_numpy(dtype=object),
                "source_table": table_names[late["table"].to_numpy(dtype=np.int64)],
                "id": late["id"].to_numpy(dtype=object),
                "seq": 0,
                "in_force": True,
                "life_safety": True,
            }
        )
        timeline = pd.concat([timeline, tail], ignore_index=True)
    handle = save(timeline, save_as=save_as, source=events, suffix="timeline", note=f"merged timeline of {', '.join(names)}"[:120], roles_map={"entity": "entity", "time": "time", "id": "id"})

    n_superseded = int((superseded_np & ~in_force_np).sum())
    n_expired = int((expired_np & ~in_force_np).sum())
    n_conflict = int(in_conflict.sum())
    totals = {
        "violations": int(viol_np.sum()),
        "contradictions": int(clash_np.sum()),
        "order_uncertain": int(unsure_np.sum()),
        "superseded": n_superseded,
        "expired": n_expired,
    }
    plural = lambda count_, one, many: f"{count_:,} {one if count_ == 1 else many}"  # noqa: E731
    summary = f"{plural(n, 'event', 'events')} from {plural(n_tab, 'table', 'tables')} on {plural(n_ent, 'entity', 'entities')}; "
    summary += f"{plural(totals['violations'], 'order violation', 'order violations')}, {plural(totals['contradictions'], 'contradiction', 'contradictions')}, "
    summary += f"{plural(totals['order_uncertain'], 'order-uncertain pair', 'order-uncertain pairs')}, {n_superseded + n_expired:,} superseded or expired"
    if n_conflict:
        summary += f"; {plural(n_conflict, 'entity', 'entities')} in {CONFLICT}"
    n_life_all = int(n_life_np.sum()) + n_adrift
    if n_life_all and len(summary) + 18 <= 160:
        summary += f"; {n_life_all:,} life-safety"
    if any_expiry and not as_of and bool(np.isfinite(merged["expires"].to_numpy(dtype=np.float64)).any()):
        assumptions.append(f"no as_of given: expiry judged at the latest event, {stamp(now)}")
    hint = None
    if thin:
        hint = f"{thin[1]}, so they share the unchecked timeline '{UNASSIGNED}': set entity_field to a fuller column, or fill {thin[2]} first (resolve_assets)."
    elif not any_entity:
        subject = next((lowered[0][s] for s in _SUBJECT_NAMES if s in lowered[0]), None)
        hint = f"No entity column found: all rows form one timeline '{NO_ENTITY}'. Set entity_field" + (f" (e.g. '{subject}')" if subject else "") + " for one timeline, and one state in force, per subject."
    elif n_conflict and rank is None:
        kinds_seen = sorted(clashing, key=lambda k: (_restrictive(k), -clashing[k], k))[:6]
        hint = (
            f"State {CONFLICT}: statements in force disagree. Link the one that replaces the other with {supersedes_field}, "
            f"or pass severity={kinds_seen!r} (the kinds in conflict, as written; check they run most restrictive first)."
        )
    elif not rules and n_tab == 1 and not any_links:
        hint = "No order_rules given and one table: only ordering was done. Pass order_rules=['A before B'] or more_events to check logic."
    out = ok(
        summary[:160],
        total=n_ent,
        events=n,
        **totals,
        conflicts=n_conflict or None,
        life_safety=n_life_all or None,
        as_of=stamp(now),
        rows=rows,
        more=more,
        handle=handle,
        tables={name: int((merged["table"] == i).sum()) for i, name in enumerate(names)},
        used=used,
        warnings=warnings or None,
        assumptions=assumptions or None,
        hint=hint,
    )
    return _fit(out) if top_k <= 10 else out
