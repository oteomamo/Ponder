"""list_data: what is in the workspace, what one handle holds, or drop a handle."""

from __future__ import annotations

import fnmatch
import re
from typing import Annotated, Any

from pydantic import Field

from ..core import ToolFail, cap, clean, device, dumps, fit_summary, get_store, models, ok, roles, snippet, tool
from ..core.result import row_value
from ..core.store import Store, handle_name
from ..core.tables import field_type

MAX_HANDLES = 40
MAX_CHARS = 3900
MAX_COLS = 40
MAX_NAMES = 15
MAX_SOURCES = 10
SAMPLE_ROWS = 3
SAMPLE_COLS = 12
SAMPLE_WIDTH = 80
NOTE_WIDTH = 60
REASON_WIDTH = 160

_AUTO = re.compile(r"(?:^|\.)query(?:_\d+)?$")


def _missing_hint(store: Store, name: str) -> str:
    """The closest existing handle names (bounded, from core.store) and how to make one."""
    text = store.suggest(name)
    return text if text.endswith("create one with load_data.") else f"{text} Create one with load_data."


def _known(name: str) -> str:
    """The stored name of a handle, or a failure that names the closest existing handles."""
    store = get_store()
    handle = handle_name(str(name))
    if not store.has(handle):
        raise ToolFail(f"no handle named '{snippet(handle, 80)}'", hint=_missing_hint(store, handle))
    return handle


def _metas(store: Store) -> dict[str, dict[str, Any]]:
    """Meta of every handle now in the workspace (a handle another client drops meanwhile is left out)."""
    out: dict[str, dict[str, Any]] = {}
    for name in store.names():
        try:
            out[name] = store.meta(name)
        except ToolFail:
            continue
    return out


def _lineage(meta: dict[str, Any]) -> dict[str, int]:
    """{source handle: version it had} recorded when the handle was written."""
    out: dict[str, int] = {}
    for src, old in (meta.get("derived_from") or {}).items():
        try:
            out[str(src)] = int(old or 0)
        except (TypeError, ValueError):
            out[str(src)] = -1
    return out


class _Staleness:
    """Which sources of each handle are out of date: changed since (another version now), gone, or themselves stale.

    A handle made from a stale handle is stale too (feed -> signals -> claims: appending to feed makes both
    out of date). Lineage loops in a damaged meta are cut, never followed forever.
    """

    def __init__(self, metas: dict[str, dict[str, Any]]):
        self.metas = metas
        self.versions = {h: int(m.get("version") or 0) for h, m in metas.items()}
        self._memo: dict[str, tuple[list[str], list[str]]] = {}

    def direct(self, name: str) -> list[str]:
        """Sources that changed since `name` was made or no longer exist."""
        return self._of(name)[0]

    def upstream(self, name: str) -> list[str]:
        """Sources that are unchanged but were themselves made from data that changed since."""
        return self._of(name)[1]

    def sources(self, name: str) -> list[str]:
        return sorted(set(self.direct(name)) | set(self.upstream(name)))

    def _of(self, name: str) -> tuple[list[str], list[str]]:
        if name in self._memo:
            return self._memo[name]
        self._memo[name] = ([], [])
        derived = _lineage(self.metas.get(name) or {})
        direct = sorted(s for s, old in derived.items() if s not in self.versions or self.versions[s] != old)
        upstream = sorted(s for s in derived if s not in direct and s != name and self.sources(s))
        self._memo[name] = (direct, upstream)
        return self._memo[name]

    def warning(self, name: str, src: str, old: int) -> str:
        """Direct ones in the same wording core.data.resolve uses when a tool reads the stale handle."""
        if src not in self.versions:
            return f"'{name}' was made from '{src}' v{old}, which no longer exists"
        if self.versions[src] != old:
            return f"'{name}' was made from '{src}' v{old}, which has changed since (now v{self.versions[src]}): re-run the step that made it"
        return f"'{name}' was made from '{src}', which is itself stale (made from data that has changed since): re-run the steps that made both"


def _model_status() -> dict[str, Any]:
    """models.status() with any failure reason cut short; unavailable models keep their reason and remedy."""
    status = models.status()
    for entry in status.values():
        if isinstance(entry, dict) and entry.get("reason"):
            entry["reason"] = snippet(str(entry["reason"]), REASON_WIDTH)
    return status


def _cell(v: Any) -> Any:
    """A sample cell: text cut to SAMPLE_WIDTH, whole numbers exact, other numbers at 10 significant digits."""
    if isinstance(v, str):
        return snippet(v, SAMPLE_WIDTH)
    shown = row_value(v)
    if isinstance(shown, float):
        return shown
    c = clean(shown)
    if isinstance(c, (list, dict)) and len(dumps(c)) > SAMPLE_WIDTH:
        return snippet(dumps(c), SAMPLE_WIDTH)
    return c


@tool
def list_data(
    handle: Annotated[
        str | None,
        Field(description='Handle to describe, or a pattern with * to list the matching handles. Omit to list every handle.'),
    ] = None,
    drop: Annotated[
        str | None,
        Field(description='Handle to delete from the workspace (memory and disk); cannot be undone.'),
    ] = None,
) -> dict[str, Any]:
    """List every handle (saved table) in the workspace, describe one, or drop one.

    No arguments: each handle's rows, cols, kind, note and stale flag, plus `device` and `models` status. With
    `handle`: column types and roles, three sample rows, version, saved_at, derived_from and stale sources; a
    pattern such as 'reports*' lists the matching handles. Not for reading, filtering or aggregating rows
    (use query_data).
    """
    store = get_store()
    handle = handle.strip() if isinstance(handle, str) and handle.strip() else None
    drop = drop.strip() if isinstance(drop, str) and drop.strip() else None
    if handle and drop:
        raise ToolFail("pass handle or drop, not both", hint="Call once with drop=, then again with handle= or with no arguments.")

    if drop:
        if any(ch in drop for ch in "*?"):
            raise ToolFail("drop takes one exact handle name, not a pattern", hint="List the matches with handle='<pattern>', then drop them one at a time.")
        name = _known(drop)
        meta = store.meta(name)
        store.drop(name)
        left = store.names()
        shown, more = cap(left, MAX_NAMES)
        return ok(
            f"dropped '{name}' ({meta['rows']:,} rows x {len(meta['columns'])} cols); {len(left)} handles remain",
            dropped=name,
            handles=shown,
            more=more,
        )

    pattern = handle_name(handle) if handle and any(ch in handle for ch in "*?") else None
    if handle and not pattern:
        name = _known(handle)
        df = store.get(name)
        meta = store.meta(name)
        try:
            role_map = roles(df).as_dict()
        except TypeError:
            role_map = dict(df.attrs.get("roles") or {})
        role_of = {column: role for role, column in role_map.items()}
        columns = []
        for col in df.columns:
            entry = {"name": str(col), "type": field_type(df[col])}
            if col in role_of:
                entry["role"] = role_of[col]
            columns.append(entry)
        def sample_rows(n_rows: int, n_cols: int) -> list[dict[str, Any]]:
            if n_cols <= 0 or n_rows <= 0:
                return []
            return [
                {snippet(str(k), SAMPLE_WIDTH): c for k, c in ((k, _cell(v)) for k, v in row.items()) if c is not None and c != ""}
                for row in df.iloc[:n_rows, :n_cols].to_dict("records")
            ]

        derived = _lineage(meta)
        staleness = _Staleness(_metas(store)) if derived else None
        stale = staleness.sources(name) if staleness else []
        lineage = dict(sorted(derived.items())[:MAX_SOURCES])
        clauses = []
        if stale:
            quoted = ", ".join(f"'{snippet(s, 40)}'" for s in stale[:3]) + (f" +{len(stale) - 3}" if len(stale) > 3 else "")
            how = "changed since" if set(stale) <= set(staleness.direct(name)) else "out of date"
            clauses.append(f"STALE: made from {quoted}, {how}")

        def describe(n_cols: int, n_rows: int, s_cols: int) -> dict[str, Any]:
            shown, more = cap(columns, n_cols)
            hints = []
            if stale:
                hints.append("Re-run the step that made this handle to bring it up to date.")
            if len(df.columns) > s_cols:
                hints.append(f"sample shows {max(s_cols, 0)} of {len(df.columns)} columns; read others with query_data select=")
            rows = sample_rows(n_rows, s_cols)
            return ok(
                fit_summary(f"{name}: {len(df):,} rows x {len(df.columns)} cols ({meta['kind']})", clauses),
                handle=name,
                rows=len(df),
                cols=len(df.columns),
                kind=meta["kind"],
                version=int(meta.get("version") or 0),
                saved_at=meta.get("saved_at") or None,
                derived_from=lineage or None,
                derived_more=len(derived) - len(lineage) or None,
                stale=stale[:MAX_SOURCES] if derived else None,
                stale_more=len(stale) - MAX_SOURCES if len(stale) > MAX_SOURCES else None,
                columns=shown,
                more=more,
                sample=rows,
                path=store.path(name),
                note=snippet(meta.get("note"), 160) or None,
                warnings=[staleness.warning(name, s, derived.get(s, 0)) for s in stale[:MAX_SOURCES]] if stale else None,
                hint=" ".join(hints) or None,
            )

        n_cols, n_rows, s_cols = MAX_COLS, SAMPLE_ROWS, SAMPLE_COLS
        out = describe(n_cols, n_rows, s_cols)
        while len(dumps(out)) > MAX_CHARS and n_cols > 10:
            n_cols = max(10, n_cols * 4 // 5)
            out = describe(n_cols, n_rows, s_cols)
        while len(dumps(out)) > MAX_CHARS and n_rows > 1:
            n_rows -= 1
            out = describe(n_cols, n_rows, s_cols)
        while len(dumps(out)) > MAX_CHARS and s_cols > 0:
            s_cols = s_cols // 2
            out = describe(n_cols, n_rows, s_cols)
        while len(dumps(out)) > MAX_CHARS and n_cols > 1:
            n_cols = max(1, n_cols // 2)
            out = describe(n_cols, n_rows, s_cols)
        return out

    staleness = _Staleness(_metas(store))
    stale_of = {h: bool(staleness.sources(h)) for h in staleness.metas}
    everything = [item for item in store.list() if not pattern or fnmatch.fnmatchcase(item["handle"], pattern)]
    total_rows = sum(item["rows"] for item in everything)
    n_stale = sum(1 for item in everything if stale_of.get(item["handle"]))
    if pattern:
        info = status = None
        shown_pattern = snippet(pattern, 60)
        head = f"{len(everything)} of {len(store.names())} handles match '{shown_pattern}', {total_rows:,} rows in total"
        empty = f"No handle matches '{shown_pattern}'. {_missing_hint(store, pattern.replace('*', '').replace('?', ''))}"
        clauses = []
    else:
        info, status = device.info(), _model_status()
        where = info["device"] + (f" ({info['gpu']})" if info.get("gpu") else " (no GPU in use)")
        head = f"{len(everything)} handles, {total_rows:,} rows in total; compute device {where}"
        empty = "The workspace is empty. Load a file or records with load_data."
        states = {kind: entry.get("state") for kind, entry in status.items() if isinstance(entry, dict)}
        down = [kind for kind, state in states.items() if state == "unavailable"]
        clauses = [f"models unavailable: {', '.join(down)} (see models.reason)"] if down else []
        if any(state == "off" for state in states.values()):
            clauses.append("models off (PONDER_MODELS=off)")
    if n_stale:
        clauses.insert(0, f"{n_stale} stale")
    summary = fit_summary(head, clauses)
    stale_hint = (
        f"{n_stale} handles were made from data that has changed since (stale: true); "
        "list_data(handle=...) shows which source changed. Re-run the steps that made them."
        if n_stale
        else None
    )

    def build(items: list[dict[str, Any]], note_width: int) -> dict[str, Any]:
        shown = []
        for item in items:
            entry = {"handle": item["handle"], "rows": item["rows"], "cols": item["cols"], "kind": item["kind"]}
            if stale_of.get(item["handle"]):
                entry["stale"] = True
            if item.get("note") and note_width:
                entry["note"] = snippet(item["note"], note_width)
            shown.append(entry)
        more = len(everything) - len(shown)
        hints = [] if everything else [empty]
        if more:
            hints.append(f"{more} handles not shown (results query_data saved by itself are listed last): narrow the listing with handle='<prefix>*'.")
        if stale_hint:
            hints.append(stale_hint)
        return ok(summary, handles=shown, more=more, total=len(everything), device=info, models=status, hint=" ".join(hints) or None)

    for note_width in (NOTE_WIDTH, NOTE_WIDTH // 2, 0):
        out = build(everything[:MAX_HANDLES], note_width)
        if len(dumps(out)) <= MAX_CHARS:
            break
    if len(everything) > MAX_HANDLES or len(dumps(out)) > MAX_CHARS:
        ranked = sorted(everything, key=lambda item: (bool(_AUTO.search(item["handle"])), item["handle"]))
        keep = min(len(ranked), MAX_HANDLES)
        for note_width in (NOTE_WIDTH, NOTE_WIDTH // 2, 0):
            out = build(ranked[:keep], note_width)
            if len(dumps(out)) <= MAX_CHARS:
                break
        while keep > 1 and len(dumps(out)) > MAX_CHARS:
            keep = max(1, keep * 4 // 5)
            out = build(ranked[:keep], 0)
    return out
