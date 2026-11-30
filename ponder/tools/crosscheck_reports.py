"""crosscheck_reports: compare each report with one independent reference layer and write Evidence rows."""

from __future__ import annotations

import copy
import difflib
import json
import math
import re
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import (
    ToolFail,
    arrival_column,
    arrival_seconds,
    cap,
    cut_as_of,
    device,
    dumps,
    fit_summary,
    geo,
    get_store,
    iso,
    merged,
    ok,
    pack,
    parse_time,
    require,
    resolve,
    roles,
    safety,
    save,
    seconds,
    sig,
    snippet,
    tool,
)
from ..core import text as ctext
from ..core.evidence import claim_fingerprint, merge_evidence
from ..core.store import handle_name

ASSERTIONS = ("out", "energized", "damage", "hazard")
STATUSES = ("consistent", "contradicted", "inconclusive", "no_coverage", "stale", safety.LIVE_STATUS, safety.UNKNOWN_STATUS)
_CONSISTENT, _CONTRADICTED, _INCONCLUSIVE, _NO_COVERAGE, _STALE, _LIVE, _HELD_UNKNOWN = range(7)
_SHOW_RANK = np.array([3, 2, 4, 6, 5, 0, 1])
_STANCE = np.array(["supports", "refutes", "neutral", "neutral", "neutral", "neutral", "neutral"], dtype=object)
_GATE = "held_life_safety"
MAX_PAIRS = 50_000_000
BUDGET = 3900
MAX_DEPTH = 32

_DEFAULTS = {"radius_km": 0.3, "window_min": 30.0, "stale_min": 15.0, "min_refs": 1, "settle_min": 0.0}
_AGGREGATE = {
    "max_witnesses": 3, "clip": 50.0, "consistent_at": 2.0, "contradicted_at": 0.5,
    "whole_area_terms": ["all of", "whole", "entire", "everything", "everyone", "total blackout", "all dark", "todo"],
    "local_terms": [
        "block", "street", "st", "road", "rd", "avenue", "ave", "lane", "ln", "drive", "dr", "court", "ct", "house", "home",
        "building", "apartment", "apartments", "complex", "floor", "cuadra", "calle", "casa", "edificio", "apartamento",
    ],
}
_CLAIM_TYPES = {"outage": "out", "restored": "energized", "damage": "damage", "hazard": "hazard"}
_EARLIER = ("support_only", "both")
_SETTINGS = frozenset({
    "witness_field", "state_field", "ref_time_field", "source_type", "min_refs", "tree", "radius_km", "window_min",
    "stale_min", "earlier_stale_min", "earlier_readings", "settle_min", "labels", "limit", "only", "origin", "columns", "mode", "bands",
    "hazards",
})
_PACK_KEYS = ("aggregate", "claim_types", "defaults", "extends", "replace")
_WITNESS_COLS = ("sensor_id", "device_id", "meter_id", "point_id", "station_id")
_TREE_MODES = ("beneath", "above", "above_all")


_KEYISH = {
    "asset_id", "entity", "entity_id", "point_id", "sensor_id", "sensor", "device_id", "device", "meter_id", "station_id",
    "station", "node", "node_id", "facility_id", "transformer_id", "feeder_id", "substation_id", "parent_id",
}
_FP = "__claim_fp__"
EVIDENCE_COLUMNS = (
    "claim_id", "source", "source_type", "stance", "lr", "confidence", "time", "origin", "note", "claim_fp", "known_at",
    "valid_from", "valid_until", "gate", "model_stance", "span", "status", "n_refs", "age_min",
)
_DEVICE_COLUMNS = ("asset_id", "state", "p_out")
_DEVICE_ASSERTS = {"out": "out", "energized": "energized"}


def _is_evidence_handle(store: Any, name: str) -> bool:
    """A stored handle that holds evidence rows (claim_id and source columns)."""
    try:
        cols = {str(c) for c in (store.meta(name) or {}).get("columns") or []}
    except ToolFail:
        return False
    return {"claim_id", "source"} <= cols


def _device_state(df: pd.DataFrame) -> bool:
    """True for a device-state table: rows written by a model from telemetry (infer_outage), not reports by
    people. Its 'note' column is machine text, and it has no claim_type: the state is what each row asserts."""
    return all(c in df.columns for c in _DEVICE_COLUMNS) and not any(c in df.columns for c in ("claim_type", "sig_claim_type", "text"))


def _positive(value: Any, what: str) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        f = float("nan")
    if not (math.isfinite(f) and f > 0):
        raise ToolFail(
            f"likelihoods: {what} must be a positive number, got {value!r}",
            hint="A likelihood ratio is above 0: above 1 supports the report, below 1 goes against it, 1 says nothing.",
        )
    return f


def _public(obj: Any) -> dict[str, Any]:
    if not isinstance(obj, dict):
        return {}
    return {k: v for k, v in obj.items() if not str(k).startswith("_")}


def _unjson(value: Any, what: str) -> Any:
    """A JSON array or object that arrived as text, parsed. Anything else is returned unchanged.

    core.resolve() tests a string as a file path before it tries JSON, which raises OSError on a long
    string, so inline records passed as JSON text are parsed here first (CPU: text).
    """
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"{what} looks like JSON but does not parse: {exc}", hint=f"Pass {what} as a handle, a file path, or valid JSON.") from exc
    return value


def _hazard_key(value: Any) -> str:
    return re.sub(r"[\s-]+", "_", str(value).strip().lower())


def _table_key(key: str, custom: str | None) -> bool:
    """A key of an inline likelihoods object that names a ratio table: an assertion, 'hazard:<name>',
    '<assertion>:<name>', or the caller's own assertion name (asserts=)."""
    head = key.split(":", 1)[0]
    return head in ASSERTIONS or (custom is not None and head == custom)


def _layer_spec(layer: str, likelihoods: Any, asserts: str) -> tuple[str, dict[str, Any], dict[str, Any], str, str | None, bool]:
    """(layer name as the pack spells it, layer spec, whole pack, pack label, the caller's own assertion name or
    None, whether the layer is one of the built-in pack's).

    Every form of likelihoods is merged over the default pack (core.packs.merged): a pack name or path, a whole
    pack {'layers': {...}}, one layer's spec {'lr': {...}, ...}, or the shorthand of one layer's ratio tables
    ({'out': {...}}, 'hazard:<name>' tables, a flat state map with asserts=) plus layer settings.
    """
    likelihoods = _unjson(likelihoods, "likelihoods")
    if likelihoods is not None and not isinstance(likelihoods, (str, dict)):
        raise ToolFail("likelihoods must be a pack name, a .json path or an object", hint="Example: likelihoods={'out': {'STATE_A': 20, 'STATE_B': 0.05}}")
    builtin = {str(k).lower(): str(k) for k in _public(pack("likelihoods", None).get("layers"))}
    custom = asserts if asserts not in ("auto",) + ASSERTIONS else None
    if isinstance(likelihoods, dict) and not isinstance(likelihoods.get("layers"), dict):
        public = _public(likelihoods)
        if not public:
            raise ToolFail("likelihoods is empty", hint="Example: likelihoods={'out': {'STATE_A': 20, 'STATE_B': 0.05}}")
        key = builtin.get(layer.lower(), layer)
        top = {k: likelihoods[k] for k in _PACK_KEYS if k in likelihoods}
        if "lr" in likelihoods or "mode" in likelihoods:
            over = {k: v for k, v in likelihoods.items() if k not in _PACK_KEYS}
        else:
            over, tables, flat = {}, {}, {}
            for k, v in public.items():
                k = str(k)
                if k in _PACK_KEYS:
                    continue
                if k in _SETTINGS:
                    over[k] = v
                elif k == "time_field":
                    over["ref_time_field"] = v
                elif isinstance(v, (dict, list, str)) and _table_key(k, custom):
                    tables[k] = v
                else:
                    flat[k] = v
            if flat:
                named = sorted(str(k) for k, v in flat.items() if isinstance(v, dict))
                if asserts == "auto" and named:
                    raise ToolFail(
                        f"likelihoods has table(s) {named[:4]} that are not assertions (out, energized, damage, hazard), and asserts='auto'",
                        hint=f"Set asserts='{named[0]}' to check every report against that table, or name the table out, energized, damage or hazard.",
                    )
                if asserts == "auto":
                    raise ToolFail(
                        "likelihoods is a flat state -> ratio map, so asserts must say what the reports assert",
                        hint="Set asserts= one of out, energized, damage, hazard; or pass likelihoods={'out': {...}, 'energized': {...}}; "
                        "or name your own: likelihoods={'<your name>': {'STATE': ratio}} with asserts='<your name>'.",
                    )
                if custom is not None:
                    raise ToolFail(
                        f"asserts='{asserts}' is not one of out, energized, damage, hazard, and likelihoods has no '{asserts}' table",
                        hint=f"Pass likelihoods={{'{asserts}': {{'STATE': ratio}}}} with asserts='{asserts}', or set asserts= one of out, energized, damage, hazard.",
                    )
                own = tables.get(asserts)
                tables[asserts] = {**flat, **(own if isinstance(own, dict) else {})}
            if tables:
                over["lr"] = tables
        if "time_field" in over:
            over["ref_time_field"] = over.pop("time_field")
        full, label = merged("likelihoods", {**top, "layers": {key: over}})
    else:
        full, label = merged("likelihoods", likelihoods)

    layers = _public(full.get("layers"))
    by_lower = {str(k).lower(): k for k in layers}
    name = by_lower.get(layer.lower())
    spec = copy.deepcopy(layers[name]) if name is not None and isinstance(layers[name], dict) else {}
    if "time_field" in spec and "ref_time_field" not in spec:
        spec["ref_time_field"] = spec.pop("time_field")
    counting = str(spec.get("mode") or "").strip().lower() == "count"
    if name is not None and not counting and not (isinstance(spec.get("lr"), dict) and _public(spec["lr"])):
        entry = layers[name]
        if not isinstance(entry, dict):
            found = f"a {type(entry).__name__}, not an object"
        elif "lr" in entry:
            found = "'lr' is empty" if isinstance(entry["lr"], dict) else f"'lr' is a {type(entry['lr']).__name__}, not an object"
        else:
            found = f"keys {sorted(map(str, entry))[:5]}" if entry else "an empty object"
        inherit = (
            f" or add \"extends\": \"default\" to the pack to use the built-in '{builtin[layer.lower()]}' layer"
            if layer.lower() in builtin else ""
        )
        raise ToolFail(
            f"likelihoods pack '{label}': layer '{name}' has no lr table (found {found})",
            hint=f"Give layers.{name} an 'lr' object of ratio tables, e.g. {{'lr': {{'out': {{'STATE_A': 20, 'STATE_B': 0.05}}, "
            f"'energized': {{...}}}}}} (or 'mode': 'count'){inherit}.",
        )
    if not spec.get("lr") and not counting:
        raise ToolFail(
            f"unknown layer '{layer}'",
            hint=f"Known layers: {sorted(layers)}. For any other layer pass state_field= and "
            "likelihoods={'out': {'STATE_A': 20, 'STATE_B': 0.05}, 'energized': {...}} (ratio of each reference state).",
        )
    if custom is not None:
        lr = dict(_public(spec.get("lr")))
        if custom not in lr:
            raise ToolFail(
                f"asserts='{asserts}' is not one of auto, out, energized, damage, hazard, and likelihoods has no '{asserts}' table",
                hint=f"Pass likelihoods={{'{asserts}': {{'STATE': ratio}}}} with asserts='{asserts}', or set asserts= one of out, energized, damage, hazard.",
            )
        lr["out"] = lr.pop(custom)
        for k in [k for k in lr if str(k).startswith(custom + ":")]:
            lr["out:" + str(k)[len(custom) + 1:]] = lr.pop(k)
        spec["lr"] = lr
    return (str(name) if name is not None else layer), spec, full, label, custom, layer.lower() in builtin


def _tables(spec: dict[str, Any]) -> dict[str, Any]:
    """Assertion (or '<assertion>:<hazard>' / 'hazard:<hazard>') -> its table (a state map, or a list of numeric
    bands), following 'same as' names."""
    lr = _public(spec.get("lr"))

    def follow(table: Any) -> Any:
        hops = 0
        while isinstance(table, str) and hops < 4:
            table, hops = lr.get(table), hops + 1
        if isinstance(table, dict) and _public(table):
            return _public(table)
        if isinstance(table, list) and table:
            return table
        return None

    out: dict[str, Any] = {}
    for a in ASSERTIONS:
        table = follow(lr.get(a))
        if table is not None:
            out[a] = table
    for k, v in lr.items():
        head, sep, hazard = str(k).partition(":")
        if sep and head in ASSERTIONS and hazard.strip():
            table = follow(v)
            if table is not None:
                out[f"{head}:{_hazard_key(hazard)}"] = table
    return out


def _number(value: Any, what: str) -> float:
    """A pack setting read as a number; a value that is not one fails with a hint, never a bare ValueError."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        f = float("nan")
    if isinstance(value, bool) or not math.isfinite(f):
        raise ToolFail(f"likelihoods: {what} must be a number, got {value!r}", hint="Write it as a number, e.g. 1 or 0.5, or leave it out to use the pack default.")
    return f


def _setting(name: str, given: Any, spec: dict[str, Any], full: dict[str, Any]) -> float:
    if given is not None:
        return float(given)
    for src in (spec, full.get("defaults") or {}, pack("likelihoods", None).get("defaults") or {}, _DEFAULTS):
        if isinstance(src, dict) and src.get(name) is not None:
            return _number(src[name], name)
    return float(_DEFAULTS[name])


def _states_of(spec: dict[str, Any], tables: dict[str, Any]) -> list[str]:
    """The reference states a layer reads (for hints): the keys of its first state table, else its labels."""
    for table in tables.values():
        if isinstance(table, dict):
            return [str(k) for k in table]
    return [str(k) for k in _public(spec.get("labels"))]


def _columns_text(name: str, spec: dict[str, Any], tables: dict[str, Any], state: str | None) -> str:
    if spec.get("columns"):
        return str(spec["columns"])
    states = _states_of(spec, tables)
    what = state or "a state column"
    return f"a key (asset_id) or lat/lon, time, and {what}" + (f" with values {' | '.join(states[:8])}" if states else "")


def _canon(value: Any) -> str:
    """A state as the pack and the data both spell it: trimmed, upper-case, 1.0 -> '1', true -> '1'."""
    s = str(value).strip().upper()
    if s == "TRUE":
        return "1"
    if s == "FALSE":
        return "0"
    try:
        f = float(s)
        if math.isfinite(f) and f == int(f):
            return str(int(f))
    except ValueError:
        pass
    return s


def _keys(s: pd.Series) -> pd.Series:
    """Join keys as trimmed upper-case text, so 12.0, 12 and '12' are one key and 'tx01' matches 'TX01'."""
    s = s.reset_index(drop=True)
    if pd.api.types.is_float_dtype(s):
        v = s.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(v)
        if fin.any() and bool(np.all(v[fin] == np.floor(v[fin]))):
            s = pd.Series(pd.array(np.where(fin, v, 0).astype(np.int64), dtype="Int64")).mask(~fin)
    out = s.astype("string").str.strip().str.upper()
    return out.mask((out.str.len() == 0).fillna(False))


def _is_dt(df: pd.DataFrame, col: str | None) -> bool:
    return bool(col) and col in df.columns and pd.api.types.is_datetime64_any_dtype(df[col])


def _arrivals(df: pd.DataFrame, time_col: str | None) -> np.ndarray:
    """When each row became known (known_at, received_time, else its time) as epoch seconds; NaN when that is not
    a timestamp column."""
    return arrival_seconds(df, time_col) if _is_dt(df, arrival_column(df, time_col)) else np.full(len(df), np.nan)


def _state_lr(
    ref: pd.DataFrame, state_col: str, tables: dict[str, Any], assertions: list[str], labels_map: dict[str, Any], layer: str
) -> tuple[torch.Tensor, torch.Tensor, list[str], list[str]]:
    """For each assertion in use, the likelihood ratio of every reference row and the index of its state label.

    Returns (L [assertions, rows] float64, NaN where the state is not in the pack; S [assertions, rows] label
    index, -1 where unknown; the label texts; examples of states the pack does not list).
    """
    m = len(ref)
    dev = device.get()
    L = torch.full((len(assertions), m), float("nan"), dtype=device.F64, device=dev)
    S = torch.full((len(assertions), m), -1, dtype=torch.int64, device=dev)
    labels: list[str] = []
    index: dict[str, int] = {}

    def label_id(text: str) -> int:
        if text not in index:
            index[text] = len(labels)
            labels.append(text)
        return index[text]

    nice = {_canon(k): str(v) for k, v in _public(labels_map).items()}
    codes_t = None
    seen_states: list[Any] = []
    canon_u: list[str] = []
    listed: set[str] = set()
    numeric_t = None
    for r, a in enumerate(assertions):
        table = tables[a]
        if isinstance(table, dict):
            if codes_t is None:
                codes, uniques = pd.factorize(ref[state_col])
                seen_states = list(uniques)
                canon_u = [_canon(u) for u in seen_states]
                codes_t = device.tensor(codes, dtype=None)
            want = {_canon(k): (_positive(v, f"layer '{layer}' {a}.{k}"), nice.get(_canon(k), str(k))) for k, v in table.items()}
            listed.update(want)
            lut = np.full(len(canon_u) + 1, np.nan)
            lab = np.full(len(canon_u) + 1, -1, dtype=np.int64)
            for u, c in enumerate(canon_u):
                if c in want:
                    lut[u], lab[u] = want[c][0], label_id(want[c][1])
            L[r] = device.tensor(lut)[codes_t]
            S[r] = device.tensor(lab, dtype=None)[codes_t]
        else:
            if numeric_t is None:
                numeric_t = device.tensor(pd.to_numeric(ref[state_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan))
                if m and bool(torch.isnan(numeric_t).all()):
                    raise ToolFail(
                        f"state_field '{state_col}' has no numeric values, but layer '{layer}' reads '{a}' from numeric bands",
                        hint="Point state_field at a numeric column, or pass likelihoods with a state map instead of bands.",
                    )
            floor_lr, bands = float("nan"), []
            for band in table:
                if not isinstance(band, dict) or "lr" not in band:
                    raise ToolFail(
                        f"likelihoods: layer '{layer}' {a} bands must be objects like {{'at_least': 50, 'lr': 2}}",
                        hint="Example: likelihoods={'damage': [{'at_least': 50, 'lr': 2}, {'at_least': 30, 'lr': 1}, {'lr': 0.4}]} (the band without at_least is the lowest).",
                    )
                bound = band.get("at_least", band.get("min"))
                if bound is None:
                    floor_lr = _positive(band["lr"], f"layer '{layer}' {a} lowest band")
                else:
                    bands.append((float(bound), _positive(band["lr"], f"layer '{layer}' {a} band at_least {bound}")))
            bands.sort()
            bounds = [b for b, _ in bands]
            names = [f"{state_col} under {bounds[0]:g}"] if bounds else [f"{state_col} any"]
            names += [f"{state_col} {b:g}-{bounds[k + 1]:g}" if k + 1 < len(bounds) else f"{state_col} {b:g}+" for k, b in enumerate(bounds)]
            ratios = [floor_lr] + [v for _, v in bands]
            ratio = device.tensor(ratios)
            ids = device.tensor(np.array([label_id(nm) if math.isfinite(v) else -1 for nm, v in zip(names, ratios)], dtype=np.int64), dtype=None)
            known = ~torch.isnan(numeric_t)
            bucket = torch.bucketize(torch.nan_to_num(numeric_t), device.tensor(np.array(bounds, dtype=np.float64)), right=True)
            L[r] = torch.where(known, ratio[bucket], torch.full_like(numeric_t, float("nan")))
            S[r] = torch.where(known, ids[bucket], torch.full_like(bucket, -1))
    unknown = [str(u) for u, c in zip(seen_states, canon_u) if c not in listed][:3]
    return L, S, labels, unknown


def _key_links(
    ref_code: np.ndarray, rep_code: np.ndarray, parent: np.ndarray, n_codes: int, beneath: bool, above: bool, fed: bool = True
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Links between reports and reference rows that share a key or lie on one path of the asset tree.

    Returns (link report, link key, link is-above flag, reference key, reference row). Keys 0..n-1 mean "rows at
    or beneath this asset"; keys n..2n-1 mean "rows exactly on this asset" and are only reached from below.
    With `fed` the rows reached from below are flagged (they speak only when the supply is dead); without it
    (tree mode 'above_all') they count both ways like the report's own. Without a tree only equal keys link.
    The tree is climbed level by level on the compute device.
    """
    dev = device.get()
    up = device.tensor(parent, dtype=None)
    ref_rows = device.tensor(np.flatnonzero(ref_code >= 0), dtype=None)
    ref_keys = device.tensor(ref_code[ref_code >= 0], dtype=None)
    rep_rows = device.tensor(np.flatnonzero(rep_code >= 0), dtype=None)
    rep_keys = device.tensor(rep_code[rep_code >= 0], dtype=None)

    def climb(keys: torch.Tensor, rows: torch.Tensor):
        for _ in range(MAX_DEPTH):
            keys = up[keys]
            alive = keys >= 0
            if not bool(alive.any()):
                return
            keys, rows = keys[alive], rows[alive]
            yield keys, rows
        raise ToolFail(
            f"assets tree is deeper than {MAX_DEPTH} levels or loops back on itself",
            hint="Following parent_id from any asset must end at an asset with no parent.",
        )

    ext_k, ext_r = [ref_keys], [ref_rows]
    if beneath:
        for keys, rows in climb(ref_keys, ref_rows):
            ext_k.append(keys)
            ext_r.append(rows)
    covered = torch.zeros(n_codes + 1, dtype=torch.bool, device=dev)
    covered[torch.cat(ext_k)] = True
    hit = covered[rep_keys]
    link_i, link_k = [rep_rows[hit]], [rep_keys[hit]]
    link_up = [torch.zeros(int(hit.sum()), dtype=torch.bool, device=dev)]
    if above:
        exact = torch.zeros(n_codes + 1, dtype=torch.bool, device=dev)
        exact[ref_keys] = True
        ext_k.append(n_codes + ref_keys)
        ext_r.append(ref_rows)
        for keys, rows in climb(rep_keys, rep_rows):
            hit = exact[keys]
            link_i.append(rows[hit])
            link_k.append(n_codes + keys[hit])
            link_up.append(torch.full((int(hit.sum()),), bool(fed), dtype=torch.bool, device=dev))
    return tuple(device.numpy(torch.cat(part)) for part in (link_i, link_k, link_up, ext_k, ext_r))  # type: ignore[return-value]


def _scan(
    link_i: np.ndarray,
    link_k: np.ndarray,
    link_up: np.ndarray,
    ref_key: np.ndarray,
    ref_row: np.ndarray,
    ref_wit: np.ndarray,
    ref_unit: np.ndarray,
    t_rep: np.ndarray,
    own_time: np.ndarray,
    a_rep: np.ndarray,
    en_rep: np.ndarray,
    ref_t: np.ndarray,
    ref_arr: np.ndarray,
    L: torch.Tensor,
    S: torch.Tensor,
    n_labels: int,
    window_s: float,
    stale_s: float,
    earlier_s: float,
    timed: bool,
    support_only: bool,
    max_witnesses: float,
    limit: tuple[float, float],
    consistent_at: float,
    contradicted_at: float,
    settle_s: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Per-report statistics of the reference rows near it, computed on the compute device.

    A link (i, k) says report i may be answered by reference rows carrying join key k (an asset id, or a
    location within the radius). Reference rows are sorted by (key, time) once; a binary search then gives,
    for every link, the run of rows inside the time window, so no reports x reference matrix is ever built.

    Each witness (meter, point, station) votes once per report, with its reading closest in time to the
    report. With `support_only`, a reading taken BEFORE the report may support it but never count against
    it (the state may have changed after the reading): such a reading gives way to the witness's first
    reading at or after the report, and when there is none the witness abstains (counted in `n_early`).
    `own_time` marks the reports that carry a time of their own; the others are compared with the latest
    reading, which speaks both ways. A vote read before the report is fresh only within `earlier_s` (pack
    earlier_stale_min; a crew that confirmed an incident hours before a report may have fixed it since), a vote
    at or after it within `stale_s`; a fresh reading on one side is preferred to a stale one on the other.
    With `settle_s` (pack settle_min), a reading at most that long after the report that supports it replaces a
    vote that does not: a report dated by its first sign may precede the device's change of state by a sample or two.

    The fresh votes of one unit (the reference rows of one asset; all rows for a radius join) combine into one
    ratio, exp(mean(log lr) * min(n, max_witnesses)) held inside `limit`. `en_rep` marks the reports asserting
    'energized'. `ref_arr` is when each reference row arrived (epoch seconds, NaN unknown): the latest arrival
    among the rows that counted becomes part of the evidence row's known_at.
    """
    dev = device.get()
    n_rep = len(t_rep)
    f64 = device.F64

    def filled(value: float) -> torch.Tensor:
        return torch.full((n_rep,), value, dtype=f64, device=dev)

    stats = {
        "n_range": filled(0.0),
        "n_fresh": filled(0.0),
        "n_early": filled(0.0),
        "units": filled(0.0),
        "agree": filled(0.0),
        "own_sum": filled(0.0),
        "own_logsum": filled(0.0),
        "own_n": filled(0.0),
        "own_hi": filled(0.0),
        "own_low": filled(0.0),
        "own_below": filled(0.0),
        "up_hi": filled(float("-inf")),
        "up_lo": filled(float("inf")),
        "gap_range": filled(float("inf")),
        "gap_fresh": filled(float("inf")),
        "new_range": filled(float("-inf")),
        "new_fresh": filled(float("-inf")),
        "arr_range": filled(float("-inf")),
        "arr_fresh": filled(float("-inf")),
    }
    counts = torch.zeros(n_rep * n_labels, dtype=f64, device=dev)
    device.mark()
    if len(link_i) and len(ref_key):
        li, lk, lu = device.tensor(link_i, dtype=None), device.tensor(link_k, dtype=None), device.tensor(link_up, dtype=None)
        by_report = torch.argsort(li, stable=True)
        li, lk, lu = li[by_report], lk[by_report], lu[by_report]
        rk, rrow, wit, unit = (device.tensor(x, dtype=None) for x in (ref_key, ref_row, ref_wit, ref_unit))
        t_r, t_f, a_r = device.tensor(t_rep), device.tensor(ref_t), device.tensor(a_rep, dtype=None)
        en_r = device.tensor(en_rep, dtype=None)
        arr_f = device.tensor(np.where(np.isfinite(ref_arr), ref_arr, -np.inf))
        own_t = device.tensor(own_time, dtype=None)
        n_keys = int(max(int(rk.max()), int(lk.max()))) + 1
        n_wit = int(wit.max()) + 1
        n_unit = int(unit.max()) + 1

        if timed:
            t0 = float(t_f[rrow].min())
            step = max(1e-3, (float(t_f[rrow].max()) - t0) * n_keys / 2.0**61)
            tq = torch.floor((t_f[rrow] - t0) / step).to(torch.int64)
            M = int(tq.max()) + 2
            lo_q = torch.clamp(torch.floor((t_r[li] - window_s - t0) / step) - 1, 0, M - 1).to(torch.int64)
            hi_q = torch.clamp(torch.floor((t_r[li] + window_s - t0) / step) + 1, -1, M - 1).to(torch.int64)
        else:
            tq = torch.zeros_like(rk)
            M = 2
            lo_q = hi_q = torch.zeros_like(lk)
        comp = rk * M + tq
        order = torch.argsort(comp, stable=True)
        comp = comp[order]
        lo = torch.searchsorted(comp, lk * M + lo_q, right=False)
        hi = torch.searchsorted(comp, lk * M + hi_q, right=True)
        cnt = (hi - lo).clamp(min=0)
        ends = torch.cumsum(cnt, 0)
        total = int(ends[-1])
        if total > MAX_PAIRS:
            raise ToolFail(
                f"more than {MAX_PAIRS:,} report-reference pairs in range",
                hint="Lower window_min or radius_km, or filter the reports or the reference first with query_data.",
            )

        budget = device.row_chunk(1, itemsize=8 * 32)
        blocks: list[tuple[int, int]] = []
        start, n_links = 0, int(li.numel())
        while start < n_links:
            done = int(ends[start - 1]) if start else 0
            stop = max(int(torch.searchsorted(ends, torch.tensor(done + budget, device=dev), right=True)), start + 1)
            if stop < n_links:
                stop = int(torch.searchsorted(li, li[stop - 1], right=True))
            blocks.append((start, stop))
            start = stop

        big = torch.iinfo(torch.int64).max
        for start, stop in blocks:
            c = cnt[start:stop]
            if int(c.sum()) == 0:
                continue
            link = torch.repeat_interleave(torch.arange(start, stop, device=dev), c)
            first = torch.cumsum(c, 0) - c
            j = order[lo[link] + torch.arange(link.numel(), device=dev) - first[link - start]]
            i, row, w, u, above = li[link], rrow[j], wit[j], unit[j], lu[link]
            tf = t_f[row]
            ahead = (tf - t_r[i]) if timed else torch.zeros(link.numel(), dtype=f64, device=dev)
            gap = ahead.abs()
            a = a_r[i]
            ratio = L[a, row]
            ratio = torch.where(above, torch.where(en_r[i], ratio.clamp(max=1.0), ratio.clamp(min=1.0)), ratio)
            keep = torch.isfinite(ratio) & (gap <= window_s)
            i, row, w, u, above, tf, gap, ahead, a, ratio = (x[keep] for x in (i, row, w, u, above, tf, gap, ahead, a, ratio))
            if not i.numel():
                continue
            if timed and (support_only or earlier_s < stale_s):
                side = ((ahead >= 0) | ~own_t[i]).to(torch.int64)
            else:
                side = torch.ones_like(i)
            if timed and settle_s > 0:
                settle = own_t[i] & (ahead >= 0) & (ahead <= settle_s) & (ratio > 1.0)
                if bool(settle.any()):
                    extra = torch.nonzero(settle).squeeze(1)
                    i, row, w, u, above, tf, gap, ahead, a, ratio = (torch.cat([x, x[extra]]) for x in (i, row, w, u, above, tf, gap, ahead, a, ratio))
                    side = torch.cat([side, torch.full((int(extra.numel()),), 2, dtype=side.dtype, device=dev)])
            pair = i * n_wit + w
            _, grp = torch.unique(pair * 3 + side, return_inverse=True)
            n_grp = int(grp.max()) + 1
            best = torch.full((n_grp,), float("inf"), dtype=f64, device=dev).scatter_reduce(0, grp, gap, reduce="amin")
            pick = gap <= best[grp]
            late = torch.full((n_grp,), float("-inf"), dtype=f64, device=dev).scatter_reduce(
                0, grp, torch.where(pick, tf, torch.full_like(tf, float("-inf"))), reduce="amax"
            )
            pick &= tf >= late[grp]
            head = torch.full((n_grp,), big, dtype=torch.int64, device=dev).scatter_reduce(
                0, grp, torch.where(pick, row, torch.full_like(row, big)), reduce="amin"
            )
            pick &= row == head[grp]
            i, row, u, above, tf, gap, a, ratio, side, pair = (x[pick] for x in (i, row, u, above, tf, gap, a, ratio, side, pair))
            stats["gap_range"].scatter_reduce_(0, i, gap, reduce="amin")
            stats["new_range"].scatter_reduce_(0, i, tf, reduce="amax")
            stats["arr_range"].scatter_reduce_(0, i, arr_f[row], reduce="amax")

            pairs, slot = torch.unique(pair, return_inverse=True)
            n_pairs = int(pairs.numel())
            far = torch.full_like(gap, float("inf"))
            gap_after = torch.full((n_pairs,), float("inf"), dtype=f64, device=dev).scatter_reduce(0, slot, torch.where(side == 1, gap, far), reduce="amin")
            gap_before = torch.full((n_pairs,), float("inf"), dtype=f64, device=dev).scatter_reduce(0, slot, torch.where(side == 0, gap, far), reduce="amin")
            muted = torch.zeros(n_pairs, dtype=torch.bool, device=dev)
            if support_only:
                muted[slot[(side == 0) & (ratio < 1.0)]] = True
            fresh_before, fresh_after = gap_before <= earlier_s, gap_after <= stale_s
            use_before = ~muted & torch.where(fresh_before == fresh_after, gap_before < gap_after, fresh_before)
            use_after = ~use_before & torch.isfinite(gap_after)
            gap_settle = torch.full((n_pairs,), float("inf"), dtype=f64, device=dev).scatter_reduce(0, slot, torch.where(side == 2, gap, far), reduce="amin")
            low = torch.full_like(ratio, float("-inf"))
            r_before = torch.full((n_pairs,), float("-inf"), dtype=f64, device=dev).scatter_reduce(0, slot, torch.where(side == 0, ratio, low), reduce="amax")
            r_after = torch.full((n_pairs,), float("-inf"), dtype=f64, device=dev).scatter_reduce(0, slot, torch.where(side == 1, ratio, low), reduce="amax")
            chosen_supports = (use_before & (r_before > 1.0)) | (use_after & (r_after > 1.0))
            use_settle = torch.isfinite(gap_settle) & ~chosen_supports
            use_before, use_after = use_before & ~use_settle, use_after & ~use_settle
            who = torch.div(pairs, n_wit, rounding_mode="floor")
            stats["n_range"].index_add_(0, who, torch.ones(n_pairs, dtype=f64, device=dev))
            stats["n_early"].index_add_(0, who, (~use_before & ~use_after & ~use_settle).to(f64))
            vote = torch.where(side == 2, use_settle[slot], torch.where(side == 1, use_after[slot], use_before[slot]))
            i, row, u, above, tf, gap, a, ratio = (x[vote] for x in (i, row, u, above, tf, gap, a, ratio))
            if not i.numel():
                continue

            early = (tf < t_r[i]) & own_t[i] if timed else torch.zeros_like(gap, dtype=torch.bool)
            fresh = gap <= torch.where(early, torch.full_like(gap, earlier_s), torch.full_like(gap, stale_s))
            one = torch.ones_like(gap)
            stats["n_fresh"].index_add_(0, i, fresh.to(f64))
            stats["gap_fresh"].scatter_reduce_(0, i[fresh], gap[fresh], reduce="amin")
            stats["new_fresh"].scatter_reduce_(0, i[fresh], tf[fresh], reduce="amax")
            stats["arr_fresh"].scatter_reduce_(0, i[fresh], arr_f[row[fresh]], reduce="amax")
            lab = S[a, row]
            seen = fresh & (lab >= 0)
            counts.index_add_(0, i[seen] * n_labels + lab[seen], one[seen])
            if not bool(fresh.any()):
                continue
            keys, grp = torch.unique(i[fresh] * n_unit + u[fresh], return_inverse=True)
            votes = torch.zeros(keys.numel(), dtype=f64, device=dev).index_add_(0, grp, one[fresh])
            logs = torch.zeros(keys.numel(), dtype=f64, device=dev).index_add_(0, grp, torch.log(ratio[fresh]))
            lr_unit = torch.exp(logs / votes * votes.clamp(max=float(max_witnesses))).clamp(limit[0], limit[1])
            lr_unit = torch.round(lr_unit, decimals=6)
            fed = torch.zeros(keys.numel(), dtype=torch.bool, device=dev)
            fed[grp] = above[fresh]
            who = torch.div(keys, n_unit, rounding_mode="floor")
            stats["units"].index_add_(0, who, torch.ones_like(lr_unit))
            stats["agree"].index_add_(0, who, (lr_unit >= consistent_at).to(f64))
            own_who, own_lr = who[~fed], lr_unit[~fed]
            stats["own_sum"].index_add_(0, own_who, own_lr)
            stats["own_logsum"].index_add_(0, own_who, torch.log(own_lr))
            stats["own_n"].index_add_(0, own_who, torch.ones_like(own_lr))
            stats["own_hi"].index_add_(0, own_who, (own_lr >= consistent_at).to(f64))
            stats["own_low"].index_add_(0, own_who, (own_lr <= contradicted_at).to(f64))
            stats["own_below"].index_add_(0, own_who, (own_lr < 1.0).to(f64))
            stats["up_hi"].scatter_reduce_(0, who[fed], lr_unit[fed], reduce="amax")
            stats["up_lo"].scatter_reduce_(0, who[fed], lr_unit[fed], reduce="amin")
    stats["mode_count"], stats["mode_label"] = counts.view(n_rep, n_labels).max(dim=1)
    return stats


def _verdicts(
    stats: dict[str, torch.Tensor], known: np.ndarray, restored: np.ndarray, whole: np.ndarray, min_refs: int, consistent_at: float, contradicted_at: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """One likelihood ratio and one status code per report (before any life-safety hold), how many of its units
    are silent, and whether the majority rule held a whole-asset claim down (on the compute device).

    With one unit (a key match on the report's own asset, or a radius join) the ratio is that unit's. With an
    asset tree the report may be true of any one of the `known` reference assets on or beneath its own, each
    as likely as the next, so its ratio is the AVERAGE of their ratios (the likelihood ratio of that mixture),
    where an asset with no usable reading counts as 1: silence says nothing. Taking the best asset instead
    would let one silent transformer in sixty support a report about the whole substation. A report about the
    WHOLE asset (`whole`: 'all of SUB1 is dark', or the asset named in its text) claims every unit beneath it,
    so its ratio is the GEOMETRIC mean over them (silent units count as 1), held at or below 1 when more than
    half of the units that answered read against it (majority rule). A unit on an asset that feeds the report's
    can only raise an 'out' report or lower an 'energized' one.
    """
    n = stats["n_fresh"]
    verdict = n >= min_refs
    cover = stats["n_range"] >= min_refs
    one = torch.ones_like(n)
    spoke = stats["own_n"]
    total = torch.maximum(device.tensor(known), spoke)
    silent = total - spoke
    arith = (stats["own_sum"] + silent) / total.clamp(min=1.0)
    whole_t = device.tensor(whole, dtype=None)
    majority = whole_t & (spoke > 0) & (2.0 * stats["own_below"] > spoke)
    geom = torch.exp(stats["own_logsum"] / total.clamp(min=1.0))
    geom = torch.where(majority, geom.clamp(max=1.0), geom)
    own = torch.where(spoke > 0, torch.where(whole_t, geom, arith), one)
    own = torch.round(own, decimals=6)
    lr = torch.where(
        device.tensor(restored, dtype=None),
        torch.where(stats["up_lo"] < 1.0, torch.minimum(own, stats["up_lo"]), own),
        torch.where(stats["up_hi"] > 1.0, torch.maximum(own, stats["up_hi"]), own),
    )
    lr = torch.where(verdict, lr, one)
    code = torch.full_like(lr, _INCONCLUSIVE, dtype=torch.int64)
    code = torch.where(lr >= consistent_at, torch.full_like(code, _CONSISTENT), code)
    code = torch.where(lr <= contradicted_at, torch.full_like(code, _CONTRADICTED), code)
    code = torch.where(verdict, code, torch.full_like(code, _STALE))
    code = torch.where(cover, code, torch.full_like(code, _NO_COVERAGE))
    return lr, code, torch.where(verdict, silent, torch.zeros_like(silent)), majority & verdict


def _hold(lr: np.ndarray, code: np.ndarray, live: np.ndarray, unknown: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Life safety, not configurable: no layer may contradict a life-safety report or one whose life safety is
    unknown, and its ratio never drops below 1 (CPU: one pass over small arrays)."""
    code = code.copy()
    code[live & (code == _CONTRADICTED)] = _LIVE
    code[unknown & (code == _CONTRADICTED)] = _HELD_UNKNOWN
    return np.where(live | unknown, np.maximum(lr, 1.0), lr), code


def _notes(
    layer: str, code: np.ndarray, n_fresh: np.ndarray, n_range: np.ndarray, age: np.ndarray, mode_count: np.ndarray,
    mode_label: np.ndarray, labels: list[str], stale_min: float, min_refs: int, units: np.ndarray, agree: np.ndarray,
    silent: np.ndarray, n_early: np.ndarray, whole: np.ndarray, own: dict[str, np.ndarray], word: np.ndarray,
    earlier_min: float | None = None,
) -> np.ndarray:
    """One readable line per report (CPU: string assembly, vectorised through pandas)."""
    text = np.array(labels + ["with a known state"], dtype=object)[np.where(mode_count > 0, mode_label, len(labels))]
    num = lambda x: pd.Series(np.asarray(x).astype(np.int64)).astype(str)  # noqa: E731
    fresh, in_range, top = num(n_fresh), num(n_range), num(mode_count)
    minutes = pd.Series(np.rint(np.nan_to_num(age)).astype(np.int64)).astype(str)
    near = (", nearest " + minutes + " min from report").where(np.isfinite(age), "")
    votes = top + " of " + fresh + " " + pd.Series(text).astype(str)
    quiet = (", " + num(silent) + " silent").where(silent > 0, "")
    across = num(agree) + " of " + num(units) + " assets consistent with the report" + quiet + " (" + votes + ")"
    said = f"{layer}: " + votes.where((units <= 1) & (silent <= 0), across) + near
    is_out = np.asarray(word) == "out"
    against = pd.Series(np.where(is_out, num(own["below"]).to_numpy(object) + " energized", num(own["below"]).to_numpy(object) + " against it"), dtype=object)
    entire = (
        f"{layer}: whole-asset claim, " + num(own["hi"]) + " of " + num(own["n"]) + " units " + pd.Series(word).astype(str) + ", "
        + against + pd.Series(np.where(own["majority"], " (majority rule)", ""), dtype=object) + near
    )
    said = said.where(~np.asarray(whole, dtype=bool), entire)
    before = f" ({earlier_min:g} before it)" if earlier_min is not None and earlier_min < stale_min else ""
    stale = f"{layer}: " + in_range + " in range but " + fresh + f" within {stale_min:g} min of the report{before}, need {min_refs}" + near
    early = f"{layer}: " + in_range + " in range, " + fresh + f" usable (need {min_refs}): " + num(n_early) + " read only before the report, which cannot count against it"
    stale = stale.where(n_early <= 0, early)
    none = (f"{layer}: " + in_range + f" in range, need {min_refs}").where(n_range > 0, f"{layer}: no reference data in range")
    return np.select([code == _NO_COVERAGE, code == _STALE], [none.to_numpy(object), stale.to_numpy(object)], default=said.to_numpy(object))


def _terms(agg: dict[str, Any], key: str) -> list[str]:
    raw = agg.get(key) or []
    raw = [raw] if isinstance(raw, str) else raw
    return [safety.fold(t) for t in raw if isinstance(t, str) and t.strip()] if isinstance(raw, (list, tuple)) else []


def _whole_words(texts: pd.Series, agg: dict[str, Any]) -> np.ndarray:
    """Reports whose text claims a whole area ('all of Driftwood is dark', 'total blackout') (CPU: text).

    A text that also names a street-scale place ('the whole block on Lighthouse St', 'toda la cuadra') is about
    that place, not about every unit beneath the asset it was resolved to, so its whole-area words do not count.
    """
    terms, local = _terms(agg, "whole_area_terms"), _terms(agg, "local_terms")
    if not terms:
        return np.zeros(len(texts), dtype=bool)
    rx = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in terms) + r")\b")
    lx = re.compile(r"\b(?:" + "|".join(re.escape(t) for t in local) + r")\b") if local else None

    def one(value: Any) -> bool:
        body = safety.fold(value)
        return bool(rx.search(body)) and not (lx is not None and lx.search(body))

    codes, uniques = pd.factorize(texts.astype("string").fillna(""))
    hits = np.array([one(u) for u in uniques] + [False], dtype=bool)
    return hits[codes]


def _named_in_text(rep: pd.DataFrame, key_col: str | None, text_col: str | None) -> np.ndarray:
    """Reports whose own asset is named in their text (CPU: text).

    resolve_assets marks such rows resolve_reason 'ID_IN_TEXT' ('substation SUB04 exploded'). A street name
    matched to a lateral ('NAME_IN_TEXT') or an asset given in a column ('ASSET_FIELD') is not a claim about
    the whole asset. Without resolve_reason, the asset id appearing in the text decides, and a table that only
    carries resolve_method falls back to resolve_method == 'id'.
    """
    n = len(rep)
    named = np.zeros(n, dtype=bool)
    if "resolve_reason" in rep.columns:
        named |= rep["resolve_reason"].astype("string").str.strip().str.upper().eq("ID_IN_TEXT").fillna(False).to_numpy(dtype=bool)
    elif "resolve_method" in rep.columns:
        named |= rep["resolve_method"].astype("string").str.strip().str.lower().eq("id").fillna(False).to_numpy(dtype=bool)
    if key_col and text_col and key_col in rep.columns and text_col in rep.columns:
        keys = _keys(rep[key_col]).fillna("").tolist()
        bodies = rep[text_col].astype("string").fillna("").str.upper().tolist()
        for i, (k, body) in enumerate(zip(keys, bodies)):
            if named[i] or len(k) < 2:
                continue
            at = body.find(k)
            while at >= 0:
                before = body[at - 1] if at else " "
                after = body[at + len(k)] if at + len(k) < len(body) else " "
                if not (before.isalnum() or after.isalnum()):
                    named[i] = True
                    break
                at = body.find(k, at + 1)
    return named


def _fit(result: dict[str, Any]) -> dict[str, Any]:
    """Hold a default result inside the output budget whatever the ids and notes look like: shorten the
    notes first, then list fewer rows. Rows left out are counted in more=, and all of them are in the handle."""
    if len(dumps(result)) <= BUDGET:
        return result
    for row in result["rows"]:
        row["note"] = snippet(row["note"], 90)
    while len(dumps(result)) > BUDGET and len(result["rows"]) > 1:
        result["rows"].pop()
        result["more"] = int(result.get("more", 0)) + 1
    return result


_claimed_count = ctext.claim_count


def _count_bands(spec: dict[str, Any], name: str) -> list[tuple[float, float]]:
    """(above, lr) pairs read top down; the band without 'above' answers everything below the others."""
    raw = spec.get("bands") or [{"above": 3, "lr": 0.1}, {"above": 1.5, "lr": 0.4}, {"lr": 1}]
    if not isinstance(raw, list):
        raise ToolFail(f"likelihoods: layer '{name}' bands must be a list", hint="Example: 'bands': [{'above': 3, 'lr': 0.1}, {'above': 1.5, 'lr': 0.4}, {'lr': 1}]")
    out: list[tuple[float, float]] = []
    for band in raw:
        if not isinstance(band, dict) or "lr" not in band:
            raise ToolFail(f"likelihoods: layer '{name}' bands must be objects like {{'above': 3, 'lr': 0.1}}", hint="Example: 'bands': [{'above': 3, 'lr': 0.1}, {'lr': 1}]")
        bound = band.get("above")
        out.append((float("-inf") if bound is None else _number(bound, f"layer '{name}' band above"), _positive(band["lr"], f"layer '{name}' band above {bound}")))
    return sorted(out, reverse=True)


def _count_layer(
    rep: pd.DataFrame, ref: pd.DataFrame, counts: np.ndarray, rep_key: str | None, ref_key: str | None, count_col: str,
    parents: dict[str, str] | None, bands: list[tuple[float, float]], name: str, consistent_at: float, contradicted_at: float,
    text_col: str | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, str]:
    """(lr, status code, note, n_refs, what the claims were compared with) per report (CPU: a lookup per asset;
    the reference holds one row per asset, so this is small work).

    A report whose asset was named in its text (its id in the text, resolve_reason 'ID_IN_TEXT') is compared with that asset's
    customers_out, rolled up from the assets beneath it when the table has no row for it; every other report
    with the system total: the sum over the top assets (with an asset tree: rows with no table row above them;
    without one: the rows of the same kind as the largest row).
    """
    n = len(rep)
    vals = pd.to_numeric(ref[count_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    usable = np.isfinite(vals) & (vals >= 0)
    if not usable.any():
        lr = np.ones(n)
        return lr, np.full(n, _NO_COVERAGE), np.full(n, f"{name}: no {count_col} value in the reference", dtype=object), np.zeros(n, np.int64), "nothing"
    keys = _keys(ref[ref_key]) if ref_key else pd.Series([pd.NA] * len(ref), dtype="string")
    per_asset: dict[str, float] = {}
    for k, v, good in zip(keys.tolist(), vals.tolist(), usable.tolist()):
        if good and k is not None and k is not pd.NA:
            per_asset[str(k)] = v
    rollup: dict[str, float] = {}
    if parents:
        top_total = 0.0
        for k, v in per_asset.items():
            x, covered = parents.get(k), False
            for _ in range(MAX_DEPTH):
                if x is None:
                    break
                if x in per_asset:
                    covered = True
                    break
                rollup[x] = rollup.get(x, 0.0) + v
                x = parents.get(x)
            if not covered:
                top_total += v
        total, basis = top_total, "system total"
    elif "kind" in ref.columns:
        kinds = ref["kind"].astype("string").to_numpy(dtype=object, na_value=None)
        biggest = int(np.nanargmax(np.where(usable, vals, -np.inf)))
        same = usable & (kinds == kinds[biggest])
        total, basis = float(vals[same].sum()), "system total"
    else:
        total, basis = float(vals[usable].max()), "largest asset"
    named = _named_in_text(rep, rep_key, text_col)
    rk = _keys(rep[rep_key]).tolist() if rep_key else [None] * n
    lr = np.ones(n)
    code = np.full(n, _INCONCLUSIVE)
    notes = np.empty(n, dtype=object)
    for i in range(n):
        key = rk[i]
        key = None if key is None or key is pd.NA else str(key)
        if named[i] and key is not None and (key in per_asset or key in rollup):
            refv, what = per_asset.get(key, rollup.get(key, 0.0)), f"at {key}"
        else:
            refv, what = total, f"({basis})"
        r = counts[i] / max(1.0, refv)
        lr[i] = next((v for bound, v in bands if r > bound), 1.0)
        code[i] = _CONSISTENT if lr[i] >= consistent_at else _CONTRADICTED if lr[i] <= contradicted_at else _INCONCLUSIVE
        notes[i] = f"{name}: report says {int(counts[i]):,} customers, outage table {int(round(refv)):,} {what}, " + (f"{r:,.0f}x" if r >= 10 else f"{r:.2g}x")
    return lr, code, notes, np.ones(n, dtype=np.int64), basis


@tool
def crosscheck_reports(
    reports: Annotated[
        str | list[dict[str, Any]],
        Field(description='Reports or claims: claim_id or report_id, claim_type, time, and asset_id or lat/lon.'),
    ],
    reference: Annotated[
        str | list[dict[str, Any]],
        Field(description="The reference layer's table, e.g. 'storm.meters'."),
    ],
    layer: Annotated[
        str,
        Field(description="'meters', 'outage_state' (derived from meters), 'scada', 'crew' (finding = confirmed|not_found), 'weather', or 'customer_count' (infer_outage's table vs counts such as '16,100 customers'). Other names need state_field and likelihoods."),
    ],
    asserts: Annotated[
        str,
        Field(description='What reports assert: auto (from claim_type: outage -> out, restored -> energized, damage, hazard), out, energized, damage, hazard, or a name defined in likelihoods.'),
    ] = "auto",
    state_field: Annotated[
        str | None,
        Field(description="Reference state column. Default: the layer's own (meters: event_type)."),
    ] = None,
    join: Annotated[
        Literal["auto", "key", "radius"],
        Field(description='key = same key_field value; radius = within radius_km; auto = key when both tables have it, else radius.'),
    ] = "auto",
    key_field: Annotated[
        str | None,
        Field(description="Column in both tables for join=key, or 'report_col=reference_col', e.g. 'asset_id=transformer_id'."),
    ] = None,
    radius_km: Annotated[
        float | None,
        Field(description="Radius for join=radius, km. Default: the layer's pack value.", gt=0, le=500),
    ] = None,
    window_min: Annotated[
        float | None,
        Field(description='Reference rows more than this many minutes from the report are out of range. Default: pack value.', gt=0),
    ] = None,
    stale_min: Annotated[
        float | None,
        Field(description='Reference rows more than this many minutes from the report are stale and unused. Default: pack value.', gt=0),
    ] = None,
    min_refs: Annotated[
        int | None,
        Field(description='Witnesses (devices) needed in range before the layer says anything. Default: meters 3, others 1.', ge=1),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Replay: only rows known by this time are used.'),
    ] = None,
    likelihoods: Annotated[
        str | dict[str, Any] | None,
        Field(description="Ratio pack merged over 'default'; inline for this layer: {'out': {'LOW': 20, 'OK': 0.05}}, optionally with witness_field, source_type, min_refs, hazards (the only hazards checked) or 'hazard:<name>' tables."),
    ] = None,
    append_to: Annotated[
        str | None,
        Field(description="Evidence handle to extend (created if missing). Default: '<reports handle>.evidence'."),
    ] = None,
    top_k: Annotated[int, Field(description='Reports to list, most actionable first.', ge=1, le=50)] = 10,
    save_as: Annotated[
        str | None,
        Field(description="New evidence handle holding only this call's rows."),
    ] = None,
    assets: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Asset tree (asset_id, parent_id): a report on a lateral or feeder is checked against the devices beneath it and the SCADA above.'),
    ] = None,
    time_field: Annotated[
        str | None,
        Field(description='Report time column.'),
    ] = None,
) -> dict[str, Any]:
    """Cross-check reports or claims against one reference layer (meters, outage_state, scada, crew, weather,
    customer_count) near each in space and time.

    Writes one Evidence row per report (likelihood ratio, stance) to an accumulating evidence handle; status:
    consistent, contradicted, inconclusive, no_coverage, stale, or held for life safety. Earlier readings, and any
    reading about a life-safety report, never count against it. Not for deciding truth (use verify_claims).
    """
    reports, reference, assets = _unjson(reports, "reports"), _unjson(reference, "reference"), _unjson(assets, "assets")
    layer_arg = str(layer or "").strip()
    if not layer_arg:
        raise ToolFail("layer is empty", hint="Name the reference layer, e.g. layer='meters'.")
    asserts_arg = str(asserts or "").strip() or "auto"
    if asserts_arg.lower() in ("auto",) + ASSERTIONS:
        asserts_arg = asserts_arg.lower()
    name, spec, full, pack_label, custom, builtin = _layer_spec(layer_arg, likelihoods, asserts_arg)
    counting = str(spec.get("mode") or "").strip().lower() == "count"
    shown_asserts = asserts_arg
    asserts_in = "out" if custom else asserts_arg
    tables = {} if counting else _tables(spec)
    if not counting and not tables:
        given = _public(spec.get("lr"))

        def what(v: Any) -> str:
            if isinstance(v, dict):
                return "an empty object"
            if isinstance(v, list):
                return "an empty list"
            if isinstance(v, str):
                return f"a name ('{v[:40]}') of no table in lr"
            return "a number, not a table" if isinstance(v, (int, float)) else "not a table"

        named = [(k, v) for k, v in given.items() if str(k).partition(":")[0] in ASSERTIONS]
        other = [str(k)[:40] for k in given if str(k).partition(":")[0] not in ASSERTIONS]
        bad = [f"'{str(k)[:40]}' is {what(v)}" for k, v in named[:4]]
        if other:
            more = f" +{len(other) - 3} more" if len(other) > 3 else ""
            bad.append(f"not named out, energized, damage or hazard: {other[:3]}{more}")
        raise ToolFail(
            f"layer '{name}' has no likelihood ratios" + (f" (lr: {'; '.join(bad)})" if bad else ""),
            hint="Each lr table must be an object of reference state -> ratio, a list of numeric bands, or the name of "
            "another table, keyed out, energized, damage, hazard or '<one of those>:<hazard>'. "
            "Example: likelihoods={'out': {'STATE_A': 20, 'STATE_B': 0.05}}.",
        )
    if not counting and asserts_in != "auto" and asserts_in not in tables:
        raise ToolFail(
            f"layer '{name}' has no likelihood ratios for asserts='{shown_asserts}'",
            hint=f"It can check: {sorted(t for t in tables if ':' not in t)}. Set asserts to one of those, or pass likelihoods={{'{shown_asserts}': {{'STATE': ratio}}}}.",
        )
    radius = _setting("radius_km", radius_km, spec, full)
    window = _setting("window_min", window_min, spec, full)
    stale = _setting("stale_min", stale_min, spec, full)
    need = max(1, int(_setting("min_refs", min_refs, spec, full)))
    if min(radius, window, stale) <= 0:
        raise ToolFail("radius_km, window_min and stale_min must be above 0", hint="Example: radius_km=0.3, window_min=30, stale_min=15.")
    earlier_cfg = None if stale_min is not None else next(
        (src["earlier_stale_min"] for src in (spec, full.get("defaults") or {}) if isinstance(src, dict) and src.get("earlier_stale_min") is not None),
        None,
    )
    earlier_stale = min(_number(earlier_cfg, "earlier_stale_min"), stale) if earlier_cfg is not None else stale
    if earlier_stale <= 0:
        raise ToolFail("likelihoods: earlier_stale_min must be above 0", hint="Example: 'earlier_stale_min': 60, or leave it out to use stale_min for both sides.")
    settle = _setting("settle_min", None, spec, full)
    if settle < 0:
        raise ToolFail("likelihoods: settle_min must be 0 or more", hint="Example: 'settle_min': 5 (minutes), or 0 to always use the nearest reading.")
    settle = min(settle, window, stale)
    agg = {**_AGGREGATE, **_public(full.get("aggregate"))}
    for key in ("max_witnesses", "consistent_at", "contradicted_at"):
        agg[key] = _positive(agg[key], f"aggregate.{key}")
    clip = _positive(agg["clip"], "aggregate.clip")
    limit = (min(1.0 / clip, clip), max(1.0 / clip, clip))
    if isinstance(spec.get("limit"), (list, tuple)) and len(spec["limit"]) == 2:
        limit = (max(limit[0], _positive(spec["limit"][0], f"layer '{name}' limit")), min(limit[1], _positive(spec["limit"][1], f"layer '{name}' limit")))
    claim_map = {str(k).lower(): str(v) for k, v in {**_CLAIM_TYPES, **_public(full.get("claim_types"))}.items()}
    source_type = str(spec.get("source_type") or name)
    origin = str(spec.get("origin") or name)
    earlier = next(
        (str(src["earlier_readings"]).strip().lower() for src in (spec, full.get("defaults") or {}) if isinstance(src, dict) and src.get("earlier_readings")),
        _EARLIER[0],
    )
    if earlier not in _EARLIER:
        raise ToolFail(f"likelihoods: layer '{name}' earlier_readings='{earlier}' is not valid", hint=f"Use one of {list(_EARLIER)}.")
    if as_of:
        parse_time(as_of, "as_of")
    warnings: list[str] = []
    assumptions = [f"likelihood ratios are assumed defaults from pack likelihoods.{pack_label}, layer {name}: edit the pack to change them"]
    if source_type not in _public(pack("priors", None).get("source_types")):
        warnings.append(
            f"evidence typed '{source_type}', which the priors pack does not know: verify_claims treats it as 'unknown' (capped, never confirms); "
            f"pass verify_claims(authoritative=['{source_type}']) or likelihoods={{..., 'source_type': 'sensor'}}"
        )

    rep_all = resolve(reports, what="reports")
    if time_field:
        time_field = require(rep_all, time_field, "time_field")
        col = rep_all[time_field]
        tf_hint = f"Name the column holding each report's ISO-8601 time. Columns: {[str(c) for c in rep_all.columns][:40]}"
        if pd.api.types.is_bool_dtype(col):
            raise ToolFail(f"time_field '{time_field}' is not a time column (it holds true/false)", hint=tf_hint)
        if not (pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_numeric_dtype(col)):
            try:
                secs = seconds(col)
            except ToolFail as exc:
                raise ToolFail(f"time_field '{time_field}' is not a time column (its values do not read as timestamps)", hint=tf_hint) from exc
            stamps = pd.to_datetime(pd.Series(np.where(np.isfinite(secs), np.round(secs * 1e6), np.nan)), unit="us", utc=True)
            stamps.index = rep_all.index
            rep_all = rep_all.assign(**{time_field: stamps})
    r_roles = roles(rep_all, time=time_field)
    device_rows = _device_state(rep_all)
    if "claim_id" in rep_all.columns:
        id_col = "claim_id"
    elif device_rows and rep_all["asset_id"].notna().all() and not rep_all["asset_id"].duplicated().any():
        id_col = "asset_id"
    elif r_roles.id and r_roles.id in rep_all.columns and r_roles.id.lower() not in _KEYISH:
        id_col = r_roles.id
    else:
        rep_all, id_col = rep_all.copy(), "_id"
        if "_id" not in rep_all.columns:
            rep_all.insert(0, "_id", [f"r{k + 1}" for k in range(len(rep_all))])
        warnings.append("reports have no id column: rows are numbered r1..rN in input order (id='_id')")
    fp_all = claim_fingerprint(rep_all, id_col)
    current_fp: dict[str, str] = {}
    clash: set[str] = set()
    for cid, f in zip(rep_all[id_col].tolist(), fp_all.tolist()):
        if cid is None or (isinstance(cid, float) and math.isnan(cid)):
            continue
        key = str(cid)
        if key in current_fp and current_fp[key] != f:
            clash.add(key)
        current_fp[key] = f
    for key in clash:
        current_fp.pop(key, None)
    rep_all = rep_all.assign(**{_FP: fp_all.to_numpy()})
    rep = cut_as_of(rep_all, as_of, r_roles.time)
    keep = rep[id_col].notna().to_numpy(dtype=bool, copy=True)
    if (~keep).any():
        warnings.append(f"{int((~keep).sum())} reports skipped: no {id_col}")
    text_col = r_roles.text if r_roles.text in rep.columns else None

    type_col = next((c for c in ("claim_type", "sig_claim_type") if c in rep.columns), None)
    claimed = np.full(len(rep), np.nan)
    if counting:
        said = np.full(len(rep), "out" if asserts_in == "auto" else asserts_in, dtype=object)
        if text_col is None:
            raise ToolFail(
                f"layer {name} reads a number of customers from the report text, and reports has no text column",
                hint="Pass reports with a text column naming a count such as '16,100 customers'.",
            )
        codes_c, texts_c = pd.factorize(pd.Series(rep[text_col]).astype(object))
        per_text = np.array([np.nan if (c := _claimed_count(t)) is None else float(c) for t in texts_c] + [np.nan], dtype=np.float64)
        claimed = per_text[codes_c]
        nocount = ~np.isfinite(claimed) & keep
        if nocount.any():
            warnings.append(f"{int(nocount.sum())} reports skipped: their text names no number of customers, people or homes")
            keep &= ~nocount
    elif asserts_in != "auto":
        said = np.full(len(rep), asserts_in, dtype=object)
    elif type_col is None and device_rows:
        state_txt = rep["state"].astype("string").str.strip().str.lower()
        said = state_txt.map(_DEVICE_ASSERTS).astype(object).to_numpy(copy=True)
        said[pd.isna(said)] = None
        odd = pd.isna(said) & keep
        if odd.any():
            warnings.append(f"{int(odd.sum())} device rows skipped: state {sorted(set(state_txt[odd].fillna('(empty)').tolist()))[:4]} asserts neither out nor energized")
            keep &= ~odd
        assumptions.append("reports is a device-state table (asset_id, state, p_out): each row asserts its asset's state (out or energized)")
    elif type_col is None:
        raise ToolFail(
            "reports has no claim_type or sig_claim_type column, so what each report asserts is unknown",
            hint="Set asserts= (out, energized, damage or hazard) when every report asserts the same thing, "
            "or run extract_signals or cluster_reports first: they add the claim type.",
        )
    else:
        ctype = rep[type_col].astype("string").str.strip().str.lower()
        said = ctype.map(claim_map).astype(object).to_numpy(copy=True)
        said[pd.isna(said)] = None
        odd = pd.isna(said) & keep
        if odd.any():
            kinds = sorted(set(ctype[odd].dropna().tolist()))[:4] or ["(empty)"]
            warnings.append(f"{int(odd.sum())} reports skipped: claim type {kinds} cannot be checked against a reference layer (set asserts= to force)")
            keep &= ~odd
    said_s = pd.Series(said, dtype=object)
    table_of = said_s.copy()
    refined = [k for k in tables if ":" in k]
    hz_col = next((c for c in ("hazard", "sig_hazard") if c in rep.columns), None)
    if refined and hz_col:
        hz = rep[hz_col].astype("string").str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True).fillna("").astype(object).reset_index(drop=True)
        for cand in (said_s.astype(str) + ":" + hz, "hazard:" + hz):
            hit = (cand.isin(refined) & said_s.notna() & (hz != "") & (table_of == said_s)).to_numpy(dtype=bool)
            table_of[hit] = cand[hit]
    table_np = table_of.to_numpy(dtype=object)
    if not counting:
        speaks = table_of.isin(list(tables)).to_numpy(dtype=bool)
        if (keep & ~speaks).any():
            mute = sorted({str(v) for v in said[keep & ~speaks]})
            warnings.append(f"{int((keep & ~speaks).sum())} reports skipped: layer {name} says nothing about {mute}")
            keep &= speaks
    hz_all = (
        rep[hz_col].astype("string").str.strip().str.lower().str.replace(r"[\s-]+", "_", regex=True).fillna("").astype(object).reset_index(drop=True)
        if hz_col else None
    )
    bears = spec.get("hazards")
    off_ids: set[str] = set()
    if bears is not None:
        listed = [bears] if isinstance(bears, str) else bears
        if not isinstance(listed, (list, tuple)) or not listed or not all(isinstance(h, str) and h.strip() for h in listed):
            raise ToolFail(
                f"likelihoods: layer '{name}' hazards must be a list of hazard names, got {bears!r}",
                hint="Example: likelihoods={'hazard': {'CHLORINE_OK': 0.2, 'CHLORINE_LOW': 5}, 'hazards': ['contamination']}, or leave hazards out to check every hazard.",
            )
        allowed = {_hazard_key(h) for h in listed}
        if hz_all is None:
            raise ToolFail(
                f"layer '{name}' checks only hazards {sorted(allowed)}, and reports has no hazard or sig_hazard column",
                hint="Run extract_signals (it adds sig_hazard) or cluster_reports first, or drop 'hazards' from likelihoods to check every report.",
            )
        off = keep & ~hz_all.isin(allowed).to_numpy(dtype=bool)
        if off.any():
            seen = sorted({str(v) or "(none)" for v in hz_all[off].tolist()})
            warnings.append(f"{int(off.sum())} reports skipped: layer {name} checks only hazards {sorted(allowed)[:4]} (they name {seen[:4]})")
            ids_s = rep[id_col].astype("string").to_numpy(dtype=object, na_value=None)
            off_ids = {str(v) for v in ids_s[off] if v is not None}
            keep &= ~off
    elif not builtin and hz_all is not None and not counting:
        broad = keep & pd.Series(table_np, dtype=object).isin(["hazard", "damage"]).to_numpy(dtype=bool)
        kinds = sorted({str(v) for v in hz_all[broad].tolist() if str(v) not in ("", "none", "unknown", "nan", "<na>")})
        if len(kinds) >= 2:
            warnings.append(
                f"layer {name} checked hazard reports naming {len(kinds)} different hazards {kinds[:4]} with one table: "
                f"add 'hazards': [...] to likelihoods (or 'hazard:<name>' tables) so it checks only those it bears on"
            )
    rep = rep.loc[keep].reset_index(drop=True)
    said, table_np, claimed = said[keep], table_np[keep], claimed[keep]
    n = len(rep)
    used: dict[str, Any] = {"id": id_col}
    if type_col and asserts_in == "auto" and not counting:
        used["claim_type"] = type_col
    if asserts_arg != "auto":
        used["asserts"] = shown_asserts
    elif device_rows and type_col is None and not counting:
        used["asserts"] = "state"
    rep_time = r_roles.time if r_roles.time in rep.columns else None
    if rep_time:
        used["time"] = rep_time
    n_refined = int(pd.Series(table_np, dtype=object).astype(str).str.contains(":", regex=False).sum()) if refined else 0
    if n_refined:
        assumptions.append(f"{n_refined:,} reports use a per-hazard ratio table ({', '.join(sorted({str(t) for t in table_np if ':' in str(t)})[:3])})")

    store = get_store()
    base_name: str | None = None
    target = save_as
    if append_to:
        if any(isinstance(arg, str) and handle_name(arg) == handle_name(append_to) for arg in (reports, reference, assets)):
            raise ToolFail(
                f"append_to='{append_to}' is one of the input tables",
                hint="append_to names the evidence table to grow, e.g. 'storm.evidence', not the reports, the reference or the assets.",
            )
        if not store.has(append_to):
            name_new = handle_name(store.check_name(append_to))
            twins = [h for h in difflib.get_close_matches(name_new, store.names(), n=3, cutoff=0.85) if _is_evidence_handle(store, h)]
            if twins:
                raise ToolFail(
                    f"append_to='{append_to}' is not an existing handle, and evidence handle(s) {twins} have a very similar name",
                    hint=f"Set append_to='{twins[0]}' to grow it, or pick a clearly different name to start a new evidence handle.",
                )
            target = save_as or name_new
            warnings.append(
                f"append_to='{append_to}' did not exist: "
                + ("started it as a new evidence handle" if not save_as or handle_name(save_as) == name_new else f"this call's rows were saved as '{save_as}' only")
            )
        else:
            base_name = handle_name(append_to)
            target = save_as or base_name
    elif not save_as and isinstance(reports, str) and store.has(reports):
        target = f"{handle_name(reports)}.evidence"[:64]
        base_name = target if store.has(target) else None
    if base_name is not None:
        peek = store.get(base_name)
        if len(peek.columns) and ("claim_id" not in peek.columns or "source" not in peek.columns):
            raise ToolFail(
                f"'{base_name}' is not an evidence table (it needs claim_id and source columns)",
                hint="Point append_to at an evidence handle, or set save_as= to start a new one.",
            )
    def unbearable(base: pd.DataFrame, keep_ids: frozenset[str] | set[str] = frozenset()) -> np.ndarray:
        """Rows this layer wrote earlier about reports it now says it does not bear on (hazards): a re-run with
        'hazards' must not leave an old (held) refutation of a main break behind."""
        ids = off_ids - set(keep_ids)
        if not ids or not len(base) or "source" not in base.columns or "claim_id" not in base.columns:
            return np.zeros(len(base), dtype=bool)
        return ((base["source"].astype("string") == name) & base["claim_id"].astype("string").isin(ids)).fillna(False).to_numpy(dtype=bool)

    if n == 0:
        handle = base_name
        dropped = int(unbearable(store.get(base_name)).sum()) if base_name is not None else 0
        prune = lambda b: b.loc[~unbearable(b)].reset_index(drop=True)  # noqa: E731
        if base_name is not None and target == base_name:
            if dropped:
                handle = store.update(target, prune, kind="evidence", note=f"evidence rows; layer {name} had nothing to check")
        else:
            gathered = prune(store.get(base_name)) if base_name is not None else pd.DataFrame({c: pd.Series(dtype=object) for c in EVIDENCE_COLUMNS})
            handle = save(gathered, save_as=target, source=reports, suffix="evidence", kind="evidence", note=f"evidence rows; layer {name} had nothing to check")
        if dropped:
            warnings.append(f"{dropped} earlier {name} evidence rows dropped: about reports this layer does not bear on (hazards)")
        return ok(
            f"{name}: 0 reports to check",
            handle=handle,
            total=0,
            layer=name,
            evidence_rows=int(len(store.get(handle))) if handle else 0,
            replaced=dropped or None,
            used=used,
            warnings=warnings or None,
            hint="No report is left after as_of and the skips above: no evidence row was written. Check as_of, or set asserts= to say what the reports assert.",
        )
    assertions = [a for a in tables if a in set(table_np.tolist())] if not counting else []
    a_rep = pd.Series(table_np, dtype=object).map({a: k for k, a in enumerate(assertions)}).fillna(0).to_numpy(dtype=np.int64)
    en_rep = np.asarray(said == "energized", dtype=bool)

    judged = rep
    if text_col and text_col != id_col:
        echo = (rep[text_col].astype("string").str.strip() == rep[id_col].astype("string").str.strip()).fillna(False).to_numpy(dtype=bool)
        if echo.any():
            judged = rep.assign(**{text_col: rep[text_col].where(~echo)})
    device_safe = device_rows and not any(c in rep.columns for c in safety.FLAG_COLUMNS + safety.HAZARD_COLUMNS)
    ls = safety.life_safety(judged, text_col=None if device_safe else text_col)
    live = ls.state == 1
    flagged = any(c in rep.columns for c in safety.FLAG_COLUMNS)
    unknown_ls = (ls.state == -1) & (ls.informed | flagged)
    if device_safe:
        live, unknown_ls = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
        assumptions.append(
            "device-state rows are a model's reading of each asset, not reports by people: none is a life-safety report "
            "(add a life_safety column to protect a row)"
        )
    if ls.cols:
        used["life_safety"] = ls.cols[0] if len(ls.cols) == 1 else ls.cols
    if text_col and (ls.by_text or unknown_ls.any()):
        assumptions.append(
            f"reports are treated as life-safety when flagged, when their hazard is a life-safety hazard or when their text names a danger "
            f"to people such as a wire down, fire, entrapment or medical device: {int(live.sum()):,} here ({ls.by_text:,} by the text alone); "
            "a report whose life safety is unknown is never contradicted either"
        )
    if (override := safety.override_warning(ls)):
        warnings.append(override)
    bare = int(((ls.state == -1) & ~unknown_ls).sum())
    if device_safe:
        pass
    elif not ls.cols:
        warnings.append("no life_safety column or text to recognise life-safety reports: none is protected by this call")
    elif bare:
        warnings.append(f"{bare:,} reports have neither a life-safety flag nor text: they are not protected by this call")
    if rep[id_col].duplicated().any():
        warnings.append(f"{id_col} repeats ({n} rows, {int(rep[id_col].nunique())} ids): one evidence row is written per input row")

    ref_all = resolve(reference, what="reference")
    ref_time_spec = spec.get("ref_time_field")
    if ref_time_spec and str(ref_time_spec) not in ref_all.columns:
        raise ToolFail(
            f"reference has no '{ref_time_spec}' column, which likelihoods names as the reference time (time_field)",
            hint=f"Name a column of the reference. Columns: {[str(c) for c in ref_all.columns][:40]}",
        )
    f_roles = roles(ref_all, time=str(ref_time_spec) if ref_time_spec else None)
    ref = cut_as_of(ref_all, as_of, f_roles.time)
    if state_field:
        state_col = require(ref, state_field, "state_field")
    else:
        want = spec.get("state_field")
        options = [want] if isinstance(want, str) else [str(w) for w in (want or [])]
        state_col = next((c for c in options if c in ref.columns), None)
        if state_col is None:
            raise ToolFail(
                f"reference has no '{options[0]}' column, which layer '{name}' reads its state from" if options else f"layer '{name}' does not say which reference column holds the state",
                hint=f"Layer {name} needs columns {_columns_text(name, spec, tables, options[0] if options else None)} (pack likelihoods). "
                f"Set state_field= to the column holding them. Columns: {[str(c) for c in ref.columns][:40]}",
            )
    used["state"] = state_col
    ref_time = f_roles.time if f_roles.time in ref.columns else None
    timed = ref_time is not None
    if timed and rep_time and pd.api.types.is_datetime64_any_dtype(rep[rep_time]) != pd.api.types.is_datetime64_any_dtype(ref[ref_time]):
        raise ToolFail(
            f"reports '{rep_time}' and reference '{ref_time}' are not the same kind of time (one is a timestamp, the other a number)",
            hint="Use ISO-8601 timestamps in both tables, or name the right report column with time_field=.",
        )
    usable = np.ones(len(ref), dtype=bool)
    for col, allowed in _public(spec.get("only")).items():
        if col in ref.columns:
            wanted = {str(v).strip().upper() for v in (allowed if isinstance(allowed, list) else [allowed])}
            usable &= ref[col].astype("string").str.strip().str.upper().isin(wanted).to_numpy(dtype=bool)
    if timed and not counting:
        no_time = ~np.isfinite(seconds(ref[ref_time]))
        if (usable & no_time).any():
            warnings.append(f"{int((usable & no_time).sum())} reference rows skipped: no {ref_time}")
        usable &= ~no_time
        used["ref_time"] = ref_time
    elif not timed:
        assumptions.append("reference has no time column: every reference row is treated as current")
    ref = ref.loc[usable].reset_index(drop=True)
    m = len(ref)
    if m == 0:
        why = [f"{k} in {v}" for k, v in _public(spec.get("only")).items() if k in ref.columns]
        warnings.append(
            f"reference has no usable rows ({len(ref_all):,} given"
            + (f", {len(ref_all) - int(len(cut_as_of(ref_all, as_of, f_roles.time))):,} not yet known at as_of" if as_of else "")
            + (f"; layer {name} only reads rows with {' and '.join(why)}" if why else "")
            + ")"
        )
    ref_t = seconds(ref[ref_time]) if timed else np.zeros(m)
    ref_arr = _arrivals(ref, ref_time)
    rep_arr = _arrivals(rep, rep_time)

    tree_frame: pd.DataFrame | None = None
    t_id = t_parent = None
    if assets is not None:
        tree_frame = resolve(assets, what="assets")
        t_roles = roles(tree_frame)
        t_id = "asset_id" if "asset_id" in tree_frame.columns else (t_roles.entity or t_roles.id)
        t_parent = next((c for c in ("parent_id", "parent", "parent_asset_id", "upstream_id") if c in tree_frame.columns), None)
        if not t_id or not t_parent:
            raise ToolFail(
                "assets needs an id column and a parent column",
                hint=f"Expected asset_id and parent_id (the upstream asset). Columns: {[str(c) for c in tree_frame.columns][:40]}",
            )

    hint = None
    if counting:
        rep_key = ref_key = None
        if key_field:
            left, _, right = str(key_field).partition("=")
            rep_key, ref_key = require(rep, left.strip(), "key_field (reports)"), require(ref, (right or left).strip(), "key_field (reference)")
        elif "asset_id" in rep.columns and "asset_id" in ref.columns:
            rep_key = ref_key = "asset_id"
        if ref_key is None and "asset_id" in ref.columns:
            ref_key = "asset_id"
        if rep_key:
            used["key"] = rep_key if rep_key == ref_key else f"{rep_key}={ref_key}"
        parents = None
        if tree_frame is not None:
            ids, ups = _keys(tree_frame[t_id]).tolist(), _keys(tree_frame[t_parent]).tolist()
            parents = {str(c): str(p) for c, p in zip(ids, ups) if c is not None and c is not pd.NA and p is not None and p is not pd.NA}
            used["assets"] = f"{t_id} under {t_parent}"
        bands = _count_bands(spec, name)
        raw_lr, raw_code, note, n_fresh, basis = _count_layer(
            rep, ref, claimed, rep_key, ref_key, state_col, parents, bands, name, float(agg["consistent_at"]), float(agg["contradicted_at"]), text_col
        )
        used["join"] = "count"
        if m == 0:
            raw_lr, raw_code = np.ones(n), np.full(n, _NO_COVERAGE)
            note = np.full(n, f"{name}: no reference data", dtype=object)
            n_fresh = np.zeros(n, dtype=np.int64)
        n_range = n_fresh.astype(np.float64)
        age = np.full(n, np.nan)
        snap = float(np.nanmax(ref_t)) if timed and m and np.isfinite(ref_t).any() else np.nan
        newest = np.full(n, snap)
        arr = np.full(n, float(np.nanmax(ref_arr)) if m and np.isfinite(ref_arr).any() else np.nan)
        whole_rows = np.zeros(n, dtype=bool)
        assumptions.append(
            "a number of customers named in a report is compared with the outage table: the named asset's customers_out when the text names the asset, "
            f"else the {basis}; r = claimed / reference, lr " + ", ".join(f"{v:g} above {b:g}" if math.isfinite(b) else f"{v:g} otherwise" for b, v in bands)
            + "; spelt-out numbers are read ('five thousand'), a vague one at its least value ('thousands of' = 2,000)"
        )
        lr, code = _hold(raw_lr, raw_code, live, unknown_ls)
        n_early = np.zeros(n)
    else:
        t_rep = seconds(rep[rep_time]) if rep_time else np.full(n, np.nan)
        own_time = np.isfinite(t_rep)
        if timed:
            blank = ~own_time
            if blank.any():
                now = parse_time(as_of, "as_of").timestamp() if as_of else (float(ref_t.max()) if m else 0.0)
                t_rep = np.where(blank, now, t_rep)
                stamp = iso(pd.Timestamp(now, unit="s", tz="UTC")) if pd.api.types.is_datetime64_any_dtype(ref[ref_time]) else sig(now)
                warnings.append(f"{int(blank.sum())} reports have no time: compared with the reference at {stamp}")
        else:
            t_rep = np.zeros(n)
        L, S, labels, unknown = _state_lr(ref, state_col, tables, assertions, spec.get("labels") or {}, name)
        n_labels = max(1, len(labels))
        n_unknown = int((~torch.isfinite(L)).all(dim=0).sum()) if m else 0
        if n_unknown and state_field and n_unknown == m and any(isinstance(tables[a], dict) for a in assertions):
            states = _states_of(spec, tables)
            raise ToolFail(
                f"state_field {state_col} holds none of the states layer {name} reads: {states[:8]}",
                hint=f"Set state_field= to the column holding {' | '.join(states[:8])}, or pass likelihoods= mapping your values.",
            )
        if n_unknown:
            warnings.append(f"{n_unknown} reference rows skipped: {state_col} missing or not a state in the pack" + (f" (e.g. {unknown})" if unknown else ""))

        key_cols: tuple[str, str] | None = None
        if join != "radius":
            if key_field:
                left, _, right = str(key_field).partition("=")
                key_cols = (require(rep, left.strip(), "key_field (reports)"), require(ref, (right or left).strip(), "key_field (reference)"))
            else:
                shared = next(
                    (c for c in ("asset_id", r_roles.entity, f_roles.entity)
                     if c and c in rep.columns and c in ref.columns and (c != id_col or (device_rows and c == "asset_id"))),
                    None,
                )
                key_cols = (shared, shared) if shared else None
        elif key_field:
            raise ToolFail("key_field is set but join='radius'", hint="Use join='key' (or 'auto') with key_field, or drop key_field.")
        geo_cols = (r_roles.lat, r_roles.lon, f_roles.lat, f_roles.lon)
        have_geo = all(c for c in geo_cols) and geo_cols[0] in rep.columns and geo_cols[2] in ref.columns
        lacking = [side for side, a, b in (("reports", geo_cols[0], geo_cols[1]), ("reference", geo_cols[2], geo_cols[3])) if not (a and b)]
        if join == "key" and key_cols is None:
            raise ToolFail(
                "join='key' needs a column present in both tables",
                hint=f"Set key_field= (or 'report_col=reference_col'). reports: {[str(c) for c in rep.columns if c != _FP][:20]}; reference: {[str(c) for c in ref.columns][:20]}",
            )
        if join == "radius" and not have_geo:
            raise ToolFail(
                f"join='radius' needs lat and lon in both tables; missing in {' and '.join(lacking)}",
                hint="Use join='key' with key_field= (default asset_id), or add coordinates, e.g. by joining the assets table.",
            )
        if key_cols is None and not have_geo:
            raise ToolFail(
                "cannot place reports next to the reference: no shared key column" + (f", and no lat/lon in {' or '.join(lacking)}" if lacking else ""),
                hint=f"Set key_field= to a column in both tables (default asset_id), e.g. key_field='asset_id=transformer_id'. reports: {[str(c) for c in rep.columns if c != _FP][:20]}; reference: {[str(c) for c in ref.columns][:20]}",
            )

        tree_ids: pd.Series | None = None
        tree_parents: pd.Series | None = None
        raw_tree = spec.get("tree")
        if raw_tree is None and not builtin:
            raw_tree = ["beneath", "above_all"]
        reach = [str(t).lower() for t in (raw_tree if isinstance(raw_tree, list) else [raw_tree] if raw_tree else [])]
        if any(t not in _TREE_MODES for t in reach):
            raise ToolFail(f"likelihoods: layer '{name}' tree {reach} is not valid", hint=f"Use a list of {list(_TREE_MODES)}, e.g. ['beneath', 'above'].")
        if tree_frame is not None:
            if key_cols is None:
                warnings.append("assets is only used with a key join (a column shared by both tables): not used")
            elif not reach:
                warnings.append(f"layer {name} compares a report with rows on its own asset only: assets not used")
            else:
                tree_ids, tree_parents = _keys(tree_frame[t_id]), _keys(tree_frame[t_parent])
                used["assets"] = f"{t_id} under {t_parent}"
                assumptions.append(
                    "asset tree: a report may be true of any one asset on or beneath its own, so its ratio is the average of theirs; an asset with no usable reading counts as 1"
                    + ("; an asset feeding it counts only when its supply is dead" if "above" in reach else "")
                    + ("; readings on the assets feeding it count both ways" if "above_all" in reach else "")
                )

        link_i: list[np.ndarray] = []
        link_k: list[np.ndarray] = []
        link_up: list[np.ndarray] = []
        ext_key: list[np.ndarray] = []
        ext_row: list[np.ndarray] = []
        ext_unit: list[np.ndarray] = []
        matched = np.zeros(n, dtype=bool)
        known = np.zeros(n, dtype=np.float64)
        n_codes = 0
        modes: list[str] = []
        examples: tuple[str, str] | None = None
        keyless = 0
        placeless = 0
        if key_cols is not None:
            rep_keys, ref_keys = _keys(rep[key_cols[0]]), _keys(ref[key_cols[1]])
            parts = [ref_keys, rep_keys] + ([tree_ids, tree_parents] if tree_ids is not None else [])
            codes, names = pd.factorize(pd.concat(parts, ignore_index=True))
            ref_code, rep_code = codes[:m], codes[m : m + n]
            n_codes = len(names)
            parent = np.full(n_codes + 1, -1, dtype=np.int64)
            if tree_ids is not None:
                child, above_child = codes[m + n : m + n + len(tree_ids)], codes[m + n + len(tree_ids) :]
                parent[child[child >= 0]] = above_child[child >= 0]
            on_tree = tree_ids is not None
            k_i, k_k, k_up, e_k, e_r = _key_links(
                ref_code, rep_code, parent, n_codes, on_tree and "beneath" in reach,
                on_tree and ("above" in reach or "above_all" in reach), fed="above_all" not in reach,
            )
            link_i.append(k_i)
            link_k.append(k_k)
            link_up.append(k_up)
            ext_key.append(e_k)
            ext_row.append(e_r)
            ext_unit.append(ref_code[e_r].astype(np.int64))
            matched[k_i] = True
            if tree_ids is not None and len(e_k):
                below = e_k < n_codes
                pairs = torch.unique(device.tensor(e_k[below], dtype=None) * (n_codes + 1) + device.tensor(ref_code[e_r[below]].astype(np.int64), dtype=None))
                per_key = device.numpy(torch.bincount(torch.div(pairs, n_codes + 1, rounding_mode="floor"), minlength=n_codes + 1))
                has_key = rep_code >= 0
                known[has_key] = per_key[rep_code[has_key]]
            n_codes *= 2
            used["key"] = key_cols[0] if key_cols[0] == key_cols[1] else f"{key_cols[0]}={key_cols[1]}"
            modes.append("key+tree" if tree_ids is not None else "key")
            keyless = int((rep_code < 0).sum())
            stray = rep_keys[(rep_code >= 0) & ~matched]
            if len(stray) and ref_keys.notna().any():
                examples = (str(stray.iloc[0]), str(ref_keys.dropna().iloc[0]))
        if have_geo and (join == "radius" or (join == "auto" and not matched.all())):
            rlat = pd.to_numeric(rep[geo_cols[0]], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            rlon = pd.to_numeric(rep[geo_cols[1]], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            flat = pd.to_numeric(ref[geo_cols[2]], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            flon = pd.to_numeric(ref[geo_cols[3]], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            ask = np.flatnonzero(~matched & geo.valid(rlat, rlon))
            placeless = int((~matched & ~geo.valid(rlat, rlon)).sum())
            rows = np.flatnonzero(geo.valid(flat, flon))
            if len(ask) and len(rows):
                spots, where = torch.unique(device.tensor(np.column_stack([flat[rows], flon[rows]])), dim=0, return_inverse=True)
                spots_np = device.numpy(spots)
                qi, sj, _dist = geo.pairs_within(spots_np[:, 0], spots_np[:, 1], radius, qlat=rlat[ask], qlon=rlon[ask])
                link_i.append(ask[qi])
                link_k.append(n_codes + sj.astype(np.int64))
                link_up.append(np.zeros(len(qi), dtype=bool))
                ext_key.append(n_codes + device.numpy(where).astype(np.int64))
                ext_row.append(rows)
                ext_unit.append(np.full(len(rows), n_codes, dtype=np.int64))
                matched[ask[qi]] = True
            used["lat"], used["lon"] = geo_cols[0], geo_cols[1]
            modes.append("radius")
        used["join"] = "+".join(modes)
        by_key = modes[0].startswith("key")
        lost = int((~matched).sum())
        if lost:
            why = []
            if by_key:
                why.append(f"no {used['key']} match" + (" on their asset or the assets linked to it" if "tree" in modes[0] else "") + (f" ({keyless} have no {key_cols[0]})" if keyless and key_cols else ""))
            if "radius" in modes:
                why.append(f"nothing within {radius:g} km" + (f" ({placeless} have no lat/lon)" if placeless else ""))
            elif join == "auto":
                why.append("no lat/lon in both tables to fall back on")
            warnings.append(f"{lost} reports found no reference: {', '.join(why)}")

        li = np.concatenate(link_i) if link_i else np.empty(0, np.int64)
        lk = np.concatenate(link_k) if link_k else np.empty(0, np.int64)
        lup = np.concatenate(link_up) if link_up else np.empty(0, bool)
        rk = np.concatenate(ext_key) if ext_key else np.empty(0, np.int64)
        rrow = np.concatenate(ext_row) if ext_row else np.empty(0, np.int64)
        runit = np.concatenate(ext_unit) if ext_unit else np.empty(0, np.int64)
        witness = spec.get("witness_field")
        if not witness:
            saved_entity = (ref_all.attrs.get("roles") or {}).get("entity")
            witness = next((c for c in (saved_entity, *_WITNESS_COLS, f_roles.entity, "asset_id") if c and c in ref.columns), None)
        if witness and witness in ref.columns:
            wcode, _ = pd.factorize(ref[witness])
            wcode = np.where(wcode < 0, wcode.max(initial=-1) + 1 + np.arange(m), wcode).astype(np.int64)
            wit = wcode[rrow]
            used["witness"] = witness
        else:
            wit = rk
            if witness:
                warnings.append(f"reference has no '{witness}' column: rows sharing a join key count as one witness")
            used["witness"] = "join key"

        whole = np.zeros(n, dtype=bool)
        if tree_ids is not None:
            named = _named_in_text(rep, key_cols[0] if key_cols else None, text_col)
            said_whole = np.zeros(n, dtype=bool)
            if text_col:
                said_whole = _whole_words(rep[text_col], agg)
            whole = np.isin(said, ["out", "damage", "hazard"]) & (known > 1) & (named | said_whole)

        support_only = earlier == "support_only" and timed
        stats = _scan(
            li, lk, lup, rk, rrow, wit, runit, t_rep, own_time, a_rep, en_rep, ref_t, ref_arr, L, S, n_labels, window * 60.0, min(stale, window) * 60.0,
            min(earlier_stale, stale, window) * 60.0, timed,
            support_only, float(agg["max_witnesses"]), limit, float(agg["consistent_at"]), float(agg["contradicted_at"]),
            settle_s=settle * 60.0,
        )
        lr_t, code_t, silent_t, maj_t = _verdicts(stats, known, en_rep, whole, need, float(agg["consistent_at"]), float(agg["contradicted_at"]))
        n_early = device.numpy(stats["n_early"])
        verdict_t = stats["n_fresh"] >= need
        gap_t = torch.where(verdict_t, stats["gap_fresh"], stats["gap_range"]) / 60.0
        new_t = torch.where(verdict_t, stats["new_fresh"], stats["new_range"])
        arr_t = torch.where(verdict_t, stats["arr_fresh"], stats["arr_range"])
        raw_lr, raw_code = device.numpy(lr_t), device.numpy(code_t)
        n_fresh, n_range = device.numpy(stats["n_fresh"]), device.numpy(stats["n_range"])
        age = np.round(device.numpy(torch.where(torch.isfinite(gap_t), gap_t, torch.full_like(gap_t, float("nan")))), 1) if timed else np.full(n, np.nan)
        newest = device.numpy(torch.where(torch.isfinite(new_t), new_t, torch.full_like(new_t, float("nan")))) if timed else np.full(n, np.nan)
        arr = device.numpy(torch.where(torch.isfinite(arr_t), arr_t, torch.full_like(arr_t, float("nan"))))
        whole_rows = whole & (raw_code != _NO_COVERAGE) & (raw_code != _STALE)
        own = {k: device.numpy(stats[f"own_{k}"]) for k in ("n", "hi", "low", "below")}
        own["majority"] = device.numpy(maj_t)
        word = np.where(said == "out", "out", "consistent")
        note = _notes(
            name, raw_code, n_fresh, n_range, age, device.numpy(stats["mode_count"]), device.numpy(stats["mode_label"]), labels, min(stale, window), need,
            device.numpy(stats["units"]), device.numpy(stats["agree"]), device.numpy(silent_t), n_early, whole_rows, own, word,
            earlier_min=min(earlier_stale, stale, window),
        )
        if whole_rows.any():
            assumptions.append(
                "a report about a whole asset (its asset named in the text, or 'all of', 'whole', 'entire' ...) claims every unit beneath it: "
                "its ratio is the geometric mean over them, at most 1 when more than half of the units that answered read against it"
            )
        lr, code = _hold(raw_lr, raw_code, live, unknown_ls)

    n_fresh = np.asarray(n_fresh)
    held = (raw_code == _CONTRADICTED) & (code != _CONTRADICTED)
    note = np.asarray(note, dtype=object)
    note = np.where(code == _LIVE, note + "; life-safety report, treated as live", note)
    note = np.where(code == _HELD_UNKNOWN, note + "; life safety unknown, treated as live", note)
    status = np.array(STATUSES, dtype=object)[code]
    if timed and pd.api.types.is_datetime64_any_dtype(ref[ref_time]):
        when: Any = pd.to_datetime(pd.Series(newest), unit="s", utc=True)
    else:
        when = newest if timed else pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]")
    arrival = np.where(code == _NO_COVERAGE, rep_arr, np.fmax(rep_arr, arr))
    never = pd.Series(pd.NaT, index=range(n), dtype="datetime64[ns, UTC]")
    evidence = pd.DataFrame(
        {
            "claim_id": rep[id_col].to_numpy(),
            "source": name,
            "source_type": source_type,
            "stance": _STANCE[code],
            "lr": lr,
            "confidence": np.nan,
            "time": when,
            "origin": origin,
            "note": note,
            "claim_fp": rep[_FP].to_numpy(),
            "known_at": pd.to_datetime(pd.Series(np.where(np.isfinite(arrival), np.round(arrival * 1e6), np.nan)), unit="us", utc=True),
            "valid_from": never,
            "valid_until": never,
            "gate": np.where(held, _GATE, None),
            "model_stance": _STANCE[raw_code],
            "span": None,
            "status": status,
            "n_refs": n_fresh.astype(np.int64),
            "age_min": age,
        }
    )
    ev_ids = set(evidence["claim_id"].astype("string").tolist())
    info: dict[str, Any] = {"replaced": 0, "stale": 0, "stale_ids": [], "shared": None, "rows": len(evidence), "unbearable": 0}

    def merge(base: pd.DataFrame) -> pd.DataFrame:
        if len(base.columns) and ("claim_id" not in base.columns or "source" not in base.columns):
            raise ToolFail(
                f"'{base_name}' is not an evidence table (it needs claim_id and source columns)",
                hint="Point append_to at an evidence handle, or set save_as= to start a new one.",
            )
        again = None
        if len(base):
            mine = base["claim_id"].astype("string").isin(ev_ids)
            again = ((base["source"].astype("string") == name) & mine).fillna(False).to_numpy(dtype=bool)
            off_rows = unbearable(base, ev_ids) & ~again
            info["unbearable"] = int(off_rows.sum())
            again |= off_rows
            if "origin" in base.columns:
                twin = ((base["origin"].astype("string") == origin) & (base["source"].astype("string") != name) & mine).fillna(False)
                if bool(twin.any()):
                    info["shared"] = sorted({str(s) for s in base.loc[twin.to_numpy(dtype=bool), "source"].tolist()})[:3]
        frame, replaced, stale_n, stale_ids = merge_evidence(base, evidence, replace_mask=again, current_fp=current_fp)
        info.update(replaced=replaced, stale=stale_n, stale_ids=stale_ids, rows=len(frame))
        return frame

    note_text = f"evidence rows; last layer added: {name}"
    if base_name is not None and target == base_name:
        handle = store.update(target, merge, kind="evidence", note=note_text)
    else:
        combined = merge(store.get(base_name) if base_name is not None else pd.DataFrame())
        handle = save(combined, save_as=target, source=reports, suffix="evidence", kind="evidence", note=note_text)
    if info["stale"]:
        warnings.append(
            f"{info['stale']} evidence rows dropped: written for an earlier version of claim(s) {info['stale_ids']} (the claims table was rebuilt)"
        )
    if info["unbearable"]:
        warnings.append(f"{info['unbearable']} earlier {name} evidence rows dropped: about reports this layer does not bear on (hazards)")
    if info["shared"]:
        warnings.append(f"{name} shares origin {origin} with rows already in {handle} ({', '.join(info['shared'])}): verify_claims counts the stronger of the two once")
    n_held_unknown = int((code == _HELD_UNKNOWN).sum())
    if n_held_unknown:
        warnings.append(
            f"{n_held_unknown:,} reports the reference contradicts have unknown life safety and were held at lr 1: "
            "set life_safety=false on reports known to be safe, or run extract_signals first"
        )

    counts = {s: int((code == k).sum()) for k, s in enumerate(STATUSES)}
    shown_order = [STATUSES[k] for k in np.argsort(_SHOW_RANK)]
    order = np.lexsort((np.arange(n), -np.abs(np.log(lr)), _SHOW_RANK[code]))
    ids = rep[id_col].tolist()
    shown, more = cap(order.tolist(), top_k)
    rows = [
        {
            key: value
            for key, value in (
                ("id", ids[k]),
                ("status", status[k]),
                ("lr", sig(lr[k], 3)),
                ("n_refs", int(n_fresh[k])),
                ("age_min", sig(age[k], 3)),
                ("note", snippet(note[k], 150)),
            )
            if value is not None
        }
        for k in shown
    ]
    tally = [f"{counts[s]:,} {s}" for s in shown_order if counts[s]]
    summary = f"{name}: {n:,} reports checked; " + ", ".join(tally)
    if len(summary) > 160:
        summary = f"{name}: {n:,} checked; " + ", ".join(tally)
    if len(summary) > 160:
        summary = fit_summary(f"{name}: {n:,} checked", tally, sep=", ")
    if not counting:
        silent = counts["no_coverage"] + counts["stale"]
        wait_mask = (code == _STALE) & (n_early > 0) & ((n_fresh == 0) | (n_fresh + n_early >= need))
        waiting = int(wait_mask.sum())
        thin = (code == _STALE) & (n_fresh > 0) & (n_fresh < need) & ~wait_mask
        few = int(((code == _NO_COVERAGE) & (n_range > 0)).sum())
        tree_tip = ""
        if reach and assets is None and by_key and (builtin or "asset_id" in ref.columns):
            found_tree = next((h for h in store.names() if h.lower().endswith("assets") and "parent_id" in store.meta(h)["columns"]), None)
            tree_tip = f"assets={repr(found_tree) if found_tree else '<table with asset_id, parent_id>'}"
        if by_key and 2 * keyless > n:
            hint = (
                f"{keyless:,} of {n:,} reports have no {key_cols[0]}: run resolve_assets on them first"  # type: ignore[index]
                + (", or use join='radius'" if have_geo else "")
                + (f"; then pass {tree_tip} if they name laterals or feeders." if tree_tip else ".")
            )
        elif by_key and 2 * lost > n and examples:
            lead = f"{lost:,} of {n:,} reports match no reference row on {used['key']} (reports name '{examples[0]}', the reference '{examples[1]}'). "
            both = [str(c) for c in rep.columns if c in ref.columns and c not in (key_cols[0], rep_time, id_col, geo_cols[0], geo_cols[1])][:6]  # type: ignore[index]
            if tree_tip:
                hint = (
                    lead
                    + f"Pass {tree_tip} to link assets on different levels of the tree"
                    + (", or check infer_outage's table with layer='outage_state'." if name == "meters" else ".")
                )
            elif both:
                hint = lead + f"Other columns in both tables: {both}; set key_field=."
            else:
                hint = lead + "Set key_field= to a column both tables share" + (", or join='radius'." if have_geo else ".")
        elif m == 0:
            hint = f"The reference holds no row layer {name} can read (see warnings): check that '{reference if isinstance(reference, str) else 'reference'}' is the {name} table."
        elif 2 * few > n:
            hint = (
                f"{few:,} of {n:,} reports have devices in range but fewer than min_refs={need}: they stay neutral, not false. "
                "Lower min_refs to let fewer devices speak (weaker evidence)" + (f", or pass {tree_tip} to count the devices beneath a lateral or feeder." if tree_tip else ".")
            )
        elif counts["no_coverage"] == n:
            hint = (
                f"No report has {need} reference rows within {window:g} min"
                + (f" and {radius:g} km" if "radius" in modes else "")
                + ". Raise window_min" + (" or radius_km" if "radius" in modes else "") + ", or check that the reference covers the time of the reports."
            )
        elif 2 * waiting > n:
            hint = (
                f"{waiting:,} of {n:,} reports only have readings taken before the report, which cannot count against it: they stay neutral, not false. "
                "Run again once later readings have arrived" + (" (a later as_of)." if as_of else ".")
            )
        elif 2 * int(thin.sum()) > n:
            lo, hi = int(n_fresh[thin].min()), int(n_fresh[thin].max())
            hint = f"{int(thin.sum()):,} of {n:,} reports have {lo if lo == hi else f'{lo}-{hi}'} usable readings but min_refs={need}: lower min_refs or raise stale_min."
        elif 2 * silent > n:
            hint = (
                f"{silent:,} of {n:,} reports had too little fresh reference data: they stay neutral, not false. "
                "A snapshot only speaks for reports made near its own time: raise window_min and stale_min only if the state cannot have changed in between."
            )
        witness_word = "each witness" if used.get("witness") == "join key" else f"each {used.get('witness')}"
        assumptions.append(
            f"one ratio per report = exp(mean(log lr) * min(n, {agg['max_witnesses']:g})) held in {sig(limit[0], 3)}..{sig(limit[1], 3)}; {witness_word} votes once, with its reading closest in time to the report"
            + (" (rows sharing a join key are one witness)" if used.get("witness") == "join key" else "")
            + ("; a reading taken before the report can support it but not count against it" if support_only else "")
            + (f"; a reading taken before the report is used only within {min(earlier_stale, stale, window):g} min of it (earlier_stale_min)"
               if timed and min(earlier_stale, stale, window) < min(stale, window) else "")
            + (f"; a reading up to {settle:g} min after the report that supports it outranks a nearer one that does not (settle_min)"
               if timed and settle > 0 else "")
        )
    settings = {"radius_km": sig(radius), "window_min": sig(window), "stale_min": sig(min(stale, window)), "min_refs": need, **({"earlier_readings": earlier} if timed and not counting else {})}
    if timed and not counting and min(earlier_stale, stale, window) < min(stale, window):
        settings["earlier_stale_min"] = sig(min(earlier_stale, stale, window))
    if timed and not counting and settle > 0:
        settings["settle_min"] = sig(settle)
    if asserts_arg != "auto":
        settings["asserts"] = shown_asserts
    result = ok(
        summary,
        handle=handle,
        total=n,
        layer=name,
        counts=counts,
        rows=rows,
        more=more,
        evidence_rows=info["rows"],
        replaced=info["replaced"] or None,
        stale=info["stale"] or None,
        used=used,
        settings=settings,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
    return _fit(result) if top_k <= 10 else result
