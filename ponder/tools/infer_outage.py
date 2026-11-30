"""infer_outage: fold smart-meter events into the most likely state of every device in a dependency tree."""

from __future__ import annotations

import copy
import difflib
import json
import math
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, clean, cut_as_of, device, dumps, iso, merged, ok, pack, packs, parse_time, pct, resolve, roles, save, seconds, sig, tool

MAX_DEPTH = 64
DEFAULT_TOP_K = 10
BUDGET_CHARS = 3900
EPS = 1e-9
NEG = float("-inf")
UNKNOWN, ENERGIZED, OUT = 0, 1, 2
STATES = np.array(["unknown", "energized", "out"], dtype=object)
FLAGS = (
    "NESTED", "SILENCE_ONLY", "COLLECTOR_DOWN", "CONFLICT", "PARTIAL", "INHERITED", "LOW_COVERAGE", "NO_DATA", "BURST", "SINGLE_COLLECTOR",
    "SCADA_CLOSED", "SCADA_OPEN",
)
SETTINGS = {
    "prior_out": 0.5, "out_at": 0.8, "energized_at": 0.2, "strong_lr": 10.0, "collector_down_below": 0.2, "min_coverage": 0.5, "clock_skew_s": 0.0,
    "burst_min_events": 20.0, "burst_spread_s": 15.0, "burst_share": 0.9,
    "scada_closed_lr": 0.02, "scada_open_lr": 20.0,
}

_ID = ("asset_id", "node_id", "node", "id")
_PARENT = ("parent_id", "parent", "parent_asset_id", "upstream_id", "upstream", "fed_from")
_KIND = ("kind", "type", "asset_type", "level", "class")
_CUSTOMERS = ("customers", "customer_count", "n_customers", "premises", "connections", "served")
_TYPE = ("event_type", "event", "type", "status", "kind")
_METER = ("meter_id", "meter", "endpoint_id", "endpoint", "sensor_id", "logger_id")
_COLLECTOR = ("collector_id", "collector", "gateway_id", "gateway", "concentrator_id")
_SC_ASSET = ("asset_id", "device_id", "feeder_id", "breaker_id")
_SC_KIND = ("kind", "point_kind", "point_type", "measurement", "signal")
_STATUS_KINDS = {"status", "breaker", "breaker_status", "switch", "switch_status", "cb_status"}
_AMPS_KINDS = {"amps", "amp", "current", "a"}
_BAD_QUALITY = {"COMM_LOST", "FORCED", "BAD", "INVALID", "OVER_RANGE", "STALE", "SUSPECT"}
_CLOSED_TEXT = {"1", "closed", "close", "true", "on"}
_OPEN_TEXT = {"0", "open", "opened", "tripped", "trip", "false", "off"}
AMPS_BEFORE_S = 3600.0
AMPS_GONE = 0.1
AMPS_HELD = 0.5


def _col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _device_word(meter_col: str | None, grid_feed: bool = True) -> str:
    """What the notes call one event source: the column's own noun when it is a familiar one ('sensor', 'logger',
    'endpoint'), else 'device'. A meter column (or none) reads 'meter' only for a feed of smart-meter event types
    (last gasp, ping, restore); a feed of other event types (pressure, level) reads 'sensor'."""
    base = "meter" if meter_col is None else str(meter_col).lower().removesuffix("_id")
    if base == "meter":
        return "meter" if grid_feed else "sensor"
    return base if base in ("sensor", "logger", "endpoint") else "device"


def _keys(s: pd.Series) -> np.ndarray:
    """An identifier column as stripped strings ('' for missing); 12.0 reads as '12'."""
    if pd.api.types.is_float_dtype(s):
        whole = s.dropna()
        if len(whole) and bool((whole % 1 == 0).all()):
            s = s.astype("Int64")
    return s.astype("string").str.strip().fillna("").to_numpy(dtype=object)


def _fold(keys: np.ndarray) -> np.ndarray:
    return np.array([k.casefold() for k in keys], dtype=object)


class _Tree:
    """A registry as index arrays on the compute device: parent, depth and the nodes of each level."""

    def __init__(self, reg: pd.DataFrame) -> None:
        self.warnings: list[str] = []
        id_col = _col(reg, _ID) or roles(reg).id
        if not id_col:
            raise ToolFail("assets has no id column", hint=f"Expected asset_id. Columns: {list(map(str, reg.columns))[:30]}")
        parent_col = _col(reg, _PARENT)
        if not parent_col:
            raise ToolFail(
                "assets has no parent column, so it is not a tree",
                hint=f"Add parent_id: the upstream asset_id, empty for the top. Columns: {list(map(str, reg.columns))[:30]}",
            )
        ids = _keys(reg[id_col])
        if (ids == "").any():
            self.warnings.append(f"{int((ids == '').sum())} assets without an id ignored")
            reg = reg.loc[ids != ""].reset_index(drop=True)
            ids = ids[ids != ""]
        if not len(ids):
            raise ToolFail("assets has no rows with an id", hint=f"Fill {id_col} on every asset row (the device id that events name), or pass a registry that has it.")
        parent_keys = _keys(reg[parent_col])
        repeat = pd.Series(ids).duplicated().to_numpy()
        if repeat.any():
            first_parent = pd.Series(parent_keys).groupby(ids).transform("first").to_numpy(dtype=object)
            clash = sorted(set(ids[repeat & (parent_keys != first_parent)].tolist()))
            if clash:
                raise ToolFail(
                    f"{len(clash)} asset ids appear under more than one parent, e.g. {clash[:3]}",
                    hint="Each asset must appear once in the registry: remove or rename the conflicting rows (query_data can filter them).",
                )
            self.warnings.append(f"{int(repeat.sum())} repeated registry rows ignored (same asset id and parent)")
            reg, ids, parent_keys = reg.loc[~repeat].reset_index(drop=True), ids[~repeat], parent_keys[~repeat]
        folded = _fold(ids)
        self.fold = len(set(folded)) == len(ids)
        self.ids, self.n = ids, len(ids)
        self.index = pd.Index(folded if self.fold else ids)
        parent = self.index.get_indexer(self.key(parent_keys))
        dangling = int(((parent_keys != "") & (parent < 0)).sum())
        if dangling:
            self.warnings.append(f"{dangling} assets name a parent that is not in the registry; treated as top of tree")
        kind_col, cust_col = _col(reg, _KIND), _col(reg, _CUSTOMERS)
        self.has_customers = cust_col is not None
        customers = pd.to_numeric(reg[cust_col], errors="coerce").fillna(0).to_numpy(np.float64) if cust_col else np.zeros(self.n)
        self.used = {k: v for k, v in dict(id=id_col, parent=parent_col, kind=kind_col, customers=cust_col).items() if v}

        self.parent = device.tensor(parent, dtype=None)
        self.customers = device.tensor(customers)
        self.depth = self._depth()
        self.levels = [torch.nonzero(self.depth == d).squeeze(1) for d in range(int(self.depth.max()) + 1)]
        has_child = torch.zeros(self.n, dtype=torch.bool, device=self.parent.device)
        has_child[self.parent[self.parent >= 0]] = True
        self.leaf = ~has_child
        depth = device.numpy(self.depth)
        self.kind = np.array([k.casefold() for k in _keys(reg[kind_col])], dtype=object) if kind_col else np.array([f"level{d}" for d in depth], dtype=object)

    def key(self, keys: np.ndarray) -> np.ndarray:
        return _fold(keys) if self.fold else keys

    def _depth(self) -> torch.Tensor:
        """Steps from each node to its root: every node walks up one parent per pass, all at once."""
        depth = torch.zeros(self.n, dtype=torch.long, device=self.parent.device)
        cur = self.parent.clone()
        for _ in range(MAX_DEPTH + 1):
            alive = cur >= 0
            if not bool(alive.any()):
                return depth
            depth += alive
            cur = torch.where(alive, self.parent[cur.clamp_min(0)], cur)
        raise ToolFail(
            f"assets parent links loop or run deeper than {MAX_DEPTH} levels",
            hint="Check parent_id: following it upward from any asset must reach an asset with no parent.",
        )

    def accumulate(self, values: torch.Tensor) -> torch.Tensor:
        """Subtree totals of `values` [n, k]: each level is scatter-added into its parents, deepest level first."""
        total = values.clone()
        for nodes in reversed(self.levels[1:]):
            total.index_add_(0, self.parent[nodes], total[nodes])
        return total

    def maximum(self, values: torch.Tensor) -> torch.Tensor:
        """Subtree maxima of `values` [n, k], scatter-reduced level by level."""
        total = values.clone()
        for nodes in reversed(self.levels[1:]):
            index = self.parent[nodes][:, None].expand(-1, values.shape[1])
            total.scatter_reduce_(0, index, total[nodes], reduce="amax", include_self=True)
        return total


_CONTROL = ("extends", "replace")


def _truth(value: Any, what: str) -> bool:
    """A yes/no pack switch: true/false, 1/0, or the text 'true'/'false'/'yes'/'no' (any other value is refused)."""
    if value is None or isinstance(value, bool):
        return bool(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    text = str(value).strip().lower()
    if text in ("true", "yes", "y", "1"):
        return True
    if text in ("false", "no", "n", "0", ""):
        return False
    raise ToolFail(f"likelihoods: {what} must be true or false, got {str(value)[:40]!r}", hint="Use true or false, e.g. {'PING_OK': {'lr': 0.02, 'fresh_only': true}}.")


def _canonical(layer: dict[str, Any]) -> dict[str, Any]:
    """A pings pack in one shape: every event type under 'events', upper case, as {'lr': ...} objects.

    Flat event keys ({"LAST_GASP": 30}) and bare numbers ({"events": {"PING_OK": 0.05}}) are accepted, so that
    a partial override merged over the built-in pack changes only the numbers it names and keeps the rest of
    an event's entry (silent, fresh_only). A lower-case key close to a setting name is refused as a typo.
    """
    out: dict[str, Any] = {}
    events: dict[str, dict[str, Any]] = {}

    def add(key: Any, value: Any) -> None:
        if str(key).startswith("_"):
            return
        name = str(key).strip().upper()
        entry = copy.deepcopy(value) if isinstance(value, dict) else {"lr": value}
        events[name] = {**events.get(name, {}), **entry}

    nested = layer.get("events")
    if nested is not None and not isinstance(nested, dict):
        raise ToolFail(
            f"likelihoods: 'events' must be an object of event types, got {type(nested).__name__}",
            hint='Pass e.g. {"events": {"LAST_GASP": 20, "PING_OK": {"lr": 0.02, "fresh_only": true}}}, or the event types at the top level.',
        )
    for key, value in (nested.items() if isinstance(nested, dict) else ()):
        add(key, value)
    for key, value in layer.items():
        if key == "events":
            continue
        if str(key).startswith("_") or key in SETTINGS or key in _CONTROL:
            out[key] = copy.deepcopy(value)
            continue
        close = difflib.get_close_matches(str(key), list(SETTINGS), n=1, cutoff=0.6)
        if close and str(key) == str(key).lower():
            raise ToolFail(f"likelihoods: unknown setting '{key}'", hint=f"Did you mean '{close[0]}'? Settings: {list(SETTINGS)}")
        add(key, value)
    out["events"] = events
    return out


def _policy(ref: Any) -> tuple[dict[str, dict[str, Any]], dict[str, float], str, list[str]]:
    """Event likelihoods and settings: the built-in pack, with a named pack, a file or inline overrides merged over it.

    The merge is core.packs.merged: an override changes only the keys it names (event entries key by key);
    "replace": true uses the given pack alone, and "extends": "<name>" merges over another pings pack. A named
    pack or file without "extends" is merged over the built-in pack, as inline overrides are. Inline overrides
    may be flat, e.g. {"LAST_GASP": 30, "prior_out": 0.3}. Also returns the event types the overlay added to the
    built-in pack, so a mistyped name can be reported when the feed never uses it.
    """
    if isinstance(ref, str) and ref.strip().startswith("{"):
        try:
            ref = json.loads(ref)
        except json.JSONDecodeError:
            raise ToolFail(
                "likelihoods looks like an inline object but is not valid JSON",
                hint='Pass an object such as {"LAST_GASP": 30, "prior_out": 0.4}, a pack name such as "default", or a .json path.',
            ) from None
    if ref is not None and not isinstance(ref, (str, dict)):
        raise ToolFail("likelihoods must be a pack name, a .json path or an object", hint='Pass e.g. {"LAST_GASP": 30, "prior_out": 0.4} or "default".')
    default = ref is None or (isinstance(ref, str) and ref.strip() in ("", "default"))
    built_in = set(_canonical(pack("pings"))["events"])
    added: list[str] = []
    if default:
        layer, _ = merged("pings")
        name = "pings.default"
    else:
        if isinstance(ref, dict):
            name = "inline overrides"
        else:
            text = ref.strip()
            name = text.replace("\\", "/").rsplit("/", 1)[-1] if "/" in text or "\\" in text or text.lower().endswith(".json") else f"pings.{text}"
        over = _canonical(pack("pings", ref))
        replace = over.pop("replace", False)
        replace = replace.strip().lower() in ("true", "yes", "1", "y") if isinstance(replace, str) else bool(replace)
        base = over.pop("extends", "default")
        added = sorted(set(over["events"]) - built_in)
        if replace or base in (None, False, ""):
            layer = over
        else:
            if not isinstance(base, str):
                raise ToolFail("likelihoods: extends must be a pings pack name", hint=f"Set \"extends\" to one of {packs.available('pings')}, or remove it.")
            layer = packs.deep_merge(_canonical(merged("pings", base)[0]), over)
            name += f" merged over pings.{base.strip()}"
    layer = _canonical(layer)
    events: dict[str, dict[str, Any]] = layer["events"]
    settings = dict(SETTINGS)
    for key, value in layer.items():
        if key in SETTINGS:
            try:
                if isinstance(value, bool):
                    raise ValueError
                settings[key] = float(value)
                if not math.isfinite(settings[key]):
                    raise ValueError
            except (TypeError, ValueError):
                raise ToolFail(f"likelihoods: '{key}' must be a finite number", hint=f"Settings and their defaults: {SETTINGS}") from None
    for key, entry in events.items():
        for field in ("silent", "fresh_only"):
            if field in entry:
                entry[field] = _truth(entry[field], f"event '{key}' {field}")
        for field in ("lr", "lr_collector_down"):
            if field == "lr" or field in entry:
                try:
                    entry[field] = float(entry.get(field))
                except (TypeError, ValueError):
                    entry[field] = float("nan")
                if not (math.isfinite(entry[field]) and entry[field] > 0):
                    raise ToolFail(
                        f"likelihoods: event '{key}' needs {field} > 0",
                        hint="Example: {'LAST_GASP': 20, 'PING_OK': 0.02, 'PING_NO_RESPONSE': {'lr': 3, 'lr_collector_down': 1.2, 'silent': true, 'fresh_only': true}}",
                    )
    if not events:
        raise ToolFail(
            "likelihoods: the pack names no event types",
            hint='Add "events", e.g. {"LAST_GASP": 20, "PING_OK": {"lr": 0.02, "fresh_only": true}}, or drop "replace": true to keep the built-in ones.',
        )
    s = settings
    in_range = 0 < s["prior_out"] < 1 and 0 < s["energized_at"] < s["out_at"] < 1 and s["strong_lr"] > 1 and s["clock_skew_s"] >= 0
    burst_ok = s["burst_min_events"] >= 1 and s["burst_spread_s"] >= 0 and 0 < s["burst_share"] <= 1
    burst_ok = burst_ok and 0 < s["scada_closed_lr"] < 1 < s["scada_open_lr"]
    if not (in_range and burst_ok and 0 <= s["collector_down_below"] <= 1 and 0 <= s["min_coverage"] <= 1):
        raise ToolFail(
            "likelihoods: settings out of range",
            hint="Need 0 < prior_out < 1, 0 < energized_at < out_at < 1, strong_lr > 1, clock_skew_s >= 0, collector_down_below and "
            "min_coverage within 0-1, burst_min_events >= 1, burst_spread_s >= 0, 0 < burst_share <= 1, 0 < scada_closed_lr < 1 < scada_open_lr.",
        )
    return events, settings, name, added


def _breaker(values: pd.Series) -> np.ndarray:
    """Breaker status as 1.0 closed, 0.0 open, NaN unreadable (numbers 1/0, or text such as 'CLOSED' / 'TRIPPED')."""
    num = pd.to_numeric(values, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    text = values.astype("string").str.strip().str.lower().fillna("").to_numpy(dtype=object)
    word = np.where(np.isin(text, list(_CLOSED_TEXT)), 1.0, np.where(np.isin(text, list(_OPEN_TEXT)), 0.0, np.nan))
    return np.where(np.isfinite(num), np.where(num == 1, 1.0, np.where(num == 0, 0.0, np.nan)), word)


def _scada_verdicts(sc: pd.DataFrame, tree: _Tree, starts: dict[int, float], now: float) -> tuple[dict[int, str], dict[str, str], list[str]]:
    """Per burst device (tree index -> time of its first last gasp): 'closed', 'open', 'mixed' or 'no_status'.

    The breaker state over the burst is its last status reading at or before the first gasp (status is often sent
    only on change) plus every reading after it up to now. 'closed' needs every one of them closed and, where the
    device's current is measured, current still at AMPS_HELD of its level or more; 'open' needs an open reading and,
    where measured, the current gone. A current that dropped part way is a real loss of load further out: 'mixed'.
    Readings marked COMM_LOST, FORCED and the like are not used. CPU: a handful of devices, labels and times.
    """
    columns = list(map(str, sc.columns))[:30]
    asset_col, kind_col = _col(sc, _SC_ASSET), _col(sc, _SC_KIND)
    found = roles(sc)
    time_col = found.time or _col(sc, ("time", "timestamp"))
    value_col = _col(sc, ("value", "reading")) or found.value
    point_col = _col(sc, ("point_id", "point", "tag"))
    if not asset_col or not time_col or not value_col or not (kind_col or point_col):
        raise ToolFail(
            "scada needs asset_id, kind, time and value columns",
            hint=f"Pass SCADA readings shaped like generate_scenario's '<prefix>.scada' (status 1 closed, 0 open), or leave scada out. Columns: {columns}",
        )
    used = {k: v for k, v in dict(asset=asset_col, kind=kind_col or point_col, time=time_col, value=value_col).items() if v}
    if kind_col:
        kinds = sc[kind_col].astype("string").str.strip().str.lower().fillna("").to_numpy(dtype=object)
    else:
        kinds = sc[point_col].astype("string").str.rsplit(".", n=1).str[-1].str.lower().fillna("").to_numpy(dtype=object)
    node = tree.index.get_indexer(tree.key(_keys(sc[asset_col])))
    t = seconds(sc[time_col])
    keep = np.isin(node, list(starts)) & np.isfinite(t) & (t <= now)
    if "quality" in sc.columns:
        q = sc["quality"].astype("string").str.strip().str.upper().fillna("").to_numpy(dtype=object)
        keep &= ~np.isin(q, list(_BAD_QUALITY))
    is_status, is_amps = keep & np.isin(kinds, list(_STATUS_KINDS)), keep & np.isin(kinds, list(_AMPS_KINDS))
    state = np.full(len(sc), np.nan)
    status_rows = np.flatnonzero(is_status)
    if len(status_rows):
        state[status_rows] = _breaker(sc[value_col].iloc[status_rows])
    amps = pd.to_numeric(sc[value_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    warnings: list[str] = []
    if starts and not is_status.any():
        warnings.append(f"scada has no breaker status reading for any burst device (kinds tried: {sorted(_STATUS_KINDS)})")
    verdicts: dict[int, str] = {}
    for i, t0 in starts.items():
        rows = np.flatnonzero(is_status & (node == i) & np.isfinite(state))
        rows = rows[np.argsort(t[rows], kind="stable")]
        before, after = rows[t[rows] <= t0], rows[t[rows] > t0]
        seq = np.concatenate([before[-1:], after])
        if not len(seq):
            verdicts[i] = "no_status"
            continue
        a_rows = np.flatnonzero(is_amps & (node == i) & np.isfinite(amps))
        after_a = amps[a_rows[t[a_rows] >= t0]]
        before_a = amps[a_rows[(t[a_rows] < t0) & (t[a_rows] >= t0 - AMPS_BEFORE_S)]]
        flowing = None
        if len(after_a):
            level, now_a = (float(np.median(before_a)) if len(before_a) else 0.0), float(np.median(after_a))
            if level <= 0:
                flowing = now_a > 0
            else:
                flowing = True if now_a >= AMPS_HELD * level else (False if now_a <= AMPS_GONE * level else "dropped")
        closed_all, open_any = bool((state[seq] == 1).all()), bool((state[seq] == 0).any())
        if closed_all and flowing in (True, None):
            verdicts[i] = "closed"
        elif open_any and flowing in (False, None):
            verdicts[i] = "open"
        else:
            verdicts[i] = "mixed"
    return verdicts, used, warnings


def _amax(size: int, index: torch.Tensor, values: torch.Tensor, fill: float) -> torch.Tensor:
    out = torch.full((size,), fill, dtype=device.F64, device=index.device)
    return out.scatter_reduce_(0, index, values, reduce="amax", include_self=True)


def _count(size: int, index: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
    out = torch.zeros(size, dtype=device.F64, device=index.device)
    return out.index_add_(0, index, torch.ones(index.numel(), dtype=device.F64, device=index.device) if weights is None else weights)


def _logit(p: float) -> float:
    return math.log(p / (1.0 - p))


def _order(*keys: torch.Tensor) -> torch.Tensor:
    """Row order for descending keys, first key most significant; ties keep input order."""
    order = torch.arange(keys[0].numel(), device=keys[0].device)
    for key in reversed(keys):
        order = order[torch.sort(key[order], descending=True, stable=True).indices]
    return order


@tool
def infer_outage(
    events: Annotated[
        str | list[dict[str, Any]],
        Field(description="Smart-meter events: asset_id (the meter's transformer), event_type, time; optional meter_id, collector_id, received_time."),
    ],
    assets: Annotated[
        str | list[dict[str, Any]],
        Field(description='Asset tree: asset_id, parent_id; optional kind, customers.'),
    ],
    as_of: Annotated[
        str | None,
        Field(description='Judge the state with only events that had arrived by then. Default: the newest arrival (received_time), else event time.'),
    ] = None,
    stale_min: Annotated[float, Field(description='Pings older than this many minutes are ignored.', gt=0, le=10080)] = 15,
    predict_share: Annotated[
        float,
        Field(description="Share of a device's observed children that must be out to predict it out.", gt=0, le=1),
    ] = 0.3,
    likelihoods: Annotated[
        str | dict[str, Any] | None,
        Field(description="Likelihood ratios for 'out' per event type: pings pack, or inline overrides, e.g. {'LAST_GASP': 30, 'prior_out': 0.4}."),
    ] = None,
    top_k: Annotated[int, Field(description='Predicted outage devices to return, most customers out first.', ge=1, le=50)] = DEFAULT_TOP_K,
    save_as: Annotated[str | None, Field(description='Handle for the per-asset state table.')] = None,
    scada: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='SCADA readings (asset_id, kind, time, value; status 1 closed, 0 open; amps) to test BURST outages: a closed breaker carrying current gives SCADA_CLOSED and no outage; an open one confirms it (SCADA_OPEN).'),
    ] = None,
) -> dict[str, Any]:
    """Infer which grid devices are out from smart-meter events (last gasp, restore, ping) and the asset tree: the
    upstream device that explains each outage, as an outage management system does.

    Returns those devices (state, p_out, customers_out, coverage, flags such as NESTED, SILENCE_ONLY or BURST;
    pass scada to test a burst) and a handle with one state row per asset: out, energized, or unknown when meters
    are silent. Not for checking reports against that state (use crosscheck_reports).
    """
    ev = resolve(events, what="events")
    tree = _Tree(resolve(assets, what="assets"))
    lrs, cfg, pack_name, added_types = _policy(likelihoods)
    warnings = list(tree.warnings)
    n = tree.n
    dev = tree.parent.device

    found = roles(ev)
    columns = list(map(str, ev.columns))[:30]
    device_names = tuple(c for c in (tree.used["id"].lower(), "asset_id", "transformer_id", "device_id", "node_id") if c not in ("id", "_id", "uid", "key"))
    asset_col = _col(ev, device_names) or found.entity
    type_col = _col(ev, _TYPE)
    time_col = found.time or _col(ev, ("time", "timestamp", "event_time", "ts", "received_time"))
    if not asset_col:
        raise ToolFail("events has no column naming the device each event belongs to", hint=f"Expected asset_id. Columns: {columns}")
    if not type_col:
        raise ToolFail("events has no event type column", hint=f"Expected event_type holding values such as {sorted(lrs)}. Columns: {columns}")
    if not time_col:
        raise ToolFail("events has no time column", hint=f"Expected time (ISO-8601). Columns: {columns}")
    meter_col, coll_col = _col(ev, _METER), _col(ev, _COLLECTOR)
    is_dt = not pd.api.types.is_numeric_dtype(ev[time_col])
    as_of_s: float | None = None
    if as_of is not None and str(as_of).strip():
        if not is_dt:
            try:
                as_of_s = float(as_of)
            except (TypeError, ValueError):
                stamps = seconds(ev[time_col]) if len(ev) else np.empty(0)
                if not (np.isfinite(stamps).any() and float(np.nanmedian(stamps)) > 1e8):
                    raise ToolFail(
                        f"as_of='{as_of}' is a date, but events '{time_col}' holds plain seconds",
                        hint="Pass as_of in the same seconds as the feed, e.g. as_of='600'.",
                    ) from None
        if as_of_s is None:
            as_of_s = parse_time(as_of, "as_of").timestamp()
            ev = cut_as_of(ev, str(as_of), time_col)
        else:
            arrival = seconds(ev["received_time"] if "received_time" in ev.columns else ev[time_col])
            ev = ev.loc[~(arrival > as_of_s)].reset_index(drop=True)
    used_ev = {k: v for k, v in dict(asset=asset_col, type=type_col, time=time_col, meter=meter_col, collector=coll_col).items() if v}
    if as_of_s is not None and "received_time" in ev.columns:
        used_ev["arrival"] = "received_time"

    t_np = seconds(ev[time_col]) if len(ev) else np.empty(0)
    stamped = t_np[np.isfinite(t_np)]
    clock = "as_of"
    if as_of_s is not None:
        now = as_of_s
    else:
        arrived = seconds(ev["received_time"]) if "received_time" in ev.columns and len(ev) else np.empty(0)
        arrived = arrived[np.isfinite(arrived)]
        if len(arrived) and 2 * len(arrived) >= len(ev):
            now, clock = float(arrived.max()), "the newest arrival"
        else:
            now = float(np.concatenate([stamped, arrived]).max()) if len(stamped) + len(arrived) else float("nan")
            if len(stamped) >= 20:
                first, bulk = (float(v) for v in np.quantile(stamped, [0.01, 0.99], method="lower"))
                if now - bulk > max(4 * stale_min * 60.0, 3600.0, bulk - first):
                    hours = (now - bulk) / 3600.0
                    lead = f"{hours / 24.0:,.0f} days" if hours >= 48 else f"{hours:.1f} h"
                    when = f"'{iso(pd.Timestamp(bulk, unit='s', tz='UTC'))}'" if is_dt else f"'{sig(bulk, 10)}'"
                    warnings.append(f"the newest event is {lead} after 99% of the feed: if that time stamp is wrong every ping reads stale; pass as_of, e.g. {when}")
    names = sorted(lrs)
    type_keys = np.array([k.upper() for k in _keys(ev[type_col])], dtype=object) if len(ev) else np.empty(0, dtype=object)
    type_np = pd.Index(names).get_indexer(type_keys)
    node_np = tree.index.get_indexer(tree.key(_keys(ev[asset_col]))) if len(ev) else np.empty(0, dtype=np.int64)
    timed = np.isfinite(t_np)
    future = timed & (t_np > now)
    valid = (node_np >= 0) & (type_np >= 0) & timed & ~future
    for count, what in (
        (int((node_np < 0).sum()), f"events for a device that is not in the registry ('{asset_col}')"),
        (int((~timed).sum()), "events without a usable time"),
        (int(future.sum()), f"events time-stamped after {clock}"),
    ):
        if count:
            warnings.append(f"{count:,} {what} ignored")
    if (type_np < 0).any():
        odd = sorted(set(type_keys[type_np < 0].tolist()))
        warnings.append(f"{int((type_np < 0).sum()):,} events of unknown type ignored: {odd[:4]}; known types: {names}")
    seen_types = [names[i] for i in sorted(set(type_np[valid].tolist()))]
    unused = [k for k in added_types if k not in set(type_keys.tolist())]
    if unused:
        warnings.append(f"likelihoods: event type(s) {unused[:4]} never occur in events; settings are {list(SETTINGS)}")
    n_events = int(valid.sum())
    if meter_col:
        meter_keys = _keys(ev[meter_col])[valid]
        meter_np = pd.factorize(meter_keys)[0].astype(np.int64)
        blank = meter_keys == ""
        meter_np[blank] = meter_np.max(initial=-1) + 1 + np.arange(int(blank.sum()))
    else:
        meter_np = np.arange(n_events, dtype=np.int64)
        if n_events:
            warnings.append("events has no meter column: every event is counted as a separate meter")
    if coll_col:
        coll_np, coll_names = pd.factorize(_keys(ev[coll_col])[valid])
    else:
        coll_np, coll_names = np.zeros(n_events, dtype=np.int64), np.array(["(all meters)"], dtype=object)
    n_coll = max(1, len(coll_names))
    blank_coll = next((i for i, c in enumerate(coll_names) if c == ""), -1) if coll_col else -1

    f64 = device.F64
    node = device.tensor(node_np[valid], dtype=None)
    kind = device.tensor(type_np[valid], dtype=None)
    t = device.tensor(t_np[valid])
    meter = device.tensor(meter_np, dtype=None)
    coll = device.tensor(coll_np.astype(np.int64), dtype=None)
    ll_ok = device.tensor(np.log([lrs[k]["lr"] for k in names]))[kind]
    ll_down = device.tensor(np.log([lrs[k].get("lr_collector_down", lrs[k]["lr"]) for k in names]))[kind]
    silent = device.tensor(np.array([bool(lrs[k].get("silent")) for k in names]), dtype=None)[kind]
    fresh_only = device.tensor(np.array([bool(lrs[k].get("fresh_only")) for k in names]), dtype=None)[kind]
    strong = math.log(cfg["strong_lr"])
    says_out, says_on = ll_ok > 0, ll_ok < 0
    strong_out, strong_on = ll_ok >= strong - EPS, ll_ok <= -strong + EPS
    fresh = (now - t) <= stale_min * 60.0

    skew = cfg["clock_skew_s"]
    t_out_any = _amax(n, node[strong_out], t[strong_out], NEG)
    t_on_any = _amax(n, node[strong_on], t[strong_on], NEG)
    current = (says_out & (t + skew >= t_on_any[node])) | (says_on & (t > t_out_any[node] + skew))
    counted = current & (fresh | ~fresh_only)
    tied = strong_on & (t >= t_out_any[node]) & ~current

    n_meter = int(meter.max()) + 1 if n_events else 1
    pair, pair_of = torch.unique(coll[fresh] * n_meter + meter[fresh], return_inverse=True)
    answered = _amax(pair.numel(), pair_of, (~silent[fresh]).to(f64), 0.0)
    pair_coll = torch.div(pair, n_meter, rounding_mode="floor")
    heard = _count(n_coll, pair_coll)
    down_c = (heard > 0) & (_count(n_coll, pair_coll, answered) + EPS < cfg["collector_down_below"] * heard)
    down = down_c[coll]
    ll = torch.where(down, ll_down, ll_ok)
    dead = counted & silent & down
    seen = counted & ~dead

    grp, grp_of = torch.unique(node * n_meter + meter, return_inverse=True)
    g_node = torch.div(grp, n_meter, rounding_mode="floor")
    g = grp.numel()
    out_g = _amax(g, grp_of[seen], ll[seen].clamp_min(0), 0.0)
    on_g = -_amax(g, grp_of[seen], (-ll[seen]).clamp_min(0), 0.0)
    evidence = _count(n, g_node, out_g + on_g)
    evidence += _amax(n, node[dead], ll[dead].clamp_min(0), 0.0)
    meters = _count(n, g_node)
    answering = _count(n, g_node, (on_g < 0).to(f64))
    gasping = _count(n, g_node, (out_g >= strong - EPS).to(f64))
    leaning_out = _count(n, g_node, (out_g + on_g > 0).to(f64))
    observed = _count(n, node[seen]) > 0
    last = _amax(n, node[seen], t[seen], NEG)
    answered_here = _count(n, node[seen & strong_on]) > 0
    behind_dead = _count(n, node[dead]) > 0

    prior = _logit(cfg["prior_out"])
    p_own = torch.sigmoid(prior + evidence)
    p = p_own.clone()
    own_out = observed & (prior + evidence >= _logit(cfg["out_at"]) - EPS)
    own_on = observed & (prior + evidence <= _logit(cfg["energized_at"]) + EPS)

    unit = tree.leaf | (meters > 0)
    per_node = [unit, observed, meters, answering, gasping, behind_dead, answered_here | own_on]
    sub = tree.accumulate(torch.stack([c.to(f64) for c in per_node], dim=1))
    sub_units, sub_obs, sub_meters, sub_answering, sub_gasping, sub_dead, live = sub.unbind(1)
    sub_last = tree.maximum(last[:, None])[:, 0]
    coverage = sub_obs / sub_units.clamp_min(1)
    covered = coverage + EPS >= cfg["min_coverage"]

    inner = ~tree.leaf
    out = own_out.clone()
    state = torch.where(own_out, OUT, torch.where(own_on, ENERGIZED, UNKNOWN))
    kids_obs = (observed & inner).to(f64)
    kids_out = (own_out & inner).to(f64)
    p_outs = kids_out * p
    n_kids = torch.zeros(n, dtype=f64, device=dev)
    for d in range(len(tree.levels) - 1, 0, -1):
        kids = tree.levels[d]
        par = tree.parent[kids]
        k_obs, k_out = (sub_obs[kids] > 0).to(f64), out[kids].to(f64)
        kids_obs.index_add_(0, par, k_obs)
        kids_out.index_add_(0, par, k_out)
        p_outs.index_add_(0, par, k_out * p[kids])
        n_kids.index_add_(0, par, torch.ones_like(k_obs))
        q = tree.levels[d - 1]
        q = q[inner[q]]
        by_children = (kids_out[q] > 0) & (kids_out[q] + EPS >= predict_share * kids_obs[q]) & covered[q]
        predicted = (by_children | own_out[q]) & (live[q] == 0)
        out[q] = predicted
        state[q] = torch.where(predicted, OUT, torch.where((covered[q] & (live[q] > 0)) | own_on[q], ENERGIZED, UNKNOWN))
        p[q] = p_outs[q] / kids_out[q].clamp_min(1)

    here = torch.arange(n, device=dev)
    below_out = torch.zeros(n, dtype=torch.bool, device=dev)
    below_on = torch.zeros(n, dtype=torch.bool, device=dev)
    cause = torch.where(out, here, torch.full_like(here, -1))
    for kids in tree.levels[1:]:
        par = tree.parent[kids]
        below_out[kids] = out[par] | below_out[par]
        below_on[kids] = (state[par] == ENERGIZED) | below_on[par]
        cause[kids] = torch.where(cause[par] >= 0, cause[par], cause[kids])
    top = out & ~below_out
    is_out = out | below_out
    state = torch.where(is_out, OUT, state)

    ev_cause = cause[node]
    under = ev_cause >= 0
    gasp = seen & strong_out & under
    g_cause = ev_cause[gasp]
    gasp_events = _count(n, g_cause)
    spread = _amax(n, g_cause, t[gasp], NEG) + _amax(n, g_cause, -t[gasp], NEG)

    def distinct(owner: torch.Tensor, value: torch.Tensor, width: int) -> torch.Tensor:
        """Per device: how many different `value`s its events carry."""
        pairs = torch.unique(owner * width + value)
        return _count(n, torch.div(pairs, width, rounding_mode="floor"))

    meters_under, meters_gasp = distinct(ev_cause[under], meter[under], n_meter), distinct(g_cause, meter[gasp], n_meter)
    many = top & (meters_gasp + EPS >= cfg["burst_min_events"]) & (gasp_events > 0)
    burst_mask = many & (meters_gasp + EPS >= cfg["burst_share"] * meters_under) & (spread <= cfg["burst_spread_s"] + EPS)
    named = coll != blank_coll
    colls_under = distinct(ev_cause[under & named], coll[under & named], n_coll)
    colls_gasp = distinct(g_cause, coll[gasp], n_coll)
    single_mask = many & (colls_gasp == 1) & (distinct(ev_cause[gasp & named], coll[gasp & named], n_coll) == 1) & (colls_under >= 2)

    first_gasp = -_amax(n, g_cause, -t[gasp], NEG)

    none_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    scada_closed, scada_open, vetoed = none_mask, none_mask, none_mask
    veto_by = torch.full((n,), -1, dtype=cause.dtype, device=dev)
    scada_info: dict[str, Any] | None = None
    used_scada: dict[str, str] | None = None
    if scada is not None:
        burst_ids = device.numpy(torch.nonzero(burst_mask & top).squeeze(1)).tolist()
        starts = dict(zip(burst_ids, device.numpy(first_gasp)[burst_ids].tolist()))
        verdicts, scada_used, scada_notes = _scada_verdicts(resolve(scada, what="scada"), tree, starts, now)
        warnings += scada_notes
        pick = lambda v: device.tensor(np.isin(np.arange(n), [i for i, x in verdicts.items() if x == v]), dtype=None)  # noqa: E731
        scada_closed, scada_open = pick("closed"), pick("open")
        logit = lambda q: torch.logit(q.clamp(1e-12, 1 - 1e-12))  # noqa: E731
        vetoed = (cause >= 0) & scada_closed[cause.clamp_min(0)]
        one_gasp = max(math.log(lrs[k]["lr"]) for k in names)
        p_burst = 1.0 / (1.0 + math.exp(-(_logit(cfg["prior_out"]) + one_gasp + math.log(cfg["scada_closed_lr"]))))
        p_own, p = torch.where(vetoed, torch.full_like(p_own, p_burst), p_own), torch.where(vetoed, torch.full_like(p, p_burst), p)
        out, below_out, top, is_out = out & ~vetoed, below_out & ~vetoed, top & ~vetoed, is_out & ~vetoed
        veto_by = torch.where(vetoed, cause, torch.full_like(cause, -1))
        cause = torch.where(vetoed, torch.full_like(cause, -1), cause)
        state = torch.where(vetoed, UNKNOWN, state)
        p = torch.where(scada_open, torch.sigmoid(logit(p) + math.log(cfg["scada_open_lr"])), p)
        named_v = lambda v: sorted(str(tree.ids[i]) for i, x in verdicts.items() if x == v)  # noqa: E731
        scada_info = {k: cap(named_v(k), 10)[0] or None for k in ("closed", "open", "mixed", "no_status")}
        scada_info = {"checked": len(verdicts), **{k: v for k, v in scada_info.items() if v}}
        used_scada = scada_used

    p_unit = torch.where(below_out, torch.maximum(p_own, p[cause.clamp_min(0)]), p_own)
    lost = tree.accumulate(torch.stack([tree.customers * is_out, (unit & is_out).to(f64), p_unit * unit], dim=1))
    customers_out, units_out, p_below = lost.unbind(1)
    p = torch.where(inner & ~out, p_below / sub_units.clamp_min(1), torch.where(inner, p, p_unit))
    children_out = torch.where(inner, kids_out, leaning_out)
    children_total = torch.where(inner, n_kids + (meters > 0).to(f64), meters)
    flag_masks = {
        "NESTED": top & below_on,
        "SILENCE_ONLY": out & (sub_gasping == 0),
        "COLLECTOR_DOWN": sub_dead > 0,
        "CONFLICT": (_count(n, node[tied]) > 0) | (own_out & inner & ~out & ~vetoed),
        "PARTIAL": (state == ENERGIZED) & (units_out > 0),
        "INHERITED": below_out,
        "LOW_COVERAGE": (sub_obs > 0) & ~covered,
        "NO_DATA": sub_obs == 0,
        "BURST": burst_mask,
        "SINGLE_COLLECTOR": single_mask,
        "SCADA_CLOSED": scada_closed,
        "SCADA_OPEN": scada_open,
    }

    as_int = lambda x: device.numpy(x).round().astype(np.int64)  # noqa: E731
    state_np, p_np, cov_np = device.numpy(state), device.numpy(p), device.numpy(coverage)
    own_last = device.numpy(sub_last)
    last_np = device.numpy(torch.where(below_out, torch.maximum(sub_last, sub_last[cause.clamp_min(0)]), sub_last))
    last_np = np.where(np.isfinite(last_np), last_np, np.nan)
    cust_np, cause_np = as_int(customers_out), device.numpy(cause)
    cause_ids = np.where(cause_np >= 0, tree.ids[np.clip(cause_np, 0, None)], None)
    ch_out_np, ch_tot_np = as_int(children_out), as_int(children_total)
    ans_np, met_np, gasp_np = as_int(sub_answering), as_int(sub_meters), as_int(sub_gasping)
    age_np = (now - own_last) / 60.0
    flags_np = {name: device.numpy(mask) for name, mask in flag_masks.items()}
    flags = ["|".join(name for name in FLAGS if flags_np[name][i]) for i in range(n)]
    grid_types = set(_canonical(pack("pings"))["events"])
    word = _device_word(meter_col, grid_feed=not seen_types or bool(grid_types & set(seen_types)))
    veto_np = device.numpy(veto_by)
    notes = [
        (f"out with {cause_ids[i]}; " if flags_np["INHERITED"][i] else "")
        + (f"not out: SCADA breaker closed at {tree.ids[veto_np[i]]}; " if veto_np[i] >= 0 else "")
        + (
            f"no {word} events"
            if not met_np[i]
            else f"{ans_np[i]} of {met_np[i]} {word}{'' if met_np[i] == 1 else 's'} answering, {gasp_np[i]} reporting out, "
            + (f"newest {int(age_np[i])} min old" if np.isfinite(age_np[i]) else "no fresh observation")
        )
        for i in range(n)
    ]
    table = pd.DataFrame(
        {
            "asset_id": tree.ids,
            "kind": tree.kind,
            "state": STATES[state_np],
            "p_out": np.round(p_np, 4),
            "coverage_pct": np.round(100.0 * cov_np, 1),
            "last_obs": pd.to_datetime(last_np, unit="s", utc=True) if is_dt else last_np,
            "customers_out": cust_np,
            "cause_id": cause_ids,
            "children_out": ch_out_np,
            "children_total": ch_tot_np,
            "flags": flags,
            "note": notes,
        }
    )
    if not tree.has_customers:
        table = table.drop(columns="customers_out")
        warnings.append("assets has no customers column: customers_out not computed")
    handle = save(
        table,
        save_as=save_as,
        source=events,
        suffix="outage_state",
        note=f"device states as of {iso(pd.Timestamp(now, unit='s', tz='UTC')) if is_dt and math.isfinite(now) else now}",
        roles_map={"id": "asset_id", "entity": "asset_id", "time": "last_obs"},
    )

    tops = torch.nonzero(top).squeeze(1)
    tops = device.numpy(tops[_order(customers_out[tops], sub_units[tops])])
    shown, more = cap(tops.tolist(), top_k)
    rows = []
    for i in shown:
        rec = table.iloc[i]
        row = {c: rec[c] for c in ("asset_id", "kind", "state") if c in table.columns}
        row["p_out"] = sig(rec["p_out"], 3)
        row.update({c: rec[c] for c in ("customers_out", "children_out", "children_total", "coverage_pct", "note") if c in table.columns})
        row["flags"] = rec["flags"].split("|") if rec["flags"] else None
        rows.append(row)
    rows = clean(rows)

    unit_np = device.numpy(unit)
    depth_np = device.numpy(tree.depth)
    states = {str(STATES[s]): int(((state_np == s) & unit_np).sum()) for s in (OUT, ENERGIZED, UNKNOWN)}
    n_units = int(unit_np.sum())
    unit_kinds = pd.Series(tree.kind[unit_np]).value_counts()
    one_kind = "kind" in tree.used and (len(unit_kinds) == 1 or unit_kinds.iloc[0] >= 0.9 * n_units)
    unit_word = str(unit_kinds.index[0]) if one_kind else "leaf device"
    unit_word += "" if n_units == 1 else "s"
    by_level: dict[str, int] = {}
    for i in tops[np.argsort(depth_np[tops], kind="stable")]:
        by_level[str(tree.kind[i])] = by_level.get(str(tree.kind[i]), 0) + 1
    total_out = int(cust_np[device.numpy(tree.levels[0])].sum()) if tree.has_customers else None
    cover = pct(int(device.numpy(observed & unit).sum()) / max(1, n_units))
    seen_part = f"; {cover}% of {n_units:,} {unit_word} observed"
    bursts = int((flags_np["BURST"][tops] & ~flags_np["SCADA_OPEN"][tops]).sum())
    single_coll = int(flags_np["SINGLE_COLLECTOR"][tops].sum())
    n_closed = int(flags_np["SCADA_CLOSED"].sum())
    clauses = []
    if n_closed:
        clauses.append(f"{n_closed:,} burst{'s' if n_closed != 1 else ''} not out: breaker closed in SCADA")
    if bursts:
        clauses.append(f"{bursts:,} outage{'s rest' if bursts != 1 else ' rests'} on a burst: check SCADA")
    clause = "; ".join(clauses)
    if len(tops):
        levels = " (" + ", ".join(f"{v:,} {k}" for k, v in by_level.items()) + ")"
        lost_part = f", {total_out:,} customers out" if total_out is not None else ""
        tail = f"{lost_part}{seen_part}, {states['unknown']:,} unknown"
        summary = f"{len(tops):,} outage{'s' if len(tops) != 1 else ''} predicted{levels}{tail}"
        if len(summary) > 160:
            summary = f"{len(tops):,} outages predicted{tail}"
        if clause:
            short = f"{len(tops):,} outage{'s' if len(tops) != 1 else ''} predicted{tail}"
            least = f"{len(tops):,} outage{'s' if len(tops) != 1 else ''} predicted{lost_part}"
            summary = next(f"{x}; {clause}" for x in (summary, short, least) if len(x) + 2 + len(clause) <= 160 or x is least)
    else:
        summary = f"No outage predicted{seen_part}: {states['energized']:,} energized, {states['unknown']:,} unknown"
        if n_closed:
            summary = f"No outage predicted{seen_part}; {clauses[0]}"
    silence_only = int(flags_np["SILENCE_ONLY"][tops].sum())
    if silence_only:
        warnings.append(f"{silence_only:,} of {len(tops):,} predicted outages rest on silent {word}s alone, no last gasp (flag SILENCE_ONLY): confirm before acting")
    if single_coll:
        warnings.append(
            f"{single_coll:,} of {len(tops):,} predicted outages rest on last gasps that all came through one collector while the "
            f"{word}s below use several (flag SINGLE_COLLECTOR): confirm with SCADA before acting"
        )
    down_names = [str(coll_names[i]) or "(unnamed)" for i in np.flatnonzero(device.numpy(down_c))] if n_events else []
    if down_names:
        warnings.append(
            f"{len(down_names)} collector(s) down ({', '.join(down_names[:4])}{', ...' if len(down_names) > 4 else ''}): "
            "silence behind them is not counted as evidence"
        )
    hint = None
    if not n_events:
        hint = "No usable events: every device is unknown. Check used and warnings, or move as_of later."
    elif n_closed:
        hint = (
            f"SCADA shows the breaker closed with current flowing at {', '.join((scada_info or {}).get('closed') or [])[:120]}: "
            "the last gasps there disagree with it. Ping those meters before dispatching (or standing down) a crew."
        )
    elif not len(tops) and states["unknown"]:
        hint = f"No device reaches 'out'; {states['unknown']:,} are unknown for lack of fresh evidence: wait for pings or raise stale_min."
    elif not len(tops):
        hint = "Every observed device is answering."
    elif bursts and scada is not None:
        hint = "SCADA gave no clear breaker state for the burst device(s) (see scada): confirm them with a meter ping or the operator before acting."
    elif bursts or single_coll:
        which = "BURST" if bursts else "SINGLE_COLLECTOR"
        hint = (
            f"Check the device against SCADA: query_data(data='{handle}', where=\"contains(flags, '{which}')\", save_as=<name>), then "
            "crosscheck_reports(reports=<name>, reference=<scada>, layer='scada', asserts='out', key_field='asset_id')."
        )
    ratios = ", ".join(
        f"{k} {sig(lrs[k]['lr'], 3)}" + (f" ({sig(lrs[k]['lr_collector_down'], 3)} behind a down collector)" if "lr_collector_down" in lrs[k] else "")
        for k in (seen_types or names)[:6]
    )
    assumptions = [
        f"assumed likelihood ratios for 'out' ({pack_name}): {ratios}; prior_out {sig(cfg['prior_out'], 3)}",
        f"predicted out = at least {pct(predict_share)}% of a device's observed children out and no {word} below it answering; radial tree",
        f"{'pings' if word == 'meter' else 'fresh_only events'} older than {sig(stale_min, 3)} min ignored; collector down under {pct(cfg['collector_down_below'])}% answering; unknown under {pct(cfg['min_coverage'])}% coverage",
    ]

    def result() -> dict[str, Any]:
        return ok(
            summary[:160],
            total=len(tops),
            predicted=by_level or None,
            customers_out=total_out,
            coverage_pct=cover,
            states=states,
            rows=rows,
            more=more,
            handle=handle,
            as_of=iso(pd.Timestamp(now, unit="s", tz="UTC")) if is_dt and math.isfinite(now) else sig(now, 10),
            used={"events": used_ev, "assets": tree.used, "scada": used_scada},
            scada=scada_info,
            assumptions=assumptions,
            hint=hint,
            warnings=warnings or None,
        )

    while top_k <= DEFAULT_TOP_K and len(rows) > 3 and len(dumps(result())) > BUDGET_CHARS:
        rows.pop()
        more += 1
    return result()
