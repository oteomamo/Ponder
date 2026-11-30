"""resolve_assets: attach each report to an asset in a registry and trace it up the dependency tree."""

from __future__ import annotations

import difflib
import re
import unicodedata
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core.data import cut_as_of
from ..core import ToolFail, cap, clean, device, dumps, ensure_id, geo, ok, require, resolve, roles, save, sig, text, texts, tool

MAX_DEPTH = 64
DEFAULT_TOP_K = 10
BUDGET_CHARS = 3900
MIN_NAME_CHARS = 4
MAX_KEY_CHARS = 120
TIE_KM = 1e-6
RANK = {"ID_IN_TEXT": 0, "FACILITY_NAME": 1, "NAME_IN_TEXT": 2}

_ID = ("asset_id", "node_id", "node", "id")
_PARENT = ("parent_id", "parent", "parent_asset_id", "upstream_id", "upstream", "fed_from")
_KIND = ("kind", "type", "asset_type", "level", "class")
_NAME = ("name", "asset_name", "facility_name", "label", "title")
_CUSTOMERS = (
    "customers", "customer_count", "n_customers", "premises", "connections", "service_connections",
    "connections_served", "accounts", "households", "served", "population_served",
)
_LAT = ("lat", "latitude", "lat_deg", "y_lat")
_LON = ("lon", "lng", "long", "longitude", "lon_deg", "x_lon")
_GENERIC_ID = ("id", "_id", "uid", "key")
MAX_LEVEL_COLUMNS = 8
OUTPUT_COLUMNS = (
    "asset_id", "resolve_method", "resolve_reason", "resolve_m", "feeder_id", "substation_id",
    "customers_downstream", "critical_downstream", "facility", "asset_lat", "asset_lon",
)
PROTECTED = ("claim_id", "claim_type", "task_id", "report_id", "text")


def _col(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _degrees(df: pd.DataFrame, lat_col: str | None, lon_col: str | None, what: str, notes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude as float arrays (NaN where missing); values that are not numbers are counted, not fatal."""
    n = len(df)
    if not (lat_col and lon_col):
        return np.full(n, np.nan), np.full(n, np.nan)
    out = []
    junk = np.zeros(n, dtype=bool)
    for col in (lat_col, lon_col):
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if not pd.api.types.is_numeric_dtype(df[col]):
            junk |= np.isnan(values) & df[col].notna().to_numpy() & (df[col].astype("string").str.strip().fillna("") != "").to_numpy()
        out.append(values)
    if junk.any():
        notes.append(f"{int(junk.sum()):,} {what} have a {lat_col}/{lon_col} that is not a number: treated as no coordinates")
    return out[0], out[1]


def _norm(value: object) -> str:
    """Text as matched against the registry: lower-case, single-spaced, accents removed ('San José' = 'san jose')."""
    s = unicodedata.normalize("NFKD", text.norm(value))
    return "".join(ch for ch in s if not unicodedata.combining(ch))


def _nearest(qlat: np.ndarray, qlon: np.ndarray, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nearest reference point for each query point: (km, index, whether several points are equally near).

    core.geo distances on the compute device, in row blocks sized to its memory. Unlike core.geo.nearest
    (torch.topk), equally near points resolve to the lowest index on every device, so CPU and GPU agree when
    assets share a pole.
    """
    m = len(lat)
    pl, po = device.tensor(lat), device.tensor(lon)
    cols = torch.arange(m, device=pl.device)
    dist, index, tied = np.empty(len(qlat)), np.empty(len(qlat), dtype=np.int64), np.zeros(len(qlat), dtype=bool)
    step = device.row_chunk(m * 6)
    for start in range(0, len(qlat), step):
        rows = slice(start, start + step)
        d = geo.haversine_km(device.tensor(qlat[rows])[:, None], device.tensor(qlon[rows])[:, None], pl[None, :], po[None, :])
        near = d <= d.min(dim=1, keepdim=True).values + TIE_KM
        first = torch.where(near, cols[None, :], m).min(dim=1).values
        dist[rows] = device.numpy(d.gather(1, first[:, None]).squeeze(1))
        index[rows] = device.numpy(first)
        tied[rows] = device.numpy(near.sum(dim=1) > 1)
    return dist, index, tied


def _keys(s: pd.Series) -> np.ndarray:
    """An identifier column as stripped strings ('' for missing); 12.0 reads as '12'."""
    if pd.api.types.is_float_dtype(s):
        whole = s.dropna()
        if len(whole) and bool((whole % 1 == 0).all()):
            s = s.astype("Int64")
    return s.astype("string").str.strip().fillna("").to_numpy(dtype=object)


def _fold(keys: np.ndarray) -> np.ndarray:
    return np.array([k.casefold() for k in keys], dtype=object)


def _kind_key(value: object) -> str:
    """An asset kind as compared with `level`: case-folded, spaces and hyphens read as '_' ('Pressure Zone' = 'pressure_zone')."""
    return re.sub(r"[\s\-]+", "_", str(value).strip().casefold())


def _slug(kind: str) -> str:
    return re.sub(r"[^0-9a-z]+", "_", kind.casefold()).strip("_")


class _Tree:
    """A registry as index arrays on the compute device: parent, depth and the nodes of each level."""

    def __init__(self, reg: pd.DataFrame, customers_field: str | None = None) -> None:
        self.warnings: list[str] = []
        found = roles(reg)
        id_col = _col(reg, _ID) or found.id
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
            raise ToolFail(
                "assets has no rows with an id",
                hint=f"Fill '{id_col}' with each asset's unique id (or name the registry's id column asset_id) and pass the registry again.",
            )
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
        kind_col, name_col = _col(reg, _KIND), _col(reg, _NAME)
        cust_col = require(reg, customers_field, "customers_field") if customers_field else _col(reg, _CUSTOMERS)
        if not customers_field and cust_col:
            lower = {str(c).lower(): str(c) for c in reg.columns}
            others = [lower[c] for c in _CUSTOMERS if c in lower and lower[c] != cust_col]
            if others:
                self.warnings.append(f"customers counted from '{cust_col}', also saw {others[:3]}; pass customers_field= to use another")
        self.kind = np.array([_kind_key(k) if k else "" for k in _keys(reg[kind_col])], dtype=object) if kind_col else None
        self.names = _keys(reg[name_col]) if name_col else None
        self.has_customers = cust_col is not None
        customers = np.zeros(self.n)
        if cust_col:
            raw = pd.to_numeric(reg[cust_col], errors="coerce")
            junk = int((raw.isna() & reg[cust_col].notna() & (reg[cust_col].astype("string").str.strip().fillna("") != "")).sum())
            if junk:
                self.warnings.append(f"{junk:,} assets have a {cust_col} that is not a number: counted as 0 customers")
            customers = raw.fillna(0).to_numpy(np.float64, copy=True)
            negative = customers < 0
            if negative.any():
                self.warnings.append(f"{int(negative.sum()):,} assets have a negative {cust_col}: counted as 0 customers")
                customers[negative] = 0.0
        lat_col, lon_col = found.lat or _col(reg, _LAT), found.lon or _col(reg, _LON)
        self.lat, self.lon = _degrees(reg, lat_col, lon_col, "assets", self.warnings)
        self.used = {k: v for k, v in dict(id=id_col, parent=parent_col, kind=kind_col, name=name_col, customers=cust_col, lat=lat_col, lon=lon_col).items() if v}

        self.parent = device.tensor(parent, dtype=None)
        self.customers = device.tensor(customers)
        self.depth = self._depth()
        self.levels = [torch.nonzero(self.depth == d).squeeze(1) for d in range(int(self.depth.max()) + 1)]
        has_child = torch.zeros(self.n, dtype=torch.bool, device=self.parent.device)
        has_child[self.parent[self.parent >= 0]] = True
        self.leaf = ~has_child
        located = geo.valid(self.lat, self.lon)
        parent_np = np.asarray(parent, dtype=np.int64)
        self.located_child = np.zeros(self.n, dtype=bool)
        self.located_child[parent_np[(parent_np >= 0) & located]] = True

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

    def ancestor(self, wanted: torch.Tensor) -> torch.Tensor:
        """Index of the nearest node at or above each node where `wanted` is true (-1 when none), filled top-down."""
        here = torch.arange(self.n, device=self.parent.device)
        anc = torch.where(wanted, here, torch.full_like(here, -1))
        for nodes in self.levels[1:]:
            anc[nodes] = torch.where(wanted[nodes], nodes, anc[self.parent[nodes]])
        return anc

    def of_kind(self, kind: str) -> np.ndarray:
        return np.flatnonzero(self.kind == _kind_key(kind)) if self.kind is not None else np.empty(0, np.int64)

    def kinds(self) -> list[str]:
        """Kinds present, shallowest first (then by name)."""
        if self.kind is None:
            return []
        depth = device.numpy(self.depth)
        first = pd.Series(depth).groupby(self.kind).min()
        return [k for k, _ in sorted(first.items(), key=lambda kv: (int(kv[1]), str(kv[0]))) if k]


def _non_leaf_warning(tree: _Tree, inner: np.ndarray) -> str:
    """Warning for reports snapped (level='any') to assets that have located children, naming the kind to pass."""
    kinds = tree.kind if tree.kind is not None else np.full(tree.n, "", dtype=object)
    inner_kinds = pd.Series(kinds[inner]).replace("", "asset")
    kind = str(inner_kinds.value_counts().sort_index().idxmax()) if len(inner_kinds) else "asset"
    located_leaf = device.numpy(tree.leaf) & geo.valid(tree.lat, tree.lon) & (kinds != "")
    if located_leaf.any():
        counts = pd.Series(kinds[located_leaf]).value_counts()
        leaf_kind = sorted(counts.index[counts == counts.max()].tolist())[0]
    else:
        leaf_kind = "transformer"
    return (
        f"{len(inner):,} report{'' if len(inner) == 1 else 's'} snapped to a non-leaf {kind} (customers_downstream is its whole subtree): "
        f'pass level="{leaf_kind}"'
    )


def _trie_regex(words: list[str]) -> str:
    """One regular expression matching any of `words`, longest first, in time independent of how many there are."""
    trie: dict[str, Any] = {}
    for word in words:
        node = trie
        for ch in word:
            node = node.setdefault(ch, {})
        node[""] = True

    def build(node: dict[str, Any]) -> str:
        alts = [re.escape(ch) + build(child) for ch, child in sorted(node.items()) if ch]
        if not alts:
            return ""
        body = alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"
        return "(?:" + body + ")?" if "" in node else body

    return build(trie)


def _mentions(tree: _Tree, fac_names: np.ndarray | None, fac_node: np.ndarray | None) -> tuple[re.Pattern[str] | None, dict[str, tuple[int, str, str | None]], list[str]]:
    """Regex over the registry's own vocabulary and what each match means: (asset index, reason, facility name).

    Only keys that cannot be ordinary prose are kept. An id must look like an id: a letter plus a digit or an
    inner separator ('TX01', 'MAIN-A'), never a bare number or word. A name must belong to exactly one asset and
    be more than one common word ('Mercy Hospital', 'Feeder 12', not 'Main').
    """
    notes: list[str] = []
    table: dict[str, tuple[int, str, str | None]] = {}
    generic = 0
    for i, asset_id in enumerate(tree.ids):
        key = _norm(asset_id)
        if 3 <= len(key) <= MAX_KEY_CHARS and re.search(r"[^\W\d_]", key) and re.search(r"\d|\w[-_./:]\w", key):
            table.setdefault(key, (i, "ID_IN_TEXT", None))
        else:
            generic += 1
    if generic:
        notes.append(f"{generic} asset ids are too short or are plain numbers or words: matched through asset_field only, never in text")
    named: dict[str, list[tuple[int, str, str | None]]] = {}
    if tree.names is not None:
        for i, name in enumerate(tree.names):
            named.setdefault(_norm(name), []).append((i, "NAME_IN_TEXT", None))
    if fac_names is not None and fac_node is not None:
        for name, node in zip(fac_names, fac_node):
            if node >= 0:
                named.setdefault(_norm(name), []).append((int(node), "FACILITY_NAME", name))
    ambiguous = single = 0
    for key, hits in named.items():
        if not key or key.isdigit() or key in table or len(key) > MAX_KEY_CHARS:
            continue
        if len(key) < MIN_NAME_CHARS or not (" " in key or re.search(r"\d", key)):
            single += 1
            continue
        if len({h[0] for h in hits}) > 1:
            ambiguous += 1
            continue
        table[key] = next((h for h in hits if h[1] == "FACILITY_NAME"), hits[0])
    if ambiguous:
        notes.append(f"{ambiguous} names are shared by several assets and were not matched in text")
    if single:
        notes.append(f"{single} one-word names are too generic to match in text (e.g. 'Main'); their ids still match")
    if not table:
        return None, table, notes
    pattern = re.compile(r"(?<!\w)(?<!\w-)(?:" + _trie_regex(sorted(table)) + r")(?!\w|-\w)")
    return pattern, table, notes


def _median(values: np.ndarray) -> float:
    """Median on the compute device, the mean of the two middle values for an even count (as numpy.median;
    torch.median would return the lower one, and torch.quantile refuses very large inputs)."""
    ordered = torch.sort(device.tensor(values)).values
    k = ordered.numel()
    return float(0.5 * (ordered[(k - 1) // 2] + ordered[k // 2]))


def _order(*keys: torch.Tensor) -> np.ndarray:
    """Row order for descending keys, first key most significant; ties keep input order."""
    order = torch.arange(keys[0].numel(), device=keys[0].device)
    for key in reversed(keys):
        order = order[torch.sort(key[order], descending=True, stable=True).indices]
    return device.numpy(order)


@tool
def resolve_assets(
    reports: Annotated[
        str | list[dict[str, Any]],
        Field(description='Reports, claims or tasks to place.'),
    ],
    assets: Annotated[
        str | list[dict[str, Any]],
        Field(description='Asset tree: asset_id, parent_id; optional kind, name, lat, lon, customers.'),
    ],
    facilities: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Critical facilities (name, asset_id serving each) to count downstream and match by name.'),
    ] = None,
    asset_field: Annotated[str | None, Field(description='Report column already holding an asset id.')] = None,
    text_field: Annotated[str | None, Field(description='Report column searched for asset ids and names.')] = None,
    lat_field: Annotated[str | None, Field(description='Report latitude column.')] = None,
    lon_field: Annotated[str | None, Field(description='Report longitude column.')] = None,
    level: Annotated[
        str,
        Field(description="Asset kind a coordinate snaps to: any kind in the registry (e.g. 'transformer', 'lateral', 'feeder', 'substation', 'dma') or 'any'. Ids and names always resolve to the asset they name."),
    ] = "transformer",
    customers_field: Annotated[str | None, Field(description="Registry column counting customers per asset, e.g. 'service_connections'.")] = None,
    max_km: Annotated[float, Field(description='Farthest a coordinate may be from its asset; beyond it the report stays unresolved (TOO_FAR).', gt=0, le=500)] = 0.5,
    top_k: Annotated[int, Field(description='Rows to return: highest downstream impact first, one report per asset before repeats.', ge=1, le=50)] = DEFAULT_TOP_K,
    save_as: Annotated[str | None, Field(description='Handle for the resolved table.')] = None,
    as_of: Annotated[str | None, Field(description='Replay: place only reports known by this time.')] = None,
) -> dict[str, Any]:
    """Attach each report to an asset in a registry tree (grid, water, comms) by asset id, exact name, or nearest
    location.

    Returns counts by method (id, geo, none), unresolved reasons, top rows, and a handle adding asset_id, the ids
    of the assets above it (feeder_id, substation_id or <kind>_id), customers_downstream and critical_downstream.
    Reports with neither a match nor coordinates stay unresolved, never guessed. Not for deciding whether that
    asset is out (use infer_outage).
    """
    rep = resolve(reports, what="reports")
    late = 0
    if as_of:
        before = len(rep)
        rep = cut_as_of(rep, as_of, roles(rep).time)
        late = before - len(rep)
    tree = _Tree(resolve(assets, what="assets"), customers_field)
    warnings = list(tree.warnings)
    if late:
        warnings.append(f"{late:,} reports arrived after as_of and were left out")
    n, na = len(rep), tree.n
    found = roles(rep, text=text_field, lat=lat_field, lon=lon_field)
    saved_entity = (rep.attrs.get("roles") or {}).get("entity")
    if asset_field:
        asset_col: str | None = require(rep, asset_field, "asset_field")
    elif saved_entity in rep.columns:
        asset_col = saved_entity
    else:
        asset_col = _col(rep, tuple(c for c in (tree.used["id"].lower(), "asset_id") if c not in _GENERIC_ID)) or found.entity
    rest, id_col = ensure_id(rep.drop(columns=[asset_col]) if asset_col else rep)
    if id_col not in rep.columns:
        rep = rep.copy()
        rep.insert(0, id_col, rest[id_col].to_numpy())
    lat_col, lon_col = found.lat or _col(rep, _LAT), found.lon or _col(rep, _LON)

    fac_names = fac_node = None
    used_fac: dict[str, str] = {}
    per_asset = torch.zeros((na, 2), dtype=device.F64, device=tree.parent.device)
    per_asset[:, 0] = tree.customers
    if facilities is not None:
        fac = resolve(facilities, what="facilities")
        link = _col(fac, tuple(c for c in (tree.used["id"].lower(), "asset_id", "transformer_id", "node_id") if c not in _GENERIC_ID))
        if not link:
            raise ToolFail(
                "facilities has no column naming the asset that serves each facility",
                hint=f"Expected asset_id. Columns: {list(map(str, fac.columns))[:30]}",
            )
        fac_node = tree.index.get_indexer(tree.key(_keys(fac[link])))
        name_col = _col(fac, ("name", "facility_name", "facility"))
        fac_names = _keys(fac[name_col]) if name_col else None
        used_fac = {k: v for k, v in dict(asset=link, name=name_col).items() if v}
        orphan = int((fac_node < 0).sum())
        if orphan:
            warnings.append(f"{orphan} facilities name an asset that is not in the registry; not counted")
        placed = device.tensor(fac_node[fac_node >= 0], dtype=None)
        per_asset[:, 1].index_add_(0, placed, torch.ones(placed.numel(), dtype=device.F64, device=placed.device))
    downstream = device.numpy(tree.accumulate(per_asset))

    depth = tree.depth
    feeders, subs = tree.of_kind("feeder"), tree.of_kind("substation")
    if len(feeders) or len(subs):
        is_feeder = torch.zeros(na, dtype=torch.bool, device=depth.device)
        is_feeder[device.tensor(feeders, dtype=None)] = True
        is_sub = torch.zeros(na, dtype=torch.bool, device=depth.device)
        is_sub[device.tensor(subs, dtype=None)] = True
    else:
        is_feeder, is_sub = depth == 1, depth == 0
    feeder_of = device.numpy(tree.ancestor(is_feeder))
    sub_of = device.numpy(tree.ancestor(is_sub))
    level_cols: dict[str, str] = {}
    level_of: dict[str, np.ndarray] = {}
    if not (len(feeders) or len(subs)):
        if tree.kind is not None:
            reserved = set(OUTPUT_COLUMNS) | set(PROTECTED) | {id_col, asset_col, found.text, lat_col, lon_col}
            for kind in tree.kinds():
                col = f"{_slug(kind)}_id"
                if len(level_cols) >= MAX_LEVEL_COLUMNS or col == "_id" or col in reserved or col in level_cols.values():
                    continue
                wanted = torch.zeros(na, dtype=torch.bool, device=depth.device)
                wanted[device.tensor(tree.of_kind(kind), dtype=None)] = True
                level_cols[kind] = col
                level_of[col] = device.numpy(tree.ancestor(wanted))
        named = f"; each kind also has its own column: {', '.join(level_cols.values())}" if level_cols else ""
        warnings.append(f"registry has no 'feeder' or 'substation' kind: feeder_id is the second level of the tree, substation_id its top{named}")

    node = np.full(n, -1, dtype=np.int64)
    reason = np.full(n, "", dtype=object)
    facility = np.full(n, None, dtype=object)
    if asset_col:
        given = _keys(rep[asset_col])
        hit = tree.index.get_indexer(tree.key(given))
        if not asset_field and not (hit >= 0).any():
            if (given != "").any():
                warnings.append(f"no value in '{asset_col}' is in the registry, so that column was not used; pass asset_field= if it should be")
            asset_col = None
        else:
            node = hit.astype(np.int64)
            reason[node >= 0] = "ASSET_FIELD"
            unknown = int(((given != "") & (hit < 0)).sum())
            if unknown:
                warnings.append(f"{unknown} values in '{asset_col}' are not in the registry; resolved by text or location instead")
    pattern, table, notes = _mentions(tree, fac_names, fac_node)
    warnings += notes
    if found.text and pattern is not None:
        depth_np = device.numpy(depth)
        several = 0
        for row, body in enumerate(texts(rep, found.text)):
            if node[row] >= 0 or not body:
                continue
            best, named = None, set()
            for pos, match in enumerate(pattern.finditer(_norm(body))):
                hit_node, why, fac_name = table[match.group(0)]
                named.add(hit_node)
                rank = (RANK[why], -int(depth_np[hit_node]), pos)
                if best is None or rank < best[0]:
                    best = (rank, hit_node, why, fac_name)
            if best is not None:
                node[row], reason[row], facility[row] = best[1], best[2], best[3]
                several += len(named) > 1
        if several:
            warnings.append(f"{several:,} report{'' if several == 1 else 's'} name{'s' if several == 1 else ''} more than one asset: the most specific was used (an id, then a facility, then the deepest asset)")
    by_id = node >= 0

    level_key = _kind_key(level)
    if not level_key:
        raise ToolFail(
            "level is empty",
            hint=f"Pass level= one of the kinds present: {tree.kinds()[:12] or 'none'}, or level='any' (or leave it out: 'transformer', else the leaf assets).",
        )
    if level_key == "any":
        cand = np.arange(na)
        level_word = "asset"
    else:
        cand, level_word = tree.of_kind(level_key), level_key
        if not len(cand) and level_key == "transformer":
            cand = device.numpy(torch.nonzero(tree.leaf).squeeze(1))
            level_word = "leaf asset"
            warnings.append(f"registry has no kind 'transformer': coordinates snap to its {len(cand)} leaf assets")
        elif not len(cand):
            kinds = tree.kinds()
            close = difflib.get_close_matches(level_key, kinds, n=1, cutoff=0.6)
            guess = f" Did you mean level='{close[0]}'?" if close else ""
            present = kinds[:12] or ("none (its kind column is empty)" if tree.kind is not None else "none (no kind column)")
            raise ToolFail(
                f"no asset of kind '{str(level)[:60]}' in the registry",
                hint=f"Pass level= one of the kinds present: {present}, or level='any' to snap to the nearest asset of any kind.{guess}",
            )
    cand = cand[geo.valid(tree.lat[cand], tree.lon[cand])]
    qlat, qlon = _degrees(rep, lat_col, lon_col, "reports", warnings)
    located = geo.valid(qlat, qlon)
    resolve_m = np.full(n, np.nan)
    nearest_km = np.full(n, np.nan)
    todo = np.flatnonzero(~by_id & located)
    if len(todo) and len(cand):
        dist, index, tied = _nearest(qlat[todo], qlon[todo], tree.lat[cand], tree.lon[cand])
        nearest_km[todo] = dist
        near = dist <= max_km
        node[todo[near]] = cand[index[near]]
        reason[todo[near]] = "NEAREST"
        resolve_m[todo[near]] = np.round(dist[near] * 1000.0)
        reason[todo[~near]] = "TOO_FAR"
        if (tied & near).any():
            warnings.append(f"{int((tied & near).sum()):,} reports are equally near several {level_word}s at one spot: the first in the registry was used")
        if level_key == "any":
            hit_nodes = cand[index[near]]
            inner = hit_nodes[tree.located_child[hit_nodes]]
            if len(inner):
                warnings.append(_non_leaf_warning(tree, inner))
    elif len(todo):
        reason[todo] = "NO_CANDIDATE"
        warnings.append(f"no {level_word} in the registry has coordinates: reports can only resolve by id or name")
    reason[(node < 0) & (reason == "")] = "NO_LOCATION"
    by_geo = reason == "NEAREST"
    resolved = node >= 0
    method = np.where(by_id, "id", np.where(by_geo, "geo", "none"))

    safe = np.clip(node, 0, None)

    def lookup(of: np.ndarray) -> np.ndarray:
        idx = np.where(resolved, of[safe], -1)
        return np.where(idx >= 0, tree.ids[np.clip(idx, 0, None)], None)

    out = rep.copy()
    out["asset_id"] = np.where(resolved, tree.ids[safe], None)
    out["resolve_method"] = method
    out["resolve_reason"] = reason
    out["resolve_m"] = resolve_m
    out["feeder_id"] = lookup(feeder_of)
    out["substation_id"] = lookup(sub_of)
    customers = np.where(resolved, downstream[safe, 0], np.nan)
    critical = np.where(resolved, downstream[safe, 1], np.nan)
    out["customers_downstream"] = pd.array(customers if tree.has_customers else np.full(n, np.nan), dtype="Int64")
    out["critical_downstream"] = pd.array(critical if facilities is not None else np.full(n, np.nan), dtype="Int64")
    out["facility"] = facility
    for col, of in level_of.items():
        out[col] = lookup(of)
    replaced = []
    for col in ("feeder_id", "substation_id", *level_of):
        if col in rep.columns and col != asset_col:
            before, after = _keys(rep[col]), _keys(pd.Series(out[col].to_numpy(), dtype=object))
            changed = int(((before != "") & (before != after)).sum())
            if changed:
                replaced.append(f"{col} ({changed:,})")
    if replaced:
        warnings.append(f"reports already had {', '.join(replaced[:4])} with other values: replaced by the resolved asset's tree; rename that column to keep it")
    if "lat" in tree.used and "lon" in tree.used:
        out["asset_lat"] = np.where(resolved, tree.lat[safe], np.nan)
        out["asset_lon"] = np.where(resolved, tree.lon[safe], np.nan)
    role_map = {**found.as_dict(), "id": id_col, "entity": "asset_id"}
    handle = save(out, save_as=save_as, source=reports, suffix="assets", note=f"reports resolved to assets ({level_word})", roles_map=role_map)

    first_on_asset = resolved & ~pd.Series(node).duplicated().to_numpy()
    order = _order(
        device.tensor(resolved.astype(np.float64)),
        device.tensor(first_on_asset.astype(np.float64)),
        device.tensor(np.nan_to_num(critical)),
        device.tensor(np.nan_to_num(customers)),
    )
    show = ["asset_id", "resolve_method", "resolve_reason", "resolve_m", "feeder_id", "customers_downstream", "critical_downstream", "facility"]
    if not tree.has_customers:
        show.remove("customers_downstream")
    if facilities is None:
        show.remove("critical_downstream")
    shown, more = cap(order.tolist(), top_k)
    rows = []
    for i in shown:
        rec = out.iloc[i]
        row = {id_col: rec[id_col]}
        row.update({c: rec[c] for c in show})
        rows.append(row)
    rows = clean(rows)

    n_id, n_geo, n_none = int(by_id.sum()), int(by_geo.sum()), int((~resolved).sum())
    unresolved = {r: int((reason == r).sum()) for r in ("NO_LOCATION", "TOO_FAR", "NO_CANDIDATE") if (reason == r).any()}
    noun = {"claim_id": "claim", "task_id": "task"}.get(str(id_col).lower(), "report")
    summary = f"{n:,} {noun}{'' if n == 1 else 's'}: {n_id:,} by id, {n_geo:,} by nearest {level_word}"
    if n_geo:
        summary += f" (median {sig(_median(resolve_m[by_geo]), 3)} m)"
    summary += f", {n_none:,} unresolved"
    if unresolved:
        summary += " (" + ", ".join(f"{v:,} {k}" for k, v in unresolved.items()) + ")"
    hint = None
    if unresolved.get("TOO_FAR"):
        far_km = nearest_km[reason == "TOO_FAR"]
        far = device.tensor(far_km)
        hint = (
            f"TOO_FAR reports lie {sig(float(far.min()), 2)} to {sig(float(far.max()), 2)} km (median {sig(_median(far_km), 2)}) from the nearest {level_word}. "
            f"Raise max_km (now {max_km}) only if such a distance is credible; they may be outside the service area."
        )
    elif n == 0:
        hint = "reports has no rows: nothing to resolve."
    elif n_none == n:
        hint = "Nothing resolved: check used, pass asset_field/text_field/lat_field/lon_field, or level='any'."
    if not tree.has_customers:
        warnings.append("assets has no customers column: customers_downstream is empty")
    used = {
        "reports": {k: v for k, v in dict(id=id_col, asset=asset_col, text=found.text, lat=lat_col, lon=lon_col).items() if v},
        "assets": tree.used,
    }
    if used_fac:
        used["facilities"] = used_fac
    if level_cols:
        used["level_columns"] = level_cols

    def result() -> dict[str, Any]:
        return ok(
            summary[:160],
            total=n,
            by_method={"id": n_id, "geo": n_geo, "none": n_none},
            unresolved=unresolved or None,
            rows=rows,
            more=more,
            handle=handle,
            used=used,
            hint=hint,
            warnings=warnings or None,
        )

    while top_k <= DEFAULT_TOP_K and len(rows) > 3 and len(dumps(result())) > BUDGET_CHARS:
        rows.pop()
        more += 1
    return result()
