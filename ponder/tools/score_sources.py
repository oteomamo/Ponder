"""score_sources: how much to trust each source, from its track record and a prior for its type."""

from __future__ import annotations

import json
import math
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy.stats import beta as beta_dist

from ..core import ToolFail, cap, device, dumps, iso, ok, require, resolve, roles, save, seconds, sig, snippet, tool
from ..core.packs import merged

FLAGS = ("LOW_N", "NEW", "STREAK_WRONG", "DEMOTED")
DEMOTED_CAP = 0.5
BUDGET = 3900
_RIGHT = {"true", "1", "1.0", "yes", "y", "t", "right", "correct", "confirmed", "accurate"}
_WRONG = {"false", "0", "0.0", "no", "n", "f", "wrong", "incorrect", "refuted", "inaccurate"}
_FLAG_COLUMNS = ("coordinated", "flagged", "is_anomaly", "anomaly", "anomalous", "distrusted", "demote")
_PACK_SECTIONS = ("source_types", "claim_priors", "bands", "replace", "extends")
_ALWAYS_AUTHORITATIVE = ("911", "crew")


def _unjson(value: Any, what: str) -> Any:
    """A JSON array or object that arrived as text, parsed. Anything else is returned unchanged.

    core.resolve() tests a string as a file path before it tries JSON, which raises OSError on a long
    string, so inline records passed as JSON text are parsed here first.
    """
    if isinstance(value, str) and value.lstrip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"{what} looks like JSON but does not parse: {exc}", hint=f"Pass {what} as a handle, a file path, or valid JSON.") from exc
    return value


def _shorthand(priors: dict[str, Any]) -> dict[str, Any]:
    """A flat {'radio': 0.7} (or {'radio': {'reliability': 0.7}}) object rewritten as {'source_types': {...}}.

    Pack sections and control keys ('claim_priors', 'bands', 'replace', 'extends', '_about') stay where they are.
    """
    flat = {k: v for k, v in priors.items() if k not in _PACK_SECTIONS and not str(k).startswith("_")}
    nested = priors.get("source_types")
    if not flat or ("source_types" in priors and not isinstance(nested, dict)):
        return priors
    out = {k: v for k, v in priors.items() if k not in flat}
    out["source_types"] = {**flat, **(nested or {})}
    return out


def _prior_table(priors: Any) -> tuple[dict[str, tuple[float, float]], str, set[str]]:
    """Source type -> (prior reliability, prior strength in observations), the pack's label, and its authoritative types.

    An inline object merges over the default pack (core.packs.merged) unless it carries "replace": true.
    """
    priors = _unjson(priors, "priors")
    if priors is not None and not isinstance(priors, (str, dict)):
        raise ToolFail("priors must be a pack name, a .json path or an object", hint="Example: priors={'source_types': {'social': {'reliability': 0.45, 'strength': 10}}}")
    if isinstance(priors, dict):
        priors = _shorthand(priors)
    data, label = merged("priors", priors)
    types = data.get("source_types") if isinstance(data.get("source_types"), dict) else data
    out: dict[str, tuple[float, float]] = {}
    authoritative: set[str] = set()
    for name, value in types.items():
        if str(name).startswith("_"):
            continue
        if types is data and str(name) in _PACK_SECTIONS:
            continue
        mean, strength = (value.get("reliability"), value.get("strength", 10)) if isinstance(value, dict) else (value, 10)
        try:
            mean, strength = float(mean), float(strength)
        except (TypeError, ValueError):
            mean = float("nan")
        if not (math.isfinite(mean) and 0.0 <= mean <= 1.0 and math.isfinite(strength) and strength > 0):
            raise ToolFail(
                f"priors: source type '{name}' needs reliability between 0 and 1 and strength above 0",
                hint="Example: priors={'source_types': {'social': {'reliability': 0.45, 'strength': 10}, 'unknown': {'reliability': 0.5, 'strength': 10}}}",
            )
        key = str(name).strip().lower()
        out[key] = (min(max(mean, 1e-3), 1.0 - 1e-3), strength)
        if isinstance(value, dict) and str(value.get("authoritative")).strip().lower() in ("true", "1", "yes"):
            authoritative.add(key)
    if not out:
        raise ToolFail("priors pack lists no source types", hint="It needs a 'source_types' object: {'social': {'reliability': 0.45, 'strength': 10}, ...}")
    out.setdefault("unknown", (0.5, 10.0))
    return out, label, authoritative | set(_ALWAYS_AUTHORITATIVE)


def _ids(s: pd.Series) -> pd.Series:
    """Source ids as trimmed text (empty -> missing). Whole numbers read the same whether stored as 17 or 17.0."""
    s = s.reset_index(drop=True)
    if pd.api.types.is_float_dtype(s):
        v = s.to_numpy(dtype=np.float64, na_value=np.nan)
        fin = np.isfinite(v)
        if fin.any() and bool(np.all(v[fin] == np.floor(v[fin]))):
            s = pd.Series(pd.array(np.where(fin, v, 0).astype(np.int64), dtype="Int64")).mask(~fin)
    out = s.astype("string").str.strip()
    return out.mask((out.str.len() == 0).fillna(False))


def _types(df: pd.DataFrame, col: str | None) -> pd.Series:
    if not col:
        return pd.Series(pd.NA, index=range(len(df)), dtype="string")
    return _ids(df[col]).str.lower()


def _outcome(s: pd.Series) -> np.ndarray:
    """1.0 right, 0.0 wrong, NaN when the value is neither."""
    if pd.api.types.is_bool_dtype(s):
        return s.to_numpy(dtype=np.float64, na_value=np.nan)
    if pd.api.types.is_numeric_dtype(s):
        v = s.to_numpy(dtype=np.float64, na_value=np.nan)
        return np.where(v == 1, 1.0, np.where(v == 0, 0.0, np.nan))
    low = s.astype("string").str.strip().str.lower()
    return np.where(low.isin(_RIGHT).to_numpy(dtype=bool), 1.0, np.where(low.isin(_WRONG).to_numpy(dtype=bool), 0.0, np.nan))


def _column(df: pd.DataFrame, given: str | None, found: str | None, what: str, strict: bool) -> str | None:
    """The column to use: the caller's `*_field` (required to exist when `strict`), else the detected role."""
    if given and (given in df.columns or strict):
        return require(df, given, what)
    return found if found in df.columns else None


def _flagged(flagged: Any, source_field: str | None) -> tuple[pd.Series, pd.Series, str | None]:
    """Distrusted source ids, their types where the table gives one, and the column they came from."""
    if isinstance(flagged, (list, tuple)) and flagged and all(not isinstance(v, dict) for v in flagged):
        ids = _ids(pd.Series([None if v is None else str(v) for v in flagged], dtype="object"))
        return ids, pd.Series(pd.NA, index=range(len(ids)), dtype="string"), None
    try:
        df = resolve(flagged, what="flagged")
    except ToolFail as exc:
        if isinstance(flagged, str):
            raise ToolFail(exc.error, hint=f"{exc.hint or ''} To distrust source ids directly pass a list, e.g. flagged=['{flagged.strip()}'].".strip()) from exc
        if isinstance(flagged, (list, tuple)):
            raise ToolFail(exc.error, hint="Pass either a list of source ids, e.g. flagged=['u17', 'u18'], or a list of records, e.g. [{'source': 'u17'}], not both.") from exc
        raise
    found = roles(df)
    col = source_field if source_field and source_field in df.columns else (found.source or found.entity or found.id)
    if not col:
        raise ToolFail(
            "flagged has no source, entity or id column to read distrusted sources from",
            hint=f"Pass a list of source ids, or a table with a source column. Columns: {[str(c) for c in df.columns][:40]}",
        )
    present = [c for c in _FLAG_COLUMNS if c in df.columns]
    marker = next((c for c in present if df[c].notna().any()), None)
    if marker is None and present and "group_id" not in df.columns:
        marker = present[0]
    if marker:
        mark = df[marker]
        if pd.api.types.is_bool_dtype(mark):
            hit = mark.fillna(False).to_numpy(dtype=bool)
        elif pd.api.types.is_numeric_dtype(mark):
            hit = np.nan_to_num(mark.to_numpy(dtype=np.float64, na_value=0.0)) != 0
        else:
            hit = mark.astype("string").str.strip().str.lower().isin(_RIGHT).to_numpy(dtype=bool)
        df = df.loc[hit]
        how = f"{col} where {marker}"
    elif "group_id" in df.columns:
        gid = df["group_id"]
        text = gid.astype("string").str.strip()
        df = df.loc[(gid.notna() & text.notna() & (text.str.len() > 0) & ~text.str.lower().isin(["nan", "none", "null"])).fillna(False).to_numpy(dtype=bool)]
        how = f"{col} where group_id set"
    else:
        how = col
    return _ids(df[col]), _types(df, found.source_type), how


@tool
def score_sources(
    history: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Scored past claims: source, source_type, correct (true/false), time. Omit for the priors alone.'),
    ] = None,
    sources: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description="Table whose sources (source, source_type columns) are all scored even without history, e.g. 'storm.reports'."),
    ] = None,
    source_field: Annotated[str | None, Field(description='Source id column.')] = None,
    type_field: Annotated[str | None, Field(description='Source type column.')] = None,
    outcome_field: Annotated[
        str | None,
        Field(description="History column saying whether the claim proved right (true/false, 1/0, right/wrong). Default: 'correct'."),
    ] = None,
    time_field: Annotated[str | None, Field(description='History time column (orders streaks, drives decay).')] = None,
    priors: Annotated[
        str | dict[str, Any] | None,
        Field(description="Priors pack, or inline {'source_types': {'radio': {'reliability': 0.7, 'strength': 10}}} (or flat {'radio': 0.7}), merged over default unless 'replace': true. Pack values are assumed."),
    ] = None,
    half_life_days: Annotated[
        float | None,
        Field(description='Time decay: a claim this many days older than the newest counts half. Default: none.', gt=0),
    ] = None,
    flagged: Annotated[
        str | list[dict[str, Any]] | list[str] | None,
        Field(description='Distrusted sources: ids, records or a handle; a detect_coordination handle counts only grouped accounts. Reliability is capped at 0.5 (DEMOTED).'),
    ] = None,
    min_n: Annotated[int, Field(description='A source with fewer scored claims than this gets LOW_N.', ge=1, le=1000)] = 5,
    top_k: Annotated[int, Field(description='Sources to list, least reliable first.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the reliability table.')] = None,
) -> dict[str, Any]:
    """Score how much to trust each source from its track record of right and wrong claims, starting from a prior per
    source type so it works with no history.

    Returns reliability (Beta posterior mean) with a 5-95% range, n, and flags LOW_N, NEW, STREAK_WRONG, DEMOTED
    per source, least reliable first, and saves the reliability table verify_claims accepts. Not for judging one
    claim (use verify_claims).
    """
    history, sources, flagged = _unjson(history, "history"), _unjson(sources, "sources"), _unjson(flagged, "flagged")
    if half_life_days is not None and not (math.isfinite(float(half_life_days)) and float(half_life_days) > 0):
        raise ToolFail(f"half_life_days={half_life_days} must be above 0", hint="Example: half_life_days=30. Omit it for no time decay.")
    min_n = max(1, int(min_n))
    prior, prior_label, authoritative = _prior_table(priors)
    warnings: list[str] = []
    used: dict[str, Any] = {}
    frames: list[pd.DataFrame] = []

    h_src = pd.Series([], dtype="string")
    h_y = np.empty(0)
    h_t = np.empty(0)
    newest = None
    if history is not None:
        hist = resolve(history, what="history")
        found = roles(hist)
        s_col = _column(hist, source_field, found.source, "source_field", True)
        if not s_col:
            raise ToolFail("history has no source column", hint=f"Set source_field=. Columns: {[str(c) for c in hist.columns][:40]}")
        o_col = _column(hist, outcome_field, next((c for c in ("correct", "is_true") if c in hist.columns), found.label), "outcome_field", True)
        if not o_col:
            raise ToolFail(
                "history has no outcome column saying whether each claim proved right",
                hint=f"Set outcome_field= to a true/false column (default 'correct'). Columns: {[str(c) for c in hist.columns][:40]}",
            )
        ty_col = _column(hist, type_field, found.source_type, "type_field", True)
        t_col = _column(hist, time_field, found.time, "time_field", True)
        if half_life_days and not t_col:
            raise ToolFail("half_life_days needs a time column in history", hint="Set time_field=, or drop half_life_days.")
        used.update({k: v for k, v in (("source", s_col), ("source_type", ty_col), ("outcome", o_col), ("time", t_col)) if v})
        src, y = _ids(hist[s_col]), _outcome(hist[o_col])
        good = src.notna().to_numpy(dtype=bool) & np.isfinite(y)
        if (~good).any():
            warnings.append(f"{int((~good).sum())} history rows skipped: no {s_col} or {o_col} not true/false")
        typ = _types(hist, ty_col)
        frames.append(pd.DataFrame({"source": src[good].to_numpy(dtype=object), "type": typ[good].to_numpy(dtype=object)}))
        h_src, h_y = src[good].reset_index(drop=True), y[good]
        if t_col:
            h_t = seconds(hist[t_col])[good]
            if np.isfinite(h_t).any():
                top = float(np.nanmax(h_t))
                newest = iso(pd.Timestamp(top, unit="s", tz="UTC")) if pd.api.types.is_datetime64_any_dtype(hist[t_col]) else sig(top)
        else:
            h_t = np.arange(len(h_y), dtype=np.float64)

    if sources is not None:
        tab = resolve(sources, what="sources")
        found = roles(tab)
        s_col = _column(tab, source_field, found.source, "source_field", False)
        if not s_col:
            raise ToolFail("sources has no source column", hint=f"Set source_field=. Columns: {[str(c) for c in tab.columns][:40]}")
        ty_col = _column(tab, type_field, found.source_type, "type_field", False)
        frames.append(pd.DataFrame({"source": _ids(tab[s_col]).to_numpy(dtype=object), "type": _types(tab, ty_col).to_numpy(dtype=object)}))
        used.setdefault("source", s_col)
        if ty_col:
            used.setdefault("source_type", ty_col)
    roster = set(pd.concat([f["source"] for f in frames], ignore_index=True).dropna().tolist()) if frames else set()
    flagged_ids: set[str] = set()
    if flagged is not None and not (isinstance(flagged, (list, tuple)) and not flagged):
        f_ids, f_types, f_col = _flagged(flagged, source_field)
        flagged_ids = set(f_ids.dropna().tolist())
        if not flagged_ids and f_col:
            warnings.append(f"flagged names no source (read: {f_col}), so no source is demoted")
        frames.append(pd.DataFrame({"source": f_ids.to_numpy(dtype=object), "type": f_types.to_numpy(dtype=object)}))
        used["flagged"] = f_col or "list of ids"

    if frames:
        everyone = pd.concat(frames, ignore_index=True)
        everyone = everyone.loc[everyone["source"].notna()].reset_index(drop=True)
    else:
        everyone = pd.DataFrame({"source": [], "type": []})
    codes, names = pd.factorize(everyone["source"])
    n_src = len(names)
    first_type = everyone["type"].groupby(codes).first() if n_src else pd.Series([], dtype=object)
    if n_src:
        mixed = everyone["type"].groupby(codes).nunique(dropna=True) > 1
        if mixed.any():
            warnings.append(f"{int(mixed.sum()):,} sources appear with more than one source type (e.g. '{names[int(np.flatnonzero(mixed.to_numpy())[0])]}'): the first seen is used")
    src_type = first_type.reindex(range(n_src)).astype(object).to_numpy(copy=True)
    src_type[pd.isna(src_type)] = "unknown"
    type_names = list(prior)
    extra = [t for t in pd.unique(src_type) if t not in prior]
    if extra:
        warnings.append(f"source types not in the priors pack use the 'unknown' prior: {sorted(map(str, extra))[:6]}")
    type_names += [str(t) for t in extra]
    type_index = {t: k for k, t in enumerate(type_names)}
    src_tcode = np.array([type_index[t] for t in pd.unique(src_type)], dtype=np.int64)[pd.factorize(src_type)[0]] if n_src else np.empty(0, np.int64)
    prior_mean = np.array([prior.get(t, prior["unknown"])[0] for t in type_names])
    prior_strength = np.array([prior.get(t, prior["unknown"])[1] for t in type_names])
    h_code = pd.Index(names).get_indexer(h_src.to_numpy(dtype=object)).astype(np.int64) if len(h_y) else np.empty(0, np.int64)

    n_types, n_rows = len(type_names), len(h_y)
    dev = device.get()
    code = device.tensor(h_code, dtype=None)
    y = device.tensor(h_y)
    t = device.tensor(np.where(np.isfinite(h_t), h_t, -np.inf)) if n_rows else device.tensor(np.empty(0))
    tcode = device.tensor(src_tcode, dtype=None)
    mean_t, strength_t = device.tensor(prior_mean), device.tensor(prior_strength)
    weight = torch.ones_like(y)
    if half_life_days and n_rows:
        age_days = (t.max() - t) / 86400.0
        weight = torch.where(torch.isfinite(age_days), torch.pow(torch.full_like(age_days, 0.5), age_days / float(half_life_days)), torch.ones_like(age_days))
        undated = int((~np.isfinite(h_t)).sum())
        if undated:
            warnings.append(f"{undated} history rows have no time: counted at full weight")

    def total(index: torch.Tensor, values: torch.Tensor, size: int) -> torch.Tensor:
        return torch.zeros(size, dtype=device.F64, device=dev).index_add_(0, index, values)

    right, wrong = total(code, y, n_src), total(code, 1.0 - y, n_src)
    a_src = mean_t[tcode] * strength_t[tcode] + total(code, weight * y, n_src)
    b_src = (1.0 - mean_t[tcode]) * strength_t[tcode] + total(code, weight * (1.0 - y), n_src)
    row_type = tcode[code]
    right_ty, wrong_ty = total(row_type, y, n_types), total(row_type, 1.0 - y, n_types)
    a_ty = mean_t * strength_t + total(row_type, weight * y, n_types)
    b_ty = (1.0 - mean_t) * strength_t + total(row_type, weight * (1.0 - y), n_types)

    streak = torch.zeros(n_src, dtype=torch.bool, device=dev)
    if n_rows:
        by_time = torch.argsort(t, stable=True)
        order = by_time[torch.argsort(code[by_time], stable=True)]
        run_end = torch.cumsum(torch.bincount(code, minlength=n_src), 0)
        from_end = run_end[code[order]] - 1 - torch.arange(n_rows, device=dev)
        tail = from_end < 3
        streak = total(code[order][tail], 1.0 - y[order][tail], n_src) >= 3

    a = np.round(device.numpy(torch.cat([a_src, a_ty])), 9)
    b = np.round(device.numpy(torch.cat([b_src, b_ty])), 9)
    reliability = device.numpy(torch.round(torch.cat([a_src / (a_src + b_src), a_ty / (a_ty + b_ty)]), decimals=6))
    lo = np.round(beta_dist.ppf(0.05, a, b), 6)
    hi = np.round(beta_dist.ppf(0.95, a, b), 6)
    n_right = device.numpy(torch.cat([right, right_ty])).round().astype(np.int64)
    n_wrong = device.numpy(torch.cat([wrong, wrong_ty])).round().astype(np.int64)
    n_scored = n_right + n_wrong
    streak_all = np.concatenate([device.numpy(streak), np.zeros(n_types, dtype=bool)])

    source_col = np.concatenate([np.asarray(names, dtype=object), np.asarray(type_names, dtype=object)])
    type_col = np.concatenate([src_type, np.asarray(type_names, dtype=object)])
    level = np.array(["source"] * n_src + ["type"] * n_types, dtype=object)
    demoted = np.concatenate([pd.Series(names, dtype=object).isin(flagged_ids).to_numpy(dtype=bool), np.zeros(n_types, dtype=bool)])
    reliability = np.where(demoted, np.minimum(reliability, DEMOTED_CAP), reliability)
    in_roster = pd.Series(names, dtype=object).isin(roster).to_numpy(dtype=bool)
    n_roster, n_demoted = int(in_roster.sum()), int((demoted[:n_src] & in_roster).sum())
    if n_roster and n_demoted * 2 > n_roster:
        warnings.append(
            f"{n_demoted:,} of {n_roster:,} sources demoted ({round(100 * n_demoted / n_roster)}%): the flagged table seems to list every source; "
            "pass only the flagged rows (e.g. query_data where coordinated == true) or a list of ids"
        )
    auth_hit = demoted[:n_src] & pd.Series(src_type, dtype=object).astype(str).str.lower().isin(sorted(authoritative)).to_numpy(dtype=bool)
    if auth_hit.any():
        hit_types = sorted({str(t) for t in src_type[auth_hit]})
        warnings.append(f"{int(auth_hit.sum()):,} authoritative sources demoted ({', '.join(hit_types[:6])}): check the flagged table")
    lo = np.where(demoted, np.minimum(lo, DEMOTED_CAP), lo)
    hi = np.where(demoted, np.minimum(hi, DEMOTED_CAP), hi)
    marks = [
        np.where((n_scored > 0) & (n_scored < min_n), "LOW_N", ""),
        np.where(n_scored == 0, "NEW", ""),
        np.where(streak_all, "STREAK_WRONG", ""),
        np.where(demoted, "DEMOTED", ""),
    ]
    flags = pd.Series(marks[0]).str.cat([pd.Series(mk) for mk in marks[1:]], sep=",").str.replace(r",{2,}", ",", regex=True).str.strip(",")
    table = pd.DataFrame(
        {
            "source": source_col,
            "source_type": type_col,
            "reliability": reliability,
            "lo": lo,
            "hi": hi,
            "n": n_scored,
            "right": n_right,
            "wrong": n_wrong,
            "flags": flags.to_numpy(dtype=object),
            "level": level,
        }
    )
    if half_life_days:
        table["n_eff"] = np.round(a + b - np.concatenate([prior_strength[src_tcode], prior_strength]), 3)
    own_type = (level == "source") & (pd.Series(source_col).astype("string").str.lower() == pd.Series(type_col).astype("string")).fillna(False).to_numpy(dtype=bool)
    clash = (level == "source") & ~own_type & pd.Series(source_col).astype("string").str.lower().isin(type_names).to_numpy(dtype=bool)
    if clash.any():
        warnings.append(f"{int(clash.sum())} source ids are also source-type names (e.g. '{source_col[clash][0]}'): their own rows come first, with level='source'")
    table = table.loc[~own_type].reset_index(drop=True)
    handle = save(
        table,
        save_as=save_as,
        source=history if isinstance(history, str) else sources,
        suffix="reliability",
        kind="reliability",
        note=f"reliability by source and by source type (priors.{prior_label})",
        roles_map={"source": "source", "source_type": "source_type"},
    )

    is_source = (table["level"] == "source").to_numpy(dtype=bool)
    src_rows = table.loc[is_source]
    type_rows = table.loc[~is_source]
    by_type = {str(r.source): sig(r.reliability, 3) for r in type_rows.itertuples()}
    total_sources = len(src_rows)
    rel = src_rows["reliability"].to_numpy(dtype=np.float64)
    order = np.lexsort((src_rows["source"].astype(str).to_numpy(), -src_rows["n"].to_numpy(), rel)) if total_sources else np.empty(0, np.int64)
    shown, more = cap(order.tolist(), top_k)
    rows = [
        {
            key: value
            for key, value in (
                ("source", snippet(r.source, 120)),
                ("source_type", r.source_type),
                ("reliability", sig(r.reliability, 3)),
                ("lo", sig(r.lo, 3)),
                ("hi", sig(r.hi, 3)),
                ("n", int(r.n)),
                ("flags", r.flags or None),
            )
            if value is not None
        }
        for r in src_rows.iloc[shown].itertuples()
    ]
    flag_counts = {f: int(src_rows["flags"].str.contains(f, regex=False).sum()) for f in FLAGS} if total_sources else {}
    flag_counts = {k: v for k, v in flag_counts.items() if v}
    if total_sources:
        with_history = int((src_rows["n"] > 0).sum())
        summary = (
            f"{total_sources:,} sources scored ({with_history:,} with history, {n_rows:,} scored claims): "
            f"median reliability {sig(float(np.median(rel)), 3)}, {int((rel < 0.5).sum()):,} below 0.5"
        )
        extras = [f"{flag_counts[f]:,} {f}" for f in ("DEMOTED", "STREAK_WRONG") if f in flag_counts]
        if extras:
            summary += "; " + ", ".join(extras)
    else:
        type_rel = type_rows["reliability"].to_numpy(dtype=np.float64)
        summary = (
            f"0 sources scored; {len(type_rows)} source-type {'priors' if not n_rows else 'rows'} returned: "
            f"median reliability {sig(float(np.median(type_rel)), 3)}, {int((type_rel < 0.5).sum())} below 0.5"
        )
    assumptions = [f"prior reliability and strength per source type are assumed defaults from pack priors.{prior_label}, not measurements"]
    if "+" in prior_label:
        assumptions[0] += f" ({prior_label.split('+')[-1]} values merged over priors.{prior_label.rsplit('+', 1)[0]}; pass 'replace': true to use only your own)"
    if n_rows:
        assumptions.append("each source type's row pools every scored claim of that type, so a prolific source weighs more")
    if half_life_days and n_rows:
        assumptions.append(f"a claim {half_life_days:g} days older than the newest ({newest}) counts half")
    hint = None
    if not n_rows and history is not None:
        hint = f"history has no usable row (see warnings), so these are priors only. Set outcome_field= to the true/false column{' and source_field= to the source id' if not used.get('source') else ''}."
    elif not n_rows:
        hint = "No track record given: these are priors only. Pass history= (source, source_type, correct, time) to learn from outcomes."
    result = ok(
        snippet(summary, 160),
        handle=handle,
        total=total_sources,
        rows=rows,
        more=more,
        by_type=by_type,
        flag_counts=flag_counts or None,
        used=used or None,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
    while top_k <= 10 and len(result["rows"]) > 1 and len(dumps(result)) > BUDGET:
        result["rows"].pop()
        result["more"] = int(result.get("more", 0)) + 1
    return result
