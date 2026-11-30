"""verify_claims: fuse the evidence about each claim into one score, a verdict and an action band.

The arithmetic, in log-odds, for every claim at once on the compute device:

    item      log(lr) when the row carries a likelihood ratio, otherwise
              sign(stance) * log(r / (1 - r)) * confidence, r = source reliability clamped to floor..0.95
    decay     item * 0.5 ** (age_minutes / half_life_min of its source type)
    witness   rows sharing (claim, origin) count once: the newest stance a witness took (a later statement from
              the same source replaces an earlier one), then the single strongest item (equal and opposite cancel)
    cap       per claim, the summed witnesses of a non-authoritative source type are clamped to +-log(8)
    score     p = sigmoid(logit(prior) + sum over source types)

The reliability floor is 0.5 unless the priors pack says otherwise (bands.reliability_floor, down to 0.05):
a source rated no better than a coin flip carries no weight. It is not counted in reverse, because then an
untrusted account could move a claim by saying the opposite of what it wants believed.

Verdict and action come from the bands in the priors pack. A claim is auto-confirmed or auto-dismissed only
when an authoritative source type itself moves the odds by at least bands.authoritative_lr (2): a crowd plus
an authoritative reading that says next to nothing decides nothing. 'probable' and 'unlikely' need net evidence
that way (never the prior alone), and 'probable' also needs an authoritative type or enough independent
origins of types the pack trusts (CROWD_ONLY otherwise). A claim is only auto-dismissed when it is known not
to be a life-safety claim (core.safety: unknown is protected like true) and is not a public-health claim; that
rule is not configurable.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import (
    ToolFail, arrival_column, arrival_seconds, cap, cut_as_of, device, dumps, fit_summary, iso, ok, pack, packs,
    parse_time, pct, require, resolve, roles, save, seconds, sig, snippet, tool,
)
from ..core import safety
from ..core.evidence import claim_fingerprint
from ..core.schema import ACTIONS, CLAIMS, VERDICTS
from ..core.text import states_count, states_scope

R_LO, R_HI = 0.05, 0.95
EPS = 1e-9
NONE = "(none)"
DEFAULT_CHARS = 3920
MIN_DRIVER = 0.05
STALE_SHARE = 0.1
TEXT_CHARS = 60
EXTRA_RELIABILITY, EXTRA_HALF_LIFE = 0.95, 60.0
LOCATED_LAYERS = frozenset({"meters", "scada"})

FLAGS = (
    "LIFE_SAFETY_HOLD", "LIFE_SAFETY_UNKNOWN", "LIFE_SAFETY", "CONFLICT", "NEEDS_AUTHORITATIVE", "CAPPED", "STALE",
    "NO_EVIDENCE", "CROWD_ONLY", "PUBLIC_HEALTH_HOLD", "HELD_REFUTATION", "NUMBER_UNCHECKED", "NUMBER_CONTRADICTED",
    "SCOPE_UNCHECKED",
)
COUNT_LAYER = "customer_count"
COUNT_AGAINST = 0.5
_NO_GATE = frozenset({"none", "nan", "null", "<na>", "false", "0"})
CONTRARY_GATES = frozenset({"other_state", "reverse_contradicts"})
VERIFIED_COLUMNS = (
    "claim_id", "p", "verdict", "action", "n_evidence", "n_independent", "drivers", "next_check", "flags", "prior", "evidence_logodds",
)
RESULT_COLUMNS = frozenset(
    {"claim_id", "p", "verdict", "action", "n_evidence", "n_independent", "drivers", "next_check", "flags", "prior",
     "evidence_logodds", "hypothesis", "hypotheses"}
)

MIN_NET_LOGODDS = 0.5

DEFAULT_CHECKS = [
    {"name": "ping meters", "minutes": 1, "sensitivity": 0.90, "specificity": 0.95},
    {"name": "SCADA status", "minutes": 1, "sensitivity": 0.85, "specificity": 0.97},
    {"name": "drone pass", "minutes": 15, "sensitivity": 0.92, "specificity": 0.95},
    {"name": "send assessor", "minutes": 25, "sensitivity": 0.98, "specificity": 0.99},
]

_CLAIM_NAMES = ("claim_id", "claim", "claimid")
_STANCE = {
    "supports": 1, "support": 1, "supported": 1, "confirms": 1,
    "refutes": -1, "refute": -1, "refuted": -1, "contradicts": -1, "denies": -1,
    "neutral": 0, "unrelated": 0, "none": 0,
}
_BOOL = {"true": 1, "t": 1, "yes": 1, "y": 1, "1": 1, "1.0": 1, "false": 0, "f": 0, "no": 0, "n": 0, "0": 0, "0.0": 0}
_EVIDENCE_HINT = (
    "Evidence rows need claim_id plus stance (supports|refutes|neutral) or lr; optional source, source_type, "
    "confidence, time, origin. Produce them with crosscheck_reports or assess_stance."
)


@dataclass(frozen=True)
class _Policy:
    label: str
    names: list[str]
    reliability: np.ndarray
    authoritative: np.ndarray
    half_life: np.ndarray
    claim_priors: dict[str, float]
    auto_confirm: float
    auto_dismiss: float
    probable: float
    unlikely: float
    min_independent: int
    cap_lr: float
    authoritative_lr: float
    min_net: float
    floor: float
    merged: bool
    added: tuple[str, ...]


def _label(ref: Any) -> str:
    return "inline" if isinstance(ref, dict) else ("default" if ref in (None, "", "default") else str(ref))


def _ref(value: Any, what: str) -> Any:
    """A pack reference as given, except that an inline object sent as JSON text is parsed (models do this)."""
    if isinstance(value, str) and value.strip()[:1] == "{":
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ToolFail(
                f"{what} looks like JSON but does not parse: {exc}",
                hint=f"Pass {what} as a pack name such as 'default', a path to a .json file, or an inline object.",
            ) from exc
    return value


def _between(value: Any, what: str, lo: float, hi: float) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        f = math.nan
    if not (lo < f < hi):
        raise ToolFail(
            f"priors pack: {what}={value!r} must be above {lo:g} and below {hi:g}",
            hint="Fix the value in the pack file, or pass priors= as an inline object.",
        )
    return f


def _yes(value: Any, what: str) -> bool:
    """A true/false pack value. A quoted "false" must not read as true: that would make a source type authoritative."""
    if isinstance(value, bool):
        return value
    key = str(value).strip().lower()
    if key not in _BOOL:
        raise ToolFail(f"priors pack: {what}={value!r} must be true or false", hint="Write true or false, without quotes.")
    return bool(_BOOL[key])


def _policy(ref: Any, extra: list[str] | None = None) -> _Policy:
    """The priors pack with inheritance applied: inline values merge over the default pack ('replace': true
    replaces it), so a partial object adds or changes types without losing the rest."""
    data, label = packs.merged("priors", ref)
    types = data.get("source_types")
    if not isinstance(types, dict) or not types:
        raise ToolFail(
            "priors pack has no source_types",
            hint="Expected {'source_types': {'crew': {'reliability': 0.95, 'authoritative': true, 'half_life_min': 120}}, "
            "'claim_priors': {'outage': 0.6}, 'bands': {'auto_confirm': 0.9, 'auto_dismiss': 0.1, 'min_independent': 2}}.",
        )
    names, rel, auth, half = [], [], [], []
    for name, spec in types.items():
        if str(name).startswith("_"):
            continue
        spec = spec if isinstance(spec, dict) else {"reliability": spec}
        names.append(str(name).strip().lower())
        rel.append(_between(spec.get("reliability", 0.5), f"{name}.reliability", 0.0, 1.0))
        auth.append(_yes(spec.get("authoritative", False), f"{name}.authoritative"))
        half.append(_between(spec.get("half_life_min", 60), f"{name}.half_life_min", 0.0, math.inf))
    if "unknown" not in names:
        names.append("unknown")
        rel.append(0.5)
        auth.append(False)
        half.append(60.0)
    added: list[str] = []
    for item in extra or []:
        key = str(item).strip().lower()
        if not key or key == "unknown":
            continue
        if key in names:
            auth[names.index(key)] = True
        elif key not in added:
            names.append(key)
            rel.append(EXTRA_RELIABILITY)
            auth.append(True)
            half.append(EXTRA_HALF_LIFE)
            added.append(key)
    priors = {
        str(k).strip().lower(): _between(v, f"claim_priors.{k}", 0.0, 1.0)
        for k, v in (data.get("claim_priors") or {}).items()
        if not str(k).startswith("_")
    }
    bands = data.get("bands") or {}
    own = (ref.get("bands") if isinstance(ref, dict) else bands) or {}
    own = own if isinstance(own, dict) else {}
    confirm = _between(bands.get("auto_confirm", 0.9), "bands.auto_confirm", 0.0, 1.0)
    dismiss = _between(bands.get("auto_dismiss", 0.1), "bands.auto_dismiss", 0.0, 1.0)
    if dismiss >= confirm:
        raise ToolFail(
            f"priors pack: bands.auto_dismiss ({dismiss}) must be below bands.auto_confirm ({confirm})",
            hint="Typical values: auto_confirm 0.9, auto_dismiss 0.1.",
        )
    probable = bands.get("probable", 0.7) if "probable" in own else min(_between(bands.get("probable", 0.7), "bands.probable", 0.0, 1.0), confirm)
    unlikely = bands.get("unlikely", 0.3) if "unlikely" in own else max(_between(bands.get("unlikely", 0.3), "bands.unlikely", 0.0, 1.0), dismiss)
    probable = _between(probable, "bands.probable", 0.0, 1.0)
    unlikely = _between(unlikely, "bands.unlikely", 0.0, 1.0)
    if not (dismiss <= unlikely < probable <= confirm):
        raise ToolFail(
            f"priors pack: bands must run auto_dismiss <= unlikely < probable <= auto_confirm, got {dismiss:g}, {unlikely:g}, {probable:g}, {confirm:g}",
            hint="Typical values: auto_dismiss 0.1, unlikely 0.3, probable 0.7, auto_confirm 0.9.",
        )
    try:
        floor = float(bands.get("reliability_floor", 0.5))
    except (TypeError, ValueError):
        floor = math.nan
    if not (R_LO <= floor <= 0.5):
        raise ToolFail(
            f"priors pack: bands.reliability_floor={bands.get('reliability_floor')!r} must be between {R_LO:g} and 0.5",
            hint="0.5 (the default): a source rated below a coin flip carries no weight. 0.05: its word counts in reverse.",
        )
    return _Policy(
        label=label,
        names=names,
        reliability=np.asarray(rel, dtype=np.float64),
        authoritative=np.asarray(auth, dtype=bool),
        half_life=np.asarray(half, dtype=np.float64),
        claim_priors=priors,
        auto_confirm=confirm,
        auto_dismiss=dismiss,
        probable=probable,
        unlikely=unlikely,
        min_independent=int(_between(bands.get("min_independent", 2), "bands.min_independent", -1.0, math.inf)),
        cap_lr=_between(bands.get("cap_lr", 8.0), "bands.cap_lr", 1.0, math.inf),
        authoritative_lr=_between(bands.get("authoritative_lr", 2.0), "bands.authoritative_lr", 1.0, math.inf),
        min_net=_between(bands.get("min_net_logodds", MIN_NET_LOGODDS), "bands.min_net_logodds", -1e-12, math.inf),
        floor=floor,
        merged="+" in label,
        added=tuple(added),
    )


_states_count = states_count


def _first(item: dict[str, Any], keys: tuple[str, ...]) -> Any:
    return next((item[k] for k in keys if item.get(k) is not None), None)


def _names(value: Any) -> set[str] | None:
    """A restriction list from a check (claim_types, hazards) as a lower-case set; None when absent or empty."""
    value = [value] if isinstance(value, str) else value
    if not isinstance(value, (list, tuple, set)) or not value:
        return None
    return {str(t).strip().lower().replace(" ", "_").replace("-", "_") for t in value}


def _parse_checks(data: dict[str, Any]) -> list[dict[str, Any]]:
    items: Any = data.get("checks")
    if isinstance(items, dict):
        items = [{"name": k, **v} for k, v in items.items() if isinstance(v, dict)]
    if not isinstance(items, list):
        items = [{"name": k, **v} for k, v in data.items() if isinstance(v, dict) and not str(k).startswith("_")]
    out = []
    for item in items:
        if not isinstance(item, dict):
            continue
        name = _first(item, ("name", "check", "label"))
        try:
            minutes = float(_first(item, ("minutes", "min", "cost_min", "time_min", "duration_min")))
            se = float(_first(item, ("sensitivity", "sens", "tpr")))
            sp = float(_first(item, ("specificity", "spec", "tnr")))
        except (TypeError, ValueError):
            continue
        if not name or not (minutes > 0 and 0 <= se <= 1 and 0 <= sp <= 1):
            continue
        layer = item.get("layer")
        out.append({
            "name": str(name).replace("_", " ").strip(), "minutes": minutes, "sensitivity": se, "specificity": sp,
            "claim_types": _names(_first(item, ("claim_types", "applies_to"))),
            "hazards": _names(item.get("hazards")),
            "layer": str(layer).strip().lower() if isinstance(layer, str) and layer.strip() else None,
        })
    return out


def _domain_from_hazards(values: pd.Series) -> str | None:
    """The installed domain lexicon (one with its own checks pack) whose own hazard names the most claims use, or
    None when no claim names a hazard that only a domain pack knows."""
    from ..core.lexicon import lexicon_for

    named = {str(v).strip().lower() for v in values.dropna().tolist() if str(v).strip()}
    if not named:
        return None
    try:
        base = {h["name"] for h in lexicon_for(None).hazards}
    except ToolFail:
        return None
    best, best_hits = None, 0
    for name in packs.available("lexicon"):
        if name == "default" or name not in packs.available("checks"):
            continue
        try:
            own = {h["name"] for h in lexicon_for(name).hazards} - base
        except ToolFail:
            continue
        hits = len(named & own)
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def _checks(ref: Any, lexicon: str | None = None, lexicon_on: str | None = None) -> tuple[list[dict[str, Any]], str, str | None, str | None]:
    """The checks next_check chooses from, a label saying where they came from, a warning if a pack was
    unusable, and an assumption when the pack was chosen from the lexicon recorded on the claims handle."""
    if ref in (None, "", "default"):
        if ref is None and lexicon and lexicon != "default" and lexicon in packs.available("checks"):
            found = _parse_checks(pack("checks", lexicon))
            if found:
                note = f"checks pack '{lexicon}' chosen from the lexicon recorded on {lexicon_on}" if not str(lexicon_on or "").startswith("the claims'") else f"checks pack '{lexicon}' chosen from {lexicon_on}"
                return found, f"checks pack '{lexicon}'", None, note
        if "default" not in packs.available("checks"):
            return _parse_checks({"checks": DEFAULT_CHECKS}), "built-in checks", None, None
        try:
            found = _parse_checks(pack("checks", None))
        except ToolFail:
            found = []
        if found:
            return found, "checks pack 'default'", None, None
        return _parse_checks({"checks": DEFAULT_CHECKS}), "built-in checks", "checks.default.json has no usable checks: built-in checks used", None
    found = _parse_checks(pack("checks", ref))
    if not found:
        raise ToolFail(
            "checks pack has no usable checks",
            hint="Expected {'checks': [{'name': 'ping meters', 'minutes': 1, 'sensitivity': 0.9, 'specificity': 0.95}]}.",
        )
    return found, f"checks pack '{_label(ref)}'", None, None


def _find(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    lower = {str(c).strip().lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _tidy(s: pd.Series, lower: bool) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        num = pd.to_numeric(s, errors="coerce")
        out = num.astype("string")
        whole = ((num % 1 == 0) & (num.abs() < 2**53)).fillna(False).to_numpy(dtype=bool)
        if whole.any():
            out = out.mask(whole, num.where(whole).astype("Int64").astype("string"))
    else:
        out = s.astype("string").str.strip()
        if pd.api.types.infer_dtype(s, skipna=True) not in ("string", "empty"):
            out = out.str.replace(r"^(-?\d+)\.0$", r"\1", regex=True)
        if lower:
            out = out.str.lower()
    return out.mask(out == "").reset_index(drop=True)


def _keys(s: pd.Series, lower: bool = False) -> pd.Series:
    """Identifiers as stripped strings (missing and '' become NA); integral numbers lose '.0' so 12.0 matches '12'.

    The string work runs once per distinct value, not once per row: a table of 500,000 evidence rows has far
    fewer distinct ids, sources and labels than rows.
    """
    try:
        codes, distinct = pd.factorize(s)
    except TypeError:
        return _tidy(s, lower)
    return _tidy(pd.Series(distinct), lower).reindex(codes).reset_index(drop=True)


def _missing(n: int) -> pd.Series:
    return pd.Series(pd.NA, index=range(n), dtype="string")


def _floats(df: pd.DataFrame, col: str | None) -> np.ndarray:
    if col is None:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _times(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """A time column as epoch seconds, NaN where missing; a column that is not a time at all reads as all NaN."""
    if col is None:
        return np.full(len(df), np.nan)
    try:
        return np.asarray(seconds(df[col].reset_index(drop=True)), dtype=np.float64)
    except (ToolFail, TypeError, ValueError, OverflowError):
        return np.full(len(df), np.nan)


def _lookup(keys: pd.Series, table: dict[str, Any]) -> np.ndarray:
    """Dictionary lookup per row as float64, NaN where the key is missing or not in the table."""
    out = np.full(len(keys), np.nan)
    if not table:
        return out
    codes, distinct = pd.factorize(keys)
    found = pd.to_numeric(pd.Series([table.get(k) for k in distinct], dtype=object), errors="coerce")
    values = found.to_numpy(dtype=np.float64, na_value=np.nan)
    known = codes >= 0
    out[known] = values[codes[known]]
    return out


def _stance(s: pd.Series) -> tuple[np.ndarray, np.ndarray, str | None]:
    """Stance as +1 / -1 / 0 (NaN where missing or not recognised), which values were not recognised, and one of them."""
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        return np.sign(_floats(s.to_frame("s"), "s")), np.zeros(len(s), dtype=bool), None
    key = _keys(s, lower=True)
    val = _lookup(key, _STANCE)
    odd = key.notna().to_numpy(dtype=bool) & np.isnan(val)
    return val, odd, (str(key[odd].iloc[0]) if odd.any() else None)


def _per_claim(state: np.ndarray, keys: pd.Series, unknown_over_false: bool = False) -> pd.Series:
    """The most serious state per claim id among a table's rows: 1 beats 0 beats -1 (true > false > unknown).

    With `unknown_over_false` (life safety) an unknown row beats a false one (true > unknown > false): two rows
    of one claim that disagree on whether a person may be in danger leave it unknown, never known safe.
    """
    with_id = keys.notna().to_numpy(dtype=bool)
    state = np.asarray(state)[with_id]
    groups = keys[with_id].to_numpy(dtype=object)
    if not unknown_over_false:
        return pd.Series(state).groupby(groups).max()
    rank = pd.Series(np.where(state == 1, 2, np.where(state == -1, 1, 0))).groupby(groups).max()
    return rank.map({2: 1, 1: -1, 0: 0}).astype(state.dtype)


def _seen(n_claims: int, codes: np.ndarray, rows: np.ndarray, state: np.ndarray) -> np.ndarray:
    """Per claim, the most serious state the selected evidence rows carry (-1 when none)."""
    out = np.full(n_claims, -1, dtype=np.int8)
    np.maximum.at(out, codes[rows], state[rows])
    return out


def _any(n_claims: int, codes: np.ndarray, rows: np.ndarray) -> np.ndarray:
    out = np.zeros(n_claims, dtype=bool)
    out[codes[rows]] = True
    return out


def _reliability_table(ref: Any) -> tuple[dict[str, float], dict[str, float], dict[str, str], int]:
    """From a RELIABILITY table: reliability by source id, by source type, the type each source belongs to,
    and how many rows were skipped because their reliability is not a number between 0 and 1."""
    df = resolve(ref, what="reliability")
    value_col = _find(df, ("reliability",))
    found = roles(df)
    source_col = _find(df, ("source",)) or found.source
    type_col = _find(df, ("source_type",)) or found.source_type
    if value_col is None or (source_col is None and type_col is None):
        raise ToolFail(
            "reliability needs a reliability column and a source or source_type column",
            hint=f"Pass the table saved by score_sources (source, source_type, reliability). Columns found: {list(map(str, df.columns))[:20]}",
        )
    value = pd.to_numeric(df[value_col], errors="coerce").reset_index(drop=True)
    good = value.between(0, 1).to_numpy(dtype=bool)
    source = _keys(df[source_col]) if source_col else _missing(len(df))
    kind = _keys(df[type_col], lower=True) if type_col else _missing(len(df))
    has_source = source.notna().to_numpy(dtype=bool)
    level_col = _find(df, ("level",))
    by_level = (_keys(df[level_col], lower=True) == "type").fillna(False).to_numpy(dtype=bool) if level_col else ~has_source
    type_key = kind.where(kind.notna(), _keys(df[source_col], lower=True)) if source_col else kind
    named = good & has_source & ~by_level
    typed = good & by_level & type_key.notna().to_numpy(dtype=bool)
    by_source = dict(zip(source[named].tolist(), value[named].tolist()))
    by_type = dict(zip(type_key[typed].tolist(), value[typed].tolist()))
    if not level_col:
        by_type = {**{str(k).lower(): v for k, v in by_source.items()}, **by_type}
    both = named & kind.notna().to_numpy(dtype=bool)
    type_of = dict(zip(source[both].tolist(), kind[both].tolist()))
    return by_source, by_type, type_of, int((~good).sum())


def _one_row_per_claim(
    claim_table: pd.DataFrame, id_col: str, keys: pd.Series, text_col: str | None, warnings: list[str],
) -> np.ndarray:
    """Which claims rows to score: one per claim_id.

    A claim_id given to rows that say different things (another text or claim type) is refused, as assess_stance
    refuses it: evidence is keyed by claim_id, so it could not tell which claim a row is about. Rows that repeat
    the same claim are one claim; the row kept is the most serious (life safety, then unknown, then not), so a
    life-safety row is never the one dropped. A row with no claim_id is refused too, as assess_stance refuses it,
    so a person in danger is never left out of an ok result and named only in a warning.
    """
    named = keys.notna().to_numpy(dtype=bool)
    good = named.copy()
    if not named.all():
        unnamed = claim_table.loc[~named].reset_index(drop=True)
        ls_state = safety.life_safety(unnamed, text_col=text_col if text_col in unnamed.columns else None).state
        n_life, n_unknown = int((ls_state == 1).sum()), int((ls_state == -1).sum())
        at_risk = ", ".join(t for t in (f"{n_life:,} life safety" if n_life else "", f"{n_unknown:,} of unknown life-safety status" if n_unknown else "") if t)
        rows = np.flatnonzero(~named)[:5].tolist()
        raise ToolFail(
            f"claims has {_count(int((~named).sum()), 'row')} with an empty claim_id (row numbers from 0: {rows}"
            + (f"; {at_risk}" if at_risk else "") + ")",
            hint="Give every claims row a unique claim_id (evidence is keyed by it; a row without one cannot be scored), "
            "or remove those rows if they are not claims.",
        )
    repeated = named & keys.duplicated(keep=False).to_numpy(dtype=bool)
    if not repeated.any():
        return good
    fp = claim_fingerprint(claim_table, id_col).to_numpy(dtype=object)
    spread = pd.Series(fp[repeated]).groupby(keys[repeated].to_numpy(dtype=object)).nunique()
    differ = sorted(str(k) for k in spread.index[spread.to_numpy() > 1])
    if differ:
        raise ToolFail(
            f"claims has {len(differ)} claim_id values given to different claims ({', '.join(repr(k) for k in differ[:5])})",
            hint="Give each claim a unique claim_id (evidence is keyed by it), or remove the duplicates with query_data. "
            "For a table of reports per claim (cluster_reports' members), pass the claims table itself.",
        )
    state = safety.life_safety(claim_table, text_col=text_col).state
    rank = np.where(state == 1, 0, np.where(state == -1, 1, 2))
    said = np.zeros(len(keys), dtype=bool)
    for col in (c for c in safety.FLAG_COLUMNS if c in claim_table.columns):
        said |= safety.flag_state(claim_table[col])[0] == 1
    order = pd.DataFrame({"k": keys.to_numpy(dtype=object), "r": rank, "s": ~said, "i": np.arange(len(keys))})[named]
    kept = order.sort_values(["r", "s", "i"], kind="stable").drop_duplicates("k")["i"].to_numpy()
    good = np.zeros(len(keys), dtype=bool)
    good[kept] = True
    dropped = repeated & ~good
    warnings.append(
        f"{int(dropped.sum())} claims rows skipped: claim_id repeated with the same claim {_ids(keys[dropped].tolist())}; "
        "one row kept per claim (the life-safety one where any is)"
    )
    return good


def _current_fingerprints(
    claim_table: pd.DataFrame, id_col: str, keys: pd.Series, good: np.ndarray, pol: _Policy,
) -> tuple[dict[str, set[str]] | None, str | None]:
    """What each claim says now, as the set of claim_fp values an evidence row may carry to still be current,
    plus an assumption line when the check is skipped or loosened.

    The fingerprint hashes the claim's type and text. A claims table without a text column cannot be
    fingerprinted: no row is called stale (a minimal table such as [{claim_id, life_safety}] must not throw
    away every evidence row). Without a type column any claim type is accepted with the current text.
    """
    has_text = "text" in claim_table.columns or roles(claim_table).text not in (None, id_col)
    if not has_text:
        return None, "claim_fp not checked: claims has no text column to fingerprint"
    has_type = any(c in claim_table.columns for c in ("claim_type", "sig_claim_type"))
    tables = [claim_table]
    note = None
    if not has_type:
        kinds = {t.strip() for t in CLAIMS["claim_type"].split("|")} | set(pol.claim_priors) | {""}
        tables = [claim_table.assign(claim_type=k) for k in sorted(kinds)]
        note = "claim_fp checked on text only: claims has no claim_type column"
    sets: list[set[str]] = [set() for _ in range(len(claim_table))]
    for frame in tables:
        for i, f in enumerate(claim_fingerprint(frame, id_col).tolist()):
            sets[i].add(str(f))
    kept = np.flatnonzero(good)
    return {keys.iloc[i]: sets[i] for i in kept.tolist()}, note


def _applies(
    checks: list[dict[str, Any]], claim_type: pd.Series, hazard: pd.Series, located: np.ndarray,
    layer_seen: dict[str, np.ndarray],
) -> np.ndarray:
    """[claims, checks]: which checks suit which claim.

    A check applies when (a) it names no claim_types, or the claim's type is known and listed; (b) it names no
    hazards, or the claim's hazard is listed; (c) the claim has no evidence yet from the check's layer; (d) a
    claim with no asset_id and no coordinates is never offered a meters or SCADA check.
    """
    n = len(located)
    cols = []
    for c in checks:
        col = np.ones(n, dtype=bool)
        if c["claim_types"] is not None:
            col &= claim_type.isin(list(c["claim_types"])).fillna(False).to_numpy(dtype=bool)
        if c["hazards"] is not None:
            col &= hazard.isin(list(c["hazards"])).fillna(False).to_numpy(dtype=bool)
        if c["layer"] is not None:
            col &= ~layer_seen.get(c["layer"], np.zeros(n, dtype=bool))
            if c["layer"] in LOCATED_LAYERS:
                col &= located
        cols.append(col)
    return np.column_stack(cols) if cols else np.zeros((n, 0), dtype=bool)


def _entropy(p: torch.Tensor) -> torch.Tensor:
    """Binary entropy in nats; 0 at p = 0 and p = 1."""
    p = p.clamp(0.0, 1.0)
    return -(torch.xlogy(p, p) + torch.xlogy(1.0 - p, 1.0 - p))


def _witnesses(unit: torch.Tensor, o_idx: torch.Tensor, n_origin: int) -> torch.Tensor:
    """Witness group per row: rows sharing (unit, origin) are one witness; a row with no origin is its own."""
    n = int(unit.numel())
    dev = unit.device
    own = torch.arange(n, device=dev) + n_origin
    key = unit * (n_origin + n) + torch.where(o_idx < 0, own, o_idx)
    return torch.unique(key, return_inverse=True)[1]


def _fuse(
    *,
    claim: np.ndarray,
    hyp: np.ndarray,
    origin: np.ndarray,
    kind: np.ndarray,
    stance: np.ndarray,
    lr: np.ndarray,
    rel_source: np.ndarray,
    rel_type: np.ndarray,
    conf: np.ndarray,
    time_s: np.ndarray,
    as_of_s: float | None,
    prior: np.ndarray,
    life: np.ndarray,
    public: np.ndarray,
    held: np.ndarray,
    contrary: np.ndarray,
    number: np.ndarray,
    miscount: np.ndarray,
    scope: np.ndarray,
    n_hyp: int,
    checks: list[dict[str, Any]],
    applies: np.ndarray | None,
    pol: _Policy,
    decay: bool,
) -> dict[str, Any]:
    dev = device.get()
    f64 = device.F64
    n_claims, n_types = len(prior), len(pol.names)
    c_idx = device.tensor(claim, dtype=None)
    h_idx = device.tensor(hyp, dtype=None)
    o_idx = device.tensor(origin, dtype=None)
    k_idx = device.tensor(kind, dtype=None)
    stated, ratio, weight, t = (device.tensor(a) for a in (stance, lr, conf, time_s))
    auth = device.tensor(pol.authoritative, dtype=None)
    by_source, by_kind = device.tensor(rel_source), device.tensor(rel_type)
    r = torch.where(~torch.isnan(by_source), by_source, torch.where(~torch.isnan(by_kind), by_kind, device.tensor(pol.reliability)[k_idx]))
    r = r.clamp(pol.floor, R_HI)
    clipped = int((((weight < 0) | (weight > 1)) & torch.isnan(ratio)).sum())
    weight = torch.nan_to_num(weight, nan=1.0).clamp(0.0, 1.0)
    timed = torch.isfinite(t)
    ref_s = as_of_s if as_of_s is not None else (float(t[timed].max()) if bool(timed.any()) else None)

    step = n_hyp + 1
    named = torch.zeros(n_claims, dtype=torch.bool, device=dev)
    named[c_idx[h_idx > 0]] = True
    keep = ~(named[c_idx] & (h_idx == 0))
    general = int((~keep).sum())
    if general:
        c_idx, h_idx, o_idx, k_idx = c_idx[keep], h_idx[keep], o_idx[keep], k_idx[keep]
        stated, ratio, r, weight, t = stated[keep], ratio[keep], r[keep], weight[keep], t[keep]
    n = int(c_idx.numel())
    row_key = c_idx * step + h_idx
    plain = torch.nonzero(~named).squeeze(1) * step
    unit_key, inverse = torch.unique(torch.cat([row_key, plain]), return_inverse=True)
    unit = inverse[:n]
    n_units = int(unit_key.numel())
    unit_claim = torch.div(unit_key, step, rounding_mode="floor")
    used = torch.bincount(unit, minlength=n_units)
    n_origin = int(o_idx.max()) + 1 if n else 0
    n_considered = n

    superseded = 0
    if n:
        group = _witnesses(unit, o_idx, n_origin)
        n_groups = int(group.max()) + 1
        sided = torch.isnan(ratio) & (torch.nan_to_num(stated, nan=0.0) != 0)
        dated = sided & torch.isfinite(t)
        newest = torch.full((n_groups,), -math.inf, dtype=f64, device=dev).scatter_reduce(
            0, group, torch.where(dated, t, torch.full_like(t, -math.inf)), "amax"
        )[group]
        old = sided & torch.isfinite(newest) & ~(dated & (t == newest))
        superseded = int(old.sum())
        if superseded:
            stay = ~old
            c_idx, h_idx, o_idx, k_idx, unit = c_idx[stay], h_idx[stay], o_idx[stay], k_idx[stay], unit[stay]
            stated, ratio, r, weight, t = stated[stay], ratio[stay], r[stay], weight[stay], t[stay]
            n = int(c_idx.numel())

    has_lr = ~torch.isnan(ratio)
    log_lr = torch.log(torch.where(has_lr, ratio, torch.ones_like(ratio)))
    stated = torch.nan_to_num(stated, nan=0.0)
    direction = torch.where(has_lr, torch.sign(log_lr), stated)
    contradict = int((has_lr & (stated * log_lr < 0)).sum())
    contrib = torch.where(has_lr, log_lr, stated * torch.logit(r) * weight)
    takes_side = ~has_lr & (stated != 0)
    quiet = takes_side & (r == 0.5)
    n_quiet = int(quiet.sum())
    quiet_kind = int(torch.bincount(k_idx[quiet], minlength=n_types).argmax()) if n_quiet else -1
    flipped = int((takes_side & (r < 0.5)).sum())
    weight_before = torch.zeros(n_claims, dtype=f64, device=dev).index_add_(0, c_idx, contrib.abs())
    decaying = bool(decay and ref_s is not None)
    if decaying:
        age_min = torch.nan_to_num(((ref_s - t) / 60.0).clamp(min=0.0), nan=0.0)
        contrib = contrib * torch.pow(0.5, age_min / device.tensor(pol.half_life)[k_idx])
    weight_after = torch.zeros(n_claims, dtype=f64, device=dev).index_add_(0, c_idx, contrib.abs())
    total_before = float(weight_before.sum())
    lost = 1.0 - float(weight_after.sum()) / total_before if decaying and total_before > 0 else 0.0

    group = _witnesses(unit, o_idx, n_origin) if n else torch.zeros(0, dtype=torch.long, device=dev)
    n_groups = int(group.max()) + 1 if n else 0
    most = torch.full((n_groups,), -math.inf, dtype=f64, device=dev).scatter_reduce(0, group, contrib, "amax")
    least = torch.full((n_groups,), math.inf, dtype=f64, device=dev).scatter_reduce(0, group, contrib, "amin")
    up, down = most.clamp(min=0.0), least.clamp(max=0.0)
    strongest = torch.where(up > -down, up, torch.where(-down > up, down, torch.zeros_like(up)))
    winner = contrib == strongest[group]
    group_kind = torch.full((n_groups,), n_types, dtype=torch.long, device=dev).scatter_reduce(
        0, group, torch.where(winner, k_idx, n_types), "amin"
    )
    group_unit = torch.zeros(n_groups, dtype=torch.long, device=dev).scatter_(0, group, unit)
    group_active = torch.zeros(n_groups, dtype=f64, device=dev).scatter_reduce(0, group, (direction != 0).to(f64), "amax")
    group_reversed = torch.zeros(n_groups, dtype=f64, device=dev).scatter_reduce(
        0, group, (winner & (direction * contrib < 0)).to(f64), "amax"
    )

    limit = math.log(pol.cap_lr)
    cell = group_unit * (n_types + 1) + group_kind
    raw = torch.zeros(n_units * (n_types + 1), dtype=f64, device=dev)
    raw = raw.index_add_(0, cell, strongest).view(n_units, n_types + 1)[:, :n_types]
    backwards = torch.zeros(n_units * (n_types + 1), dtype=f64, device=dev)
    backwards = backwards.index_add_(0, cell, strongest * group_reversed).view(n_units, n_types + 1)[:, :n_types]
    as_said = raw - backwards
    distrusted = backwards.abs() > as_said.abs()
    by_type = torch.where(auth[None, :], raw, raw.clamp(-limit, limit))
    clamped = by_type != raw
    evidence = by_type.sum(1)
    independent = torch.zeros(n_units, dtype=f64, device=dev).index_add_(0, group_unit, group_active)
    material = math.log(pol.authoritative_lr) - EPS
    supports = ((by_type >= material) & (as_said >= material) & auth[None, :]).any(1)
    refutes = ((by_type <= -material) & (as_said <= -material) & auth[None, :]).any(1)
    leans_auth = ((by_type > EPS) & (as_said > EPS) & auth[None, :]).any(1)
    trusted = torch.cat([auth, torch.zeros(1, dtype=torch.bool, device=dev)])[group_kind] & (group_reversed == 0)
    for_it = torch.zeros(n_units, dtype=f64, device=dev).index_add_(0, group_unit, (trusted & (strongest >= material)).to(f64)) > 0
    against = torch.zeros(n_units, dtype=f64, device=dev).index_add_(0, group_unit, (trusted & (strongest <= -material)).to(f64)) > 0
    has_auth = torch.zeros(n_units, dtype=f64, device=dev).index_add_(0, unit, (auth[k_idx] & (direction != 0)).to(f64)) > 0
    decidable = (independent >= pol.min_independent) | has_auth
    pack_rel = torch.cat([device.tensor(pol.reliability), torch.zeros(1, dtype=f64, device=dev)])[group_kind]
    trusted_kind = (group_kind < n_types) & (pack_rel > pol.floor + EPS) & (group_reversed == 0)
    crowd = torch.zeros(n_units, dtype=f64, device=dev).index_add_(0, group_unit, (trusted_kind & (strongest > EPS)).to(f64))
    crowd_ok = leans_auth | (crowd >= pol.min_independent)

    score = torch.logit(device.tensor(prior))[unit_claim] + evidence
    if n_hyp:
        top_score = torch.zeros(n_claims, dtype=f64, device=dev).scatter_reduce(0, unit_claim, score, "amax")
        scaled = torch.exp(score - top_score[unit_claim])
        norm = torch.exp(-top_score).index_add_(0, unit_claim, scaled)
        share = scaled / norm[unit_claim]
        none = torch.exp(-top_score) / norm
    else:
        share = torch.sigmoid(score)
        none = 1.0 - share
    p = torch.zeros(n_claims, dtype=f64, device=dev).scatter_reduce(0, unit_claim, share, "amax")
    position = torch.arange(n_units, device=dev)
    lead = torch.full((n_claims,), n_units, dtype=torch.long, device=dev).scatter_reduce(
        0, unit_claim, torch.where(share == p[unit_claim], position, n_units), "amin"
    )
    p_any = torch.zeros(n_claims, dtype=f64, device=dev).index_add_(0, unit_claim, share).clamp(max=1.0)
    all_refuted = torch.ones(n_claims, dtype=f64, device=dev).scatter_reduce(
        0, unit_claim, (refutes & decidable).to(f64), "amin"
    ) > 0
    max_evidence = torch.full((n_claims,), -math.inf, dtype=f64, device=dev).scatter_reduce(0, unit_claim, evidence, "amax")
    n_used = torch.zeros(n_claims, dtype=torch.long, device=dev).index_add_(0, unit_claim, used)

    held_t = device.tensor(held, dtype=None).to(torch.bool)
    number_t = device.tensor(number, dtype=None).to(torch.bool)
    miscount_t = device.tensor(miscount, dtype=None).to(torch.bool)
    scope_t = device.tensor(scope, dtype=None).to(torch.bool)
    over, under = p >= pol.auto_confirm - EPS, p_any <= pol.auto_dismiss + EPS
    confirmable = over & supports[lead] & decidable[lead]
    confirmed = confirmable & ~held_t & ~number_t & ~miscount_t & ~scope_t
    refuted = under & all_refuted & ~confirmable
    net = max(pol.min_net, 2 * EPS)
    leaning = ~confirmed & ~refuted & ~held_t & ~miscount_t & (p >= pol.probable - EPS) & (evidence[lead] >= net - EPS)
    probable = leaning & crowd_ok[lead]
    crowd_only = leaning & ~crowd_ok[lead]
    unlikely = ~confirmed & ~refuted & ~leaning & (p_any <= pol.unlikely + EPS) & (max_evidence <= -net + EPS)
    verdict = torch.full((n_claims,), VERDICTS.index("unverified"), dtype=torch.long, device=dev)
    for name, mask in (("probable", probable), ("unlikely", unlikely), ("confirmed", confirmed), ("refuted", refuted)):
        verdict[mask] = VERDICTS.index(name)
    safety_t = device.tensor(life, dtype=None)
    public_t = device.tensor(public, dtype=None)
    hold = refuted & (safety_t == 1)
    unknown = refuted & (safety_t < 0)
    public_hold = refuted & (safety_t == 0) & (public_t == 1)
    action = torch.full((n_claims,), ACTIONS.index("human_review"), dtype=torch.long, device=dev)
    action[confirmed] = ACTIONS.index("auto_confirm")
    action[refuted & (safety_t == 0) & ~public_hold & ~held_t] = ACTIONS.index("auto_dismiss")
    review = action == ACTIONS.index("human_review")
    contrary_t = device.tensor(contrary, dtype=None).to(torch.bool)
    conflict = for_it[lead] & (against[lead] | contrary_t)
    needs_auth = (over & ~confirmable) | (under & ~refuted)
    weightless = (weight_before == 0) & ~held_t
    stale = (weight_before > 0) & (weight_after < STALE_SHARE * weight_before)
    marks = (
        hold, unknown, (safety_t == 1) & ~hold, conflict, needs_auth, clamped[lead].any(1), stale, weightless,
        crowd_only, public_hold, held_t, number_t, miscount_t, scope_t & confirmable,
    )
    bits = sum(mask.to(torch.long) << bit for bit, mask in enumerate(marks))

    lead_types = by_type[lead]
    ranked = torch.sort(torch.round(lead_types.abs(), decimals=9), dim=1, descending=True, stable=True).indices[:, :3]

    best = torch.full_like(action, -1)
    if checks:
        minutes, se, sp = (device.tensor([c[k] for c in checks]) for k in ("minutes", "sensitivity", "specificity"))
        pc = p[:, None]
        positive = pc * se + (1.0 - pc) * (1.0 - sp)
        negative = 1.0 - positive
        after_pos = torch.where(positive > 0, pc * se / positive, pc)
        after_neg = torch.where(negative > 0, pc * (1.0 - se) / negative, pc)
        gain = (_entropy(pc) - positive * _entropy(after_pos) - negative * _entropy(after_neg)).clamp(min=0.0)
        rate = torch.round(gain / minutes, decimals=12)
        if applies is not None:
            rate = torch.where(device.tensor(applies, dtype=None), rate, torch.full_like(rate, -1.0))
        best = torch.where(review & (rate.max(1).values > 0), rate.argmax(1), best)

    tier = torch.full((n_claims,), 7, dtype=torch.long, device=dev)
    tier[action == ACTIONS.index("auto_confirm")] = 6
    tier[review] = 5
    tier[review & conflict] = 4
    tier[unknown | public_hold] = 3
    tier[(action == ACTIONS.index("auto_confirm")) & (safety_t == 1)] = 2
    tier[review & (safety_t == 1)] = 1
    tier[hold] = 0
    order = torch.sort(tier.to(f64) + torch.round((p - 0.5).abs(), decimals=9), stable=True).indices

    out = {
        "p": p, "none": none if n_hyp else None, "verdict": verdict, "action": action, "bits": bits,
        "n_independent": independent[lead], "n_evidence": n_used, "evidence": evidence[lead], "check": best,
        "order": order, "driver_kind": ranked, "driver_value": lead_types.gather(1, ranked),
        "driver_capped": clamped[lead].gather(1, ranked), "driver_distrusted": distrusted[lead].gather(1, ranked),
        "lead": lead,
        "unit_claim": unit_claim if n_hyp else None, "unit_hyp": unit_key % step if n_hyp else None,
        "share": share if n_hyp else None,
    }
    out = {k: (device.numpy(v) if v is not None else None) for k, v in out.items()}
    out.update(
        general=general, contradict=contradict, clipped=clipped, rows=n_considered, ref_s=ref_s, lost=lost, n_quiet=n_quiet,
        quiet_kind=quiet_kind, flipped=flipped, superseded=superseded,
    )
    return out


def _show(p: float) -> float:
    """A score for display: three significant digits, never printed as a flat 0 or 1 (clipped to 0.001-0.999;
    the handle holds the exact value, and the assumptions say so)."""
    return float(min(max(sig(p, 3) or 0.0, 0.001), 0.999))


def _minutes(m: float) -> str:
    return f"{m:g}"


def _when(seconds_since_epoch: float) -> str:
    try:
        return iso(pd.Timestamp(seconds_since_epoch, unit="s", tz="UTC")) or f"t={seconds_since_epoch:g} s"
    except (ValueError, OverflowError):
        return f"t={seconds_since_epoch:g} s"


def _signed(v: float) -> str:
    """A log-odds contribution in two significant digits with its sign: +2.9, -0.12, +690. Never an exponent."""
    return f"{v:+.0f}" if abs(v) >= 99.5 else f"{v:+.2g}" if abs(v) >= 0.01 else f"{v:+.3f}"


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}" if n == 1 else f"{n:,} {noun}s"


def _ids(values: list[Any], k: int = 5) -> str:
    shown = sorted({str(v) for v in values})
    more = f", +{len(shown) - k} more" if len(shown) > k else ""
    return "[" + ", ".join(shown[:k]) + more + "]"


def _text_of(value: Any) -> str | None:
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return None
    s = snippet(value, TEXT_CHARS)
    return s or None


@tool
def verify_claims(
    evidence: Annotated[
        str | list[dict[str, Any]],
        Field(description='Evidence rows from crosscheck_reports or assess_stance: claim_id, source_type, stance (supports|refutes|neutral) or lr; optional source, confidence, time, origin.'),
    ],
    claims: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Claims: claim_type sets the prior, life_safety guards dismissal (none = no claim auto-dismissed); other columns are carried through.'),
    ] = None,
    reliability: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description="From score_sources. Default: the priors pack's source-type values; a type rated 0.5 or less (social) carries no weight."),
    ] = None,
    priors: Annotated[
        str | dict[str, Any] | None,
        Field(description="Priors pack (source_types, claim_priors, bands) merged over default; 'replace': true replaces it."),
    ] = None,
    prior: Annotated[
        float | None,
        Field(description='One prior for every claim, replacing the claim_type prior.', gt=0, lt=1),
    ] = None,
    checks: Annotated[
        str | dict[str, Any] | None,
        Field(description="Checks pack next_check picks from. Default: the claims' lexicon pack, else default."),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Replay: use only evidence and claims known by then; evidence age is measured from it. Default: the newest evidence time.'),
    ] = None,
    decay: Annotated[
        bool | None,
        Field(description="Halve a row's weight every half_life_min of its source type (meters 15 min, crew 120), age counted from as_of. Default: on when as_of is given."),
    ] = None,
    authoritative: Annotated[
        list[str] | None,
        Field(description="Extra source types to treat as authoritative, e.g. ['pressure', 'lab']; one the priors pack lacks gets reliability 0.95, half-life 60."),
    ] = None,
    hypothesis_field: Annotated[
        str | None,
        Field(description='Evidence column naming which of several mutually exclusive hypotheses a row is about; adds hypotheses {name: p} per claim.'),
    ] = None,
    top_k: Annotated[
        int,
        Field(description='Claims to list: life-safety first, then those needing a person most.', ge=1, le=50),
    ] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the full verified table.')] = None,
) -> dict[str, Any]:
    """Verify claims by fusing all evidence rows about each into one evidence score, verdict and action band.

    Returns per claim p (an evidence score, not a calibrated probability), verdict
    (confirmed|probable|unverified|unlikely|refuted), action (auto_confirm|human_review|auto_dismiss), drivers,
    next_check and flags, plus counts and a handle. Life-safety claims are never auto-dismissed. Not for reading
    text (use assess_stance) or comparing reports with sensors (use crosscheck_reports).
    """
    if isinstance(authoritative, str):
        authoritative = [authoritative]
    pol = _policy(_ref(priors, "priors"), authoritative)
    if prior is not None and not (0.0 < float(prior) < 1.0):
        raise ToolFail(f"prior={prior} must be above 0 and below 1", hint="Example: prior=0.5")
    if not 1 <= int(top_k) <= 50:
        raise ToolFail(f"top_k={top_k} must be between 1 and 50", hint="Example: top_k=10. The full table is always in the handle.")
    checks_ref = _ref(checks, "checks")
    cutoff = parse_time(as_of, "as_of") if as_of else None
    decay_on = (cutoff is not None) if decay is None else bool(decay)
    warnings: list[str] = []

    ev = resolve(evidence, what="evidence")
    ev_lexicon = ev.attrs.get("lexicon") if isinstance(getattr(ev, "attrs", None), dict) else None
    columns = list(map(str, ev.columns))[:20]
    claim_col = _find(ev, _CLAIM_NAMES)
    if claim_col is None:
        raise ToolFail("evidence has no claim_id column", hint=f"{_EVIDENCE_HINT} Columns found: {columns}")
    stance_col, lr_col = _find(ev, ("stance",)), _find(ev, ("lr", "likelihood_ratio"))
    if stance_col is None and lr_col is None:
        raise ToolFail("evidence has neither a stance nor an lr column", hint=f"{_EVIDENCE_HINT} Columns found: {columns}")
    conf_col, origin_col = _find(ev, ("confidence",)), _find(ev, ("origin",))
    found = roles(ev)
    source_col = _find(ev, ("source",)) or (found.source if found.source not in (origin_col, claim_col) else None)
    type_col, time_col = found.source_type, found.time
    hyp_col = require(ev, hypothesis_field, "hypothesis_field") if hypothesis_field else None
    received = len(ev)
    known_col = arrival_column(ev, time_col)
    ev = cut_as_of(ev, as_of, time_col).reset_index(drop=True)
    later = received - len(ev)
    n_rows = len(ev)
    used = {
        k: v
        for k, v in {
            "claim": claim_col, "stance": stance_col, "lr": lr_col, "confidence": conf_col, "source": source_col,
            "source_type": type_col, "time": time_col, "origin": origin_col, "hypothesis": hyp_col,
        }.items()
        if v
    }

    claim_key = _keys(ev[claim_col])
    has_claim = claim_key.notna().to_numpy(dtype=bool)
    lr = _floats(ev, lr_col)
    has_lr = np.isfinite(lr) & (lr > 0)
    bad_lr = ~np.isnan(lr) & ~has_lr
    lr = np.where(has_lr, lr, np.nan)
    stance, odd_stance, odd_example = (
        _stance(ev[stance_col]) if stance_col else (np.full(n_rows, np.nan), np.zeros(n_rows, dtype=bool), None)
    )
    gate_col = _find(ev, ("gate",))
    gate_key = _keys(ev[gate_col], lower=True) if gate_col else _missing(n_rows)
    gated = (gate_key.notna() & ~gate_key.isin(list(_NO_GATE))).to_numpy(dtype=bool)
    sided_gate = gated & ~has_lr & (np.nan_to_num(stance, nan=0.0) != 0)
    if sided_gate.any():
        warnings.append(
            f"{int(sided_gate.sum()):,} evidence rows carry a gate (e.g. '{gate_key[sided_gate].iloc[0]}') but take a side: read as neutral"
        )
        stance = np.where(sided_gate, 0.0, stance)
    weightless = ~has_lr & np.isnan(stance)
    conf = _floats(ev, conf_col)

    by_source: dict[str, float] = {}
    by_type: dict[str, float] = {}
    type_of: dict[str, str] = {}
    if reliability is not None:
        by_source, by_type, type_of, bad_rows = _reliability_table(reliability)
        if bad_rows:
            warnings.append(f"{bad_rows:,} reliability rows skipped: reliability is not a number between 0 and 1")
    source_key = _keys(ev[source_col]) if source_col else _missing(n_rows)
    kind_key = _keys(ev[type_col], lower=True) if type_col else _missing(n_rows)
    type_index = {name: i for i, name in enumerate(pol.names)}
    if type_of:
        kind_key = kind_key.where(kind_key.notna(), source_key.map(type_of).astype("string"))
    layer = _keys(ev[source_col], lower=True) if source_col else _missing(n_rows)
    kind_key = kind_key.where(kind_key.notna(), layer.where(layer.isin(list(type_index))))
    kind = _lookup(kind_key, type_index)
    typed = kind_key.notna().to_numpy(dtype=bool)
    kind_known = ~np.isnan(kind)
    kind = np.where(np.isnan(kind), type_index["unknown"], kind).astype(np.int64)
    rel_source, rel_type = _lookup(source_key, by_source), _lookup(kind_key, by_type)
    time_s = np.asarray(seconds(ev[time_col]), dtype=np.float64) if time_col else np.full(n_rows, np.nan)
    origin = pd.factorize(_keys(ev[origin_col]))[0].astype(np.int64) if origin_col else np.full(n_rows, -1, dtype=np.int64)
    hyp, hyp_names = np.zeros(n_rows, dtype=np.int64), []
    if hyp_col:
        codes, names = pd.factorize(_keys(ev[hyp_col]), sort=True)
        hyp, hyp_names = codes.astype(np.int64) + 1, [str(v) for v in names]

    claim_table: pd.DataFrame | None = None
    claims_lexicon: str | None = None
    claim_ids = pd.Series([], dtype="string")
    originals: list[pd.Series] = []
    listed_life = np.empty(0, dtype=np.int8)
    listed_public = np.empty(0, dtype=np.int8)
    life_cols: list[str] = []
    ls_claims: safety.LifeSafety | None = None
    id_col = text_col = None
    current_fp: dict[str, set[str]] | None = None
    fp_notes: list[str] = []
    future_ids: set[str] = set()
    if claims is not None:
        claim_table = resolve(claims, what="claims")
        if isinstance(getattr(claim_table, "attrs", None), dict):
            claims_lexicon = claim_table.attrs.get("lexicon")
        id_col = _find(claim_table, _CLAIM_NAMES) or roles(claim_table).id
        if id_col is None:
            raise ToolFail(
                "claims has no claim_id column",
                hint=f"Claims rows need claim_id; claim_type and life_safety are used when present. Columns found: {list(map(str, claim_table.columns))[:20]}",
            )
        claim_table = claim_table.reset_index(drop=True)
        c_roles = roles(claim_table)
        text_col = c_roles.text if c_roles.text not in (None, id_col) else None
        keys = _keys(claim_table[id_col])
        good = _one_row_per_claim(claim_table, id_col, keys, text_col, warnings)
        if _find(ev, ("claim_fp",)):
            current_fp, fp_note = _current_fingerprints(claim_table, id_col, keys, good, pol)
            if fp_note:
                fp_notes.append(fp_note)
        if cutoff is not None:
            future = good & (arrival_seconds(claim_table, c_roles.time) > cutoff.timestamp())
            future_ids = set(keys[future].tolist())
            good = good & ~future
        scope = keys.isin(set(keys[good].tolist())).to_numpy(dtype=bool)
        in_scope = claim_table.loc[scope].reset_index(drop=True)
        ls_claims = safety.life_safety(in_scope, text_col=text_col)
        life_cols = [c for c in ls_claims.cols if not c.endswith("(danger words)")]
        most_serious = _per_claim(ls_claims.state, keys[scope].reset_index(drop=True), unknown_over_false=True)
        public_of = _per_claim(safety.public_health(in_scope), keys[scope].reset_index(drop=True))
        claim_table = claim_table.loc[good].reset_index(drop=True)
        claim_ids = keys[good].reset_index(drop=True)
        listed_life = claim_ids.map(most_serious).to_numpy(dtype=np.int8)
        listed_public = claim_ids.map(public_of).to_numpy(dtype=np.int8)
        originals.append(claim_table[id_col])
    n_listed = len(claim_ids)

    stale = np.zeros(n_rows, dtype=bool)
    if current_fp is not None:
        row_fp = _keys(ev[_find(ev, ("claim_fp",))])
        has_fp = row_fp.notna().to_numpy(dtype=bool)
        pairs = pd.DataFrame({"c": claim_key, "f": row_fp})
        codes_fp, distinct_fp = pd.factorize(pd.MultiIndex.from_frame(pairs.fillna("")))
        matches = np.array([f in current_fp.get(c, ()) for c, f in distinct_fp.tolist()], dtype=bool)
        differs = ~matches[codes_fp]
        stale = has_claim & has_fp & differs & ~claim_key.isin(list(future_ids)).to_numpy(dtype=bool)
    from_future = has_claim & claim_key.isin(list(future_ids)).to_numpy(dtype=bool) if future_ids else np.zeros(n_rows, dtype=bool)
    ignored = stale | from_future
    has_claim = has_claim & ~ignored
    usable = has_claim & ~bad_lr & ~weightless

    out_of_force = np.zeros(n_rows, dtype=bool)
    valid_from_col, valid_until_col = _find(ev, ("valid_from",)), _find(ev, ("valid_until",))
    in_force_at: float | None = None
    if valid_from_col or valid_until_col:
        dated = usable & np.isfinite(time_s)
        in_force_at = cutoff.timestamp() if cutoff is not None else (float(np.max(time_s[dated])) if dated.any() else None)
        if in_force_at is not None:
            with np.errstate(invalid="ignore"):
                out_of_force = usable & ((_times(ev, valid_until_col) <= in_force_at) | (_times(ev, valid_from_col) > in_force_at))
    usable = usable & ~out_of_force

    codes, unique_ids = pd.factorize(pd.concat([claim_ids, claim_key[has_claim]], ignore_index=True))
    n_claims = len(unique_ids)
    claim_code = np.full(n_rows, -1, dtype=np.int64)
    claim_code[has_claim] = codes[n_listed:]
    strangers = n_claims - n_listed if claims is not None else 0

    no_weight = has_claim & ~bad_lr & weightless
    skipped = {
        "no claim_id": int((~(has_claim | ignored)).sum()),
        "lr must be a finite number above 0": int((has_claim & bad_lr).sum()),
        f"stance is not supports|refutes|neutral (e.g. '{odd_example}')": int((no_weight & odd_stance).sum()),
        "no stance or lr": int((no_weight & ~odd_stance).sum()),
    }
    orphan = ~(has_claim | ignored)
    if orphan.any():
        lost = ev.loc[orphan].reset_index(drop=True)
        text_of = _find(lost, ("text", "claim_text")) or (found.text if found.text in lost.columns else None)
        ls_orphan = safety.life_safety(lost, text_col=text_of).state
        n_life, n_unknown = int((ls_orphan == 1).sum()), int((ls_orphan == -1).sum())
        if n_life and claims is None:
            rows = np.flatnonzero(orphan)[np.flatnonzero(ls_orphan == 1)[:5]].tolist()
            raise ToolFail(
                f"evidence has {_count(n_life, 'life-safety row')} with an empty claim_id (row numbers from 0: {rows})",
                hint="Give those evidence rows the claim_id of the claim they are about, or pass claims= with every claim "
                "(a row without a claim_id cannot be scored and would be missing from the result).",
            )
        if n_life:
            skipped[f"no claim_id ({n_life:,} life safety: give them the claim_id of the claim they are about and re-run)"] = skipped.pop("no claim_id")
        elif n_unknown and claims is None:
            skipped[f"no claim_id ({n_unknown:,} of unknown life-safety status: give them a claim_id to have them scored)"] = skipped.pop("no claim_id")
    warnings += [f"{count:,} evidence rows skipped: {why}" for why, count in skipped.items() if count]
    if later:
        warnings.append(f"{later:,} evidence rows were not yet known at as_of ({known_col}): not used")
    if future_ids:
        warnings.append(
            f"{len(future_ids):,} claims first reported after as_of left out ({int(from_future.sum()):,} evidence rows about them not used)"
        )
    if stale.any():
        warnings.append(
            f"{int(stale.sum()):,} evidence rows ignored: they were written for a different version of claim(s) "
            f"{_ids(claim_key[stale].tolist())}; re-run crosscheck_reports / assess_stance on the current claims"
        )
    if out_of_force.any():
        warnings.append(f"{int(out_of_force.sum()):,} evidence rows from statements no longer in force at {_when(in_force_at)}: not used")
    odd_type = usable & typed & ~kind_known
    if odd_type.any():
        example = str(kind_key[odd_type].iloc[0])
        warnings.append(
            f"{int(odd_type.sum()):,} evidence rows have a source_type not in the priors pack (e.g. '{example}'): treated as 'unknown' "
            f"(capped, never confirms); pass authoritative=['{example}'] if it is an instrument or lab you trust"
        )
    no_type = int((usable & ~typed & np.where(has_lr, lr != 1.0, stance != 0)).sum())
    if no_type:
        warnings.append(f"{no_type:,} evidence rows have no source_type: treated as 'unknown' (not authoritative, capped)")
    if strangers:
        warnings.append(f"{strangers:,} claim_ids in evidence are not in claims: scored with the default prior, life_safety unknown")

    if n_claims == 0:
        empty = pd.DataFrame({c: pd.Series(dtype=object) for c in VERIFIED_COLUMNS})
        if claim_table is not None:
            carried = [c for c in claim_table.columns if c != id_col and c not in empty.columns and c not in RESULT_COLUMNS]
            empty = pd.concat([empty, claim_table.iloc[0:0][carried].reset_index(drop=True)], axis=1)
        handle = save(
            empty, save_as=save_as, source=evidence, suffix="verified", kind="verified", roles_map={"id": "claim_id"},
            note="verify_claims: 0 claims", inherit=tuple(f for f in (claim_table,) if f is not None),
        )
        return ok(
            "0 claims: no usable evidence rows",
            handle=handle,
            total=0,
            claims=[],
            used=used,
            warnings=warnings or None,
            hint="Pass evidence rows with a claim_id and a stance or lr (or a later as_of), or pass claims= to list claims that have no evidence yet.",
        )

    default_prior = pol.claim_priors.get("other", 0.5)
    prior_of = np.full(n_claims, float(prior) if prior is not None else default_prior)
    claim_type = _missing(n_claims)
    hazard = _missing(n_claims)
    located = np.zeros(n_claims, dtype=bool)
    number = np.zeros(n_claims, dtype=bool)
    with_count = np.zeros(n_claims, dtype=bool)
    scope = np.zeros(n_claims, dtype=bool)
    if claim_table is not None:
        type_name = _find(claim_table, ("claim_type", "sig_claim_type"))
        if type_name:
            used["claim_type"] = type_name
            listed_type = _keys(claim_table[type_name], lower=True)
            claim_type = pd.concat([listed_type, _missing(n_claims - n_listed)], ignore_index=True)
            if prior is None:
                known = _lookup(listed_type, pol.claim_priors)
                prior_of[:n_listed] = np.where(np.isnan(known), default_prior, known)
                unlisted = int((listed_type.notna().to_numpy(dtype=bool) & np.isnan(known)).sum())
                if unlisted:
                    warnings.append(f"{unlisted:,} claims have a claim_type not in the priors pack: prior {default_prior:g} used")
        negated_col = _find(claim_table, ("negated",))
        if negated_col:
            denial = safety.flag_state(claim_table[negated_col])[0] == 1
            if denial.any():
                used["negated"] = negated_col
                if prior is None:
                    prior_of[:n_listed][denial] = pol.claim_priors.get("denial", 0.5)
        hazard_col = _find(claim_table, ("hazard", "sig_hazard"))
        if hazard_col:
            listed_hazard = _keys(claim_table[hazard_col], lower=True).str.replace(r"[\s-]+", "_", regex=True)
            hazard = pd.concat([listed_hazard, _missing(n_claims - n_listed)], ignore_index=True)
        asset_col = _find(claim_table, ("asset_id",))
        c_roles = roles(claim_table)
        here = np.zeros(n_listed, dtype=bool)
        if asset_col:
            here |= _keys(claim_table[asset_col]).notna().to_numpy(dtype=bool)
        if c_roles.lat and c_roles.lon:
            here |= np.isfinite(_floats(claim_table, c_roles.lat)) & np.isfinite(_floats(claim_table, c_roles.lon))
        located[:n_listed] = here
        if text_col:
            codes_t, texts_t = pd.factorize(claim_table[text_col].astype(object))
            counted = np.array([_states_count(t) for t in texts_t] + [False], dtype=bool)
            with_count[:n_listed] = counted[codes_t]
            wide = np.array([states_scope(t) for t in texts_t] + [False], dtype=bool)
            scope[:n_listed] = wide[codes_t]
    ls_ev = safety.life_safety(ev)
    ev_life = _seen(n_claims, claim_code, has_claim, ls_ev.state)
    life = np.full(n_claims, -1, dtype=np.int8)
    life[:n_listed] = listed_life
    if claim_table is not None:
        life[:n_listed] = np.maximum(life[:n_listed], ev_life[:n_listed])
        life[n_listed:] = np.where(ev_life[n_listed:] == 1, 1, -1)
    else:
        life = ev_life
    life_cols = life_cols + [c for c in ls_ev.cols if c not in life_cols]
    if life_cols:
        used["life_safety"] = life_cols[0] if len(life_cols) == 1 else life_cols
    for ls, where in ((ls_claims, ""), (ls_ev, "evidence: ")):
        note = safety.override_warning(ls) if ls is not None else None
        if note:
            warnings.append(where + note)
        if ls is not None and ls.unreadable:
            warnings.append(f"{where}{ls.unreadable:,} life_safety values are neither true nor false: read as life-safety")
    ev_public = _seen(n_claims, claim_code, has_claim, safety.public_health(ev))
    public = np.full(n_claims, -1, dtype=np.int8)
    public[:n_listed] = listed_public
    public = np.maximum(public, np.where(np.arange(n_claims) < n_listed, ev_public, np.where(ev_public == 1, 1, -1)).astype(np.int8))
    model_col = _find(ev, ("model_stance",))
    held = np.zeros(n_claims, dtype=bool)
    contrary = np.zeros(n_claims, dtype=bool)
    held_any = np.zeros(n_rows, dtype=bool)
    if gate_col:
        if model_col:
            held_any = ((gate_key == "held_life_safety") & (_keys(ev[model_col], lower=True) == "refutes")).fillna(False).to_numpy(dtype=bool)
        contrary_any = gate_key.isin(list(CONTRARY_GATES)).fillna(False).to_numpy(dtype=bool)
        weighty = pol.authoritative[kind] | has_lr | (kind_key == "media_check").fillna(False).to_numpy(dtype=bool)
        in_scope_rows = has_claim & ~out_of_force & weighty
        contrary = _any(n_claims, claim_code, in_scope_rows & contrary_any)
        held = _any(n_claims, claim_code, in_scope_rows & held_any) | contrary
    count_rows = ((layer == COUNT_LAYER) | (kind_key == COUNT_LAYER)).fillna(False).to_numpy(dtype=bool)
    if origin_col:
        count_rows |= (_keys(ev[origin_col], lower=True) == COUNT_LAYER).fillna(False).to_numpy(dtype=bool)
    count_rows &= has_claim & ~out_of_force
    status_col = _find(ev, ("status",))
    checked_rows = count_rows.copy()
    if status_col:
        checked_rows &= ~_keys(ev[status_col], lower=True).isin(["no_coverage", "stale"]).fillna(False).to_numpy(dtype=bool)
    if with_count.any():
        number = with_count & ~_any(n_claims, claim_code, checked_rows)
    against = (has_lr & (lr <= COUNT_AGAINST + EPS)) | held_any
    if status_col:
        against |= (_keys(ev[status_col], lower=True) == "contradicted").fillna(False).to_numpy(dtype=bool)
    miscount = _any(n_claims, claim_code, count_rows & against)

    lexicon, lexicon_on = (claims_lexicon, claims) if claims_lexicon else (ev_lexicon, evidence)
    if not lexicon and checks_ref is None:
        lexicon = _domain_from_hazards(pd.concat([hazard, claim_type], ignore_index=True))
        where = "the claims' hazard names (no lexicon recorded)"
    else:
        where = f"'{lexicon_on}'" if isinstance(lexicon_on, str) else "the input table"
    check_list, check_label, check_warning, check_note = _checks(checks_ref, lexicon, where)
    if check_warning:
        warnings.append(check_warning)
    covered = has_claim & ~out_of_force
    if status_col:
        covered &= (_keys(ev[status_col], lower=True) != "no_coverage").fillna(True).to_numpy(dtype=bool)
    layer_seen = {
        c["layer"]: _any(n_claims, claim_code, covered & (kind_key == c["layer"]).fillna(False).to_numpy(dtype=bool))
        for c in check_list if c["layer"]
    }
    applies = _applies(check_list, claim_type, hazard, located, layer_seen)
    typed_checks = [c["claim_types"] for c in check_list]
    no_check_types: list[str] = []
    if any(t is not None for t in typed_checks):
        for t in sorted(set(claim_type.fillna("(none)").tolist())):
            if all(ct is not None and t not in ct for ct in typed_checks):
                no_check_types.append(str(t))

    res = _fuse(
        claim=claim_code[usable], hyp=hyp[usable], origin=origin[usable], kind=kind[usable], stance=stance[usable],
        lr=lr[usable], rel_source=rel_source[usable], rel_type=rel_type[usable], conf=conf[usable],
        time_s=time_s[usable], as_of_s=cutoff.timestamp() if cutoff is not None else None, prior=prior_of,
        life=life, public=public, held=held, contrary=contrary, number=number, miscount=miscount, scope=scope, n_hyp=len(hyp_names), checks=check_list,
        applies=applies, pol=pol, decay=decay_on,
    )
    ref_s = res["ref_s"]
    if res["general"]:
        warnings.append(f"{res['general']:,} evidence rows name no hypothesis on claims whose other rows do: not used")
    if res["contradict"]:
        warnings.append(f"{res['contradict']:,} evidence rows have a stance that contradicts their lr: the lr was used")
    if res["clipped"]:
        warnings.append(f"{res['clipped']:,} confidence values outside 0-1 were clipped")
    if res["n_quiet"]:
        fix = "" if reliability is not None else ": pass reliability= from score_sources"
        warnings.append(
            f"{res['n_quiet']:,} stance rows carry no weight (source rated 0.5 or less, "
            f"mostly '{pol.names[res['quiet_kind']]}'){fix}"
        )
    if res["flipped"]:
        warnings.append(
            f"{res['flipped']:,} stance rows come from sources rated below 0.5 and count in reverse "
            f"(bands.reliability_floor={pol.floor:g})"
        )
    decaying = decay_on and ref_s is not None
    if decaying:
        weighty = np.where(has_lr, lr != 1.0, stance != 0)
        undated = int((usable & weighty & ~np.isfinite(time_s)).sum())
        if undated:
            warnings.append(f"{undated:,} evidence rows have no time: not decayed")

    type_names = np.asarray(pol.names, dtype=object)
    drivers = [
        [
            f"{type_names[k]} {'unreliable' if d else 'supports' if v > 0 else 'refutes'} ({_signed(v)}{' capped' if c else ''})"
            for k, v, c, d in zip(kinds, values, capped, distrusted)
            if abs(v) >= MIN_DRIVER
        ]
        for kinds, values, capped, distrusted in zip(
            res["driver_kind"].tolist(), res["driver_value"].tolist(), res["driver_capped"].tolist(), res["driver_distrusted"].tolist()
        )
    ]
    flag_sets: dict[int, list[str]] = {}
    flags = [list(flag_sets.setdefault(b, [name for bit, name in enumerate(FLAGS) if b >> bit & 1])) for b in res["bits"].tolist()]
    check_names = [f"{c['name']} ({_minutes(c['minutes'])} min)" for c in check_list]
    next_check = [check_names[i] if i >= 0 else None for i in res["check"].tolist()]
    originals.append(ev[claim_col].reset_index(drop=True)[has_claim])
    first_seen = np.unique(codes, return_index=True)[1]
    ids = pd.concat(originals, ignore_index=True).iloc[first_seen].reset_index(drop=True)
    if pd.api.types.is_float_dtype(ids) and bool((ids % 1 == 0).all()):
        ids = ids.astype("int64")

    table = pd.DataFrame({
        "claim_id": ids,
        "p": res["p"],
        "verdict": np.asarray(VERDICTS, dtype=object)[res["verdict"]],
        "action": np.asarray(ACTIONS, dtype=object)[res["action"]],
        "n_evidence": res["n_evidence"],
        "n_independent": res["n_independent"].astype(np.int64),
        "drivers": drivers,
        "next_check": next_check,
        "flags": flags,
        "prior": prior_of,
        "evidence_logodds": res["evidence"],
    })
    if hyp_names:
        lead_hyp = res["unit_hyp"][res["lead"]]
        table["hypothesis"] = [hyp_names[h - 1] if h else None for h in lead_hyp.tolist()]
        spread: list[dict[str, float]] = [{} for _ in range(n_claims)]
        ranked = np.lexsort((res["unit_hyp"], -res["share"], res["unit_claim"]))
        for c, h, s in zip(res["unit_claim"][ranked].tolist(), res["unit_hyp"][ranked].tolist(), res["share"][ranked].tolist()):
            if h:
                spread[c][hyp_names[h - 1]] = s
        for c, rest in enumerate(res["none"].tolist()):
            if spread[c]:
                spread[c][NONE] = rest
        table["hypotheses"] = [d or None for d in spread]
    claim_text: list[str | None] = [None] * n_claims
    if claim_table is not None:
        carried = [c for c in claim_table.columns if c != id_col and c not in table.columns and c not in RESULT_COLUMNS]
        table = pd.concat([table, claim_table[carried].reindex(range(n_claims))], axis=1)
        if text_col:
            claim_text[:n_listed] = [_text_of(v) for v in claim_table[text_col].tolist()]
    table = table.iloc[res["order"]].reset_index(drop=True)
    role_map = {"id": "claim_id"}
    if claim_table is not None:
        role_map.update({k: v for k, v in roles(claim_table).as_dict().items() if k != "id" and v in table.columns})
    handle = save(
        table, save_as=save_as, source=evidence, suffix="verified", kind="verified", roles_map=role_map,
        note=f"verify_claims: {n_claims} claims from {res['rows']} evidence rows",
        inherit=tuple(f for f in (claim_table,) if f is not None),
    )

    head, more = cap(list(range(n_claims)), top_k)
    listed = []
    for i, rec in zip(res["order"][head].tolist(), table.iloc[head].to_dict("records")):
        row: dict[str, Any] = {"claim_id": rec["claim_id"]}
        if claim_text[i]:
            row["text"] = claim_text[i]
        row.update({"p": _show(rec["p"]), "verdict": rec["verdict"], "action": rec["action"], "n_independent": int(rec["n_independent"])})
        if rec["drivers"]:
            row["drivers"] = list(rec["drivers"])
        if isinstance(rec["next_check"], str):
            row["next_check"] = rec["next_check"]
        if rec["flags"]:
            row["flags"] = list(rec["flags"])
        if hyp_names and isinstance(rec["hypotheses"], dict):
            row["hypothesis"] = rec["hypothesis"]
            ranked_h = list(rec["hypotheses"].items())
            row["hypotheses"] = {k: _show(v) for k, v in ranked_h[:-1][:4] + ranked_h[-1:]}
        listed.append(row)

    verdicts = {name: int((res["verdict"] == i).sum()) for i, name in enumerate(VERDICTS)}
    actions = {name: int((res["action"] == i).sum()) for i, name in enumerate(ACTIONS)}
    bit = {name: 1 << i for i, name in enumerate(FLAGS)}
    held_life = int(((res["bits"] & bit["LIFE_SAFETY_HOLD"]) > 0).sum())
    unknown_mask = (res["bits"] & bit["LIFE_SAFETY_UNKNOWN"]) > 0
    unknown = int(unknown_mask.sum())
    held_public = int(((res["bits"] & bit["PUBLIC_HEALTH_HOLD"]) > 0).sum())
    review = actions["human_review"]
    life_unknown = int((life == -1).sum())
    dismissed_life = int(((res["action"] == ACTIONS.index("auto_dismiss")) & (life != 0)).sum())
    summary = (
        f"{_count(n_claims, 'claim')}: {actions['auto_confirm']:,} auto-confirmed, {actions['auto_dismiss']:,} auto-dismissed, "
        f"{review:,} to human review ({pct(review / n_claims)}%); {dismissed_life} life-safety claims dismissed"
    )
    notes = (
        ([f"{held_life:,} life-safety"] if held_life else []) + ([f"{unknown:,} life_safety unknown"] if unknown else [])
        + ([f"{held_public:,} public-health"] if held_public else [])
    )
    note = f" (refuted but held: {', '.join(notes)})" if notes else ""
    noted_unknown = 0
    if len(summary) + len(note) <= 160:
        summary += note
        noted_unknown = unknown
    authoritative_rows = int((usable & pol.authoritative[kind]).sum())
    clauses: list[str] = []
    if decaying and res["lost"] >= 0.5:
        clauses.append(f"decay removed {pct(res['lost'], 0)}% of evidence weight")
    if not authoritative_rows:
        clauses.append("no authoritative evidence: nothing can be confirmed or dismissed")
    if life_unknown and life_unknown != noted_unknown:
        clauses.append(f"{life_unknown:,} life_safety unknown")
    fitted = fit_summary(summary, clauses)
    if not authoritative_rows and "no authoritative evidence" not in fitted:
        clauses = [("no authoritative evidence" if c.startswith("no authoritative") else c) for c in clauses]
        fitted = fit_summary(summary, clauses)
    summary = fitted

    hints = []
    if unknown:
        unknown_ids = set(table.loc[table["flags"].map(lambda f: "LIFE_SAFETY_UNKNOWN" in f), "claim_id"].astype(str))
        stranger_ids = {str(v) for v in unique_ids[n_listed:]} if claims is not None else set()
        held_strangers = len(unknown_ids & stranger_ids)
        flag_cols = [c for c in life_cols if c in safety.FLAG_COLUMNS]
        if not flag_cols:
            hints.append("Pass claims= with a life_safety column (true/false) to allow auto_dismiss.")
        elif held_strangers:
            hints.append(f"{strangers:,} claim_ids in evidence are not in claims: add them to claims= with life_safety to allow auto_dismiss.")
        else:
            hints.append(f"{unknown:,} refuted claims have an empty life_safety value: set true or false to allow auto_dismiss.")
    if decaying and res["lost"] >= 0.5:
        hints.append("Decay removed most of the evidence weight: decay=false weighs all of it.")
    if not authoritative_rows and usable.any():
        not_in_pack = sorted({str(v) for v in kind_key[usable & typed & ~kind_known].tolist()})
        seen_types = not_in_pack or sorted({pol.names[k] for k in kind[usable].tolist()})
        hints.append(
            f"No usable evidence row comes from an authoritative source type (seen: {', '.join(seen_types[:6])}): "
            f"pass authoritative=[...] for instrument or lab types you trust, or add crosscheck_reports / official evidence."
        )
    assumptions = [
        f"priors pack '{pol.label}': reliability and half-life per source type, bands {pol.auto_confirm:g}/{pol.auto_dismiss:g}",
        (f"prior {float(prior):g} for every claim" if prior is not None
         else f"prior by claim_type from the pack, {default_prior:g} when unknown"),
        "p is an evidence score, not a calibrated probability",
        "p is listed rounded to 3 significant digits and clipped to 0.001-0.999; the handle holds the exact value",
        f"one witness per origin: its newest statement; non-authoritative types capped at +-log({pol.cap_lr:g}); "
        f"confirmed/refuted need an authoritative type at {pol.authoritative_lr:g}x odds",
        f"probable/unlikely need net evidence of at least {pol.min_net:g} log-odds that way; with none the verdict is unverified whatever the prior",
        (f"age from {_when(ref_s)}; decay removed {pct(res['lost'], 0)}% of evidence weight"
         if decaying else "no decay applied"),
        f"next_check from {check_label}: skips checks whose layer is already in the claim's evidence and checks "
        "that do not fit its claim type or hazard",
    ]
    if pol.merged and "inline" in pol.label:
        assumptions.insert(1, "pack priors: inline values merged over default")
    if pol.added:
        assumptions.append(f"authoritative= added types {list(pol.added)} at reliability {EXTRA_RELIABILITY:g}, half-life {EXTRA_HALF_LIFE:g} min")
    if check_note:
        assumptions.append(check_note)
    assumptions += fp_notes
    if miscount.any():
        assumptions.append(
            f"{int(miscount.sum()):,} claims state a count that customer_count evidence contradicts: never confirmed or probable (NUMBER_CONTRADICTED)"
        )
    held_scope = int(sum(1 for b in res["bits"].tolist() if b >> FLAGS.index("SCOPE_UNCHECKED") & 1))
    if held_scope:
        assumptions.append(
            f"{held_scope:,} claims state an extent (the whole area, every pole, weeks out) that local evidence cannot confirm: "
            "kept in review, at most probable (SCOPE_UNCHECKED)"
        )
    if no_check_types:
        assumptions.append(f"no check in the pack applies to claim types {no_check_types[:6]}")
    if hyp_names:
        assumptions.append(f"hypotheses share a softmax with '{NONE}' at log-odds 0; p is the leading hypothesis")
    reliability_from = None
    stance_rows = usable & ~has_lr
    if reliability is not None and stance_rows.any():
        reliability_from = {
            "source": int((stance_rows & ~np.isnan(rel_source)).sum()),
            "source_type": int((stance_rows & np.isnan(rel_source) & ~np.isnan(rel_type)).sum()),
            "pack": int((stance_rows & np.isnan(rel_source) & np.isnan(rel_type)).sum()),
        }
        if not (reliability_from["source"] or reliability_from["source_type"]):
            warnings.append("reliability table matched no evidence row by source or source_type: pack priors used")
    result = ok(
        summary,
        handle=handle,
        total=n_claims,
        n_evidence=res["rows"],
        verdicts=verdicts,
        actions=actions,
        life_safety_unknown=life_unknown or None,
        claims=listed,
        more=more,
        used=used,
        reliability_from=reliability_from,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=" ".join(hints) or None,
    )
    if top_k <= 10:
        while len(listed) > 1 and len(dumps(result)) > DEFAULT_CHARS:
            listed.pop()
            result["more"] = result.get("more", 0) + 1
    return result
