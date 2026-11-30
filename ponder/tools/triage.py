"""triage: rank items for action by an explainable, policy-driven priority."""

from __future__ import annotations

import ast
import re
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import (
    ToolFail, arrival_column, arrival_seconds, cap, cut_as_of, device, ensure_id, expr, fit_summary, iso, merged, ok, pack, packs,
    parse_time, resolve, roles, safety, save, schema, seconds, sig, snippet, tool,
)

FACTORS = ("p", "customers", "n_sources", "urgency", "age")
FACTOR_COLUMNS = {
    "p": ("p", "score", "probability", "confidence"),
    "customers": ("customers", "customers_downstream", "customers_affected", "customers_out", "n_customers"),
    "n_sources": ("n_sources", "n_independent", "n_reports"),
    "urgency": ("sig_urgency", "urgency", "severity"),
}
FLAG_COLUMNS = ("life_safety", "sig_life_safety")
HAZARD_COLUMNS = ("hazard", "sig_hazard")
TYPE_COLUMNS = ("claim_type", "sig_claim_type")
NO_HAZARD = ("none", "unknown", "nan", "null", "n/a", "na")
NOT_A_HAZARD = frozenset(("hazard", "damage", "restored", "etr", "price", "shutdown", "other"))
TIME_NAMES = ("received_time", "time", "timestamp", "datetime", "date", "event_time", "created_at", "reported_at", "posted_at", "received_at")
ID_NAMES = ("id", "claim_id", "report_id", "incident_id", "task_id", "event_id", "ticket_id", "message_id")
NUMERIC_NAMES = frozenset(n for names in FACTOR_COLUMNS.values() for n in names) | {"critical_downstream", "n_evidence", "lat", "lon", "wind_mph", "gust_mph", "work_min"}
ACTIONS = "tier0, tier1, tier2, tier3, boost <number>, drop"
TIER_NAMES = {0: "life safety", 1: "public-safety hazard", 2: "critical facility", 3: "customer restoration"}
MAX_RULES = 50
UNKNOWN_TIER = 1
DESK_SKILLS = frozenset({"comms"})
_TIER = re.compile(r"^tier\s*([0-3])$", re.I)
_BOOST = re.compile(r"^boost\s+([+-]?(?:\d+\.?\d*|\.\d+))$", re.I)
_BACKTICK = re.compile(r"`([^`]+)`")
_WORDS = {"true", "True", "false", "False", "null", "none", "None", "nan", "pi"}
_FLAG_WORDS = (safety.YES | safety.NO) - {"1", "0", "1.0", "0.0", ""}
POLICY_FIX = (
    "A policy needs 'tiers': [{'tier': 0, 'name': 'life safety', 'any': ['life_safety']}, ...] with tier 0-3; "
    'read the default with playbook(pack="policy.default"). A partial inline policy merges over the default.'
)


_PLAUSIBLE_S = (pd.Timestamp("1900-01-01", tz="UTC").timestamp(), pd.Timestamp("2200-01-01", tz="UTC").timestamp())
MAX_READ = 10_000


def _life_from_text(texts: list[str], lexicon: Any) -> np.ndarray:
    """int8 per text from the lexicon (keywords, no embedding): 1 life safety, 0 known not to be, -1 unknown."""
    from ..core import lexicon as lex_mod

    try:
        return lex_mod.life_safety_texts(texts, lexicon)
    except ToolFail:
        return lex_mod.life_safety_texts(texts, None)


def _domain_policy(df: pd.DataFrame) -> str | None:
    """The installed domain policy whose own hazard names (skills keys the default policy lacks) the most items use:
    inline items with water hazards and no recorded lexicon get policy 'water', not grid skills."""
    named: set[str] = set()
    for col in HAZARD_COLUMNS + TYPE_COLUMNS:
        if col in df.columns and isinstance(df[col], pd.Series):
            named |= {v for v in _labels(df[col]).tolist() if v}
    if not named:
        return None
    try:
        base = set((pack("policy").get("skills") or {}).keys())
    except ToolFail:
        return None
    best, best_hits = None, 0
    for name in packs.available("policy"):
        if name == "default":
            continue
        try:
            own = {str(k).strip().lower() for k in (merged("policy", name)[0].get("skills") or {}) if not str(k).startswith("_")}
            own -= {str(k).strip().lower() for k in base} | {"default", "life_safety"}
        except ToolFail:
            continue
        hits = len(named & own)
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def _flag(state: np.ndarray) -> Any:
    """A tri-state array (1 / 0 / -1, core.safety) as pandas booleans: True / False, NA where unknown."""
    return pd.array([None if v == -1 else bool(v == 1) for v in np.asarray(state).tolist()], dtype="boolean")


def _strictly_true(s: pd.Series) -> np.ndarray:
    """True only for values that plainly say true (True, 1, 'true', 'yes', 'si'): a marker such as negated, where an
    odd value must not reorder anything."""
    def one(v: Any) -> bool:
        if isinstance(v, (bool, np.bool_)):
            return bool(v)
        if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
            return v == v and float(v) == 1.0
        return isinstance(v, str) and v.strip().lower() in (safety.YES - {""})
    return np.array([one(v) for v in s.tolist()], dtype=bool)


def _blank(v: Any) -> bool:
    return v is None or v is pd.NA or (isinstance(v, float) and v != v) or (isinstance(v, str) and v.strip().lower() in safety.MISSING)


def _with_real_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Copy of `df` whose true/false columns are real booleans (NA where unknown).

    A flag column with gaps (True, False, None) or spelled as text ('yes', 'si', 'falso') arrives
    as an object column, which the expression engine would read as text. life_safety_status
    ('true' / 'unknown' / 'false') stays text.
    """
    out = df
    for col in df.columns:
        s = df[col]
        if str(col) == "life_safety_status" or not isinstance(s, pd.Series):
            continue
        if pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s):
            continue
        present = (v for v in s.tolist() if not _blank(v))
        first = next(present, None)
        if isinstance(first, (bool, np.bool_)):
            flags = all(isinstance(v, (bool, np.bool_)) for v in present)
        elif isinstance(first, str) and first.strip().lower() in _FLAG_WORDS:
            flags = all(isinstance(v, str) and v.strip().lower() in _FLAG_WORDS for v in present)
        else:
            continue
        if flags:
            if out is df:
                out = df.copy()
            out[col] = _flag(safety.flag_state(s)[0])
    return out


def _names(cond: str) -> set[str]:
    """Names a condition refers to that are neither functions nor constants (parsed, never evaluated)."""
    quoted = _BACKTICK.findall(cond)
    try:
        tree = ast.parse(_BACKTICK.sub("__quoted__", cond.strip()), mode="eval")
    except SyntaxError:
        return set()
    called = {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    return ({n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - called - _WORDS - {"__quoted__"}) | set(quoted)


def _absent(cond: str, df: pd.DataFrame) -> list[str]:
    """Column names a condition mentions that the table does not have."""
    return sorted(n for n in _names(cond) if n not in df.columns)


def _hollow(cond: str, df: pd.DataFrame) -> list[str]:
    """Columns a condition mentions that exist but hold no value in any row.

    Such a column has no type, so a comparison against it cannot be evaluated; it then matches no item.
    """
    return sorted(n for n in _names(cond) if n in df.columns and not df[n].notna().any())


def _mask_or_none(cond: str, df: pd.DataFrame, what: str) -> tuple[torch.Tensor | None, list[str]]:
    """The condition's row mask; or (None, empty columns) when it matches nothing only because a column it needs holds no value."""
    hollow = _hollow(cond, df)
    try:
        mask = _mask(cond, df, what)
    except ToolFail:
        if not hollow:
            raise
        return None, hollow
    if hollow and not bool(mask.any()):
        return None, hollow
    return mask, []


def _mask(cond: str, df: pd.DataFrame, what: str) -> torch.Tensor:
    try:
        return device.tensor(expr.mask(cond, df), dtype=None)
    except ToolFail as exc:
        raise ToolFail(f"{what} '{snippet(cond, 80)}' is invalid: {exc.error}", hint=exc.hint) from exc


def _weights(raw: Any, what: str, echo: bool = True) -> dict[str, float]:
    """Factor weights; echo=False (a pack read from a file) names no key or value of the file in the error."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ToolFail(f"{what} must be an object of factor -> number", hint=f"Example: {{'customers': 0.5, 'age': 0}}. Factors: {list(FACTORS)}")
    out: dict[str, float] = {}
    for key, value in raw.items():
        if str(key).startswith("_"):
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            number = float("nan")
        if key not in FACTORS or not (number >= 0) or number == float("inf"):
            bad = f"a bad entry {snippet(str(key), 40)!r}: {snippet(repr(value), 40)}" if echo else (
                "an entry that is not a factor" if key not in FACTORS else f"a weight for {key} that is not a number >= 0")
            raise ToolFail(f"{what} has {bad}", hint=f"Use factors {list(FACTORS)} with numbers >= 0, e.g. {{'customers': 0.5, 'age': 0}}.")
        out[key] = number
    return out


def _hazard_map(pol: dict[str, Any], key: str, cast: Any, name: str) -> dict[str, Any]:
    raw = pol.get(key) or {}
    try:
        return {str(k).strip().lower(): cast(v) for k, v in raw.items() if not str(k).startswith("_")}
    except (TypeError, ValueError, AttributeError) as exc:
        what = "skill name" if cast is str else "minutes"
        raise ToolFail(f"policy '{name}': '{key}' must map hazard -> {what}", hint=POLICY_FIX) from exc


def _own_layer(ref: Any) -> dict[str, Any]:
    """The policy the caller wrote, before the default was merged under it ({} for the default itself).

    Its skills and work_min win over the default's for a life-safety item, so a water policy's own hazard skills
    (medical_need -> tanker) and make-safe skill are not replaced by grid entries it never wrote."""
    if ref is None or (isinstance(ref, str) and ref.strip() in ("", "default")):
        return {}
    if isinstance(ref, dict):
        return ref
    try:
        return pack("policy", ref)
    except ToolFail:
        return {}


def _load_policy(ref: Any) -> tuple[dict[str, Any], str, str]:
    """(parsed policy, name, merge label): an inline or named pack merged over the default (core.packs.merged)."""
    name = "inline" if isinstance(ref, dict) else ("default" if ref is None or str(ref).strip() in ("", "default") else str(ref))
    pol, label = merged("policy", ref)
    own = _own_layer(ref)
    echo = not isinstance(ref, str) or ref.strip() in ("", "default") or ref.strip() in packs.available("policy")
    tiers = pol.get("tiers")
    if not isinstance(tiers, list) or not tiers:
        raise ToolFail(f"policy '{name}' has no 'tiers' list", hint=POLICY_FIX)
    parsed = []
    for entry in tiers:
        if not isinstance(entry, dict) or not isinstance(entry.get("tier"), int) or isinstance(entry.get("tier"), bool) or not 0 <= entry["tier"] <= 3:
            raise ToolFail(f"policy '{name}': each tier needs 'tier' as a whole number 0-3", hint=POLICY_FIX)
        conds = {}
        for key in ("any", "unless"):
            value = entry.get(key) or []
            value = [value] if isinstance(value, str) else value
            if not isinstance(value, list) or not all(isinstance(c, str) and c.strip() for c in value):
                raise ToolFail(f"policy '{name}': tier {entry['tier']} '{key}' must be a list of condition strings", hint=POLICY_FIX)
            conds[key] = value
        parsed.append(
            {
                "tier": entry["tier"],
                "name": str(entry.get("name") or TIER_NAMES[entry["tier"]]),
                "any": conds["any"],
                "unless": conds["unless"],
                "weights": _weights(entry.get("weights"), f"policy '{name}' tier {entry['tier']} weights", echo),
            }
        )
    return {
        "tiers": parsed,
        "weights": _weights(pol.get("weights") or {}, f"policy '{name}' weights", echo),
        "echo": echo,
        "skills": _hazard_map(pol, "skills", str, name),
        "work_min": _hazard_map(pol, "work_min", float, name),
        "life_safety_skills": _hazard_map(pol, "life_safety_skills", str, name),
        "life_safety_work_min": _hazard_map(pol, "life_safety_work_min", float, name),
        "own_skills": _hazard_map(own, "skills", str, name) if isinstance(own.get("skills"), dict) else {},
        "own_work_min": _hazard_map(own, "work_min", float, name) if isinstance(own.get("work_min"), dict) else {},
        "own_life_safety_skills": _hazard_map(own, "life_safety_skills", str, name) if isinstance(own.get("life_safety_skills"), dict) else {},
        "own_life_safety_work_min": _hazard_map(own, "life_safety_work_min", float, name) if isinstance(own.get("life_safety_work_min"), dict) else {},
    }, name, label


def _parse_rule(rule: Any) -> tuple[str, str, float]:
    """'expr -> action' as (expr, kind, number): kind is tier, boost or drop."""
    example = "Write 'condition -> action', e.g. 'customers > 2000 -> tier1' or 'contains(text, \"hospital\") -> boost 0.2'. Actions: " + ACTIONS + "."
    if not isinstance(rule, str) or "->" not in rule:
        raise ToolFail(f"rule {snippet(rule, 60)!r} has no '->'", hint=example)
    cond, _, action = rule.rpartition("->")
    action = action.strip()
    if not cond.strip():
        raise ToolFail(f"rule {snippet(rule, 60)!r} has no condition before '->'", hint=example)
    if action.lower() == "drop":
        return cond.strip(), "drop", 0.0
    tier = _TIER.match(action)
    if tier:
        return cond.strip(), "tier", float(tier.group(1))
    boost = _BOOST.match(action)
    if boost:
        return cond.strip(), "boost", float(boost.group(1))
    raise ToolFail(f"unknown action '{snippet(action, 40)}' in rule {snippet(rule, 60)!r}", hint=example)


def _column(df: pd.DataFrame, names: tuple[str, ...]) -> str | None:
    """First of `names` that holds numbers: numeric, true/false, or text that parses as numbers ('1200').

    A column with no usable value is passed over, so an empty `customers` does not hide `customers_downstream`.
    """
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in names:
        col = lower.get(name)
        if col is None or pd.api.types.is_datetime64_any_dtype(df[col]):
            continue
        finite = int(np.isfinite(_values(df, col)).sum())
        if finite and (not _is_text(df[col]) or finite >= 0.8 * int(df[col].notna().sum())):
            return col
    return None


def _values(df: pd.DataFrame, col: str) -> np.ndarray:
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _is_text(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def _text_time(df: pd.DataFrame) -> str | None:
    """A time-named text column holding timestamps: a table stored without load_data keeps ISO times as text."""
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in TIME_NAMES:
        col = lower.get(name)
        if col is None or not _is_text(df[col]):
            continue
        try:
            parsed = seconds(df[col])
        except ToolFail:
            continue
        known = int(df[col].notna().sum())
        if known and int(np.isfinite(parsed).sum()) >= 0.8 * known:
            return col
    return None


def _labels(s: pd.Series) -> np.ndarray:
    """Category text in one spelling: 'Wire Down', 'wire-down' and ' WIRE_DOWN ' all become 'wire_down'; missing -> ''."""
    return np.array([re.sub(r"[\s-]+", "_", v.strip().lower()) if isinstance(v, str) else "" for v in s.tolist()], dtype=object)


def _first_label(parts: list[np.ndarray], n: int) -> np.ndarray:
    """Row by row, the first non-empty label across several columns."""
    out = np.full(n, "", dtype=object)
    for part in parts:
        out = np.where(out != "", out, part)
    return out


def _nullable(labels: np.ndarray) -> np.ndarray:
    return np.where(labels != "", labels, None)


def _count(value: float, one: str, many: str) -> str:
    whole = int(round(value))
    return f"{whole:,} {one if whole == 1 else many}"


def _lexsort(keys: list[torch.Tensor]) -> torch.Tensor:
    """Row order sorted by keys[0], ties by keys[1], ... (stable sorts on the device, last key first)."""
    order = torch.arange(keys[0].shape[0], device=keys[0].device)
    for key in reversed(keys):
        order = order[torch.argsort(key[order], stable=True)]
    return order


def _unit(x: torch.Tensor, log: bool = False) -> torch.Tensor:
    """Scale a factor to 0-1 on the device: missing -> 0; log factors as log1p(x) / log1p(max)."""
    x = torch.clamp(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
    if log:
        x = torch.log1p(x)
    top = float(x.max()) if x.numel() else 0.0
    return x / top if top > 0 else torch.zeros_like(x)


def _median(x: torch.Tensor) -> float | int:
    v = float(torch.quantile(x.to(device.F64), 0.5))
    return int(v) if v == int(v) else round(v, 1)


@tool
def triage(
    items: Annotated[
        str | list[dict[str, Any]],
        Field(description='Items to rank, e.g. verify_claims output or an incidents table.'),
    ],
    policy: Annotated[
        str | dict[str, Any] | None,
        Field(description="Policy pack ('default', 'water', a .json path) or an inline object merged over default, e.g. {'skills': {'main_break': 'main_repair'}} ('replace': true uses it alone)."),
    ] = None,
    weights: Annotated[
        dict[str, float] | None,
        Field(description='Within-tier score weights to override (others keep the policy value): p, customers, n_sources, urgency, age.'),
    ] = None,
    rules: Annotated[
        list[str] | None,
        Field(description="Extra 'condition -> action' rules over item columns, in order: tier0..tier3, boost <n> (added to the 0-1 score) or drop; hazard, claim_type and verdict values are lower_snake_case. Example: ['customers > 2000 -> tier1']"),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Rank as of this time: later items are left out and waiting is measured to it. Default: the latest item time.'),
    ] = None,
    time_field: Annotated[str | None, Field(description='Arrival time column. Default: received_time, else the detected time column.')] = None,
    id_field: Annotated[str | None, Field(description='Item id column.')] = None,
    top_k: Annotated[int, Field(description='Top-ranked items to list.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the ranked tasks table.')] = None,
) -> dict[str, Any]:
    """Rank items for action (verified claims, hazard reports, incidents) into priority tiers with an editable
    policy: life safety, public-safety hazard, critical facility, customers; a weighted score orders each tier.

    Returns top items (id, rank, tier, score, why, FIFO position), a FIFO comparison, and a tasks handle for
    allocate. Life-safety items, and items whose life-safety status is unknown, are never dropped or demoted. Not
    for judging whether a claim is true (use verify_claims).
    """
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not 1 <= top_k <= 50:
        raise ToolFail(f"top_k={top_k!r} is out of range", hint="Set top_k to a whole number from 1 to 50.")
    if rules is not None and (not isinstance(rules, list) or len(rules) > MAX_RULES):
        raise ToolFail("rules must be a list of at most 50 strings", hint="Example: ['customers > 2000 -> tier1'].")
    chosen_by_lexicon = None
    if policy is not None:
        pol, policy_name, policy_label = _load_policy(policy)
    override = _weights(weights, "weights")
    parsed_rules = [_parse_rule(r) for r in (rules or [])]

    df = resolve(items, what="items")
    lexicon = df.attrs.get("lexicon")
    lex_policy = lexicon.strip() if isinstance(lexicon, str) and lexicon.strip() not in ("", "default", "inline") and lexicon.strip() in packs.available("policy") else None
    by_hazards = None
    if lex_policy is None and not (isinstance(lexicon, str) and lexicon.strip() not in ("", "default", "inline")):
        by_hazards = lex_policy = _domain_policy(df)
    replace = policy.get("replace") if isinstance(policy, dict) else None
    replace = replace is True or (isinstance(replace, str) and replace.strip().lower() in ("true", "yes", "1", "y"))
    inline_over = isinstance(policy, dict) and lex_policy is not None and "extends" not in policy and not replace
    if policy is None or inline_over:
        chosen_by_lexicon = lex_policy
        pol, policy_name, policy_label = _load_policy({"extends": lex_policy, **policy} if inline_over else lex_policy)
    found = roles(df, time=time_field, id=id_field)
    tcol = time_field or ("received_time" if "received_time" in df.columns else found.time) or _text_time(df)
    if tcol and _is_text(df[tcol]):
        df = df.copy()
        df[tcol] = pd.to_datetime(seconds(df[tcol]), unit="s", utc=True)
    n_in = len(df)
    text_col = found.text if found.text and found.text in df.columns else None
    warnings: list[str] = []
    if as_of and n_in and arrival_column(df, tcol) is not None:
        late = arrival_seconds(df, tcol) > parse_time(as_of, "as_of").timestamp()
        if late.any():
            gone = safety.life_safety(df.loc[late], text_col=text_col)
            k_late, u_late = int(gone.life.sum()), int(gone.unknown.sum())
            extra = f" ({k_late:,} life-safety, {u_late:,} unknown)" if (k_late or u_late) else ""
            warnings.append(f"{int(late.sum()):,} items arrived after as_of and were left out{extra}")
    df = cut_as_of(df, as_of, tcol)
    if n_in == 0:
        return ok("0 items to rank: the table is empty", total=0, ranked=[], hint="Pass a table with at least one row.")
    if len(df) == 0:
        return ok(
            "0 items to rank: none had arrived by as_of", total=0, ranked=[], warnings=warnings or None,
            hint="Use a later as_of, or omit it to rank every item in the table.",
        )
    had_id = "_id" in df.columns
    df, idc = ensure_id(df, id_field)
    n = len(df)
    dev = device.get()
    used: dict[str, str] = {"id": idc}
    if idc == "_id" and not had_id:
        repeated = next((str(c) for c in df.columns if str(c).lower() in ID_NAMES and df[c].nunique(dropna=True) < n), None)
        if repeated:
            warnings.append(f"id column '{repeated}' repeats or is empty on some rows: items are identified as r1..r{n} (the column is kept in the handle)")

    ls_cols = safety.life_safety(df)
    ls = safety.life_safety(df, text_col=text_col) if text_col else ls_cols
    state = ls.state.copy()
    flags = [c for c in FLAG_COLUMNS if c in df.columns]
    flag_cols = [c for c in safety.FLAG_COLUMNS if c in df.columns]
    lex_read = lex_unread = 0
    if not flag_cols and text_col and (state == -1).any():
        ask = np.flatnonzero(state == -1)
        cells = df[text_col] if isinstance(df[text_col], pd.Series) else df[text_col].iloc[:, 0]
        texts = [v if isinstance(v, str) else "" for v in cells.to_numpy(dtype=object)[ask].tolist()]
        if len({t for t in texts if t.strip()}) > MAX_READ:
            lex_unread = len(ask)
        else:
            read = _life_from_text(texts, lexicon if isinstance(lexicon, str) and lexicon.strip() not in ("", "inline") else None)
            state[ask] = np.where(read != -1, read, state[ask])
            lex_read = int((read != -1).sum())
    life = state == 1
    unknown = state == -1
    by_text = life & (ls_cols.state != 1)
    hazard_cols = [c for c in HAZARD_COLUMNS if c in df.columns]
    if flag_cols:
        used["life_safety"] = "+".join(flag_cols)
    if text_col:
        used["text"] = str(text_col)
    note = safety.override_warning(ls)
    if note:
        warnings.append(note)
    if ls.unreadable:
        warnings.append(f"{ls.unreadable:,} life-safety flag values are neither true, false nor empty: read as life safety")
    if not flag_cols and not hazard_cols and not text_col:
        warnings.append(
            "no life_safety, hazard or text column: every item has unknown life-safety status and cannot be dropped or demoted; "
            "run extract_signals or pass life_safety"
        )

    work = _with_real_flags(df)
    work = work.copy() if work is df else work
    for col in flags:
        if isinstance(df[col], pd.Series):
            work[col] = _flag(safety.flag_state(df[col])[0])
    work["life_safety"] = life.copy()
    if any(c in df.columns for c in safety.PUBLIC_HEALTH_COLUMNS):
        work["public_health"] = _flag(safety.public_health(df))
    hazard_parts = [_labels(df[c]) for c in hazard_cols]
    for part in hazard_parts:
        part[pd.Series(part).isin(NO_HAZARD).to_numpy()] = ""
    hazard = _first_label(hazard_parts, n)
    type_cols = [c for c in TYPE_COLUMNS if c in df.columns]
    claim_type = _first_label([_labels(df[c]) for c in type_cols], n)
    kind = np.where(hazard != "", hazard, claim_type)
    if hazard_cols:
        work["hazard"] = _nullable(hazard)
    if type_cols:
        work["claim_type"] = _nullable(claim_type)
    if hazard_cols or type_cols:
        used["hazard"] = "+".join(hazard_cols) if hazard_cols else type_cols[0]
    verdict = _labels(df["verdict"]) if "verdict" in df.columns else None
    if verdict is not None:
        work["verdict"] = _nullable(verdict)
        used["verdict"] = "verdict"
    cols: dict[str, str] = {}
    for factor, names_ in FACTOR_COLUMNS.items():
        col = _column(df, names_)
        if col is not None:
            cols[factor] = col
    for col in work.columns:
        if str(col).lower() in NUMERIC_NAMES and _is_text(work[col]):
            parsed = pd.to_numeric(work[col], errors="coerce")
            known = int(work[col].notna().sum())
            if known and int(parsed.notna().sum()) >= 0.8 * known:
                work[col] = parsed.to_numpy(dtype=np.float64, na_value=np.nan)
    if "customers" in cols:
        work["customers"] = _values(df, cols["customers"])

    tier = torch.full((n,), 3, dtype=torch.long, device=dev)
    placed = torch.zeros(n, dtype=torch.bool, device=dev)
    skipped: set[str] = set()
    n_skipped = 0
    tier_names = dict(TIER_NAMES)
    for entry in pol["tiers"]:
        tier_names[entry["tier"]] = entry["name"]
        hit = torch.zeros(n, dtype=torch.bool, device=dev)
        for key in ("any", "unless"):
            for cond in entry[key]:
                missing = _absent(cond, work)
                found_mask = None
                if not missing:
                    try:
                        found_mask, missing = _mask_or_none(cond, work, f"policy '{policy_name}' condition")
                    except ToolFail:
                        if pol["echo"]:
                            raise
                        raise ToolFail(f"policy '{policy_name}' has a tier condition that is not a valid expression", hint=POLICY_FIX) from None
                if found_mask is None:
                    skipped.update(missing)
                    n_skipped += 1
                elif key == "any":
                    hit |= found_mask
                else:
                    hit &= ~found_mask
        new = hit & ~placed
        tier[new] = entry["tier"]
        placed |= new
    if n_skipped:
        warnings.append(f"{n_skipped} policy conditions skipped: no column {', '.join(sorted(skipped))}" if pol["echo"]
                        else f"{n_skipped} policy conditions skipped: they name columns the items do not have")

    tier = torch.where(device.tensor(life, dtype=None), torch.zeros_like(tier), tier)
    unknown_t = device.tensor(unknown, dtype=None)
    raised = np.zeros(n, dtype=bool)
    if unknown.any():
        raised = unknown & (device.numpy(tier) > UNKNOWN_TIER)
        if raised.any():
            tier = torch.where(device.tensor(raised, dtype=None), torch.full_like(tier, UNKNOWN_TIER), tier)
    denial = np.zeros(n, dtype=bool)
    for col in ("negated", "sig_negated"):
        if col in df.columns and isinstance(df[col], pd.Series):
            denial |= _strictly_true(df[col])

    bonus = torch.zeros(n, dtype=device.F64, device=dev)
    dropped = torch.zeros(n, dtype=torch.bool, device=dev)
    ruled = torch.full((n,), -1, dtype=torch.long, device=dev)
    rejected = rejected_unknown = 0
    for k, (cond, action, number) in enumerate(parsed_rules):
        matched, hollow = _mask_or_none(cond, work, "rule")
        if matched is None:
            warnings.append(f"rule '{snippet(cond, 48)}' matched nothing: column {', '.join(hollow)} has no values")
            continue
        hit = matched & ~dropped
        safe = (tier == 0) | unknown_t
        if action == "drop" or (action == "boost" and number < 0):
            bad = hit & safe
        elif action == "tier":
            bad = hit & safe & (tier < int(number))
        else:
            bad = torch.zeros_like(hit)
        rejected += int((bad & (tier == 0)).sum())
        rejected_unknown += int((bad & (tier != 0)).sum())
        hit = hit & ~bad
        if action == "drop":
            dropped |= hit
        elif action == "tier":
            hit = hit & (tier != int(number))
            tier[hit] = int(number)
        else:
            bonus[hit] += number
        ruled[hit] = k
    if rejected:
        warnings.append(f"{rejected} rule outcomes rejected: a life-safety (tier 0) item cannot be dropped or demoted")
    if rejected_unknown:
        warnings.append(
            f"{rejected_unknown} rule outcomes rejected on items whose life-safety status is unknown: "
            "set life_safety=false on rows that are known safe"
        )

    last = torch.zeros(n, dtype=torch.bool, device=dev)
    if verdict is not None:
        last = device.tensor(verdict == "refuted", dtype=None) & (tier != 0) & ~unknown_t
        tier[last] = 3

    arrival = None
    if tcol:
        used["time"] = str(tcol)
        arrival = seconds(work[tcol])
        if not np.isfinite(arrival).any():
            arrival = None
    is_clock = arrival is not None and pd.api.types.is_datetime64_any_dtype(work[tcol])
    now = None
    assumptions: list[str] = [f"tiers and weights are a policy judgement (pack '{policy_label}'), not a measurement"]
    if chosen_by_lexicon and inline_over:
        assumptions.append(f"the inline policy is merged over policy '{chosen_by_lexicon}' "
                           + ("(the items name hazards only it has skills for); " if by_hazards else f"(the items were read with the {chosen_by_lexicon} lexicon); ")
                           + "add \"extends\": \"default\" to merge it over the default")
    elif chosen_by_lexicon and by_hazards:
        assumptions.append(f"policy '{chosen_by_lexicon}' chosen because the items name hazards only it has skills for (no lexicon recorded); pass policy='default' to override")
    elif chosen_by_lexicon:
        assumptions.append(f"policy '{chosen_by_lexicon}' chosen because the items were read with the {chosen_by_lexicon} lexicon; pass policy='default' to override")
    if lex_read:
        assumptions.append(f"no life_safety column: {lex_read:,} texts read with the lexicon (keywords, as extract_signals does) to tell life safety")
    if lex_unread:
        assumptions.append(f"no life_safety column and over {MAX_READ:,} texts: not read with the lexicon, so {lex_unread:,} items stay unknown; run extract_signals first")
    if raised.any():
        assumptions.append(
            f"{int(raised.sum()):,} items of unknown life-safety status placed in tier {UNKNOWN_TIER} (not lower), after every known "
            "life-safety item; set life_safety=false on rows known to be safe"
        )
    if arrival is not None:
        if as_of and is_clock:
            now = parse_time(as_of, "as_of").timestamp()
        else:
            plausible = np.isfinite(arrival) & (arrival >= _PLAUSIBLE_S[0]) & (arrival < _PLAUSIBLE_S[1]) if is_clock else np.isfinite(arrival)
            odd = int((np.isfinite(arrival) & ~plausible).sum())
            if odd:
                warnings.append(f"{odd} items have a time outside 1900-2199 (a placeholder?): not used as 'now'; pass as_of to set it")
            now = float(np.nanmax(np.where(plausible, arrival, np.nan))) if plausible.any() else float(np.nanmax(arrival))
            if odd and plausible.any():
                arrival = np.where(plausible | ~np.isfinite(arrival), arrival, np.nan)
        if not as_of and is_clock:
            assumptions.append(f"waiting time is measured to the latest item time {iso(pd.Timestamp(now, unit='s', tz='UTC'))}; pass as_of to set 'now'")
        no_time = int((~np.isfinite(arrival)).sum())
        if no_time:
            warnings.append(f"{no_time} items have no arrival time: they get no waiting credit and sit last in FIFO order")
    else:
        warnings.append("no time column: FIFO position is input row order and waiting time is not scored" + ("; as_of was ignored" if as_of else ""))

    raw: dict[str, np.ndarray] = {}
    unit: list[torch.Tensor] = []
    names: list[str] = []
    for factor in FACTORS:
        if factor == "age":
            if arrival is None:
                continue
            raw[factor] = np.clip((now - arrival) / 60.0, 0, None)
            unit.append(_unit(device.tensor(raw[factor])))
        else:
            col = cols.get(factor)
            if col is None:
                continue
            used[factor] = col
            raw[factor] = _values(df, col)
            x = device.tensor(raw[factor])
            if factor == "p":
                known = x[~torch.isnan(x)]
                if known.numel() and (float(known.min()) < 0 or float(known.max()) > 1):
                    low, high = float(known.min()), float(known.max())
                    x = (x - low) / (high - low) if high > low else torch.full_like(x, 0.5)
                n_missing_p = int(torch.isnan(x).sum())
                if n_missing_p:
                    assumptions.append(f"{col} missing on {n_missing_p} items: scored as 0.5 (unknown)")
                unit.append(torch.clamp(torch.nan_to_num(x, nan=0.5), 0.0, 1.0))
            elif factor == "urgency":
                top = float(torch.nan_to_num(x, nan=0.0).max()) if n else 0.0
                unit.append(torch.clamp(torch.nan_to_num(x, nan=0.0) / (top if top > 1 else 1.0), 0.0, 1.0))
            else:
                unit.append(_unit(x, log=True))
        names.append(factor)
    def normalised(*layers: dict[str, float]) -> np.ndarray:
        combined = {k: v for layer in layers for k, v in layer.items()}
        row = np.array([combined.get(f, 0.0) for f in names], dtype=np.float64)
        return row / row.sum() if row.sum() > 0 else row

    unused = sorted(f for f, w in override.items() if w > 0 and f not in names)
    if unused:
        warnings.append(f"weights for {', '.join(unused)} ignored: the table has no such column")
    general = normalised(pol["weights"], override)
    own = {t: next((e["weights"] for e in pol["tiers"] if e["tier"] == t and e["weights"]), None) for t in range(4)}
    table = np.stack([normalised(pol["weights"], own[t] or {}, override) for t in range(4)])
    if names:
        factors = torch.stack(unit, dim=1)
        parts = factors * device.tensor(table)[tier]
        base = torch.round(parts.sum(dim=1), decimals=6)
        if not table.any():
            warnings.append("every weight is 0: scores are 0 and items are ordered by tier, then arrival")
    else:
        parts = torch.zeros((n, 0), dtype=device.F64, device=dev)
        base = torch.zeros(n, dtype=device.F64, device=dev)
        warnings.append("no scoring column found (p, customers, n_sources, sig_urgency, time): items are ordered by tier, then arrival")
    boosted = base + bonus
    score = torch.clamp(boosted, 0.0, 1.0)

    keep = torch.nonzero(~dropped).squeeze(1)
    n_dropped = n - int(keep.numel())
    if keep.numel() == 0:
        return ok(
            f"0 items ranked: rules dropped all {n:,}", total=0, ranked=[], dropped=n_dropped, used=used, warnings=warnings or None,
            hint="Loosen or remove the 'drop' rules.",
        )
    arrival_key = device.tensor(np.where(np.isfinite(arrival), arrival, np.inf) if arrival is not None else np.arange(n, dtype=np.float64))[keep]
    m = int(keep.numel())
    positions = torch.arange(1, m + 1, device=dev)
    fifo = torch.empty(m, dtype=torch.long, device=dev)
    fifo[torch.argsort(arrival_key, stable=True)] = positions
    k_tier, k_last = tier[keep], last[keep]
    k_denial = device.tensor(denial.astype(np.float64))[keep]
    known_safe = device.tensor(((state == 0) & ~life).astype(np.float64))[keep]
    order = _lexsort([k_tier.to(device.F64), k_last.to(device.F64), known_safe, k_denial, -boosted[keep], fifo.to(device.F64)])
    rank = torch.empty(m, dtype=torch.long, device=dev)
    rank[order] = positions

    counts = torch.bincount(k_tier, minlength=4)
    tiers = {str(t): int(counts[t]) for t in range(4)}
    life_mask = k_tier == 0
    n_life = int(life_mask.sum())
    n_unknown = int((unknown_t[keep] & ~life_mask).sum())
    n_found = int(device.tensor(life, dtype=None)[keep].sum())
    compare = None
    hint = None
    head = f"{m:,} item{'s' if m != 1 else ''} ranked" + (f", {n_dropped:,} dropped" if n_dropped else "")
    if not flag_cols and n_unknown:
        how = "hazard names or danger words" if (hazard_cols and text_col) else ("hazard names" if hazard_cols else "danger words")
        found_part = f": {n_found:,} found by {how}" if (hazard_cols or text_col) else ""
        if lex_read:
            found_part += f", {lex_read:,} read with the lexicon"
        summary = fit_summary(head, [f"life-safety UNKNOWN for {n_unknown:,} (no flag column){found_part}", "run extract_signals first"])
        hint = (
            "Run extract_signals on the items, then triage its handle."
            if text_col
            else "Add a life_safety column (false only where an item is known to be safe), or run extract_signals on the report text and triage its handle."
        )
    if n_life:
        compare = {
            "life_safety_items": n_life,
            "median_position": _median(rank[life_mask]),
            "fifo_median_position": _median(fifo[life_mask]),
            "first_position": int(rank[life_mask].min()),
            "fifo_first_position": int(fifo[life_mask].min()),
        }
        if hint is None:
            summary = (
                f"{n_life:,} life-safety item{'s' if n_life != 1 else ''}: median position {compare['median_position']:,} (FIFO {compare['fifo_median_position']:,}); "
                f"first reached at position {compare['first_position']:,} vs {compare['fifo_first_position']:,}; {m:,} ranked"
            )
            unknown_part = f", {n_unknown:,} unknown" if n_unknown else ""
            if len(summary + unknown_part) <= 160:
                summary += unknown_part
            if n_dropped:
                summary += f", {n_dropped:,} dropped"
    elif hint is None and n_unknown:
        summary = f"{head}, life-safety status unknown for {n_unknown:,}; tiers 1/2/3: {tiers['1']:,}/{tiers['2']:,}/{tiers['3']:,}"
    elif hint is None:
        summary = f"{m:,} item{'s' if m != 1 else ''} ranked, no life-safety items; tiers 1/2/3: {tiers['1']:,}/{tiers['2']:,}/{tiers['3']:,}"
        if n_dropped:
            summary += f", {n_dropped:,} dropped"

    width = min(3, len(names))
    if width:
        top = torch.topk(parts[keep][order], width, dim=1)
        top_value, top_index = device.numpy(top.values), device.numpy(top.indices)
    order_np = device.numpy(keep[order])
    tier_np = device.numpy(k_tier[order])
    last_np = device.numpy(k_last[order])
    ruled_np = device.numpy(ruled[keep][order])
    rule_text = [f"rule: {snippet(r, 48)}" for r in (rules or [])]
    label = {"p": cols.get("p", "p"), "customers": "customers", "n_sources": "sources", "urgency": "urgency", "age": "min waiting"}
    single = {"customers": "customer", "n_sources": "source", "age": "min waiting"}

    def describe(factor: str, value: float) -> str:
        if not np.isfinite(value):
            return f"{label[factor]} unknown"
        if factor in ("p", "urgency"):
            return f"{label[factor]} {value:.2f}"
        return _count(value, single[factor], label[factor])

    denying = _values(df, "n_denying") if "n_denying" in df.columns else None
    why: list[list[str]] = []
    for pos, i in enumerate(order_np):
        t = int(tier_np[pos])
        reason = tier_names.get(t, TIER_NAMES[t])
        if t == 0 and by_text[i] and ruled_np[pos] < 0:
            reason += ": danger words in text"
        elif raised[i] and t == UNKNOWN_TIER and ruled_np[pos] < 0:
            reason = "life safety unknown: check"
        elif hazard[i] and t <= 1 and ruled_np[pos] < 0 and hazard[i] not in NOT_A_HAZARD:
            reason += f": {hazard[i]}"
        line = [reason]
        if last_np[pos]:
            line.append("refuted: ranked last")
        if denial[i]:
            line.append("denial: after the reports it answers")
        if ruled_np[pos] >= 0:
            line.append(rule_text[ruled_np[pos]])
        if denying is not None and np.isfinite(denying[i]) and denying[i] > 0:
            line.append(f"{int(round(denying[i])):,} denying")
        for j in range(width):
            if len(line) >= 3 or top_value[pos, j] <= 0:
                break
            factor = names[top_index[pos, j]]
            line.append(describe(factor, raw[factor][i]))
        why.append(line[:3])

    src = df.iloc[order_np].reset_index(drop=True)
    key = kind[order_np]
    skills, minutes = pol["skills"], pol["work_min"]
    skill = np.array([skills.get(h, skills.get("default")) for h in key], dtype=object)
    work_min = np.array([minutes.get(h, minutes.get("default", np.nan)) for h in key], dtype=np.float64)
    t0 = tier_np == 0
    ls_skills, ls_minutes = pol["life_safety_skills"], pol["life_safety_work_min"]
    own_skills, own_minutes = pol["own_skills"], pol["own_work_min"]
    own_ls, own_ls_minutes = pol["own_life_safety_skills"], pol["own_life_safety_work_min"]
    for j in np.flatnonzero(t0):
        h = key[j]
        if h in own_ls:
            skill[j], how = own_ls[h], "own_hazard"
        elif h and h not in ("default", "life_safety") and h in own_skills and own_skills[h] not in DESK_SKILLS:
            skill[j], how = own_skills[h], "own"
        elif "life_safety" in own_skills:
            skill[j], how = own_skills["life_safety"], "own_make_safe"
        elif h in ls_skills:
            skill[j], how = ls_skills[h], "hazard"
        elif h in schema.LIFE_SAFETY_HAZARDS:
            how = "named"
        elif "life_safety" in skills:
            skill[j], how = skills["life_safety"], "make_safe"
        else:
            how = "named"
        if how == "own_hazard" and h in own_ls_minutes:
            work_min[j] = own_ls_minutes[h]
        elif how in ("own_hazard", "hazard") and h in ls_minutes:
            work_min[j] = ls_minutes[h]
        elif how == "own" and h in own_minutes:
            work_min[j] = own_minutes[h]
        elif how == "own_make_safe" and "life_safety" in own_minutes:
            work_min[j] = float(own_minutes["life_safety"])
        elif how in ("own_make_safe", "make_safe") and "life_safety" in minutes:
            work_min[j] = float(minutes["life_safety"])
    strange = sorted({h for h in key.tolist() if h and h not in skills and h not in NOT_A_HAZARD and h not in NO_HAZARD and h != "outage"})
    if strange:
        n_strange = int(np.isin(key, strange).sum())
        knows = []
        for other in packs.available("policy"):
            if other in (policy_name, chosen_by_lexicon):
                continue
            try:
                theirs = merged("policy", other)[0].get("skills") or {}
            except ToolFail:
                continue
            if any(h in theirs for h in strange):
                knows.append(other)
        warnings.append(
            f"{n_strange:,} items name hazards policy '{policy_label}' has no skill for ({', '.join(strange[:5])}"
            + (f", +{len(strange) - 5} more" if len(strange) > 5 else "") + f"): given skill '{skills.get('default')}'"
            + (f"; policy {', '.join(repr(k) for k in knows[:3])} has skills for them" if knows else "")
            + "; pass policy=<pack> or policy={'skills': {'<hazard>': '<crew skill>'}}"
        )
    if "skill" in src.columns:
        given = src["skill"].tolist()
        skill = np.array([g if isinstance(g, str) and g.strip() else s for g, s in zip(given, skill)], dtype=object)
    if "work_min" in src.columns:
        given_min = _values(src, "work_min")
        work_min = np.where(np.isfinite(given_min), given_min, work_min)
    score_np = np.round(device.numpy(score[keep][order]), 4)
    lat_col = found.lat or _column(df, ("lat", "latitude"))
    lon_col = found.lon or _column(df, ("lon", "lng", "long", "longitude"))
    lat = _values(src, lat_col) if lat_col else np.full(m, np.nan)
    lon = _values(src, lon_col) if lon_col else np.full(m, np.nan)
    if "asset_lat" in src.columns and "asset_lon" in src.columns:
        asset_lat, asset_lon = _values(src, "asset_lat"), _values(src, "asset_lon")
        placed_at_asset = ~(np.isfinite(lat) & np.isfinite(lon)) & np.isfinite(asset_lat) & np.isfinite(asset_lon)
        if placed_at_asset.any():
            lat, lon = np.where(placed_at_asset, asset_lat, lat), np.where(placed_at_asset, asset_lon, lon)
            assumptions.append(f"{int(placed_at_asset.sum())} items without coordinates placed at their resolved asset (asset_lat, asset_lon)")
    nowhere = int(((tier_np == 0) & ~(np.isfinite(lat) & np.isfinite(lon))).sum())
    if nowhere:
        warnings.append(f"{nowhere} life-safety items have no coordinates: no crew can be routed to them until they are located (resolve_assets)")
    asset_col = "asset_id" if "asset_id" in src.columns else found.entity
    state_k = state[order_np]
    status = np.where(t0 | (state_k == 1), "true", np.where(state_k == -1, "unknown", "false"))
    out = pd.DataFrame(
        {
            "task_id": src[idc].to_numpy(),
            "lat": lat,
            "lon": lon,
            "tier": tier_np.astype(np.int64),
            "score": score_np,
            "hazard": _nullable(key),
            "asset_id": src[asset_col].to_numpy() if asset_col else np.full(m, None, dtype=object),
            "customers": _values(src, cols["customers"]) if "customers" in cols else np.full(m, np.nan),
            "skill": skill,
            "work_min": work_min,
            "rank": np.arange(1, m + 1),
            "why": why,
            "fifo_position": device.numpy(fifo[order]),
            "life_safety": pd.array([None if v == "unknown" else bool(v == "true") for v in status.tolist()], dtype="boolean"),
            "life_safety_status": status.astype(object),
        }
    )
    for col in src.columns:
        if col not in out.columns:
            out[col] = src[col].to_numpy()
    assumptions.append("skill and work_min come from the policy pack: planning assumptions, not restoration estimates")
    for t in range(4):
        if own[t] and int(counts[t]) and table[t].any():
            shown = ", ".join(f"{f} {w:.2f}" for f, w in zip(names, table[t]) if w > 0)
            assumptions.append(f"tier {t} uses its own weights: {shown}")
    handle = save(
        out, save_as=save_as, source=items, suffix="tasks", kind="tasks",
        note=f"triage ranking by policy '{policy_label}': {m} items, {n_life} life safety, {n_unknown} unknown",
        roles_map={"id": "task_id", "lat": "lat", "lon": "lon", "time": str(tcol) if tcol else "", "entity": "asset_id"},
    )

    unknown_ids = out.loc[status == "unknown", "task_id"].head(10).tolist()
    shown, more = cap(range(m), top_k)
    ranked = [
        {
            "id": out["task_id"].iloc[r],
            "rank": r + 1,
            "tier": int(tier_np[r]),
            "score": sig(score_np[r], 3),
            "why": why[r],
            "fifo_position": int(out["fifo_position"].iloc[r]),
        }
        for r in shown
    ]
    return ok(
        summary[:160],
        ranked=ranked,
        more=more,
        total=m,
        tiers=tiers,
        fifo=compare,
        life_safety_unknown={"n": n_unknown, "ids": unknown_ids} if n_unknown else None,
        dropped=n_dropped or None,
        weights={f: sig(w, 3) for f, w in zip(names, general)} or None,
        policy=policy_name,
        as_of=iso(pd.Timestamp(now, unit="s", tz="UTC")) if (now is not None and is_clock) else None,
        handle=handle,
        used=used,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
