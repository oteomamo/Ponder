"""decide: turn probabilities into a recommended action, with the expected loss behind it."""

from __future__ import annotations

import functools
import math
import re
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, device, ensure_id, get_store, ok, pack, packs, require, resolve, roles, safety, save, sig, snippet, tool
from ..core.lexicon import CLAIM_TYPES

P_NAMES = ("p", "prob", "probability", "p_true", "posterior")
_ACTION_EXAMPLE = 'Example: actions=[{"name": "dispatch", "loss_if_true": 0, "loss_if_false": 4, "dismiss": false}, {"name": "monitor", "loss_if_true": 12, "loss_if_false": 0.5, "dismiss": true}]'
_CHECK_EXAMPLE = 'Example: checks=[{"name": "ping_meters", "minutes": 2, "cost": 0.02, "sensitivity": 0.9, "specificity": 0.95, "claim_types": ["outage"]}]'
_STANDS_DOWN = re.compile(
    r"(^|_)(dismiss\w*|ignore\w*|close\w*|drop\w*|reject\w*|discard\w*|stand_?down|no_?action|none|skip\w*|archive\w*"
    r"|rebut\w*|deny|debunk\w*|monitor\w*|wait|defer\w*)($|_)",
    re.I,
)
_NOT_A_VALUE = {"", "none", "null", "nan", "<na>", "nat", "unknown"}


def _entries(ref: Any, kind: str, example: str) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
    """A pack reference or an inline list as (named entries, pack-level settings, where it came from)."""
    settings: dict[str, Any] = {}
    if isinstance(ref, (list, tuple)):
        raw, label = list(ref), "inline"
    else:
        loaded = pack(kind, ref)
        label = "inline" if isinstance(ref, dict) else ("default" if ref in (None, "", "default") else str(ref))
        body = loaded.get(kind, loaded)
        if kind in loaded:
            settings = {k: v for k, v in loaded.items() if k != kind and not str(k).startswith("_")}
        if isinstance(body, dict):
            raw = [{"name": name, **spec} for name, spec in body.items() if isinstance(spec, dict)]
        elif isinstance(body, list):
            raw = list(body)
        else:
            raise ToolFail(f"{kind} pack has no '{kind}' table", hint=example)
    names = []
    for entry in raw:
        if not isinstance(entry, dict) or not str(entry.get("name", "")).strip():
            raise ToolFail(f"every entry in {kind} needs a name", hint=example)
        names.append(str(entry["name"]).strip())
    if len(set(names)) != len(names):
        raise ToolFail(f"{kind} has duplicate names: {sorted({n for n in names if names.count(n) > 1})}", hint="Give every entry its own name.")
    return [{**entry, "name": name} for entry, name in zip(raw, names)], settings, label


def _number(entry: dict[str, Any], key: str, kind: str, example: str, default: float | None = None,
            lo: float | None = None, hi: float | None = None) -> float:
    value = entry.get(key, default)
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = math.nan
    if isinstance(value, bool) or not math.isfinite(number) or (lo is not None and number < lo) or (hi is not None and number > hi):
        bounds = "" if lo is None else (f" between {lo:g} and {hi:g}" if hi is not None else f" of at least {lo:g}")
        raise ToolFail(f"{kind} '{entry['name']}' needs a number{bounds} for {key} (got {value!r})", hint=example)
    return number


def _yes_no(entry: dict[str, Any], key: str) -> bool | None:
    """An action's true/false setting (dismiss, rebut) as a boolean; None when the action does not carry it."""
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in safety.YES:
        return True
    if text in safety.NO:
        return False
    raise ToolFail(f"action '{entry['name']}' has {key}={value!r}; it must be true or false", hint=_ACTION_EXAMPLE)


def _refuse_dominating(pick: str, committing: list[str], loss_of: dict[str, tuple[float, float]], holds: dict[str, bool]) -> None:
    """Refuse a loss table in which the protective pick costs no more than another committing action both when the
    item is real and when it is false.

    The pick is the committing action that costs least if the item is real. When it also costs least if the item is
    false, the numbers alone cannot say which of the two is the real response: an 'acknowledge' or 'log_and_move_on'
    priced that way would be given to a person in danger at any p, and 'dispatch' would be barred."""
    lt_p, lf_p = loss_of[pick]
    for name in committing:
        if name == pick or holds[name]:
            continue
        lt_o, lf_o = loss_of[name]
        if lt_o > lt_p and lf_o >= lf_p:
            raise ToolFail(
                f"action '{pick}' costs no more than '{name}' whether the item is real (loss_if_true {sig(lt_p)} vs {sig(lt_o)}) "
                f"or not (loss_if_false {sig(lf_p)} vs {sig(lf_o)}): for life-safety or unknown items the choice would ignore p, "
                f"and which action responds is unclear",
                hint=f"Give '{pick}' the loss it really carries when a real item gets only it (a loss_if_true above '{name}''s), "
                     f"or remove '{name}' if '{pick}' is itself the full response; if '{pick}' keeps the item open and responded to, set holds=true on it. "
                     + _ACTION_EXAMPLE,
            )


def _names_list(entry: dict[str, Any], key: str, kind: str = "check") -> frozenset[str] | None:
    """A check's (or action's) claim_types / hazards as lower-case names; None when it does not restrict itself."""
    value = entry.get(key)
    if value is None:
        return None
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise ToolFail(f"{kind} '{entry['name']}' needs {key} as a list of names (got {value!r})",
                       hint=f'Example: "{key}": ["outage", "restored"]; leave it out to offer the {kind} for every item.')
    return frozenset(_key(v) for v in value)


def _key(value: Any) -> str:
    """A cell as lower_snake_case text ('' for a missing value)."""
    if value is None or value is pd.NA or (isinstance(value, float) and math.isnan(value)):
        return ""
    text = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    return "" if text in _NOT_A_VALUE else text


def _column_keys(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """Every row's value of col as lower_snake_case text (object array; '' when missing or col is None).

    CPU string work, once per distinct value."""
    if col is None:
        return np.full(len(df), "", dtype=object)
    values = df[col]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    try:
        codes, uniques = pd.factorize(values, use_na_sentinel=True)
    except TypeError:
        codes, uniques = pd.factorize(values.astype(str), use_na_sentinel=True)
    keys = np.array([_key(u) for u in uniques] + [""], dtype=object)
    return keys[np.asarray(codes, dtype=np.int64)]


@functools.lru_cache(maxsize=1)
def _ph_cache() -> frozenset[str]:
    from ..core.lexicon import lexicon_for

    out: set[str] = set()
    for name in packs.available("lexicon"):
        try:
            out |= {h["name"] for h in lexicon_for(name).hazards if h["ph"]}
        except ToolFail:
            continue
    return frozenset(out)


def _PUBLIC_HEALTH_HAZARDS() -> frozenset[str]:
    """Hazard names any installed lexicon pack marks public_health."""
    return _ph_cache()


@functools.lru_cache(maxsize=4)
def _own_hazards(kind: str) -> tuple[tuple[str, frozenset[str]], ...]:
    """(domain lexicon, the hazard names only it knows) for every installed lexicon that has its own `kind` pack."""
    from ..core.lexicon import lexicon_for

    try:
        base = {h["name"] for h in lexicon_for(None).hazards}
    except ToolFail:
        return ()
    out = []
    for name in packs.available("lexicon"):
        if name == "default" or name not in packs.available(kind):
            continue
        try:
            own = frozenset(h["name"] for h in lexicon_for(name).hazards) - base
        except ToolFail:
            continue
        if own:
            out.append((name, own))
    return tuple(out)


def _domain_from_hazards(*columns: np.ndarray, kind: str = "checks") -> str | None:
    """The installed domain (a lexicon with its own `kind` pack) whose own hazard names the most items use, or None
    when no item names a hazard only a domain pack knows ('contamination', 'main_break'). The same choice verify_claims
    makes for its checks when no lexicon is recorded."""
    named = {str(v) for col in columns for v in np.asarray(col, dtype=object).tolist() if v}
    if not named:
        return None
    best, best_hits = None, 0
    for name, own in _own_hazards(kind):
        hits = len(named & own)
        if hits > best_hits:
            best, best_hits = name, hits
    return best


URGENT = 0.3
MAX_READ = 10_000


def _read_texts(texts: list[Any], lexicon: Any) -> dict[str, tuple[str, str, int, float, str, bool]] | None:
    """Keyword read (no embedding) of each distinct text: (claim type, hazard, life state 1/0/-1, urgency, language,
    a person who may be in danger). The last is the lexicon's own at_risk test (a word for a person, or a state such
    as 'alone', 'oxygen', 'wheelchair'), read over the whole text: the test that decides whether the lexicon may ever
    write a text false. None when there are too many to read quickly or the lexicon cannot be loaded."""
    from ..core import lexicon as lex_mod

    distinct = sorted({t for t in texts if isinstance(t, str) and t.strip()})
    if not distinct:
        return {}
    if len(distinct) > MAX_READ:
        return None
    try:
        lex = lex_mod.lexicon_for(lexicon)
    except ToolFail:
        lex = lex_mod.lexicon_for(None)
    cols, _ = lex_mod.extract(distinct, lex, classify=False)
    out = {}
    for k, text in enumerate(distinct):
        flag = cols["sig_life_safety"][k]
        urgency = cols["sig_urgency"][k]
        try:
            risk = flag is not True and lex.at_risk(lex.fix(lex_mod.norm(text)), []) is not None
        except Exception:  # noqa: BLE001
            risk = True
        out[text] = (_key(cols["sig_claim_type"][k]), _key(cols["sig_hazard"][k]),
                     1 if flag is True else (0 if flag is False else -1),
                     float(urgency) if isinstance(urgency, (int, float)) and math.isfinite(float(urgency)) else 0.0,
                     _key(cols["sig_lang"][k]), bool(risk))
    return out


@tool
def decide(
    items: Annotated[
        str | list[dict[str, Any]] | float,
        Field(description='Table with an id, p (probability the item is true) and, where someone could be hurt, life_safety; or one probability, e.g. 0.3.'),
    ],
    actions: Annotated[
        str | list[dict[str, Any]] | dict[str, Any] | None,
        Field(description="Loss table: actions pack (default: dispatch, hold_for_check, monitor, rebut_publicly), or a list like [{'name': 'dispatch', 'loss_if_true': 0, 'loss_if_false': 4, 'dismiss': false}]. Set dismiss=true on every action that stands an item down."),
    ] = None,
    checks: Annotated[
        str | list[dict[str, Any]] | dict[str, Any] | None,
        Field(description="Checks that could run first: checks pack (default: the items' lexicon pack, else 'default') or a list like [{'name': 'ping_meters', 'minutes': 2, 'cost': 0.02, 'sensitivity': 0.9, 'specificity': 0.95}] (cost in action-loss units); [] skips them."),
    ] = None,
    life_safety: Annotated[
        bool | None,
        Field(description='Status for items that carry none (and for one probability): false allows a dismissing action, true treats them as life-safety. Default: unknown, never dismissed.'),
    ] = None,
    p_field: Annotated[str | None, Field(description='Probability column (0-1).')] = None,
    id_field: Annotated[str | None, Field(description='Id column.')] = None,
    top_k: Annotated[int, Field(description='Rows to return: life-safety first, then the costliest decisions.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the decision table.')] = None,
) -> dict[str, Any]:
    """Turn probabilities into a recommended action by expected loss, for a table with a probability column (p) or a single number.

    Returns per item the lowest-loss action, expected_loss, breakeven (the p where action alt
    takes over), wait_for (a check worth running first) and voi, plus counts and a handle.
    Items that are, or may be, life-safety (including any without a life_safety value) never get
    a dismissing action. Not for estimating the probability (use verify_claims).
    """
    source: Any = items
    if isinstance(items, bool):
        raise ToolFail("items must be a table or a probability between 0 and 1", hint="Example: items=0.3 or items='claims.verified'.")
    if isinstance(items, str) and not get_store().has(items):
        text = items.strip()
        try:
            items = float(text[:-1]) / 100.0 if text.endswith("%") else float(text)
        except ValueError:
            pass
    if isinstance(items, (int, float)):
        if not 0.0 <= float(items) <= 1.0:
            raise ToolFail(f"probability {items} is outside 0-1", hint="Pass a probability such as 0.3 (for 30%).")
        df, source = pd.DataFrame({"id": ["item"], "p": [float(items)]}), None
    else:
        df = resolve(items, what="items")
    lexicon = df.attrs.get("lexicon")
    if p_field:
        p_col = require(df, p_field, "p_field")
    else:
        p_col = next((c for c in P_NAMES if c in df.columns), None)
        if p_col is None:
            numeric = [str(c) for c in df.columns if pd.api.types.is_numeric_dtype(df[c]) and not pd.api.types.is_bool_dtype(df[c])][:30]
            raise ToolFail("no probability column found", hint=f"Set p_field to a column holding probabilities between 0 and 1. Numeric columns: {numeric}")
    df, id_col = ensure_id(df, id_field)

    text_col = roles(df).text
    if text_col in (id_col, p_col):
        text_col = None
    ls = safety.life_safety(df, text_col=text_col, use_tier=True)
    state = ls.state.copy()
    filled = int((state == -1).sum()) if life_safety is not None else 0
    if life_safety is not None:
        state[state == -1] = 1 if life_safety else 0
    has_flag_col = any(c in df.columns for c in safety.FLAG_COLUMNS)
    health = safety.public_health(df)
    verdict_col = next((c for c in ("verdict", "status") if c in df.columns), None)
    verdicts = _column_keys(df, verdict_col)
    type_col = next((c for c in ("claim_type", "sig_claim_type") if c in df.columns), None)
    hazard_col = next((c for c in safety.HAZARD_COLUMNS if c in df.columns), None)
    hazards = _column_keys(df, hazard_col)
    if type_col is not None:
        types = _column_keys(df, type_col)
    else:
        types = np.array([h if h in CLAIM_TYPES else ("hazard" if h else "") for h in hazards], dtype=object)
    domain = None
    if not (isinstance(lexicon, str) and lexicon not in ("", "default", "inline")):
        domain = _domain_from_hazards(hazards, types, kind="checks")
    read_lexicon = lexicon if isinstance(lexicon, str) and lexicon not in ("", "inline") else domain

    read_ok = np.zeros(len(df), dtype=bool)
    from_text = np.zeros(len(df), dtype=bool)
    by_lexicon = 0
    unread_left = 0
    typed_by_text = 0
    if text_col is not None:
        ask = (state == -1) & np.isin(types, ["", "other"])
        if ask.any():
            cells = df[text_col]
            if isinstance(cells, pd.DataFrame):
                cells = cells.iloc[:, 0]
            texts = cells.to_numpy(dtype=object)
            got = _read_texts(texts[ask].tolist(), read_lexicon)
            if got is None:
                unread_left = int(ask.sum())
            else:
                for i in np.flatnonzero(ask):
                    read = got.get(texts[i]) if isinstance(texts[i], str) else None
                    if read is None:
                        continue
                    r_type, r_hazard, r_life, r_urgency, r_lang, r_risk = read
                    if r_life == 1:
                        state[i] = 1
                        by_lexicon += 1
                        continue
                    if not types[i] and r_type:
                        types[i] = r_type
                        from_text[i] = True
                        typed_by_text += 1
                        if r_hazard and not hazards[i]:
                            hazards[i] = r_hazard
                    physical = bool(r_hazard) and r_hazard not in CLAIM_TYPES
                    read_ok[i] = bool(r_lang) and r_lang != "other" and r_urgency < URGENT and not physical and not r_risk

    named_health = np.array([h in _PUBLIC_HEALTH_HAZARDS() for h in hazards], dtype=bool) if len(hazards) else np.zeros(len(df), dtype=bool)
    health = np.where((health == -1) & named_health, 1, health).astype(np.int8)

    used: dict[str, Any] = {"id": id_col, "p": p_col}
    life_cols = "+".join(ls.cols)
    if by_lexicon:
        life_cols = f"{life_cols}+{text_col} (lexicon)" if life_cols else f"{text_col} (lexicon)"
    if filled:
        life_cols = f"{life_cols}+argument" if life_cols else "argument"
    if life_cols:
        used["life_safety"] = life_cols
    if verdict_col:
        used["verdict"] = verdict_col

    p_raw = pd.to_numeric(df[p_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    usable = np.isfinite(p_raw) & (p_raw >= 0.0) & (p_raw <= 1.0)
    warnings: list[str] = []
    if ls.unreadable:
        warnings.append(f"{ls.unreadable} life_safety values are neither true nor false: treated as life-safety")
    overridden = safety.override_warning(ls)
    if overridden:
        warnings.append(overridden)
    if len(p_raw) and np.isfinite(p_raw).any() and float(np.nanmax(p_raw)) > 1.0 and float(np.nanmedian(p_raw)) > 1.0:
        raise ToolFail(f"'{p_col}' holds values above 1 (median {sig(np.nanmedian(p_raw))}); probabilities must be between 0 and 1",
                       hint="Set p_field to a probability column, or divide percentages by 100 first (query_data can derive a column).")
    life_all = state == 1
    assumed = life_all & ~usable
    keep = usable | life_all
    skipped = ~keep
    if int(skipped.sum()):
        open_ = int((skipped & (state == -1)).sum())
        warnings.append(f"{int(skipped.sum())} rows skipped: no probability between 0 and 1 in '{p_col}'"
                        + (f" ({open_} of them of unknown life-safety status: decide them once they have one)" if open_ else ""))
    if int(assumed.sum()):
        warnings.append(f"{int(assumed.sum())} life-safety items had no usable probability: kept and treated as true")
    if not keep.any():
        return ok("no items with a usable probability; nothing decided", total=0, used=used, warnings=warnings or None,
                  hint=f"Check p_field: '{p_col}' has no values between 0 and 1.")
    ids = df[id_col].to_numpy()[keep]
    p = np.where(assumed, 1.0, p_raw)[keep]
    state, assumed = state[keep], assumed[keep]
    health, verdicts, types, hazards, read_ok = health[keep], verdicts[keep], types[keep], hazards[keep], read_ok[keep]
    from_text = from_text[keep]
    life = state == 1
    unknown = state == -1
    guard = state != 0
    health_hold = (health == 1) & ~guard
    n_unknown = int(unknown.sum())
    if n_unknown:
        warnings.append(f"{n_unknown} items have no life_safety value: not given a dismissing action; set life_safety=false (column or argument) to allow one")
    n = len(p)

    action_list, action_settings, action_label = _entries(actions, "actions", _ACTION_EXAMPLE)
    if not action_list:
        raise ToolFail("actions is empty", hint=_ACTION_EXAMPLE)
    loss_of = {a["name"]: (_number(a, "loss_if_true", "action", _ACTION_EXAMPLE), _number(a, "loss_if_false", "action", _ACTION_EXAMPLE))
               for a in action_list}
    free = [name for name, (lt_, lf_) in loss_of.items() if lt_ == 0 and lf_ == 0]
    if free:
        raise ToolFail(f"action '{free[0]}' has loss_if_true = loss_if_false = 0",
                       hint="An action that costs nothing whether the item is real or not would always win; give it the loss it really carries.")
    stated = {a["name"]: _yes_no(a, "dismiss") for a in action_list}
    rebuts = {a["name"]: bool(_yes_no(a, "rebut")) for a in action_list}
    holds = {a["name"]: bool(_yes_no(a, "holds")) for a in action_list}
    named_down = {name: bool(_STANDS_DOWN.search(re.sub(r"[\s\-]+", "_", name))) for name in stated}
    position = {a["name"]: k for k, a in enumerate(action_list)}
    responding = [name for name in stated if not stated[name] and not named_down[name]]
    does_least = dict.fromkeys(stated, False)
    if responding:
        committing = [name for name in responding if not holds[name]] or responding
        guard_pick = min(committing, key=lambda k: (loss_of[k][0], -loss_of[k][1], position[k]))
        floor = min(lf_ for _, lf_ in loss_of.values())
        for name in responding:
            does_least[name] = (name != guard_pick and not holds[name] and loss_of[name][1] == floor
                                and floor < loss_of[guard_pick][1])
        lt_g, lf_g = loss_of[guard_pick]
        for name in responding:
            if holds[name] and name != guard_pick and loss_of[name][0] <= lt_g and loss_of[name][1] <= lf_g and guard.any():
                warnings.append(f"action '{name}' (holds=true) costs no more than '{guard_pick}' whether the item is real or not: "
                                "life-safety and unknown items get it whatever p says; give it the loss it carries if a real item gets only it")
    unflagged = [name for name, flag in stated.items() if flag is None]
    if guard.any() and unflagged:
        raise ToolFail(f"{int(guard.sum())} items are life-safety (or of unknown status) and action(s) {unflagged[:6]} do not say whether they dismiss",
                       hint="Add dismiss=true to every action that stands an item down (monitor, ignore, rebut) and dismiss=false to the others. "
                            "Or pass life_safety=false if no item without a value could hurt anyone. " + _ACTION_EXAMPLE)
    if guard.any() and responding:
        _refuse_dominating(guard_pick, committing, loss_of, holds)
    stands_down = {name: bool(stated[name]) or named_down[name] or does_least[name] for name in stated}
    unproven = {name: not stands_down[name] and name != guard_pick and not holds[name] for name in stated} if responding else dict.fromkeys(stated, False)
    bars_guard = {name: stands_down[name] or unproven[name] for name in stated}
    if guard.any():
        for name in stated:
            if stated[name] is False and named_down[name]:
                warnings.append(f"action '{name}' is flagged dismiss=false but its name says it stands an item down: "
                                "never chosen for life-safety or unknown items; rename it or set dismiss=true")
            elif does_least[name]:
                warnings.append(f"action '{name}' costs least of all if the item is false (loss_if_false {sig(loss_of[name][1])}), so it does "
                                "the least: never chosen for life-safety or unknown items; set holds=true if it keeps the item open")
        loose = [name for name in stated if unproven[name]]
        if loose:
            warnings.append(f"action(s) {', '.join(repr(x) for x in loose[:4])} neither cost least if the item is real (as {guard_pick!r} does) "
                            "nor say holds=true: never chosen for life-safety or unknown items; set holds=true on an action that keeps the item open")
    action_list = sorted(action_list, key=lambda a: bars_guard[a["name"]])
    names = [a["name"] for a in action_list]
    loss_true = [loss_of[name][0] for name in names]
    loss_false = [loss_of[name][1] for name in names]
    dismisses = [bool(stated[name]) for name in names]
    barred_guard = [bars_guard[name] for name in names]
    barred_health = [stands_down[name] and not rebuts[name] for name in names]
    unit = str(action_settings.get("unit", "loss units"))
    inherited = None
    if "life_safety_multiplier" not in action_settings:
        inherited = _entries(None, "actions", _ACTION_EXAMPLE)[1].get("life_safety_multiplier")
    multiplier = _number({"name": "pack", **action_settings, **({"life_safety_multiplier": inherited} if inherited is not None else {})},
                         "life_safety_multiplier", "actions", "Set life_safety_multiplier to 1 or more.", default=1.0, lo=1.0)
    rebut_max_p = _number({"name": "pack", **action_settings}, "rebut_max_p", "actions", "Set rebut_max_p between 0 and 1, e.g. 0.1.", default=0.1, lo=0.0, hi=1.0)
    if guard.any() and all(barred_guard):
        raise ToolFail(f"every action dismisses (by flag or by name), but {int(guard.sum())} items are life-safety (or of unknown status) and can never be dismissed",
                       hint="Add an action with dismiss=false whose name does not say it stands an item down, such as dispatch. " + _ACTION_EXAMPLE)
    if health_hold.any() and all(barred_health):
        raise ToolFail(f"every action dismisses, but {int(health_hold.sum())} items are public-health claims, which only a public rebuttal may stand down",
                       hint="Add an action with dismiss=false (such as hold_for_check), or mark the correction action rebut=true. " + _ACTION_EXAMPLE)
    verdict_actions = action_settings.get("verdict_actions") or {}
    if not isinstance(verdict_actions, dict):
        raise ToolFail("verdict_actions in the actions pack must map a verdict to an action name",
                       hint='Example: "verdict_actions": {"refuted": "rebut_publicly"}, or remove it.')
    refuted_action = verdict_actions.get("refuted")
    if refuted_action is not None and refuted_action not in names:
        warnings.append(f"verdict_actions names '{refuted_action}', which is not one of the actions: refuted items are decided by expected loss")
        refuted_action = None
    refuted = verdicts == "refuted"
    by_verdict = refuted & ~guard & (health != 1) if refuted_action is not None else np.zeros(n, dtype=bool)

    from_hazards = False
    if checks is None and isinstance(lexicon, str) and lexicon not in ("", "default", "inline") and lexicon in packs.available("checks"):
        checks, from_lexicon = lexicon, True
    else:
        from_lexicon = False
        if checks is None and domain is not None:
            checks, from_hazards = domain, True
    check_list, check_settings, check_label = _entries(checks, "checks", _CHECK_EXAMPLE)
    check_names = [c["name"] for c in check_list]
    sens = [_number(c, "sensitivity", "check", _CHECK_EXAMPLE, lo=0.0, hi=1.0) for c in check_list]
    spec = [_number(c, "specificity", "check", _CHECK_EXAMPLE, lo=0.0, hi=1.0) for c in check_list]
    cost = [_number(c, "cost", "check", _CHECK_EXAMPLE, default=0.0, lo=0.0) for c in check_list]
    mins = [_number(c, "minutes", "check", _CHECK_EXAMPLE, default=0.0, lo=0.0) for c in check_list]
    for_types = [_names_list(c, "claim_types") for c in check_list]
    for_hazards = [_names_list(c, "hazards") for c in check_list]
    wait_rate = _number({"name": "pack", **check_settings}, "wait_loss_per_min_if_true", "checks", "Set wait_loss_per_min_if_true to 0 or more.", default=0.0, lo=0.0)
    n_chk = len(check_names)
    pairs = pd.Series([f"{t}\x00{h}" for t, h in zip(types, hazards)], dtype=object)
    pair_codes, pair_keys = pd.factorize(pairs)
    fits = np.ones((len(pair_keys), n_chk), dtype=bool)
    for u, key in enumerate(pair_keys):
        t, h = str(key).split("\x00", 1)
        for j in range(n_chk):
            fits[u, j] = (for_types[j] is None or t in for_types[j]) and (for_hazards[j] is None or not h or h in for_hazards[j])
    applies = fits[np.asarray(pair_codes, dtype=np.int64)] if n_chk else np.zeros((n, 0), dtype=bool)

    act_types = {a["name"]: _names_list(a, "claim_types", "action") for a in action_list}
    act_for = [act_types[name] for name in names]
    restricted = np.zeros((n, len(names)), dtype=bool)
    if any(t is not None for t in act_for):
        combos = pd.Series([f"{t}\x00{h}\x00{s_}\x00{int(r_)}\x00{int(x_)}" for t, h, s_, r_, x_ in zip(types, hazards, state, read_ok, from_text)], dtype=object)
        combo_codes, combo_keys = pd.factorize(combos)
        cut = np.zeros((len(combo_keys), len(names)), dtype=bool)
        for u, key in enumerate(combo_keys):
            t, h, s_, r_, x_ = str(key).split("\x00", 4)
            if s_ == "1" or not t or (s_ == "-1" and (t == "other" or x_ == "1") and r_ != "1"):
                continue
            physical = bool(h) and h not in CLAIM_TYPES
            for j, allowed_types in enumerate(act_for):
                if allowed_types is not None and t not in allowed_types and h not in allowed_types and not (physical and "hazard" in allowed_types):
                    cut[u, j] = True
        restricted = cut[np.asarray(combo_codes, dtype=np.int64)]
        static = (guard[:, None] & np.array(barred_guard, dtype=bool)[None, :]) | (health_hold[:, None] & np.array(barred_health, dtype=bool)[None, :])
        nothing_left = (static | restricted).all(axis=1)
        restricted[nothing_left] = False
    n_restricted = int(restricted.any(axis=1).sum())

    lt, lf = device.tensor(loss_true), device.tensor(loss_false)
    bar_g = device.tensor(np.array(barred_guard, dtype=bool), dtype=None)
    bar_h = device.tensor(np.array(barred_health, dtype=bool), dtype=None)
    se, sp, fee, wait = device.tensor(sens), device.tensor(spec), device.tensor(cost), device.tensor(mins) * wait_rate
    tiny = 1e-9 * max(1.0, max(abs(x) for x in loss_true + loss_false))
    n_act = len(names)
    inf = float("inf")

    def losses(prob: torch.Tensor, scale: torch.Tensor, bar: torch.Tensor) -> torch.Tensor:
        """Expected loss of every action at probability `prob` ([rows] or [rows, checks]); barred actions are inf."""
        lead = (-1,) + (1,) * (prob.dim() - 1)
        out = prob.unsqueeze(-1) * scale.view(*lead, 1) * lt + (1.0 - prob.unsqueeze(-1)) * lf
        return torch.where(bar.view(bar.shape[0], *((1,) * (prob.dim() - 1)), n_act), torch.full_like(out, inf), out)

    def first_lowest(loss: torch.Tensor) -> torch.Tensor:
        """Index of the lowest loss per row; actions within rounding error of it tie, and a tie goes to the earlier
        (responding) action. This also keeps CPU and GPU on the same choice."""
        return (loss <= loss.amin(dim=1, keepdim=True) + tiny).to(torch.int8).argmax(dim=1)

    parts: dict[str, list[torch.Tensor]] = {k: [] for k in ("el", "best", "alt", "even", "net", "top")}
    block = device.row_chunk(max(1, n_chk) * n_act * 6 + n_act * 6)
    for start in range(0, n, block):
        prob = device.tensor(p[start : start + block])
        safe = device.tensor(guard[start : start + block], dtype=None)
        held = device.tensor(health_hold[start : start + block], dtype=None)
        bar = (safe[:, None] & bar_g[None, :]) | (held[:, None] & bar_h[None, :]) | device.tensor(restricted[start : start + block], dtype=None)
        hurt = device.tensor(life[start : start + block], dtype=None)
        scale = torch.where(hurt, torch.full_like(prob, multiplier), torch.ones_like(prob))
        el = losses(prob, scale, bar)
        best = first_lowest(el)
        rest = el.scatter(1, best[:, None], inf)
        alt = first_lowest(rest)
        has_alt = torch.isfinite(rest.gather(1, alt[:, None]).squeeze(1))
        slope = scale[:, None] * lt - lf
        gap = slope.gather(1, best[:, None]) - slope
        cross = (lf - lf[best][:, None]) / torch.where(gap != 0, gap, torch.ones_like(gap))
        reachable = torch.isfinite(el) & (gap != 0) & (cross >= 0) & (cross <= 1) & (torch.arange(n_act, device=el.device) != best[:, None])
        runner_cross = cross.gather(1, alt[:, None]).squeeze(1)
        runner_ok = has_alt & reachable.gather(1, alt[:, None]).squeeze(1)
        same_side = (cross >= prob[:, None]) == (runner_cross >= prob)[:, None]
        reachable = reachable & (same_side | ~runner_ok[:, None])
        away = torch.where(reachable, (cross - prob[:, None]).abs(), torch.full_like(cross, inf))
        taker = (away <= away.amin(dim=1, keepdim=True) + 1e-12).to(torch.int8).argmax(dim=1)
        found = torch.isfinite(away.gather(1, taker[:, None]).squeeze(1))
        even = torch.where(found, cross.gather(1, taker[:, None]).squeeze(1), torch.full_like(prob, math.nan))
        parts["el"].append(el)
        parts["best"].append(best)
        parts["alt"].append(torch.where(found, taker, torch.where(has_alt, alt, torch.full_like(alt, -1))))
        parts["even"].append(even)
        if n_chk:
            col = prob[:, None]
            says_yes = col * se + (1.0 - col) * (1.0 - sp)
            says_no = 1.0 - says_yes
            if_yes = torch.where(says_yes > 0, col * se / says_yes.clamp_min(1e-300), col.expand_as(says_yes))
            if_no = torch.where(says_no > 0, col * (1.0 - se) / says_no.clamp_min(1e-300), col.expand_as(says_no))
            after = says_yes * losses(if_yes, scale, bar).amin(dim=-1) + says_no * losses(if_no, scale, bar).amin(dim=-1)
            gain = (el.gather(1, best[:, None]) - after).clamp_min(0.0)
            net = gain - fee - col * scale[:, None] * wait
            fit = device.tensor(applies[start : start + block], dtype=None)
            net = torch.where(fit, net, torch.full_like(net, -inf))
            parts["net"].append(net)
            parts["top"].append((net >= net.amax(dim=1, keepdim=True) - tiny).to(torch.int8).argmax(dim=1))
    el = device.numpy(torch.cat(parts["el"]))
    best = device.numpy(torch.cat(parts["best"]))
    alt = device.numpy(torch.cat(parts["alt"]))
    even = device.numpy(torch.cat(parts["even"]))
    if by_verdict.any():
        v = names.index(refuted_action)
        alt = np.where(by_verdict, np.where(best != v, best, alt), alt)
        best = np.where(by_verdict, v, best)
        even = np.where(by_verdict, np.nan, even)
    hold_name = next((name for name in names if holds[name]), None)
    ph_hold = (health == 1) & (state != 1) & ~refuted & (verdicts != "confirmed")
    if hold_name is not None and ph_hold.any():
        h = names.index(hold_name)
        alt = np.where(ph_hold, np.where(best != h, best, alt), alt)
        best = np.where(ph_hold, h, best)
        even = np.where(ph_hold, np.nan, even)
    else:
        ph_hold = np.zeros(n, dtype=bool)
    chosen = el[np.arange(n), best]
    if bool((guard & np.array(barred_guard, dtype=bool)[best]).any()) or bool((health_hold & np.array(barred_health, dtype=bool)[best]).any()):
        raise RuntimeError("a life-safety or public-health item was given a dismissing action")
    allowed = [j for j, flag in enumerate(barred_guard) if not flag] or list(range(n_act))
    protective = names.index(guard_pick) if responding else min(allowed, key=lambda j: (loss_true[j], -loss_false[j], j))
    act_now = life & (best == protective)
    holds_arr = np.array([holds[name] for name in names], dtype=bool)
    if bool((guard & (best != protective) & ~holds_arr[best]).any()):
        raise RuntimeError("a life-safety or unknown item was given an action that neither protects nor holds it")
    if n_chk:
        net = device.numpy(torch.cat(parts["net"]))
        top = device.numpy(torch.cat(parts["top"]))
        top_net = net[np.arange(n), top]
        worth = (top_net > tiny) & ~act_now & ~by_verdict
        net = np.where(applies, net, np.nan)
    else:
        net = np.zeros((n, 0))
        top, top_net, worth = np.zeros(n, dtype=int), np.zeros(n), np.zeros(n, dtype=bool)
    rebut = ~guard & (refuted | (p <= rebut_max_p)) & ~assumed if any(rebuts.values()) else np.zeros(n, dtype=bool)

    name_arr, check_arr = np.array(names, dtype=object), np.array(check_names + [None], dtype=object)
    table = pd.DataFrame({
        id_col: ids,
        "p": np.where(assumed, np.nan, p),
        "action": name_arr[best],
        "expected_loss": chosen,
        "breakeven": even,
        "alt": np.where(alt >= 0, name_arr[np.clip(alt, 0, None)], None),
        "wait_for": np.where(worth, check_arr[np.where(worth, top, -1)], None),
        "wait_min": np.where(worth, np.array(mins + [np.nan])[np.where(worth, top, -1)], np.nan),
        "voi": np.where(worth, top_net, 0.0),
        "life_safety": pd.array(np.where(unknown, None, life).tolist(), dtype="boolean"),
        "reason": np.where(by_verdict, "verdict refuted", np.where(ph_hold, "public health: held for a check",
                           np.where(unknown & restricted.any(axis=1) & holds_arr[best], "status unknown, no hazard read: held for a check", None))),
        "rebut": rebut,
    })
    for j, name in enumerate(names):
        table[f"loss_{name}"] = np.where(np.isfinite(el[:, j]), el[:, j], np.nan)
    for j, name in enumerate(check_names):
        table[f"voi_{name}"] = net[:, j]
    order = np.lexsort((np.arange(n), np.where(life, -p, -np.round(chosen, 9)), ~life))
    table = table.iloc[order].reset_index(drop=True)
    handle = save(table, save_as=save_as, source=source, suffix="decisions", kind="decisions",
                  note=f"decide: {action_label} actions, {check_label} checks", roles_map={"id": id_col})

    def text(value: Any) -> str | None:
        return None if value is None or (isinstance(value, float) and math.isnan(value)) or value is pd.NA else str(value)

    rows = []
    for rec in table.head(top_k).to_dict("records"):
        row = {
            "id": snippet(rec[id_col], 64) if isinstance(rec[id_col], str) else rec[id_col],
            "p": sig(rec["p"], 3),
            "action": rec["action"],
            "expected_loss": sig(rec["expected_loss"], 3),
            "breakeven": sig(rec["breakeven"], 3),
            "alt": text(rec["alt"]),
            "wait_for": text(rec["wait_for"]),
            "voi": sig(rec["voi"], 3),
        }
        if rec["life_safety"] is not pd.NA and bool(rec["life_safety"]):
            row["life_safety"] = True
        if text(rec["reason"]):
            row["reason"] = rec["reason"]
        if rec["rebut"]:
            row["rebut"] = True
        rows.append(row)
    shown, more = cap(rows, top_k)
    more = n - len(shown)

    tally = table["action"].value_counts()
    counts = {name: int(tally[name]) for name in names if name in tally.index}
    waiting = table["wait_for"].dropna().value_counts()
    waits = {name: int(waiting[name]) for name in check_names if name in waiting.index}
    n_life, n_rebut = int(life.sum()), int(rebut.sum())
    extras = []
    if n_unknown and not has_flag_col:
        extras.append(f"; {n_unknown:,} life-safety status unknown")
    n_skipped = int(skipped.sum())
    if n_skipped:
        open_skipped = int((skipped & (ls.state == -1)).sum()) if life_safety is None else 0
        extras.append((f"; {n_skipped:,} skipped without p ({open_skipped:,} of unknown life-safety status)", f"; {n_skipped:,} skipped without p")
                      if open_skipped else f"; {n_skipped:,} skipped without p")
    if n == 1:
        first = rows[0]
        summary = f"p {first['p'] if first['p'] is not None else 'unknown'}: {first['action']}"
        summary += f" ({first['reason']})" if first.get("reason") else ""
        summary += f", expected loss {first['expected_loss']} {unit}"
        if first["breakeven"] is not None:
            summary += f"; switches to {first['alt']} at p {first['breakeven']}"
        if first["wait_for"]:
            summary += f"; {first['wait_for']} first is worth {first['voi']}"
        if n_rebut:
            extras.append("; rebut publicly (draft)")
    else:
        safety_note = f"; {n_life:,} life-safety, none dismissed" if n_life else ""
        summary = snippet(f"{n:,} items: " + ", ".join(f"{name} {count:,}" for name, count in counts.items()), 160 - len(safety_note)) + safety_note
        if n_rebut:
            extras.append(f"; {n_rebut:,} to rebut publicly (drafts)")
        if waits:
            lead = max(waits, key=lambda k: waits[k])
            extras.append((f"; {sum(waits.values()):,} worth a check first (mostly {lead})", f"; {sum(waits.values()):,} worth a check first"))
    for extra in extras:
        for option in (extra if isinstance(extra, tuple) else (extra,)):
            if len(summary) + len(option) <= 160:
                summary += option
                break

    assumptions = [
        f"the {action_label} loss table is a judgement in {unit}, not a measurement; change it in the actions pack or pass actions=[...]",
        "p is used as if it were a probability; verify_claims p is an evidence score, so breakevens are indicative",
    ]
    if n_chk:
        assumptions.append(f"check sensitivity, specificity, cost and minutes ({check_label}) are assumed; waiting costs {sig(wait_rate)} {unit} per minute if the item is true"
                           + (f"; the {check_label} checks pack was chosen because the items were read with the {check_label} lexicon" if from_lexicon else "")
                           + (f"; the {check_label} checks pack was chosen from the items' hazard names (no lexicon recorded); pass checks='default' to override" if from_hazards else ""))
        if any(t is not None for t in for_types):
            assumptions.append("a check that lists claim_types is offered only for items of those types"
                               + (f" (read from '{type_col}')" if type_col else (f" (read from '{hazard_col}')" if hazard_col else (f" (claim types read from '{text_col}' with the lexicon)" if typed_by_text else "; these items have no claim_type, so none of those checks is offered"))))
        check_unit = check_settings.get("unit")
        if check_unit and "unit" in action_settings and str(check_unit) != unit:
            warnings.append(f"checks are priced in {check_unit} but actions in {unit}: voi and wait_for mix the two; pass checks priced in {unit}, or checks=[]")
        elif check_unit and "unit" not in action_settings:
            warnings.append(f"actions state no unit but checks are priced in {check_unit}: voi and wait_for assume one unit; pass checks priced like your actions, or checks=[]")
    if n_life or n_unknown:
        blocked = [name for name, flag in zip(names, barred_guard) if flag]
        assumptions.append("life-safety and unknown items" + (f": {', '.join(blocked)} never chosen for them" if blocked else "")
                           + (f"; loss if true x{sig(multiplier)} for life-safety items" + (" (the default pack's life_safety_multiplier)" if inherited is not None else "") if n_life else "")
                           + (f"; life-safety items never told to wait before {names[protective]}" if n_chk and n_life else ""))
    if n_restricted:
        offered = "; ".join(f"{name} only for {', '.join(sorted(t))}" for name, t in zip(names, act_for) if t is not None)
        assumptions.append(f"{offered} (or a named hazard), unless an item is life-safety or unread: {n_restricted:,} items not offered it"
                           + ("; type 'other' items of unknown status count as read when the lexicon reads their language and finds no hazard, urgency or person who may be in danger"
                              if bool((read_ok & restricted.any(axis=1)).any()) else ""))
    elif any(t is not None for t in act_for) and not (types != "").any():
        limited = ", ".join(name for name, t in zip(names, act_for) if t is not None)
        assumptions.append(f"no claim_type or hazard column: {limited} offered for every item; run extract_signals to read claim types")
    unread_other = int(((state == -1) & ((types == "other") | from_text) & ~read_ok).sum()) if any(t is not None for t in act_for) else 0
    if unread_other and not unread_left:
        limited = ", ".join(name for name, t in zip(names, act_for) if t is not None)
        assumptions.append(f"{unread_other:,} items of type other (or typed from their text) and unknown status not read (no text, a language the lexicon "
                           f"does not read, urgent wording, a physical hazard or a person who may be in danger): {limited} kept open for them")
    if unread_left:
        assumptions.append(f"{unread_left:,} items of type other or none not read with the lexicon (over {MAX_READ:,} texts): every action stays open for them; run extract_signals first")
    if by_lexicon:
        warnings.append(f"{by_lexicon:,} items without a life_safety value read as life-safety from their text (lexicon): treated as life-safety")
    if not has_flag_col and life_safety is None:
        assumptions.append("no life_safety column: items without a hazard or text signal are treated as unknown and never dismissed")
    if by_verdict.any():
        assumptions.append(f"refuted items known not to be life-safety get {refuted_action} whatever p says (reason 'verdict refuted'); a public draft needs approval")
    if health_hold.any():
        allowed_h = [name for name, flag in zip(names, barred_health) if not flag and stated[name]]
        assumptions.append("public-health items are held: no dismissing action" + (f" other than {', '.join(allowed_h)}" if allowed_h else ""))
    return ok(
        snippet(summary, 160),
        rows=shown,
        more=more,
        total=n,
        counts=counts,
        waits=waits or None,
        life_safety=n_life or None,
        unknown_life_safety=n_unknown or None,
        rebut=n_rebut or None,
        unit=unit,
        handle=handle,
        used=used,
        assumptions=assumptions,
        warnings=warnings or None,
    )
