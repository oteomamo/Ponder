"""assess_efficiency: how fast, how loaded and how costly a process is, now and as proposed.

The process is a chain of stages. Each stage is an M/M/c queue; arrivals thin out
by pass rates and grow by rework loops (a Jackson network, solved as a linear
system). Every number comes from one batched closed form on the compute device:
the point estimate is a batch of one, the sensitivity table a batch of
perturbed inputs, and the Monte Carlo a batch of `runs` draws.

Waits are the Erlang C steady state wherever the operating horizon is long enough
to reach it. Near or above capacity, or when jobs are long compared with the
horizon, the wait is the average over the horizon for a system that starts empty
(see `_kernel`); that figure agrees with the exact transient M/M/c chain.
"""

from __future__ import annotations

import difflib
import json
import math
import re
from dataclasses import dataclass
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, arrival_column, cap, device, dumps, merged, ok, pct, resolve, roles, seconds, sig, snippet, tool
from ..core.data import normalize
from ..core.packs import deep_merge

READ_ONLY = True

STAGE_KEYS = ("name", "servers", "minutes", "pass_rate", "error_rate", "rework_to", "cost_per_hour", "low", "high")
PLACE_KEYS = ("remove", "after", "before")
OUTCOME_KEYS = ("positives_per_hour", "share_positive", "false_positive_rate", "false_negative_rate")
ECON_KEYS = ("truck_roll_cost", "truck_roll_hours", "crew_hour_cost", "call_cost", "missed_hazard_cost", "customers_per_incident")
ECON_META = ("currency", "verified")
ECON_CONTROL = ("extends", "replace")
LOG_COLUMNS: dict[str, tuple[str, ...]] = {
    "case": ("case_id", "case", "item_id", "ticket_id", "incident_id", "report_id", "claim_id", "task_id", "job_id", "order_id", "id"),
    "stage": ("stage", "step", "activity", "phase", "queue", "state", "status", "task"),
    "start": ("start", "start_time", "started_at", "started", "begin", "begin_time", "start_ts", "time_start", "t_start"),
    "end": ("end", "end_time", "ended_at", "ended", "finish", "finish_time", "finished_at", "completed_at", "complete_time", "end_ts", "time_end", "t_end"),
}
STAGE_HINT = "[{'name': 'review', 'servers': 4, 'minutes': 6, 'pass_rate': 0.4}]"

MAX_STAGES = 40
STAGE_ECHO = 12
CHANGE_ECHO = 8
BUDGET = 3900
MAX_RUNS = 200_000
SENS_STEP = 0.2
EPS = 1e-12
AT_CAPACITY = 1e-9
TRANSIENT_GAP = 0.9
SNAP_LOW, SNAP_HIGH = 0.8, 0.95
HALF_JOB = 0.5
MIN_RUNS = 100
OBSERVED_GAP = 0.8
QUAD = 24
_x, _w = np.polynomial.legendre.leggauss(QUAD)
_NODES = (_x + 1.0) / 2.0
_WEIGHTS = _w * _NODES


@dataclass(frozen=True)
class _Stage:
    name: str
    servers: float
    minutes: float
    pass_rate: float = 1.0
    error_rate: float = 0.0
    rework_to: str | None = None
    cost_per_hour: float = 0.0
    low: float | None = None
    high: float | None = None


@dataclass(frozen=True)
class _Outcome:
    share: float | None
    positives: float | None
    fpr: float
    fnr: float
    fd_cost: float
    miss_cost: float


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def _key(name: Any) -> str:
    return " ".join(str(name).split()).casefold()


def _norm(name: Any) -> str:
    """A column or key name for matching: 'Case ID', 'case-id' and 'case_id' are the same name."""
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _parse_json(value: Any, what: str) -> Any:
    """JSON text given for a structured argument becomes the object it holds; anything else is returned as it is."""
    if isinstance(value, str) and value.strip()[:1] in ("[", "{"):
        try:
            return json.loads(value)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"{what} looks like JSON but does not parse: {exc}", hint=f"Pass {what} as a list or object rather than as text.") from exc
    return value


def _lower(raw: dict[str, Any]) -> dict[str, Any]:
    out = {str(k).strip().lower(): v for k, v in raw.items()}
    if "name" not in out and "stage" in out:
        out["name"] = out.pop("stage")
    return out


def _number(raw: Any, key: str, where: str, *, lo: float = 0.0, hi: float | None = None, lo_open: bool = False, hi_open: bool = False) -> float:
    try:
        x = float("nan") if isinstance(raw, bool) else float(raw)
    except (TypeError, ValueError):
        x = float("nan")
    good = math.isfinite(x) and (x > lo if lo_open else x >= lo) and (hi is None or (x < hi if hi_open else x <= hi))
    if not good:
        rule = f"{'>' if lo_open else '>='} {sig(lo)}" + ("" if hi is None else f" and {'<' if hi_open else '<='} {sig(hi)}")
        raise ToolFail(f"{where}: {key}={raw!r} is not valid", hint=f"{key} must be a number {rule}.")
    return x


def _check_keys(raw: dict[str, Any], allowed: tuple[str, ...], where: str, ignored: set[str]) -> None:
    """A misspelt key fails (it would silently change the answer); an unrelated extra key is ignored and reported."""
    for key in raw:
        if key in allowed:
            continue
        close = difflib.get_close_matches(key, allowed, n=1, cutoff=0.6)
        if close:
            raise ToolFail(f"{where}: unknown key '{key}'", hint=f"Did you mean '{close[0]}'? Valid keys: {list(allowed)}")
        ignored.add(key)


def _stage(raw: dict[str, Any], base: _Stage | None) -> _Stage:
    """One validated stage from `raw`; fields `raw` leaves out come from `base` (an override) or the defaults."""
    name = base.name if base else " ".join(str(raw["name"]).split())
    where = f"stage '{name}'"

    def given(key: str) -> bool:
        return key in raw and not _missing(raw[key])

    if given("minutes"):
        minutes = _number(raw["minutes"], "minutes", where)
    elif base:
        minutes = base.minutes
    else:
        raise ToolFail(f"{where} has no minutes", hint=f"Give minutes, the mean service time per item, e.g. {STAGE_HINT}")
    if given("servers"):
        servers = _number(raw["servers"], "servers", where)
    elif base:
        servers = base.servers
    elif minutes == 0:
        servers = 0.0
    else:
        raise ToolFail(f"{where} has no servers", hint="Give servers, how many work in parallel; or minutes 0 for instant automation.")
    if minutes > 0 and servers == 0:
        raise ToolFail(f"{where} takes {sig(minutes)} minutes but has 0 servers", hint="Set servers >= 1, or minutes 0 for instant automation.")

    def rate(key: str, default: float, **limits: Any) -> float:
        return _number(raw[key], key, where, **limits) if given(key) else (getattr(base, key) if base else default)

    pass_rate = rate("pass_rate", 1.0, lo_open=True, hi=1.0)
    error_rate = rate("error_rate", 0.0, hi=1.0, hi_open=True)
    cost = rate("cost_per_hour", 0.0)
    rework_to = (None if _missing(raw["rework_to"]) else " ".join(str(raw["rework_to"]).split())) if "rework_to" in raw else (base.rework_to if base else None)

    keep = base is not None and minutes == base.minutes
    low = (None if _missing(raw["low"]) else _number(raw["low"], "low", where)) if "low" in raw else (base.low if keep else None)
    high = (None if _missing(raw["high"]) else _number(raw["high"], "high", where)) if "high" in raw else (base.high if keep else None)
    if (low is not None and low > minutes) or (high is not None and high < minutes):
        raise ToolFail(f"{where}: need low <= minutes <= high, got low={low}, minutes={sig(minutes)}, high={high}", hint="low and high bound minutes for the simulation.")
    return _Stage(name, servers, minutes, pass_rate, error_rate, rework_to, cost, low, high)


def _names(stages: list[_Stage]) -> list[str]:
    return [s.name for s in stages]


def _stage_list(records: list[dict[str, Any]], warnings: list[str]) -> list[_Stage]:
    if len(records) > MAX_STAGES:
        raise ToolFail(f"{len(records)} stages given; at most {MAX_STAGES} are supported", hint="Merge minor steps into their neighbours.")
    stages: list[_Stage] = []
    ignored: set[str] = set()
    for i, raw0 in enumerate(records):
        raw = _lower(raw0)
        if _missing(raw.get("name")):
            raise ToolFail(f"stage {i + 1} has no name", hint=f"Each stage needs name, servers and minutes, e.g. {STAGE_HINT}")
        _check_keys(raw, STAGE_KEYS, f"stage '{raw['name']}'", ignored)
        stage = _stage(raw, None)
        if _key(stage.name) in {_key(s.name) for s in stages}:
            raise ToolFail(f"two stages are named '{stage.name}'", hint="Give every stage a distinct name.")
        stages.append(stage)
    if ignored:
        warnings.append(f"ignored stage keys {sorted(ignored)}; valid keys: {', '.join(STAGE_KEYS)}")
    return stages


def _show(value: Any) -> str:
    return "none" if value is None else (value if isinstance(value, str) else f"{sig(value, 3):,}")


def _place(stages: list[_Stage], raw: dict[str, Any], name: str) -> tuple[int, str]:
    """Where an inserted or moved stage goes: after `after`, before `before`, else at the end."""
    keys = [_key(s.name) for s in stages]
    for word, shift in (("after", 1), ("before", 0)):
        if not _missing(raw.get(word)):
            if _key(raw[word]) not in keys:
                raise ToolFail(f"stage '{name}': {word}='{raw[word]}' is not a stage", hint=f"Stages: {_names(stages)}")
            at = keys.index(_key(raw[word]))
            return at + shift, f"{word} {stages[at].name}"
    return len(stages), "at end"


def _apply(base: list[_Stage], overrides: Any, warnings: list[str]) -> tuple[list[_Stage], list[str]]:
    """The proposed process: baseline stages with overrides applied in order. Also returns what changed, one line each."""
    example = "[{'name': 'review', 'minutes': 2}, {'name': 'manual dedup', 'remove': True}, {'name': 'auto verify', 'servers': 0, 'minutes': 0, 'pass_rate': 0.4, 'after': 'intake'}]"
    if not isinstance(overrides, (list, tuple)) or not all(isinstance(o, dict) for o in overrides):
        raise ToolFail("proposed must be a list of stage overrides", hint=f"Example: {example}")
    stages = list(base)
    changes: list[str] = []
    ignored: set[str] = set()
    lookalikes: list[str] = []
    for raw0 in overrides:
        raw = _lower(raw0)
        if _missing(raw.get("name")):
            raise ToolFail("a proposed override has no name", hint=f"Stages: {_names(stages)}. Example: {example}")
        name = " ".join(str(raw["name"]).split())
        _check_keys(raw, STAGE_KEYS + PLACE_KEYS, f"proposed '{name}'", ignored)
        keys = [_key(s.name) for s in stages]
        at = keys.index(_key(name)) if _key(name) in keys else None
        if raw.get("remove") in (True, 1, "true", "True", "yes"):
            if at is None:
                raise ToolFail(f"cannot remove '{name}': it is not a stage", hint=f"Stages: {_names(stages)}")
            changes.append(f"-{stages.pop(at).name}")
        elif at is not None:
            old = stages[at]
            new = _stage(raw, old)
            diffs = [f"{f} {_show(getattr(old, f))}->{_show(getattr(new, f))}" for f in STAGE_KEYS[1:] if getattr(old, f) != getattr(new, f)]
            stages[at] = new
            if not _missing(raw.get("after")) or not _missing(raw.get("before")):
                stages.pop(at)
                to, where = _place(stages, raw, name)
                stages.insert(to, new)
                diffs.append(f"moved {where}")
            changes.append(f"{old.name}: {', '.join(diffs) if diffs else 'unchanged'}")
        else:
            if _missing(raw.get("minutes")):
                raise ToolFail(
                    f"proposed '{name}' is not a baseline stage and has no minutes",
                    hint=f"To change a stage use its exact name: {_names(stages)}. To add a stage give minutes and servers.",
                )
            new = _stage(raw, None)
            close = difflib.get_close_matches(_key(name), keys, n=1, cutoff=0.75)
            if close:
                lookalikes.append(f"'{snippet(name, 30)}' (like '{snippet(stages[keys.index(close[0])].name, 30)}')")
            to, where = _place(stages, raw, name)
            stages.insert(to, new)
            changes.append(f"+{name} {where}")
    if not stages:
        raise ToolFail("proposed removes every stage", hint="Keep at least one stage.")
    if lookalikes:
        more = f" and {len(lookalikes) - 2} more" if len(lookalikes) > 2 else ""
        warnings.append(f"added as NEW stage(s) although an existing stage has a similar name: {', '.join(lookalikes[:2])}{more}. To change a stage use its exact name")
    if ignored:
        warnings.append(f"ignored proposed keys {sorted(ignored)}; valid keys: {', '.join(STAGE_KEYS + PLACE_KEYS)}")
    return stages, changes


def _economics(ref: Any) -> tuple[dict[str, Any], str]:
    """The economics pack with every key present: an inline or named pack only needs the keys it changes.

    Inheritance is core.packs.merged: an inline object merges over the default pack (unless it says
    "replace": true), a named or path pack over the pack its "extends" names. A named pack without
    "extends" still takes the keys it leaves out from the default pack, as it always has.
    """
    if isinstance(ref, dict):
        extra = [k for k in ref if k not in ECON_KEYS + ECON_META + ECON_CONTROL and not str(k).startswith("_")]
        if extra:
            raise ToolFail(f"unknown economics key(s) {extra}", hint=f"Valid keys: {list(ECON_KEYS)}")
    econ, label = merged("economics", ref)
    if label != "default" and "+" not in label and any(k not in econ for k in ECON_KEYS) and not (isinstance(ref, dict) and ref.get("replace")):
        econ, label = deep_merge(merged("economics", None)[0], econ), f"default+{label}"
    label = snippet(label, 40)
    for key in ECON_KEYS:
        if key not in econ:
            raise ToolFail(f"economics pack '{label}' has no '{key}'", hint=f"Required keys: {list(ECON_KEYS)}; or drop \"replace\": true so the default pack fills the rest.")
        econ[key] = _number(econ[key], key, "economics")
    if isinstance(ref, dict) and "verified" not in ref:
        econ["verified"] = False
    return econ, label


def _outcomes(raw: Any, econ: dict[str, Any], arrival: float) -> tuple[_Outcome, _Outcome]:
    """Decision-quality inputs for baseline and proposed. A flat dict applies to both; proposed inherits what it omits."""
    example = "{'share_positive': 0.2, 'false_positive_rate': 0.3, 'false_negative_rate': 0.05}"
    if not isinstance(raw, dict):
        raise ToolFail("outcomes must be an object", hint=f"Example: {example}, or {{'baseline': {{...}}, 'proposed': {{...}}}}")
    if "baseline" in raw or "proposed" in raw:
        extra = [k for k in raw if k not in ("baseline", "proposed")]
        base, prop = raw.get("baseline"), raw.get("proposed") or {}
        if extra or not isinstance(base, dict) or not isinstance(prop, dict):
            raise ToolFail("outcomes with baseline/proposed must hold only those two objects, baseline included", hint=f"Example: {{'baseline': {example}, 'proposed': {{'false_positive_rate': 0.1}}}}")
        inherit = dict(base)
        if "positives_per_hour" in prop or "share_positive" in prop:
            inherit.pop("positives_per_hour", None)
            inherit.pop("share_positive", None)
        pairs = (("outcomes.baseline", base), ("outcomes.proposed", {**inherit, **prop}))
    else:
        pairs = (("outcomes", raw), ("outcomes", raw))
    fd_cost = econ["truck_roll_cost"] + econ["truck_roll_hours"] * econ["crew_hour_cost"]
    miss_cost = econ["missed_hazard_cost"] + econ["customers_per_incident"] * econ["call_cost"]
    out = []
    for where, spec in pairs:
        ignored: set[str] = set()
        _check_keys(spec, OUTCOME_KEYS, where, ignored)
        if ignored:
            raise ToolFail(f"{where}: unknown key(s) {sorted(ignored)}", hint=f"Valid keys: {list(OUTCOME_KEYS)}")
        has_rate, has_share = not _missing(spec.get("positives_per_hour")), not _missing(spec.get("share_positive"))
        if has_rate == has_share:
            raise ToolFail(f"{where} needs exactly one of positives_per_hour or share_positive", hint=f"Example: {example}")
        share = _number(spec["share_positive"], "share_positive", where, hi=1.0) if has_share else None
        positives = _number(spec["positives_per_hour"], "positives_per_hour", where) if has_rate else None
        if positives is not None and positives > arrival:
            raise ToolFail(f"{where}: positives_per_hour {sig(positives)} exceeds arrival_per_hour {sig(arrival)}", hint="Real positives are a part of the arriving items.")
        fpr = _number(spec.get("false_positive_rate") if not _missing(spec.get("false_positive_rate")) else 0.0, "false_positive_rate", where, hi=1.0)
        fnr = _number(spec.get("false_negative_rate") if not _missing(spec.get("false_negative_rate")) else 0.0, "false_negative_rate", where, hi=1.0)
        out.append(_Outcome(share, positives, fpr, fnr, fd_cost, miss_cost))
    return out[0], out[1]


def _is_log(names: set[str]) -> bool:
    """True when normalised column names include a start and an end time: an event log, never a stage list."""
    return bool(names & set(LOG_COLUMNS["start"])) and bool(names & set(LOG_COLUMNS["end"]))


def _log_columns(df: pd.DataFrame) -> dict[str, str]:
    lower: dict[str, str] = {}
    for c in df.columns:
        lower.setdefault(_norm(c), str(c))
    found: dict[str, str] = {}
    for role, names in LOG_COLUMNS.items():
        pick = next((lower[n] for n in names if n in lower and lower[n] not in found.values()), None)
        if pick is None:
            raise ToolFail(
                f"baseline has no {role} column",
                hint=f"Columns: {list(map(str, df.columns))[:30]}. Pass an event log with columns named case_id, stage, start, end (rename yours); or stages such as {STAGE_HINT}",
            )
        found[role] = pick
    return found


def _derive(df: pd.DataFrame, warnings: list[str]) -> tuple[list[_Stage], dict[str, Any]]:
    """Stages from an event log: order, mean service minutes, peak concurrency, pass rates and the arrival rate."""
    used = _log_columns(df)
    start, end = seconds(df[used["start"]]), seconds(df[used["end"]])
    good = df[used["case"]].notna().to_numpy() & df[used["stage"]].notna().to_numpy() & np.isfinite(start) & np.isfinite(end)
    good &= ~(end < start)
    if int((~good).sum()):
        warnings.append(f"{int((~good).sum())} log rows skipped (missing case, stage, start or end, or end before start)")
    if not good.any():
        raise ToolFail("the event log has no usable rows", hint=f"Columns used: {used}. Each row needs a case, a stage, a start and an end time.")
    case_code, case_ids = pd.factorize(df.loc[good, used["case"]].astype(str))
    stage_code, stage_ids = pd.factorize(df.loc[good, used["stage"]].astype(str).str.strip())
    n, n_cases, n_stages = int(good.sum()), len(case_ids), len(stage_ids)
    if n_stages > MAX_STAGES:
        raise ToolFail(
            f"the event log has {n_stages} distinct stages; at most {MAX_STAGES} are supported",
            hint=f"Column '{used['stage']}' was read as the stage. Rename the real stage column to 'stage', or merge minor steps.",
        )
    origin = float(start[good].min())
    s = device.tensor(start[good] - origin)
    e = device.tensor(end[good] - origin)
    cc = device.tensor(case_code.astype(np.int64), dtype=None)
    sc = device.tensor(stage_code.astype(np.int64), dtype=None)

    _, inverse = torch.unique(torch.stack([cc.to(device.F64), sc.to(device.F64), s, e], 1), dim=0, return_inverse=True)
    n_unique = int(inverse.max()) + 1
    if n_unique < n:
        row = torch.arange(n, device=s.device)
        first_row = torch.full((n_unique,), n, dtype=torch.int64, device=s.device).scatter_reduce(0, inverse, row, reduce="amin")
        keep = first_row[inverse] == row
        warnings.append(f"{n - n_unique} duplicate log rows dropped (same case, stage, start and end)")
        s, e, cc, sc, n = s[keep], e[keep], cc[keep], sc[keep], n_unique
    zeros = torch.zeros(n_stages, dtype=device.F64, device=s.device)

    visits = zeros.index_add(0, sc, torch.ones_like(s))
    total_min = zeros.index_add(0, sc, (e - s) / 60.0)
    pairs = torch.unique(cc * n_stages + sc)
    cases_at = zeros.index_add(0, pairs % n_stages, torch.ones(pairs.shape[0], dtype=device.F64, device=s.device))
    minutes = total_min / cases_at

    first = torch.full((n_cases,), float("inf"), dtype=device.F64, device=s.device).scatter_reduce(0, cc, s, reduce="amin")
    offset = zeros.index_add(0, sc, s - first[cc]) / visits

    t = torch.cat([s, e])
    step = torch.cat([torch.ones(n, dtype=torch.int64, device=s.device), -torch.ones(n, dtype=torch.int64, device=s.device)])
    g = torch.cat([sc, sc])
    order = torch.argsort(step, stable=True)
    order = order[torch.argsort(t[order], stable=True)]
    order = order[torch.argsort(g[order], stable=True)]
    running = torch.cumsum(step[order], 0)
    peak = torch.zeros(n_stages, dtype=torch.int64, device=s.device).scatter_reduce(0, g[order], running, reduce="amax")

    span_h = float(first.max() - first.min()) / 3600.0
    minutes_np, offset_np = device.numpy(minutes), device.numpy(offset)
    cases_np, peak_np = device.numpy(cases_at), device.numpy(peak)
    flow = sorted(range(n_stages), key=lambda k: (offset_np[k], k))
    stages, echo = [], []
    instant, swollen = [], []
    for pos, k in enumerate(flow):
        nxt = flow[pos + 1] if pos + 1 < n_stages else None
        pass_rate = 1.0 if nxt is None else min(1.0, float(cases_np[nxt] / cases_np[k]))
        if nxt is not None and cases_np[nxt] > 1.02 * cases_np[k]:
            swollen.append(f"'{snippet(stage_ids[nxt], 24)}' ({int(cases_np[nxt]):,} cases) follows '{snippet(stage_ids[k], 24)}' ({int(cases_np[k]):,})")
        mins = float(minutes_np[k])
        servers = 0.0 if mins == 0 else float(max(1, int(peak_np[k])))
        if mins == 0:
            instant.append(snippet(stage_ids[k], 24))
        stages.append(_Stage(str(stage_ids[k]), servers, mins, pass_rate))
        echo.append({"name": snippet(stage_ids[k], 40), "servers": int(servers), "minutes": sig(mins), "pass_rate": sig(pass_rate, 3), "cases": int(cases_np[k])})
    if swollen:
        warnings.append(f"log is not a simple chain: {'; '.join(swollen[:2])}. The model cannot grow flow between stages (pass_rate capped at 1), so loads around them are approximate")
    if cases_np[flow[0]] < 0.98 * n_cases:
        warnings.append(f"only {int(cases_np[flow[0]]):,} of {n_cases:,} cases pass the first stage '{snippet(stage_ids[flow[0]], 24)}', but it is loaded with the full arrival rate")
    if instant:
        warnings.append(f"stage(s) {instant[:3]} have zero duration in every log row: treated as instant automation")

    last = torch.full((n_cases,), float("-inf"), dtype=device.F64, device=s.device).scatter_reduce(0, cc, e, reduce="amax")
    finished = pairs[pairs % n_stages == flow[-1]] // n_stages
    observed = float(((last - first)[finished]).mean()) / 60.0 if finished.numel() else None
    return stages, {
        "used": used,
        "echo": echo,
        "arrival": (n_cases - 1) / span_h if n_cases > 1 and span_h > 0 else None,
        "cases": n_cases,
        "numeric_time": bool(pd.api.types.is_numeric_dtype(df[used["start"]])),
        "observed": observed,
        "final": snippet(stage_ids[flow[-1]], 24),
    }


def _read_baseline(baseline: Any, warnings: list[str]) -> tuple[list[_Stage], dict[str, Any] | None]:
    """Stages from an inline stage list, a stored or filed stage table, or an event log."""
    baseline = _parse_json(baseline, "baseline")
    if isinstance(baseline, dict) and {_norm(k) for k in baseline} & {"minutes", "servers"}:
        baseline = [baseline]
    if isinstance(baseline, (list, tuple)) and baseline and all(isinstance(r, dict) for r in baseline):
        keys = {_norm(k) for r in baseline for k in r}
        if not _is_log(keys) and keys & {"minutes", "servers"}:
            return _stage_list(list(baseline), warnings), None
    try:
        df = resolve(baseline, what="baseline")
    except ToolFail as exc:
        if isinstance(baseline, str) and exc.hint and "handles" in exc.hint:
            raise ToolFail(exc.error, hint=f"{exc.hint} Or pass stages such as {STAGE_HINT}, or an event log with case_id, stage, start, end.") from exc
        raise
    except OSError as exc:
        raise ToolFail(
            f"baseline is not a handle, a file path or records ({type(exc).__name__})",
            hint=f"Pass stages such as {STAGE_HINT}, or an event log (handle, path or records) with case_id, stage, start, end.",
        ) from exc
    names = {_norm(c) for c in df.columns}
    if not _is_log(names) and names & {"minutes", "servers"}:
        return _stage_list(df.to_dict("records"), warnings), None
    return _derive(df, warnings)


def _measured_arrival(source: Any, warnings: list[str]) -> tuple[float, str]:
    """Items per hour measured from a table: timed rows / hours between the first and the last time.

    `source` is a handle, a file path or records (also as JSON text). The time column is the one
    core.roles finds (else known_at / received_time). Returns the rate and an assumption line.
    """
    hint = "Pass arrival_per_hour as a number (items per hour, e.g. 120), or a table (handle, path or records) with a time column."
    data = _parse_json(source, "arrival_per_hour")
    if isinstance(data, dict):
        data = [data]
    try:
        df = resolve(data, what="arrival_per_hour")
    except ToolFail as exc:
        raise ToolFail(exc.error, hint=f"{hint} {exc.hint or ''}".strip()) from exc
    except OSError as exc:
        raise ToolFail(f"arrival_per_hour is not a number, a handle, a file path or records ({type(exc).__name__})", hint=hint) from exc
    df = normalize(df)
    col = roles(df).time or arrival_column(df, None)
    if col is None:
        raise ToolFail(f"arrival_per_hour: the table has no time column to measure a rate from (columns {list(map(str, df.columns))[:12]})", hint=hint)
    try:
        secs = np.asarray(seconds(df[col]), dtype=np.float64)
    except ToolFail as exc:
        raise ToolFail(f"arrival_per_hour: column '{col}' is not a time", hint=hint) from exc
    if not pd.api.types.is_datetime64_any_dtype(df[col]):
        warnings.append(f"arrival_per_hour: '{snippet(col, 24)}' holds numbers, read as seconds; pass ISO times if they are hours or minutes")
    secs = secs[np.isfinite(secs)]
    span_h = float(secs.max() - secs.min()) / 3600.0 if secs.size else 0.0
    if secs.size < 2 or span_h <= 0:
        raise ToolFail(f"arrival_per_hour: {secs.size} timed row(s) in '{col}' span no time, so no rate can be measured", hint=hint)
    rate = secs.size / span_h
    name = snippet(source, 40) if isinstance(source, str) and not str(source).strip()[:1] in ("[", "{") else "records"
    skipped = len(df) - secs.size
    note = f"; {skipped:,} rows without a time left out" if skipped else ""
    return rate, f"arrival {_f(rate)}/h measured from {name}: {secs.size:,} rows over {_f(span_h, 3)} h (first to last '{snippet(col, 24)}'{note})"


class _Proc:
    """A process ready for the kernel: stage parameters as [1, S] tensors and rework edges as index pairs."""

    def __init__(self, stages: list[_Stage]) -> None:
        self.stages = stages
        self.n = len(stages)
        keys = [_key(s.name) for s in stages]
        self.rework: list[tuple[int, int]] = []
        for i, st in enumerate(stages):
            if st.rework_to is None:
                continue
            if _key(st.rework_to) not in keys:
                raise ToolFail(f"stage '{st.name}': rework_to='{st.rework_to}' is not a stage", hint=f"Stages: {_names(stages)}. Set rework_to to one of them, or to null.")
            if st.error_rate > 0:
                self.rework.append((i, keys.index(_key(st.rework_to))))
        loops = np.zeros(self.n)
        loops[[i for i, _ in self.rework]] = 1.0
        self.np = {
            "minutes": np.array([s.minutes for s in stages], dtype=np.float64),
            "servers": np.array([s.servers for s in stages], dtype=np.float64),
            "pass_rate": np.array([s.pass_rate for s in stages], dtype=np.float64),
            "error_rate": np.array([s.error_rate for s in stages], dtype=np.float64),
        }
        self.loops = device.tensor(loops)
        self.cost = device.tensor([s.cost_per_hour for s in stages])
        self.t = {k: device.tensor(v[None, :]) for k, v in self.np.items()}

    def bounds(self, uncertainty: float) -> tuple[np.ndarray, np.ndarray]:
        m = self.np["minutes"]
        low = np.array([s.low if s.low is not None else s.minutes * (1 - uncertainty) for s in self.stages])
        high = np.array([s.high if s.high is not None else s.minutes * (1 + uncertainty) for s in self.stages])
        return np.minimum(low, m), np.maximum(high, m)


def _kernel(
    proc: _Proc,
    arrival: torch.Tensor,
    minutes: torch.Tensor,
    servers: torch.Tensor,
    pass_rate: torch.Tensor,
    error_rate: torch.Tensor,
    horizon: float,
    outcome: _Outcome | None,
) -> dict[str, torch.Tensor]:
    """Evaluate the process for a batch of inputs at once.

    arrival is [B]; the stage tensors are [B, S] or [1, S]. Returns per-run [B] and per-stage [B, S] tensors.
    Flows: a Jackson network. From stage m an item goes back to its rework stage with probability error_rate,
    on to m+1 with probability (1 - error_rate) * pass_rate, and otherwise leaves. A stage cannot release more
    than its capacity, so an overloaded stage starves the stages after it.
    Waits: Erlang C per stage (steady state). An overloaded stage has no steady state, and one close to
    capacity, or with jobs that are long compared with the horizon, does not reach it in time. So the wait is
    also worked out as the average over the horizon for a stage that starts empty:
      1. warm-up: no one waits until the servers have filled. The hours lost to filling come from the
         infinite-server transient (busy servers at time t are Poisson with mean a * (1 - exp(-t / service)));
      2. queue: over the remaining hours the queue is a reflected Brownian motion with drift
         (inflow - capacity) and variance (inflow + capacity) per hour, less half a job (continuity correction);
      3. below capacity that curve is rescaled to end at the Erlang C value, so only its shape is borrowed.
    A stage that reaches 95% of its steady state within the horizon reports Erlang C itself; one that reaches
    less than 80% reports the horizon average; in between the two are blended, and at or above capacity only
    the horizon average exists. The result is continuous and grows with load, which the Monte Carlo needs.
    Against the exact transient M/M/c chain the horizon average is within about 5% for a single server and for
    short jobs away from capacity, and 5-35% high for several servers within a few percent of capacity, worst
    when jobs last hours (the stage then spends long spells with a server free, which the diffusion ignores).
    """
    dev, dt = arrival.device, device.F64
    n_runs, n = arrival.shape[0], proc.n
    onward = (1.0 - error_rate * proc.loops) * pass_rate
    b = onward.shape[0]
    route = torch.zeros((b, n, n), dtype=dt, device=dev)
    if n > 1:
        idx = torch.arange(n - 1, device=dev)
        route[:, idx, idx + 1] = onward[:, :-1]
    for m, target in proc.rework:
        route[:, m, target] += error_rate[:, m]
    eye = torch.eye(n, dtype=dt, device=dev)
    route_t = route.transpose(1, 2)
    enter = torch.zeros((b, n), dtype=dt, device=dev)
    enter[:, 0] = 1.0
    done = torch.zeros((b, n), dtype=dt, device=dev)
    done[:, -1] = onward[:, -1]
    visits = torch.linalg.solve(eye - route_t, enter)
    finish = torch.linalg.solve(eye - route, done)
    inflow = arrival[:, None] * visits

    mins = minutes.expand(n_runs, n)
    srv = servers.expand(n_runs, n)
    active = (mins > 0) & (srv > 0)
    one = torch.ones_like(mins)
    capacity = torch.where(active, srv * 60.0 / torch.where(active, mins, one), torch.full_like(mins, float("inf")))

    saturated = inflow > capacity * (1 + EPS)
    rows = saturated.any(1).nonzero().squeeze(1)
    if rows.numel():
        rt = route_t[rows] if b == n_runs else route_t.expand(rows.numel(), n, n)
        cap_r, sat_r = capacity[rows], saturated[rows]
        source = torch.zeros((rows.numel(), n), dtype=dt, device=dev)
        source[:, 0] = arrival[rows]
        solved = inflow[rows]
        for _ in range(n + 1):
            fixed = torch.where(sat_r, cap_r, torch.zeros_like(cap_r))
            lhs = eye - rt * (~sat_r)[:, None, :].to(dt)
            solved = torch.linalg.solve(lhs, source + (rt * fixed[:, None, :]).sum(-1))
            still = sat_r & (solved > cap_r * (1 + EPS))
            if bool((still == sat_r).all()):
                break
            sat_r = still
        inflow = inflow.clone()
        inflow[rows] = solved
    released = torch.minimum(inflow, capacity)

    offered = inflow * mins / 60.0
    c = torch.where(active, srv, one)
    rho = torch.where(active, offered / c, torch.zeros_like(mins))
    a = offered.clamp_min(1e-300)
    erlang_b = torch.exp(c * torch.log(a) - a - torch.lgamma(c + 1.0)) / torch.special.gammaincc(c + 1.0, a)
    erlang_c = erlang_b / (1.0 - rho * (1.0 - erlang_b))
    steady = erlang_c * mins / (c * (1.0 - rho))
    stable = rho < 1.0 - AT_CAPACITY
    steady = torch.where(stable, torch.nan_to_num(steady, nan=float("inf"), posinf=float("inf")), torch.full_like(mins, float("inf")))

    nodes, weights = device.tensor(_NODES), device.tensor(_WEIGHTS)
    cap_f = torch.where(active, capacity, one)
    zero = torch.zeros_like(mins)

    fill = c - 1.0
    filling = active & (fill > 0)
    fill_safe = torch.where(filling, fill, one)
    rate = torch.where(active, 60.0 / torch.where(active, mins, one), one)
    busy_mean = a[..., None] * -torch.expm1(-rate[..., None] * (horizon * nodes * nodes))
    filled = torch.special.gammainc(fill_safe[..., None], busy_mean) / torch.special.gammainc(fill_safe, a)[..., None]
    filled = torch.nan_to_num(filled, nan=1.0, posinf=1.0).clamp(0.0, 1.0)
    lost = torch.where(filling, horizon * ((1.0 - filled) * weights).sum(-1), zero)
    span = (horizon - lost).clamp_min(0.0)

    sd = torch.sqrt(inflow + cap_f)
    root = torch.sqrt(span)
    z = ((inflow - cap_f) * root / sd)[..., None] * nodes
    tiny = z.abs() < 1e-4
    z_safe = torch.where(tiny, torch.ones_like(z), z)
    ratio = torch.where(tiny, math.sqrt(2.0 / math.pi) * (1.0 - z * z / 6.0), torch.erf(z_safe / math.sqrt(2.0)) / z_safe)
    psi = torch.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi) + z * torch.special.ndtr(z) + 0.5 * ratio
    queue = (sd * root)[..., None] * nodes * psi
    queued = ((queue - HALF_JOB).clamp_min(0.0) * weights).sum(-1) * span / horizon
    finite = queued / cap_f * 60.0
    z1 = (inflow - cap_f) * root / sd
    tiny1 = z1.abs() < 1e-4
    z1_safe = torch.where(tiny1, torch.ones_like(z1), z1)
    ratio1 = torch.where(tiny1, math.sqrt(2.0 / math.pi) * (1.0 - z1 * z1 / 6.0), torch.erf(z1_safe / math.sqrt(2.0)) / z1_safe)
    psi1 = torch.exp(-0.5 * z1 * z1) / math.sqrt(2.0 * math.pi) + z1 * torch.special.ndtr(z1) + 0.5 * ratio1
    queue_end = torch.where(active & ~stable, (sd * root * psi1 - HALF_JOB).clamp_min(0.0), zero)

    rho_safe = torch.where(stable & (rho > 0), rho, one)
    reached = torch.nan_to_num(queued * (1.0 - rho_safe) / rho_safe, nan=0.0).clamp(0.0, 1.0)
    blend = SNAP_LOW + (reached - SNAP_LOW) * (1.0 - SNAP_LOW) / (SNAP_HIGH - SNAP_LOW)
    settled = steady * torch.where(reached >= SNAP_HIGH, torch.ones_like(reached), blend)
    below = torch.where(reached > SNAP_LOW, settled, finite * erlang_c / rho_safe)
    wait = torch.where(stable, below, finite)
    wait = torch.where(active & (inflow > 0), torch.nan_to_num(wait, nan=0.0), zero)
    transient = stable & active & (wait < TRANSIENT_GAP * steady)

    in_stage = wait + mins
    through = visits * finish / finish[:, :1]
    at_capacity = active & ((rho - 1.0).abs() <= AT_CAPACITY)
    growth = torch.where(active & ~at_capacity, (inflow - capacity).clamp_min(0.0), torch.zeros_like(mins))
    throughput = arrival - growth.sum(1)
    stage_cost = (proc.cost * torch.where(srv > 0, srv, one)).sum(1)
    if outcome is not None:
        positives = outcome.share * arrival if outcome.share is not None else torch.minimum(torch.full_like(arrival, outcome.positives), arrival)
        false_dispatch = (arrival - positives).clamp_min(0.0) * outcome.fpr
        missed = positives * outcome.fnr
        error_cost = false_dispatch * outcome.fd_cost + missed * outcome.miss_cost
    else:
        false_dispatch = missed = error_cost = torch.zeros_like(arrival)
    cost = stage_cost + error_cost
    return {
        "inflow": inflow, "rho": rho, "wait": wait, "transient": transient, "steady": steady, "growth": growth,
        "cycle": (through * in_stage).sum(1),
        "queue": (through * wait).sum(1),
        "average": (visits * in_stage).sum(1),
        "throughput": throughput,
        "completed": released[:, -1] * onward[:, -1],
        "capacity": torch.where(active, capacity / visits, torch.full_like(mins, float("inf"))).amin(1),
        "labour": (visits * mins * (srv > 0)).sum(1) / 60.0 * 1000.0,
        "backlog_rate": growth.sum(1),
        "backlog_end": torch.nan_to_num(queue_end, nan=0.0).sum(1),
        "queue_end": queue_end,
        "first_wait": wait[:, 0],
        "at_capacity": at_capacity,
        "errors": (released * error_rate * (1.0 - proc.loops)).sum(1),
        "unstable": (active & ~stable).any(1),
        "false_dispatch": false_dispatch, "missed": missed, "error_cost": error_cost,
        "cost": cost, "cost_per_outcome": cost / throughput,
    }


def _point(proc: _Proc, arrival: float, horizon: float, outcome: _Outcome | None) -> dict[str, np.ndarray]:
    """The closed form at the stated inputs: a batch of one."""
    res = _kernel(proc, device.tensor([arrival]), proc.t["minutes"], proc.t["servers"], proc.t["pass_rate"], proc.t["error_rate"], horizon, outcome)
    return {k: device.numpy(v[0]) for k, v in res.items()}


def _triangular(u: torch.Tensor, low: torch.Tensor, mode: torch.Tensor, high: torch.Tensor) -> torch.Tensor:
    """Triangular(low, mode, high) variates from uniforms `u` by the inverse CDF (low == high gives the mode)."""
    span = high - low
    safe = torch.where(span > 0, span, torch.ones_like(span))
    left = low + torch.sqrt(u * safe * (mode - low))
    right = high - torch.sqrt((1.0 - u) * safe * (high - mode))
    return torch.where(span > 0, torch.where(u < (mode - low) / safe, left, right), mode + torch.zeros_like(u))


def _runs(proc: _Proc, arrival: torch.Tensor, minutes: torch.Tensor, horizon: float, outcome: _Outcome | None) -> dict[str, torch.Tensor]:
    """The closed form for every Monte Carlo draw as one batch (split only into memory-sized blocks)."""
    block = device.row_chunk(4 * proc.n * proc.n + (64 + 16 * QUAD) * proc.n)
    keep = ("cycle", "cost_per_outcome", "cost", "unstable")
    parts = []
    for i in range(0, arrival.shape[0], block):
        res = _kernel(proc, arrival[i : i + block], minutes[i : i + block], proc.t["servers"], proc.t["pass_rate"], proc.t["error_rate"], horizon, outcome)
        parts.append({k: res[k] for k in keep})
    return {k: torch.cat([p[k] for p in parts]) for k in keep}


def _simulate(
    base: _Proc, prop: _Proc | None, arrival: float, horizon: float, outcomes: tuple[_Outcome, _Outcome] | None,
    runs: int, uncertainty: float, seed: int, has_cost: bool,
) -> dict[str, Any]:
    """Monte Carlo over input uncertainty: arrival rate and every stage's minutes drawn from triangular ranges."""
    rng = np.random.default_rng(seed)
    u_arrival = device.tensor(rng.random(runs))
    u_base = device.tensor(rng.random((runs, base.n)))
    u_prop = device.tensor(rng.random((runs, prop.n))) if prop is not None else None
    scalar = lambda x: torch.tensor(x, dtype=device.F64, device=u_arrival.device)  # noqa: E731
    arr = _triangular(u_arrival, scalar(arrival * (1 - uncertainty)), scalar(arrival), scalar(arrival * (1 + uncertainty)))

    def draw(proc: _Proc, u: torch.Tensor) -> torch.Tensor:
        low, high = proc.bounds(uncertainty)
        return _triangular(u, device.tensor(low), device.tensor(proc.np["minutes"]), device.tensor(high))

    q = torch.tensor([0.1, 0.5, 0.9], dtype=device.F64, device=arr.device)

    def tiles(x: torch.Tensor, higher_is_better: bool = False) -> list[float | None]:
        lo, mid, hi = (sig(v) for v in device.numpy(torch.nanquantile(x, q)))
        return [lo, mid, hi] if higher_is_better else [hi, mid, lo]

    b = _runs(base, arr, draw(base, u_base), horizon, outcomes[0] if outcomes else None)
    out: dict[str, Any] = {"p_unstable": {"baseline": float(b["unstable"].to(device.F64).mean())}}
    rows: dict[str, list[float | None]] = {}
    if prop is None:
        rows["cycle_min"] = tiles(b["cycle"])
        if has_cost:
            rows["cost_per_outcome"] = tiles(b["cost_per_outcome"])
    else:
        assert u_prop is not None
        index = {_key(s.name): i for i, s in enumerate(base.stages)}
        for j, st in enumerate(prop.stages):
            i = index.get(_key(st.name))
            if i is not None and (st.minutes, st.low, st.high) == (base.stages[i].minutes, base.stages[i].low, base.stages[i].high):
                u_prop[:, j] = u_base[:, i]
        p = _runs(prop, arr, draw(prop, u_prop), horizon, outcomes[1] if outcomes else None)
        out["p_unstable"]["proposed"] = float(p["unstable"].to(device.F64).mean())
        out["p_better"] = float((p["cycle"] < b["cycle"]).to(device.F64).mean())
        rows["cycle_min"] = tiles(p["cycle"])
        rows["cycle_saved_min"] = tiles(b["cycle"] - p["cycle"], higher_is_better=True)
        if has_cost:
            rows["cost_per_outcome"] = tiles(p["cost_per_outcome"])
            rows["savings_per_hour"] = tiles(b["cost"] - p["cost"], higher_is_better=True)
    out["cases"] = {case: {k: v[i] for k, v in rows.items()} for i, case in enumerate(("conservative", "expected", "optimistic"))}
    return out


def _moves(proc: _Proc, arrival: float, horizon: float, outcome: _Outcome | None) -> list[tuple[str, float, float]]:
    """(input, cycle time with it at -20%, at +20%) for each input of one process, one at a time, in one batch."""
    inputs: list[tuple[str, str, int]] = [("arrival_per_hour", "arrival", 0)]
    for k, st in enumerate(proc.stages):
        inputs += [(f"{st.name}.{f}", f, k) for f in ("minutes", "servers", "pass_rate", "error_rate") if proc.np[f][k] > 0]
    n_rows = 2 * len(inputs)
    grid = {f: np.repeat(v[None, :], n_rows, axis=0) for f, v in proc.np.items()}
    arr = np.full(n_rows, arrival)
    limit = {"pass_rate": 1.0, "error_rate": 0.99}
    for i, (_, field, k) in enumerate(inputs):
        for j, factor in enumerate((1 - SENS_STEP, 1 + SENS_STEP)):
            if field == "arrival":
                arr[2 * i + j] *= factor
            else:
                grid[field][2 * i + j, k] = min(grid[field][2 * i + j, k] * factor, limit.get(field, math.inf))
    res = _kernel(proc, device.tensor(arr), *(device.tensor(grid[f]) for f in ("minutes", "servers", "pass_rate", "error_rate")), horizon, outcome)
    moved = device.numpy(res["cycle"]).reshape(-1, 2)
    return [(label, float(down), float(up)) for (label, _, _), (down, up) in zip(inputs, moved)]


def _sensitivity(
    proc: _Proc, arrival: float, horizon: float, outcome: _Outcome | None, cycle: float,
    other: tuple[_Proc, _Outcome | None, float] | None = None,
) -> list[dict[str, Any]]:
    """Move each input by plus and minus 20%, one at a time, and rank inputs by the change in cycle time.

    With `other` (the baseline, when `proc` is the proposed process) each input is moved in both processes at once
    (arrival, and a stage both share): effect_min is the larger change of the two cycle times, base_min the
    baseline's and saved_min the change in the time saved, since the headline comparison is only as firm as its weaker side (at 157/h vs 142/h, for instance, the
    baseline cycle can move from 19.8 to 12.8 min while the proposed process alone moves 0.003 min)."""

    def tiny(effect: float, ref: float) -> bool:
        return effect < 0.0005 or effect <= 1e-9 * abs(ref)

    rows = []
    if other is None:
        for label, down, up in _moves(proc, arrival, horizon, outcome):
            effect = max(abs(down - cycle), abs(up - cycle))
            if not tiny(effect, cycle):
                rows.append({"input": snippet(label, 48), "effect_min": _minutes(effect, 3), "worse_if": "higher" if up > down else "lower", "_e": effect})
    else:
        base, base_outcome, base_cycle = other
        mine = {label: (down, up) for label, down, up in _moves(proc, arrival, horizon, outcome)}
        theirs = {label: (down, up) for label, down, up in _moves(base, arrival, horizon, base_outcome)}
        saved = base_cycle - cycle
        for label in dict.fromkeys([*theirs, *mine]):
            p_down, p_up = mine.get(label, (cycle, cycle))
            b_down, b_up = theirs.get(label, (base_cycle, base_cycle))
            e_p = max(abs(p_down - cycle), abs(p_up - cycle))
            e_b = max(abs(b_down - base_cycle), abs(b_up - base_cycle))
            e_s = max(abs((b_down - p_down) - saved), abs((b_up - p_up) - saved))
            effect = max(e_p, e_b)
            if tiny(max(effect, e_s), max(cycle, base_cycle)):
                continue
            down, up = (b_down, b_up) if e_b > e_p else (p_down, p_up)
            row = {"input": snippet(label, 48), "effect_min": _minutes(effect, 3), "base_min": _minutes(e_b, 3), "saved_min": _minutes(e_s, 3)}
            rows.append({**{k: v for k, v in row.items() if v}, "worse_if": "higher" if up > down else "lower", "_e": max(effect, e_s)})
    rows.sort(key=lambda r: -r["_e"])
    return [{k: v for k, v in r.items() if k != "_e"} for r in rows]


def _f(x: Any, digits: int = 3) -> str:
    v = sig(x, digits)
    return "n/a" if v is None else f"{v:,}"


def _minutes(x: Any, digits: int = 4) -> float | int | None:
    """Minutes for the result: `digits` significant figures and nothing finer than a thousandth of a minute."""
    v = float(x)
    return sig(round(v, 3), digits) if math.isfinite(v) else None


def _rate(x: Any) -> str:
    """A capacity in words: a process with no queueing stage has no ceiling."""
    return f"{_f(x)}/h" if math.isfinite(float(x)) else "unlimited"


def _report(proc: _Proc, res: dict[str, np.ndarray], horizon: float, has_cost: bool, has_outcomes: bool, top_k: int) -> dict[str, Any]:
    """One process as a flat set of headline metrics plus its most loaded stages."""
    rho = res["rho"]
    top = int(np.argmax(rho))
    unstable = bool(res["unstable"])
    rows = []
    for k in sorted(range(proc.n), key=lambda k: (-rho[k], k)):
        state = "at_capacity" if res["at_capacity"][k] else ("unstable" if rho[k] >= 1 else ("transient" if res["transient"][k] else "ok"))
        row = {"name": snippet(proc.stages[k].name, 32), "per_hour": sig(res["inflow"][k]), "rho": sig(round(float(rho[k]), 4)), "wait_min": _minutes(res["wait"][k]), "state": state}
        if res["growth"][k] > 0:
            row["backlog_per_hour"] = sig(res["growth"][k])
        if res["queue_end"][k] > 0:
            row["queued_at_horizon"] = sig(res["queue_end"][k])
        rows.append(row)
    shown, more = cap(rows, top_k)
    out: dict[str, Any] = {
        "cycle_min": _minutes(res["cycle"]),
        "wait_min": _minutes(res["queue"]),
        "avg_min_per_item": _minutes(res["average"]),
        "throughput_per_hour": sig(res["throughput"]),
        "completed_per_hour": sig(res["completed"]),
        "capacity_per_hour": sig(res["capacity"]),
        "bottleneck": snippet(proc.stages[top].name, 32) if rho[top] > 0 else None,
        "unstable": unstable,
        "backlog_per_hour": sig(res["backlog_rate"]) if unstable else None,
        "backlog_at_horizon": sig(res["backlog_end"]) if unstable else None,
        "labour_hours_per_1000": sig(res["labour"]),
        "errors_per_hour": sig(res["errors"]) if res["errors"] > 0 else None,
        "false_dispatches_per_day": sig(res["false_dispatch"] * 24) if has_outcomes else None,
        "missed_per_day": sig(res["missed"] * 24) if has_outcomes else None,
        "error_cost_per_hour": sig(res["error_cost"]) if has_outcomes else None,
        "cost_per_hour": sig(res["cost"]) if has_cost else None,
        "cost_per_outcome": sig(res["cost_per_outcome"]) if has_cost else None,
        "stages": shown,
        "more": more or None,
    }
    return {k: v for k, v in out.items() if v is not None}


DELTA_KEYS = (
    ("cycle_min", "cycle", 1), ("avg_min_per_item", "average", 1), ("throughput_per_hour", "throughput", 1),
    ("capacity_per_hour", "capacity", 1), ("labour_hours_per_1000", "labour", 1), ("backlog_at_horizon", "backlog_end", 1),
    ("false_dispatches_per_day", "false_dispatch", 24), ("missed_per_day", "missed", 24),
    ("cost_per_hour", "cost", 1), ("cost_per_outcome", "cost_per_outcome", 1),
)


def _head(lines: list[str], keep: int, what: str) -> list[str]:
    """The first `keep` lines plus one line counting the rest; a count line from an earlier cut is folded in."""
    count = re.compile(rf"^\+(\d+) more {what}$")
    real = [ln for ln in lines if not count.match(ln)]
    cut = len(real) - keep + sum(int(m.group(1)) for m in map(count.match, lines) if m)
    return real[:keep] + ([f"+{cut} more {what}"] if cut > 0 else [])


def _fit(out: dict[str, Any]) -> dict[str, Any]:
    """Keep the compact JSON inside the size budget: drop the least loaded stage rows, then the weakest
    sensitivity rows, then the tail of the echoed changes, derived stages and warnings, counting whatever is
    cut. Long stage names are the usual reason this is needed. Headline numbers and assumptions are never cut."""
    while len(dumps(out)) > BUDGET:
        tables = [out[k] for k in ("baseline", "proposed") if k in out and len(out[k]["stages"]) > 2]
        compared = len(out["sensitivity"]) > 3 and any("base_min" in r or "saved_min" in r for r in out["sensitivity"])
        if compared:
            out["sensitivity"].pop()
            out["more"] = out.get("more", 0) + 1
        elif tables:
            table = max(tables, key=lambda t: len(t["stages"]))
            table["stages"].pop()
            table["more"] = table.get("more", 0) + 1
        elif len(out["sensitivity"]) > 2:
            out["sensitivity"].pop()
            out["more"] = out.get("more", 0) + 1
        elif len(out.get("changes") or []) > 3:
            out["changes"] = _head(out["changes"], 2, "changes")
        elif len(out.get("derived_stages") or []) > 4:
            out["derived_more"] = out.get("derived_more", 0) + len(out["derived_stages"]) - 4
            out["derived_stages"] = out["derived_stages"][:4]
        elif len(out.get("warnings") or []) > 3:
            out["warnings"] = _head(out["warnings"], 2, "warnings")
        elif len(out.get("changes") or []) > 1:
            out["changes"] = _head(out["changes"], 0, "changes")
        elif any("base_min" in r or "saved_min" in r for r in out["sensitivity"]):
            out["sensitivity"] = [{k: v for k, v in r.items() if k not in ("base_min", "saved_min")} for r in out["sensitivity"]]
        elif any(len(out[k]["stages"]) > 1 for k in ("baseline", "proposed") if k in out):
            for k in ("baseline", "proposed"):
                if k in out and len(out[k]["stages"]) > 1:
                    out[k]["more"] = out[k].get("more", 0) + len(out[k]["stages"]) - 1
                    out[k]["stages"] = out[k]["stages"][:1]
        else:
            break
    return out


def _bottleneck(proc: _Proc, res: dict[str, np.ndarray], width: int = 26) -> tuple[str, str]:
    top = int(np.argmax(res["rho"]))
    if res["rho"][top] <= 0:
        return "none", "no queueing stage"
    state = ", at capacity" if res["at_capacity"][top] else (", unstable" if res["rho"][top] >= 1 else "")
    return snippet(proc.stages[top].name, width), f"rho {_f(res['rho'][top])}{state}"


@tool
def assess_efficiency(
    baseline: Annotated[
        str | list[dict[str, Any]],
        Field(description="Current process: stages in flow order, each {name, servers, minutes, pass_rate=1, error_rate=0, rework_to, cost_per_hour=0, low, high}; minutes = mean service time, servers work in parallel (0 servers and 0 minutes = instant automation), pass_rate = share going on, error_rate = share coming out wrong (redone at rework_to), low/high bound the simulated minutes. Or an event log (case_id, stage, start, end). Example: [{'name': 'review', 'servers': 4, 'minutes': 6}]"),
    ],
    proposed: Annotated[
        list[dict[str, Any]] | None,
        Field(description="Overrides by stage name; unlisted stages are inherited; {name, remove: true} removes one; a new name goes after 'after' or before 'before', else last. Example: [{'name': 'review', 'minutes': 2}]"),
    ] = None,
    arrival_per_hour: Annotated[
        float | str | list[dict[str, Any]] | None,
        Field(description='Items entering the first stage per hour, or a table with a time column (rate = rows / hours from first to last time). Required with a stage list; for an event log, default the rate of case starts.'),
    ] = None,
    horizon_hours: Annotated[
        float,
        Field(description='Hours run from an empty start: sets the backlog, the waits of stages near or over capacity, and the ROI period.', gt=0, le=100000),
    ] = 24,
    outcomes: Annotated[
        dict[str, Any] | None,
        Field(description="Decision quality, as false dispatches and missed items per day: {share_positive or positives_per_hour, false_positive_rate (share of unreal items acted on), false_negative_rate (share of real items missed)}, flat or {'baseline': {...}, 'proposed': {...}} (proposed inherits what it omits)."),
    ] = None,
    economics: Annotated[
        str | dict[str, Any] | None,
        Field(description='Unit costs for outcomes: economics pack, or keys to change (truck_roll_cost, truck_roll_hours, crew_hour_cost, call_cost, missed_hazard_cost, customers_per_incident). Pack values are unverified placeholders.'),
    ] = None,
    investment: Annotated[
        float,
        Field(description='One-off cost of the change, for roi and breakeven_hours.', ge=0),
    ] = 0.0,
    simulate: Annotated[
        bool,
        Field(description='Run the Monte Carlo over input uncertainty (cases, p_better, p_unstable).'),
    ] = True,
    runs: Annotated[int, Field(description='Monte Carlo draws.', ge=100, le=MAX_RUNS)] = 2000,
    uncertainty: Annotated[
        float,
        Field(description='Relative half-width of the triangular range for the arrival rate and for stage minutes without low/high (0.3 = plus or minus 30%).', ge=0, le=0.9),
    ] = 0.2,
    seed: Annotated[int, Field(description='Monte Carlo seed.')] = 0,
    top_k: Annotated[int, Field(description='Sensitivity rows and stage rows to list.', ge=1, le=50)] = 5,
) -> dict[str, Any]:
    """Assess the efficiency of an operation, process or solution, current and/or proposed, from a list of stages or
    an event log: cycle time, throughput, bottleneck, utilisation, queue waits, backlog, cost, error cost and
    savings (M/M/c queueing plus Monte Carlo).

    Returns baseline and proposed metrics, delta_pct, conservative/expected/optimistic cases, ROI, break-even and
    sensitivity. Not for scoring prediction accuracy (use evaluate_predictions).
    """
    horizon = _number(horizon_hours, "horizon_hours", "assess_efficiency", lo_open=True)
    invest = _number(investment, "investment", "assess_efficiency")
    spread = _number(uncertainty, "uncertainty", "assess_efficiency", hi=0.9)
    try:
        runs = int(runs)
    except (TypeError, ValueError):
        runs = -1
    if not MIN_RUNS <= runs <= MAX_RUNS:
        raise ToolFail("runs is out of range", hint=f"Use {MIN_RUNS} to {MAX_RUNS}, e.g. runs=2000; or simulate=False to skip the Monte Carlo.")
    top_k = max(1, int(top_k))
    warnings: list[str] = []
    proposed = _parse_json(proposed, "proposed")
    if isinstance(proposed, dict):
        proposed = [proposed]
    outcomes = _parse_json(outcomes, "outcomes")
    economics = _parse_json(economics, "economics")

    stages, log = _read_baseline(baseline, warnings)
    measured = None
    if isinstance(arrival_per_hour, str) and not arrival_per_hour.strip():
        arrival_per_hour = None
    if isinstance(arrival_per_hour, str):
        try:
            arrival_per_hour = float(arrival_per_hour.strip())
        except ValueError:
            pass
    if isinstance(arrival_per_hour, (str, list, dict)):
        arrival_per_hour, measured = _measured_arrival(arrival_per_hour, warnings)
    arrival = arrival_per_hour if arrival_per_hour is not None else (log or {}).get("arrival")
    if arrival is None:
        raise ToolFail(
            "arrival_per_hour is needed" + (" (the event log has too few cases to derive it)" if log else " with a stage list"),
            hint="Set arrival_per_hour, the items entering the first stage per hour, e.g. arrival_per_hour=120.",
        )
    arrival = _number(arrival, "arrival_per_hour", "assess_efficiency", lo_open=True)
    base = _Proc(stages)
    prop, changes = None, None
    if proposed is not None:
        prop_stages, changes = _apply(stages, proposed, warnings)
        prop = _Proc(prop_stages)
        if prop_stages == stages:
            warnings.append("proposed changes nothing: it is identical to the baseline")
    elif invest > 0:
        warnings.append("investment ignored: no proposed process to pay for")

    econ, econ_label, pair = None, None, None
    if outcomes is not None:
        econ, econ_label = _economics(economics)
        pair = _outcomes(outcomes, econ, arrival)
    elif economics is not None:
        _economics(economics)
        warnings.append("economics ignored: it prices outcomes, and no outcomes were given")
    has_cost = pair is not None or any(s.cost_per_hour > 0 for s in stages + (prop.stages if prop else []))
    unit = f" {econ['currency']}" if econ and econ.get("currency") else ""

    b = _point(base, arrival, horizon, pair[0] if pair else None)
    p = _point(prop, arrival, horizon, pair[1] if pair else None) if prop else None
    focus, focus_res = (prop, p) if prop is not None and p is not None else (base, b)
    against = (base, pair[0] if pair else None, float(b["cycle"])) if focus is prop and prop is not None else None
    sens, more = cap(_sensitivity(focus, arrival, horizon, (pair[1] if prop else pair[0]) if pair else None, float(focus_res["cycle"]), against), top_k)
    sim = _simulate(base, prop, arrival, horizon, pair, runs, spread, int(seed), has_cost) if simulate else {}

    base_out = _report(base, b, horizon, has_cost, pair is not None, top_k)
    prop_out = _report(prop, p, horizon, has_cost, pair is not None, top_k) if prop is not None and p is not None else None
    for name, out in (("baseline", base_out), ("proposed", prop_out)):
        if out is not None and sim.get("p_unstable", {}).get(name):
            out["p_unstable"] = sig(sim["p_unstable"][name], 3)
    for label, proc, res in (("baseline", base, b), ("proposed", prop, p)):
        if proc is None or res is None:
            continue
        near = [snippet(proc.stages[k].name, 30) for k in np.flatnonzero(res["transient"])]
        if near:
            warnings.append(f"{label} {near[:3]} (state 'transient'): near capacity or slow to fill, the Erlang C steady state is not reached within {_f(horizon)} h, so wait_min is the lower {_f(horizon)} h average from an empty start")
        edge = [snippet(st.name, 30) for st, load in zip(proc.stages, res["rho"]) if st.servers >= 3 and 0.93 <= load <= 1.07]
        if edge:
            warnings.append(f"{label} {edge[:3]}: several servers within a few percent of capacity, where wait_min is approximate (5-35% high against an exact queue)")

    every = stages + (prop.stages if prop else [])
    idle_loops = list(dict.fromkeys(s.name for s in every if s.rework_to is not None and s.error_rate == 0))
    if idle_loops:
        warnings.append(f"rework_to has no effect on {[snippet(n, 30) for n in idle_loops[:3]]}: error_rate is 0, so nothing is sent back")
    assumptions = [f"M/M/c queue per stage, {_f(arrival)}/h random arrivals, {_f(horizon)} h from an empty start; waits are Erlang C, or the {_f(horizon)} h average where steady state is not reached (diffusion approximation)"]
    if measured:
        assumptions.append(measured)
    any_unstable = bool(b["unstable"]) or bool(p is not None and p["unstable"])
    if any_unstable:
        assumptions.append("overloaded stage: its wait keeps growing with the horizon; later stages get only what it releases")
    if any(s.servers != int(s.servers) for s in every):
        assumptions.append("fractional servers: continuous Erlang formula")
    if log:
        assumptions.append("event log: start-end = service time, servers = peak concurrency, pass_rate = share of cases reaching the next stage" + ("; numeric times read as seconds" if log["numeric_time"] else ""))
        if arrival_per_hour is None:
            assumptions.append(f"arrival rate = ({log['cases']:,} cases - 1) / span of case starts")
    if any(s.cost_per_hour > 0 for s in every):
        assumptions.append("stage cost = servers x cost_per_hour, busy or idle")
    if pair is not None and econ is not None:
        tag = "as confirmed in the pack" if econ.get("verified") is True else "UNVERIFIED placeholders, confirm with the utility"
        if econ_label and econ_label.startswith("default+"):
            what = "inline values" if econ_label.endswith("+inline") else f"pack '{econ_label.split('+')[-1]}'"
            assumptions.append(f"pack economics: {what} merged over default")
        assumptions.append(f"economics '{econ_label}' ({tag}): false dispatch {_f(pair[0].fd_cost)}{unit}, missed item {_f(pair[0].miss_cost)}{unit}, {_f(econ['truck_roll_hours'])} crew h per truck roll")
        assumptions.append("error rates apply to every arriving item, backlog included; each false positive sends a truck; per day = 24 h at this arrival rate")
    if sim:
        bounds = " (stage low/high where given)" if any(s.low is not None or s.high is not None for s in every) else ""
        assumptions.append(f"Monte Carlo: {runs:,} runs, seed {int(seed)}, triangular +/-{pct(spread, 0)}% on arrival rate and stage minutes{bounds}")

    base_name, base_load = _bottleneck(base, b)
    headline: list[str] = []
    result: dict[str, Any] = {}
    if prop is not None and p is not None and prop_out is not None:
        delta = {}
        for key, field, scale in DELTA_KEYS:
            if key in base_out or key in prop_out:
                old, new = float(b[field]) * scale, float(p[field]) * scale
                if old != 0 and math.isfinite(old) and math.isfinite(new):
                    delta[key] = pct((new - old) / abs(old))
        change = f" ({delta['cycle_min']:+}%)" if "cycle_min" in delta else ""
        lead = f"cycle {_f(p['cycle'])} min proposed vs {_f(b['cycle'])} min baseline{change}"
        extra_missed = float(p["missed"] - b["missed"]) * 24 if pair is not None else 0.0
        caution = f"; BUT misses {_f(extra_missed)} more real items/day" if extra_missed > 1e-9 else ""
        summary = ""
        for width in (26, 16, 10):
            base_name, base_load = _bottleneck(base, b, width)
            prop_name, prop_load = _bottleneck(prop, p, width)
            if prop_name == base_name:
                summary = f"{lead}; bottleneck stays {base_name} ({base_load} -> {prop_load}){caution}"
            else:
                summary = f"{lead}; bottleneck moves from {base_name} ({base_load}) to {prop_name} ({prop_load}){caution}"
            if len(summary) <= 160:
                break
        flow = "" if float(p["throughput"]) == float(b["throughput"]) else f"; clears {_f(p['throughput'])}/h vs {_f(b['throughput'])}/h of {_f(arrival)}/h arriving"
        headline.append(f"cycle time {_f(p['cycle'])} min proposed vs {_f(b['cycle'])} min baseline{change}{flow}")
        if pair is not None and econ is not None:
            avoided = float(b["false_dispatch"] - p["false_dispatch"]) * 24
            hours = avoided * econ["truck_roll_hours"]
            result["truck_rolls_avoided_per_day"] = sig(avoided)
            result["crew_hours_returned_per_day"] = sig(hours)
            verb = f"{_f(avoided)} avoided, {_f(hours)} crew hours returned" if avoided >= 0 else f"{_f(-avoided)} MORE, {_f(-hours)} crew hours lost"
            misses = "" if float(p["missed"]) == float(b["missed"]) else f"; missed items/day {_f(p['missed'] * 24)} vs {_f(b['missed'] * 24)}"
            headline.append(f"false truck rolls/day {_f(p['false_dispatch'] * 24)} vs {_f(b['false_dispatch'] * 24)}: {verb}{misses}")
            if extra_missed > 1e-9:
                warnings.insert(0, f"proposed misses {_f(extra_missed)} more real items per day than baseline ({_f(p['missed'] * 24)} vs {_f(b['missed'] * 24)}): no saving or speed-up offsets a missed hazard, and life-safety items must never be dropped")
        if any_unstable:
            headline.append(f"backlog at {_f(horizon)} h: {_f(p['backlog_end'])} vs {_f(b['backlog_end'])} items (growing {_f(p['backlog_rate'])}/h vs {_f(b['backlog_rate'])}/h)")
        else:
            headline.append(f"capacity {_rate(p['capacity'])} vs {_rate(b['capacity'])} for {_f(arrival)}/h arriving")
        if has_cost:
            saving = float(b["cost"] - p["cost"])
            result["savings_per_hour"] = sig(saving)
            money = f"cost/h {_f(p['cost'])} vs {_f(b['cost'])}{unit}: " + (f"saves {_f(saving)}/h" if saving >= 0 else f"costs {_f(-saving)}/h more")
            if invest > 0:
                result["roi"] = sig((saving * horizon - invest) / invest)
                result["breakeven_hours"] = sig(invest / saving) if saving > 0 else None
                money += f"; ROI {_f((saving * horizon - invest) / invest * 100)}% over {_f(horizon)} h, " + (f"breakeven {_f(invest / saving)} h" if saving > 0 else "never breaks even")
            headline.append(money)
        elif invest > 0:
            warnings.append("no roi: give stage cost_per_hour or outcomes so there are savings to weigh against the investment")
        shown_changes = _head([snippet(c, 60) for c in changes or []], CHANGE_ECHO, "changes")
        result = {"baseline": base_out, "proposed": prop_out, "delta_pct": delta, **result, "changes": shown_changes or None}
    else:
        queueing = f"cycle time {_f(b['cycle'])} min ({_f(_minutes(b['queue']))} min queueing)"
        if bool(b["unstable"]):
            if float(b["backlog_rate"]) > 0:
                growing = f"backlog +{_f(b['backlog_rate'])}/h"
                piling = f"{growing}, {_f(b['backlog_end'])} items at {_f(horizon)} h"
            else:
                growing = piling = f"about {_f(b['backlog_end'])} items queued at {_f(horizon)} h, growing like sqrt(time)"
            summary = f"cycle {_f(b['cycle'])} min; clears {_f(b['throughput'])}/h of {_f(arrival)}/h arriving; bottleneck {base_name} ({base_load}); {growing}"
            headline.append(f"{queueing} and growing: clears {_f(b['throughput'])}/h of {_f(arrival)}/h arriving")
            headline.append(f"bottleneck {base_name} ({base_load}): {piling}")
        else:
            summary = f"cycle {_f(b['cycle'])} min at {_f(arrival)}/h arriving; bottleneck {base_name} ({base_load}); capacity {_rate(b['capacity'])}"
            span_note = ""
            if log and log.get("observed") and arrival_per_hour is None:
                span_note = f"; {_f(log['observed'])} min observed in the log, first start to last end (model {_f(float(b['cycle'] - b['first_wait']))})"
            headline.append(f"{queueing} at {_f(arrival)}/h arriving{span_note}")
            headline.append(f"bottleneck {base_name} ({base_load}); capacity {_rate(b['capacity'])}")
        if pair is not None and econ is not None:
            headline.append(f"false truck rolls/day {_f(b['false_dispatch'] * 24)} ({_f(b['false_dispatch'] * 24 * econ['truck_roll_hours'])} crew hours); missed items/day {_f(b['missed'] * 24)}")
        if has_cost:
            headline.append(f"cost/h {_f(b['cost'])}{unit}, {_f(b['cost_per_outcome'])}{unit} per item handled")
        result = {"baseline": base_out}

    observed = log.get("observed") if log else None
    modelled_span_min = None
    if observed is not None and observed > 0 and arrival_per_hour is None:
        modelled_span_min = _minutes(b["cycle"] - b["first_wait"])
    if observed is not None and observed > 0 and arrival_per_hour is None:
        modelled_span = float(b["cycle"] - b["first_wait"])
        if min(modelled_span, observed) < OBSERVED_GAP * max(modelled_span, observed):
            why = "time spent waiting between stages is not in the start-end service times" if modelled_span < observed else "the model queues more than the log shows, or stages overlap in the log"
            warnings.append(
                f"modelled {_f(modelled_span)} min first start to last end (cycle {_f(b['cycle'])} min incl. {_f(b['first_wait'])} min waiting before the first stage)"
                f" vs {_f(observed)} min observed in the log (cases reaching '{log['final']}'): {why}"
            )

    return _fit(ok(
        snippet(summary, 160),
        headline=headline[:4],
        arrival_per_hour=sig(arrival),
        observed_cycle_min=_minutes(observed) if observed is not None else None,
        modelled_span_min=modelled_span_min,
        **result,
        cases=sim.get("cases"),
        p_better=sig(sim["p_better"], 3) if "p_better" in sim else None,
        sensitivity=sens,
        more=more,
        unstable=any_unstable,
        derived_stages=log["echo"][:STAGE_ECHO] if log else None,
        derived_more=(max(0, len(log["echo"]) - STAGE_ECHO) or None) if log else None,
        used=log["used"] if log else None,
        assumptions=assumptions,
        warnings=warnings or None,
    ))
