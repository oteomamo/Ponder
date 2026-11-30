"""allocate: propose crew-to-task assignments that minimise priority-weighted response time."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, replace
from typing import Annotated, Any, Callable, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field
from scipy.optimize import linear_sum_assignment

from ..core import ToolFail, cap, cut_as_of, device, dumps, ensure_id, geo, in_time_range, iso, merged, ok, pack, parse_time, pct, resolve, roles, save, seconds, sig, tool
from ..core import packs, safety, storm

STATUS = "proposal_pending_dispatcher_approval"
REASONS = ("NO_LOCATION", "WIND_LIMIT", "NO_SKILL", "NO_CAPACITY", "HORIZON")
WITH = "ASSIGNED_WITH"
KM_PER_MILE = 1.609344
DEFER = 2.0
DEFER_TIER3 = 1.0
AUCTION_EPS = 0.5
HUNGARIAN_WORK = 6.4e10
PLAN_ENTRIES = 1 << 23
SIZE_BUDGET = 3700
HARD_BUDGET = 7500
LIFE_LIST_MAX = 50
EXTRA_TASK_MIN = 10.0
VISIT_MAX = 6
VISIT_SHARE = 0.75
WIND_STEP_MIN = 10.0
WIND_PASSES = 3
STALE_WIND_MIN = 30.0
FALLBACK = {
    "tier_weight": {"0": 1000.0, "1": 100.0, "2": 30.0, "3": 1.0},
    "wind_exempt_skills": ["assessor", "wire_guard"],
    "also_covers": {"line": ["wire_guard"], "tree": ["wire_guard"], "assessor": ["wire_guard"]},
    "default_work_min": 60.0,
    "same_site_m": 60.0,
    "same_site_min": 60.0,
    "same_asset_m": 500.0,
    "same_hazard_m": 150.0,
    "same_incident_min": 180.0,
}
SITE_KEYS = ("same_site_m", "same_site_min", "same_asset_m", "same_hazard_m", "same_incident_min")
TIME_NAMES = ("received_time", "time", "timestamp", "datetime", "date", "event_time", "created_at", "reported_at", "posted_at", "received_at")
_SPLIT = re.compile(r"[,;|/+&]")
_INF = float("inf")
_ROW = "__allocate_row__"
_NUDGE_PRIME = 1000003


def _match_hungarian(gain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact maximum-weight matching. The matrix is built on the device; scipy solves it on the CPU."""
    g = device.numpy(gain)
    r, c = linear_sum_assignment(g, maximize=True)
    keep = g[r, c] > 0
    return device.tensor(r[keep], dtype=None), device.tensor(c[keep], dtype=None)


def _match_greedy(gain: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Repeatedly take the globally best remaining pair.

    Done in parallel sweeps: a pair that is the best of both its row and its
    column is exactly a pair the one-at-a-time greedy would take, so every
    sweep takes all such pairs at once.
    """
    g = gain.clone()
    rows = torch.arange(g.shape[0], device=g.device)
    out_r: list[torch.Tensor] = []
    out_c: list[torch.Tensor] = []
    while g.numel():
        row_best, row_arg = g.max(dim=1)
        col_arg = g.max(dim=0).indices
        mutual = (col_arg[row_arg] == rows) & (row_best > 0)
        if not bool(mutual.any()):
            break
        r, c = rows[mutual], row_arg[mutual]
        out_r.append(r)
        out_c.append(c)
        g[r, :] = 0
        g[:, c] = 0
    if not out_r:
        empty = torch.empty(0, dtype=torch.long, device=gain.device)
        return empty, empty
    return torch.cat(out_r), torch.cat(out_c)


def _auction_forward(a: torch.Tensor, price: torch.Tensor, owner: torch.Tensor, has: torch.Tensor, eps: float) -> None:
    """Every unassigned person bids at once for its best object; each object goes to its highest bidder."""
    m, n = a.shape
    stays_out = torch.zeros(m, dtype=torch.bool, device=a.device)
    while True:
        bidders = torch.nonzero((has < 0) & ~stays_out).squeeze(1)
        if bidders.numel() == 0:
            return
        value = a[bidders] - price
        v1, j1 = value.max(dim=1)
        value.scatter_(1, j1[:, None], -_INF)
        v2 = value.max(dim=1).values if n > 1 else torch.full_like(v1, -_INF)
        bids = v1 > 0
        stays_out[bidders[~bids]] = True
        if not bool(bids.any()):
            continue
        who, obj = bidders[bids], j1[bids]
        offer = price[obj] + (v1 - torch.clamp(v2, min=0.0))[bids] + eps
        top = torch.full((n,), -_INF, dtype=a.dtype, device=a.device).scatter_reduce(0, obj, offer, "amax")
        tied = torch.where(offer >= top[obj], who, torch.full_like(who, m))
        winner = torch.full((n,), m, dtype=torch.long, device=a.device).scatter_reduce(0, obj, tied, "amin")
        won = torch.nonzero(winner < m).squeeze(1)
        previous = owner[won]
        has[previous[previous >= 0]] = -1
        owner[won] = winner[won]
        has[winner[won]] = won
        price[won] = top[won]


def _auction_reverse(a: torch.Tensor, price: torch.Tensor, owner: torch.Tensor, has: torch.Tensor, eps: float) -> None:
    """Unassigned objects that still carry a price cut it until someone takes them or it reaches zero."""
    m, n = a.shape
    while True:
        objs = torch.nonzero((owner < 0) & (price > 0)).squeeze(1)
        if objs.numel() == 0:
            return
        profit = torch.zeros(m, dtype=a.dtype, device=a.device)
        held = torch.nonzero(has >= 0).squeeze(1)
        profit[held] = a[held, has[held]] - price[has[held]]
        want = a[:, objs] - profit[:, None]
        b1, i1 = want.max(dim=0)
        want.scatter_(0, i1[None, :], -_INF)
        b2 = want.max(dim=0).values if m > 1 else torch.full_like(b1, -_INF)
        unwanted = b1 <= eps
        price[objs[unwanted]] = 0.0
        if bool(unwanted.all()):
            continue
        obj, who = objs[~unwanted], i1[~unwanted]
        new_price = torch.clamp(b2[~unwanted] - eps, min=0.0)
        raise_ = b1[~unwanted] - new_price
        top = torch.full((m,), -_INF, dtype=a.dtype, device=a.device).scatter_reduce(0, who, raise_, "amax")
        tied = torch.where(raise_ >= top[who], obj, torch.full_like(obj, n))
        chosen = torch.full((m,), n, dtype=torch.long, device=a.device).scatter_reduce(0, who, tied, "amin")
        persons = torch.nonzero(chosen < n).squeeze(1)
        taken = chosen[persons]
        left = has[persons]
        owner[left[left >= 0]] = -1
        has[persons] = taken
        owner[taken] = persons
        priced = torch.zeros(n, dtype=a.dtype, device=a.device)
        priced[obj] = new_price
        price[taken] = priced[taken]


def _match_auction(gain: torch.Tensor, eps: float | None = None, theta: float = 6.0) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximum-weight matching by a batched forward/reverse auction with epsilon scaling (Bertsekas).

    All bids of a sweep are computed as one [bidders, objects] tensor operation
    on the device. The result is within 2 * eps * min(rows, cols) of the optimum.
    The smaller side bids, so the work per sweep is as small as it can be.

    Equal gains (many tasks at one spot with one weight) would make every
    bidder pick the same object and be served one per sweep. Each allowed pair
    therefore gets a fixed nudge far below eps, from integer arithmetic so it is
    identical on CPU and GPU, which spreads tied bidders over tied objects.
    """
    flip = gain.shape[0] > gain.shape[1]
    a = (gain.T if flip else gain).contiguous()
    m, n = a.shape
    empty = torch.empty(0, dtype=torch.long, device=gain.device)
    top = float(a.max()) if a.numel() else 0.0
    if top <= 0:
        return empty, empty
    final = max(float(eps) if eps else top * 1e-6, top * 1e-10)
    final *= 0.8
    i = torch.arange(m, device=a.device)[:, None]
    j = torch.arange(n, device=a.device)[None, :]
    nudge = ((i * 7919 + j * 104729) % _NUDGE_PRIME).to(a.dtype) * (0.4 * final / _NUDGE_PRIME)
    a = torch.where(a > 0, a + nudge, a)
    del nudge
    price = torch.zeros(n, dtype=a.dtype, device=a.device)
    owner = torch.full((n,), -1, dtype=torch.long, device=a.device)
    has = torch.full((m,), -1, dtype=torch.long, device=a.device)
    step = max(top / 4.0, final)
    while True:
        owner.fill_(-1)
        has.fill_(-1)
        _auction_forward(a, price, owner, has, step)
        _auction_reverse(a, price, owner, has, step)
        if step <= final:
            break
        step = max(step / theta, final)
    persons = torch.nonzero(has >= 0).squeeze(1)
    objs = has[persons]
    keep = a[persons, objs] > 0
    persons, objs = persons[keep], objs[keep]
    return (objs, persons) if flip else (persons, objs)


_SOLVERS: dict[str, Callable[..., tuple[torch.Tensor, torch.Tensor]]] = {
    "hungarian": _match_hungarian,
    "auction": _match_auction,
    "greedy": _match_greedy,
}


def _pick_solver(solver: str, rows: int, cols: int) -> str:
    if solver != "auto":
        return solver
    return "hungarian" if min(rows, cols) ** 2 * max(rows, cols) <= HUNGARIAN_WORK else "auction"


def _match(gain: torch.Tensor, solver: str) -> tuple[torch.Tensor, torch.Tensor, str]:
    name = _pick_solver(solver, gain.shape[0], gain.shape[1])
    if name == "auction":
        top = float(gain.max()) if gain.numel() else 0.0
        r, c = _match_auction(gain, eps=min(AUCTION_EPS, top * 1e-5) if top > 0 else None)
    else:
        r, c = _SOLVERS[name](gain)
    return r, c, name


_PER_TASK = ("tlat", "tlon", "service", "weight", "customers", "tier0", "tier3", "arrival", "need", "size", "lives")


@dataclass
class _Problem:
    """One planning run. A 'task' here is one visit (a task, or tasks merged on one site), held in priority order
    (tier, then weight, then score, then arrival)."""

    tlat: torch.Tensor
    tlon: torch.Tensor
    service: torch.Tensor
    weight: torch.Tensor
    customers: torch.Tensor
    tier0: torch.Tensor
    tier3: torch.Tensor
    arrival: torch.Tensor
    need: torch.Tensor
    size: torch.Tensor
    lives: torch.Tensor
    clat: torch.Tensor
    clon: torch.Tensor
    ready: torch.Tensor
    lack: torch.Tensor
    min_per_km: float
    circuity: float
    horizon: float
    max_tasks: int
    max_entries: int

    @property
    def n_tasks(self) -> int:
        return int(self.tlat.shape[0])

    @property
    def n_crews(self) -> int:
        return int(self.clat.shape[0])

    def subset(self, keep: np.ndarray) -> "_Problem":
        """The same problem restricted to the visits `keep` (indices in priority order, so the order is kept)."""
        idx = device.tensor(np.asarray(keep, dtype=np.int64), dtype=None)
        return replace(self, **{name: getattr(self, name)[idx] for name in _PER_TASK})


@dataclass
class _State:
    lat: torch.Tensor
    lon: torch.Tensor
    free: torch.Tensor
    count: torch.Tensor
    open: torch.Tensor


def _able(p: _Problem, ci: torch.Tensor, ti: torch.Tensor) -> torch.Tensor:
    """[crews, visits] True where the crew can do every task of the visit (holds a skill of each need)."""
    return (p.lack[ci] @ p.need[ti].T) < 0.5


def _legs(p: _Problem, st: _State, ci: torch.Tensor, ti: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[crews, tasks] finish minute of every pair, and which pairs are allowed (skill held, done inside the horizon)."""
    km = torch.round(geo.cross_km(st.lat[ci], st.lon[ci], p.tlat[ti], p.tlon[ti]) * p.circuity, decimals=6)
    done = st.free[ci][:, None] + km * p.min_per_km + p.service[ti][None, :]
    skilled = _able(p, ci, ti)
    return done, skilled & (done <= p.horizon)


def _plan_round(p: _Problem, st: _State, solver: str, used: set[str]) -> tuple[torch.Tensor, torch.Tensor]:
    """One round of the plan: each free crew takes at most one task.

    Life-safety tasks (tier 0) are matched first, to as many crews as can reach
    them and then as early as possible, so no other task can take a crew a
    life-safety task could have had. The other tasks are then matched to the
    remaining crews to minimise finish time x tier weight, where a task left
    for a later round is costed at DEFER x horizon (DEFER_TIER3 inside tier 3).
    """
    avail = (st.count < p.max_tasks) & (st.free < p.horizon)
    out_c: list[torch.Tensor] = []
    out_t: list[torch.Tensor] = []
    for life_safety in (True, False):
        tasks = torch.nonzero(st.open & (p.tier0 if life_safety else ~p.tier0)).squeeze(1)
        pos = 0
        while pos < tasks.numel():
            ci = torch.nonzero(avail).squeeze(1)
            if ci.numel() == 0:
                break
            block = max(1, p.max_entries // int(ci.numel()))
            ti = tasks[pos : pos + block]
            pos += block
            done, allowed = _legs(p, st, ci, ti)
            if life_safety:
                ceiling = (min(ci.numel(), ti.numel()) + 2) * (p.horizon + 1.0)
                gain = torch.where(allowed, ceiling * p.lives[ti][None, :] - done, torch.zeros_like(done))
                r, c, name = _match(gain, "auto" if solver == "greedy" else solver)
            else:
                defer = DEFER - p.tier3[ti][None, :].to(device.F64) * (DEFER - DEFER_TIER3)
                value = torch.clamp(p.weight[ti][None, :] * (defer * p.horizon - done), min=1e-9)
                gain = torch.where(allowed, value, torch.zeros_like(done))
                r, c, name = _match(gain, solver)
            used.add(name)
            if r.numel():
                avail[ci[r]] = False
                out_c.append(ci[r])
                out_t.append(ti[c])
    if not out_c:
        empty = torch.empty(0, dtype=torch.long, device=st.free.device)
        return empty, empty
    return torch.cat(out_c), torch.cat(out_t)


def _fifo_round(p: _Problem, st: _State, chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """One round of the naive baseline: tasks in arrival order, each takes the nearest free crew that may do it.

    "Each task in turn" is evaluated a block at a time: every task in the block
    names its nearest free crew, and the run of tasks before the first clash is
    accepted at once (those are exactly the choices the one-at-a-time rule makes).
    """
    avail = (st.count < p.max_tasks) & (st.free < p.horizon)
    tasks = torch.nonzero(st.open).squeeze(1)
    tasks = tasks[torch.argsort(p.arrival[tasks], stable=True)]
    out_c: list[torch.Tensor] = []
    out_t: list[torch.Tensor] = []
    pos = 0
    block = chunk
    while pos < tasks.numel():
        ci = torch.nonzero(avail).squeeze(1)
        if ci.numel() == 0:
            break
        width = max(1, min(block, p.max_entries // int(ci.numel())))
        ti = tasks[pos : pos + width]
        km = torch.round(geo.cross_km(st.lat[ci], st.lon[ci], p.tlat[ti], p.tlon[ti]) * p.circuity, decimals=6)
        done = st.free[ci][:, None] + km * p.min_per_km + p.service[ti][None, :]
        allowed = _able(p, ci, ti) & (done <= p.horizon)
        near, pick = torch.where(allowed, km, torch.full_like(km, _INF)).min(dim=0)
        has = torch.isfinite(near)
        same = (pick[:, None] == pick[None, :]) & has[:, None] & has[None, :]
        clash = torch.nonzero(torch.tril(same, diagonal=-1).any(dim=1)).squeeze(1)
        upto = int(clash[0]) if clash.numel() else int(ti.numel())
        block = chunk if clash.numel() else min(block * 4, 4096)
        take = has[:upto]
        crews = ci[pick[:upto][take]]
        avail[crews] = False
        out_c.append(crews)
        out_t.append(ti[:upto][take])
        pos += upto
    if not out_c:
        empty = torch.empty(0, dtype=torch.long, device=st.free.device)
        return empty, empty
    return torch.cat(out_c), torch.cat(out_t)


def _run(p: _Problem, picker: Callable[[_Problem, _State], tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
    """Simulate rounds: pick pairs, move each assigned crew to its task and finish time, repeat until nothing fits."""
    st = _State(
        lat=p.clat.clone(),
        lon=p.clon.clone(),
        free=p.ready.clone(),
        count=torch.zeros(p.n_crews, dtype=torch.long, device=p.clat.device),
        open=torch.ones(p.n_tasks, dtype=torch.bool, device=p.clat.device),
    )
    parts: list[tuple[torch.Tensor, ...]] = []
    rounds = 0
    while p.n_tasks and p.n_crews and rounds < p.max_tasks + 2:
        c, t = picker(p, st)
        if c.numel() == 0:
            break
        rounds += 1
        km = torch.round(geo.haversine_km(st.lat[c], st.lon[c], p.tlat[t], p.tlon[t]) * p.circuity, decimals=6)
        eta = st.free[c] + km * p.min_per_km
        done = eta + p.service[t]
        st.count[c] += 1
        st.lat[c], st.lon[c], st.free[c] = p.tlat[t], p.tlon[t], done
        st.open[t] = False
        parts.append((t, c, st.count[c].clone(), eta, done, km))
    if parts:
        task, crew, order, eta, done, km = (torch.cat(col) for col in zip(*parts))
    else:
        task = crew = order = torch.empty(0, dtype=torch.long, device=p.clat.device)
        eta = done = km = torch.empty(0, dtype=device.F64, device=p.clat.device)
    roomy = torch.nonzero(st.count < p.max_tasks).squeeze(1)
    could = torch.zeros(p.n_tasks, dtype=torch.bool, device=p.clat.device)
    if roomy.numel():
        width = max(1, p.max_entries // int(roomy.numel()))
        for a in range(0, p.n_tasks, width):
            ti = torch.arange(a, min(a + width, p.n_tasks), device=p.clat.device)
            could[ti] = _able(p, roomy, ti).any(dim=0)
    return {
        "task": task, "crew": crew, "order": order, "eta": eta, "done": done, "km": km,
        "open": st.open, "horizon_blocked": st.open & could, "rounds": rounds,
    }


def _totals(p: _Problem, run: dict[str, Any], n_all: int, life_excluded: int) -> dict[str, Any]:
    """Headline numbers (unrounded) over the tasks that could be planned; served counts tasks, merged ones included.

    A task not finished inside the horizon counts as horizon_min, which is a
    floor on its true wait, so plans that serve different tasks stay comparable.
    If any life-safety task is unserved for any reason, the life-safety maximum
    ETA is the horizon: it is never reported as better than it is.
    """
    response = torch.full((p.n_tasks,), p.horizon, dtype=device.F64, device=p.tlat.device)
    response[run["task"]] = run["done"]
    arrive = torch.full((p.n_tasks,), p.horizon, dtype=device.F64, device=p.tlat.device)
    arrive[run["task"]] = run["eta"]
    served = int(p.size[run["task"]].sum()) if run["task"].numel() else 0
    worst = None
    if life_excluded:
        worst = p.horizon
    elif bool(p.tier0.any()):
        worst = float(arrive[p.tier0].max())
    return {
        "served": served,
        "unserved": n_all - served,
        "weighted_response_min": float((p.weight * response).sum()),
        "customer_minutes": float((p.customers * response).sum()),
        "life_safety_max_eta_min": worst,
    }


def _present(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """True where the column holds a value at all (not missing, not blank text)."""
    if not col or col not in df.columns:
        return np.zeros(len(df), dtype=bool)

    def one(v: Any) -> bool:
        if isinstance(v, str):
            return bool(v.strip())
        try:
            return not bool(pd.isna(v))
        except (TypeError, ValueError):
            return True

    return np.array([one(v) for v in df[col].tolist()], dtype=bool)


def _examples(values: list[Any], k: int = 3) -> str:
    """Up to k distinct values as a caller would type them: -3, 9, 'urgent'."""
    out: list[str] = []
    for v in values:
        if isinstance(v, str):
            text = repr(v[:20])
        elif isinstance(v, (float, np.floating)) and math.isfinite(float(v)) and float(v).is_integer():
            text = str(int(v))
        else:
            text = str(v)[:20]
        if text not in out:
            out.append(text)
        if len(out) == k:
            break
    return ", ".join(out)


def _wind_max(lat: np.ndarray, lon: np.ndarray, t_from: np.ndarray, t_to: np.ndarray, track: storm.Track) -> tuple[np.ndarray, np.ndarray]:
    """Highest sustained wind (mph) the track gives at each point over [t_from, t_to] (epoch seconds), sampled every
    WIND_STEP_MIN and at t_to; and whether any sample had no estimate (NaN: outside the track's time span or place).

    The maximum is NaN only when no sample has an estimate. NaN is never read as calm: the caller decides.
    """
    n = len(lat)
    best = np.full(n, np.nan)
    gap = np.zeros(n, dtype=bool)
    if n == 0:
        return best, gap
    dur = np.maximum(np.nan_to_num(t_to - t_from, nan=0.0), 0.0)
    step = WIND_STEP_MIN * 60.0
    samples = int(np.ceil(dur.max() / step)) + 1
    offsets = np.arange(samples, dtype=np.float64) * step
    rows = max(1, (1 << 22) // samples)
    for a in range(0, n, rows):
        sl = slice(a, a + rows)
        when = t_from[sl, None] + np.minimum(offsets[None, :], dur[sl, None])
        w = storm.wind_at(lat[sl, None], lon[sl, None], when, track)
        missing = torch.isnan(w)
        top = torch.where(missing, torch.full_like(w, -_INF), w).max(dim=1).values
        top_np = device.numpy(top)
        best[sl] = np.where(np.isfinite(top_np), top_np, np.nan)
        gap[sl] = device.numpy(missing.any(dim=1))
    return best, gap


def _codes(values: np.ndarray | None) -> np.ndarray | None:
    """Category codes of a label column (asset_id, hazard): equal text -> equal code; missing or 'none' -> -1."""
    if values is None:
        return None
    seen: dict[str, int] = {}
    out = np.full(len(values), -1, dtype=np.int64)
    for k, v in enumerate(values.tolist()):
        if v is None or (not isinstance(v, str) and bool(pd.isna(v))):
            continue
        key = re.sub(r"[\s-]+", "_", str(v).strip().lower())
        if key in ("", "none", "nan", "null", "<na>", "unknown", "n/a"):
            continue
        out[k] = seen.setdefault(key, len(seen))
    return out


def _same_site(
    lat: np.ndarray, lon: np.ndarray, secs: np.ndarray | None, priority: np.ndarray, metres: float, minutes: float,
    accept: Callable[[int, np.ndarray], np.ndarray],
    asset: np.ndarray | None = None, hazard: np.ndarray | None = None,
    asset_m: float = 0.0, hazard_m: float = 0.0, incident_min: float = 0.0,
) -> tuple[np.ndarray, str | None]:
    """Lead index (into the given arrays) of each task's visit: tasks near a lead in place and time join it.

    Near means within `metres` and `minutes` (any two tasks), or within `incident_min` and either `asset_m` of a task
    on the same resolved asset or `hazard_m` of a task naming the same hazard: one incident reported as several claims
    (a pole and its wire, two reports of one wire 300 m apart along the same lateral) is one visit.
    Pairs come from geo.pairs_within on the device. Groups are stars around a lead taken in priority order (a task
    joins the first lead near it, never a chain of neighbours), so a visit is bounded and the same on every run. A
    missing time does not keep two tasks at one spot apart. accept(lead, candidates in priority order) says which
    candidates the lead's visit may take. Returns (lead, warning or None).
    """
    n = len(lat)
    lead = np.arange(n)
    asset_c, hazard_c = _codes(asset), _codes(hazard)
    asset_m = asset_m if asset_c is not None and (asset_c >= 0).any() else 0.0
    hazard_m = hazard_m if hazard_c is not None and (hazard_c >= 0).any() else 0.0
    reach = max(metres, asset_m, hazard_m)
    if reach <= 0 or n < 2:
        return lead, None
    try:
        i, j, dist_km = geo.pairs_within(lat, lon, reach / 1000.0)
    except ToolFail:
        return lead, f"too many tasks within {reach:g} m of each other to merge into visits: each task planned on its own"
    if len(i):
        dist_m = np.asarray(dist_km, dtype=np.float64) * 1000.0
        gap = np.abs(secs[i] - secs[j]) if secs is not None else np.full(len(i), np.nan)
        timed = np.isfinite(gap)
        keep = (dist_m <= metres) & ~(timed & (gap > minutes * 60.0))
        same_time = ~(timed & (gap > incident_min * 60.0))
        if asset_m > 0:
            keep |= (asset_c[i] >= 0) & (asset_c[i] == asset_c[j]) & (dist_m <= asset_m) & same_time
        if hazard_m > 0:
            keep |= (hazard_c[i] >= 0) & (hazard_c[i] == hazard_c[j]) & (dist_m <= hazard_m) & same_time
        i, j = i[keep], j[keep]
    if not len(i):
        return lead, None
    a = np.concatenate([i, j])
    b = np.concatenate([j, i])
    by = np.lexsort((b, a))
    a, b = a[by], b[by]
    starts = np.searchsorted(a, np.arange(n + 1))
    rank = np.empty(n, dtype=np.int64)
    rank[priority] = np.arange(n)
    taken = np.zeros(n, dtype=bool)
    linked = np.flatnonzero(starts[1:] > starts[:-1])
    for t in linked[np.argsort(rank[linked], kind="stable")]:
        if taken[t]:
            continue
        near = b[starts[t] : starts[t + 1]]
        near = near[~taken[near]]
        near = near[np.argsort(rank[near], kind="stable")]
        near = near[accept(int(t), near)] if len(near) else near
        lead[near] = t
        taken[near] = True
        taken[t] = True
    return lead, None


def _num(df: pd.DataFrame, col: str | None) -> np.ndarray:
    if not col or col not in df.columns:
        return np.full(len(df), np.nan)
    return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)


def _skills(df: pd.DataFrame, col: str | None) -> list[frozenset[str]]:
    """Skill tokens per row: 'Line, tree' -> {'line', 'tree'}; missing -> empty set."""
    if not col:
        return [frozenset()] * len(df)
    out = []
    for v in df[col].tolist():
        if isinstance(v, (list, tuple, set)):
            parts = [str(x) for x in v]
        elif isinstance(v, str):
            parts = _SPLIT.split(v)
        else:
            parts = []
        out.append(frozenset(t.strip().lower() for t in parts if t and t.strip() and t.strip().lower() not in ("none", "nan", "any")))
    return out


def _coordinates(df: pd.DataFrame, what: str) -> tuple[str, str]:
    """The lat and lon columns; a column named lat/lon that is entirely empty still counts (its rows have no location)."""
    found = roles(df)
    lower = {str(c).lower(): str(c) for c in df.columns}
    lat = found.lat or next((lower[n] for n in ("lat", "latitude", "asset_lat") if n in lower), None)
    lon = found.lon or next((lower[n] for n in ("lon", "lng", "long", "longitude", "asset_lon") if n in lower), None)
    if not (lat and lon):
        how = " (resolve_assets adds asset_lat and asset_lon)" if what == "tasks" else ""
        raise ToolFail(f"{what} has no lat/lon columns", hint=f"{what.capitalize()} need numeric columns lat and lon{how}. Columns: {[str(c) for c in df.columns][:30]}")
    return lat, lon


def _is_text(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def _arrival(df: pd.DataFrame, found: str | None) -> tuple[str | None, np.ndarray | None, bool]:
    """(column, seconds, is a clock time) of the task arrival time.

    `found` is received_time or the detected time column. Without one, a
    time-named text column holding ISO timestamps is used: a table stored
    without load_data keeps its times as text.
    """
    if found is not None and not _is_text(df[found]):
        return found, seconds(df[found]), bool(pd.api.types.is_datetime64_any_dtype(df[found]))
    lower = {str(c).lower(): str(c) for c in df.columns}
    for col in ([found] if found else []) + [lower[n] for n in TIME_NAMES if n in lower]:
        if not _is_text(df[col]):
            continue
        try:
            secs = seconds(df[col])
        except ToolFail:
            continue
        known = int(df[col].notna().sum())
        if known and int(np.isfinite(secs).sum()) >= 0.8 * known:
            return col, secs, True
    return None, None, False


def _domain(tdf: pd.DataFrame, tsets: list[frozenset[str]]) -> str | None:
    """The domain policy pack whose allocate settings fit these tasks, or None for the default.

    The tasks' recorded lexicon names it when a policy pack of that name exists; otherwise the task skills that only a
    domain policy hands out (main_repair, valve, tanker: policy 'water') choose it, so the water make-safe skill gets
    the water pack's also_covers."""
    lexicon = tdf.attrs.get("lexicon")
    if isinstance(lexicon, str) and lexicon.strip() not in ("", "default", "inline") and lexicon.strip() in packs.available("policy"):
        return lexicon.strip()
    asked = {t for s in tsets for t in s}
    if not asked:
        return None
    try:
        base = {str(v).strip().lower() for k, v in (pack("policy").get("skills") or {}).items() if not str(k).startswith("_")}
    except ToolFail:
        return None
    best, best_hits = None, 0
    for name in packs.available("policy"):
        if name == "default":
            continue
        try:
            skills = merged("policy", name)[0].get("skills") or {}
        except ToolFail:
            continue
        own = {str(v).strip().lower() for k, v in skills.items() if not str(k).startswith("_") and isinstance(v, str)} - base
        hits = len(asked & own)
        if hits > best_hits:
            best, best_hits = name, hits
    return best


def _policy(name: str | None = None) -> dict[str, Any]:
    section = (merged("policy", name)[0] if name else pack("policy")).get("allocate") or {}
    out = {**FALLBACK, **{k: v for k, v in section.items() if not k.startswith("_")}}
    try:
        weights = {str(k): float(v) for k, v in out["tier_weight"].items() if not str(k).startswith("_")}
        out["default_work_min"] = float(out["default_work_min"])
        for key in SITE_KEYS:
            out[key] = float(out[key])
    except (TypeError, ValueError, AttributeError) as exc:
        raise ToolFail(
            "policy pack section 'allocate' is malformed",
            hint="tier_weight must map '0'..'3' to numbers; default_work_min, " + ", ".join(SITE_KEYS) + " must be numbers.",
        ) from exc
    if not (math.isfinite(out["default_work_min"]) and out["default_work_min"] >= 0):
        raise ToolFail("policy pack: allocate.default_work_min must be a number of minutes >= 0", hint="Set default_work_min in section 'allocate', e.g. 60.")
    for key in SITE_KEYS:
        if not (math.isfinite(out[key]) and out[key] >= 0):
            raise ToolFail(f"policy pack: allocate.{key} must be a number >= 0", hint=f"Set {key} in section 'allocate', e.g. 60 (0 turns same-site visits off).")
    if any(weights.get(k, 0) <= 0 for k in "0123"):
        raise ToolFail("policy pack: allocate.tier_weight needs a positive number for each of '0', '1', '2', '3'", hint="Fix section 'allocate' of packs/policy.default.json, e.g. {\"0\": 1000, \"1\": 100, \"2\": 30, \"3\": 1}.")
    out["tier_weight"] = weights
    try:
        out["wind_exempt_skills"] = [str(s).strip().lower() for s in out["wind_exempt_skills"]]
        out["also_covers"] = {
            str(k).strip().lower(): [str(s).strip().lower() for s in v] for k, v in (out.get("also_covers") or {}).items() if not str(k).startswith("_")
        }
    except TypeError as exc:
        raise ToolFail("policy pack section 'allocate' is malformed", hint="wind_exempt_skills is a list of skills; also_covers maps a crew skill to a list of task skills.") from exc
    return out


def _check(name: str, value: Any, low: float, high: float, above: bool = False) -> float:
    """A numeric argument inside its range, else a ToolFail naming the range (direct calls bypass the schema)."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        v = float("nan")
    if not math.isfinite(v) or v > high or v < low or (above and v == low):
        raise ToolFail(f"{name}={value!r} is out of range", hint=f"Set {name} to a number {'above' if above else 'from'} {low:g} {'and at most' if above else 'to'} {high:g}.")
    return v


def _change(plan: Any, base: Any) -> float | int | None:
    if plan is None or base is None:
        return None
    if base == 0:
        return 0 if plan == 0 else None
    return pct((plan - base) / abs(base))


@tool
def allocate(
    tasks: Annotated[
        str | list[dict[str, Any]],
        Field(description="Tasks (triage's tasks handle): task_id, lat, lon, tier, customers, skill, work_min."),
    ],
    crews: Annotated[
        str | list[dict[str, Any]],
        Field(description='Crews: crew_id, skill, lat, lon, available_at.'),
    ],
    speed_mph: Annotated[float, Field(description='Average travel speed, mph.', gt=0, le=120)] = 25,
    circuity: Annotated[float, Field(description='Road distance / straight-line distance.', ge=1, le=5)] = 1.3,
    setup_min: Annotated[float, Field(description='Set-up minutes on arrival before work starts.', ge=0, le=600)] = 20,
    wind_limit_mph: Annotated[
        float,
        Field(description='Jobs in wind above this are deferred (WIND_LIMIT) unless the skill is assessor or wire_guard; wind from track= at the work time, else the wind_mph column.', ge=0),
    ] = 35,
    track: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description="Storm track (time, lat, lon, vmax_mph, rmw_km), e.g. 'storm.track': wind is checked at each crew's work time."),
    ] = None,
    max_tasks_per_crew: Annotated[int, Field(description='Most tasks one crew gets.', ge=1, le=50)] = 3,
    horizon_min: Annotated[
        float, Field(description='Planning horizon, minutes from the start; a task must finish inside it.', gt=0, le=100000)
    ] = 480,
    solver: Annotated[
        Literal["auto", "hungarian", "auction", "greedy"],
        Field(description='hungarian = exact; auction = GPU approximation for very large problems; greedy = fastest, roughest; auto picks by problem size only (same plan on any machine). Life-safety tasks are never matched greedily.'),
    ] = "auto",
    baseline: Annotated[
        bool, Field(description='Also run the naive plan (arrival order, nearest free crew, tiers ignored) and report the change.')
    ] = True,
    as_of: Annotated[
        str | None,
        Field(description='Plan start; tasks that arrived later are left out. Default: the latest task time.'),
    ] = None,
    top_k: Annotated[int, Field(description='Assignments and unserved tasks to list (unserved life-safety tasks are always listed).', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the full plan.')] = None,
) -> dict[str, Any]:
    """Assign crews to tasks to minimise priority-weighted response time, from triage's tasks and a crews table with
    location and skill.

    Returns a proposed plan (task_id, crew_id, order, ETA, finish), unserved tasks with a reason, totals, and the
    change against a first-come, nearest-crew baseline. Life-safety tasks get crews first; tasks on one site at
    one time become one visit; with track=, no crew works in wind above the limit. A proposal for a dispatcher,
    never an order. Not for ranking items (use triage).
    """
    speed = _check("speed_mph", speed_mph, 0, 120, above=True)
    circ = _check("circuity", circuity, 1, 5)
    setup = _check("setup_min", setup_min, 0, 600)
    wind_limit = _check("wind_limit_mph", wind_limit_mph, 0, 1000)
    horizon = _check("horizon_min", horizon_min, 0, 100000, above=True)
    max_tasks = int(_check("max_tasks_per_crew", max_tasks_per_crew, 1, 50))
    top_k = int(_check("top_k", top_k, 1, 50))
    if solver not in ("auto", *_SOLVERS):
        raise ToolFail(f"unknown solver '{solver}'", hint="Use one of: auto, hungarian, auction, greedy.")
    tdf = resolve(tasks, what="tasks")
    cdf = resolve(crews, what="crews")
    domain = _domain(tdf, _skills(tdf, "skill" if "skill" in tdf.columns else None))
    policy = _policy(domain) if domain else _policy()
    storm_track = storm.track_fixes(resolve(track, what="track")) if track is not None else None
    troles = roles(tdf)
    tlat_col, tlon_col = _coordinates(tdf, "tasks")
    clat_col, clon_col = _coordinates(cdf, "crews")
    ttime = _arrival(tdf, "received_time" if "received_time" in tdf.columns else troles.time)[0]
    n_before = len(tdf)
    if n_before == 0:
        return ok("0 tasks to plan: the tasks table is empty", status=STATUS, total=0, hint="Pass a tasks table with at least one row (the handle triage returns).")
    text_col = troles.text if troles.text and troles.text not in ("skill", "skills", "hazard", "status") else None
    warnings: list[str] = []
    if as_of:
        before = safety.life_safety(tdf, text_col=text_col).state
        attrs = dict(tdf.attrs)
        cut = cut_as_of(tdf.assign(**{_ROW: np.arange(n_before)}), as_of, ttime)
        kept = cut[_ROW].to_numpy(dtype=np.int64)
        tdf = cut.drop(columns=[_ROW])
        tdf.attrs = attrs
        gone = np.setdiff1d(np.arange(n_before), kept)
        if len(gone):
            warnings.append(
                f"{len(gone)} tasks arrived after as_of and were left out "
                f"({int((before[gone] == 1).sum())} life-safety, {int((before[gone] == -1).sum())} unknown)"
            )
    if len(tdf) == 0:
        return ok("0 tasks to plan: none had arrived by as_of", status=STATUS, total=0, warnings=warnings or None, hint="Use a later as_of, or omit it to plan every task in the table.")
    tid = "task_id" if "task_id" in tdf.columns else None
    cidc = "crew_id" if "crew_id" in cdf.columns else None
    tdf, tid = ensure_id(tdf, tid)
    cdf, cidc = ensure_id(cdf, cidc)
    for what, frame, col in (("task", tdf, tid), ("crew", cdf, cidc)):
        repeats = int(frame[col].duplicated().sum())
        if repeats:
            warnings.append(f"{what} id column '{col}' repeats on {repeats} rows: rows sharing an id cannot be told apart in the plan")
    used: dict[str, str] = {"task": tid, "crew": cidc, "lat": tlat_col, "lon": tlon_col}
    assumptions = [
        f"travel = great-circle km x circuity {circ:g} at {speed:g} mph; no roads, closures or traffic",
        f"set-up {setup:g} min per task; work minutes from the tasks table",
        "tier weights " + "/".join(f"{policy['tier_weight'][k]:g}" for k in "012") + f"/{policy['tier_weight']['3']:g}+ln(customers) (policy pack)",
        "totals count a plannable task left unfinished as horizon_min",
        "a heuristic: rounds of one task per crew, life safety first; not a proven optimum",
    ]
    if domain:
        assumptions.append(f"crew-matching settings (also_covers, same-site visits) from policy '{domain}': the tasks' "
                           + ("lexicon" if tdf.attrs.get("lexicon") == domain else "skills") + " are that domain's")

    n_all = len(tdf)
    tlat, tlon = _num(tdf, tlat_col), _num(tdf, tlon_col)
    if "asset_lat" in tdf.columns and "asset_lon" in tdf.columns:
        asset_lat, asset_lon = _num(tdf, "asset_lat"), _num(tdf, "asset_lon")
        at_asset = ~geo.valid(tlat, tlon) & geo.valid(asset_lat, asset_lon)
        if at_asset.any():
            tlat, tlon = np.where(at_asset, asset_lat, tlat), np.where(at_asset, asset_lon, tlon)
            assumptions.append(f"{int(at_asset.sum())} tasks without coordinates placed at their resolved asset (asset_lat, asset_lon)")
    located = geo.valid(tlat, tlon)
    tier_col = "tier" if "tier" in tdf.columns else None
    tier_raw = _num(tdf, tier_col)
    tier_ok = np.isfinite(tier_raw) & (tier_raw >= 0) & (tier_raw <= 3) & (np.round(tier_raw) == tier_raw)
    if tier_col is None:
        warnings.append("tasks has no tier column: every task is treated as tier 3 unless flagged life safety (run triage first)")
    else:
        has_tier = _present(tdf, tier_col)
        if (~has_tier).any():
            warnings.append(f"{int((~has_tier).sum())} tasks have no tier and are treated as tier 3")
        odd = has_tier & ~tier_ok
        if odd.any():
            shown = _examples([v for v, bad in zip(tdf[tier_col].tolist(), odd) if bad])
            warnings.append(f"{int(odd.sum())} tasks have tier values that are not 0-3 ({shown}): treated as tier 3")
    tier = np.where(tier_ok, tier_raw, 3.0)
    ls = safety.life_safety(tdf, text_col=text_col)
    if ls.cols:
        used["life_safety"] = ", ".join(ls.cols)
    tier = np.where(ls.state == 1, 0.0, tier)
    n_unknown = int((ls.state == -1).sum())
    if n_unknown:
        warnings.append(f"{n_unknown} tasks have unknown life-safety status: planned at their own tier (triage puts them no lower than tier 1), not as safe; check them")
    if ls.unreadable:
        warnings.append(f"{ls.unreadable} life_safety values were neither true nor false: read as life safety")
    override = safety.override_warning(ls)
    if override:
        warnings.append(override)
    cust_col = next((c for c in ("customers", "customers_downstream") if c in tdf.columns and np.isfinite(_num(tdf, c)).any()), None)
    if cust_col:
        used["customers"] = cust_col
        unknown = int((~np.isfinite(_num(tdf, cust_col))).sum())
        if unknown:
            assumptions.append(f"{cust_col} missing on {unknown} tasks: counted as 0")
    customers = np.clip(np.nan_to_num(_num(tdf, cust_col), nan=0.0, posinf=0.0), 0, None)
    work_col = "work_min" if "work_min" in tdf.columns else None
    work = _num(tdf, work_col)
    work_ok = np.isfinite(work) & (work >= 0)
    has_work = _present(tdf, work_col)
    default_work = policy["default_work_min"]
    if (~has_work).any():
        assumptions.append(f"work_min missing on {int((~has_work).sum())} tasks: assumed {default_work:g} min")
    bad_work = has_work & ~work_ok
    if bad_work.any():
        shown = _examples([v for v, bad in zip(tdf[work_col].tolist(), bad_work) if bad])
        warnings.append(f"work_min invalid on {int(bad_work.sum())} tasks ({shown}): assumed {default_work:g} min")
    work = np.where(work_ok, work, default_work)
    score = np.nan_to_num(_num(tdf, "score" if "score" in tdf.columns else None), nan=0.0)
    tskill_col = "skill" if "skill" in tdf.columns else None
    tsets = _skills(tdf, tskill_col)

    clat_all, clon_all = _num(cdf, clat_col), _num(cdf, clon_col)
    crew_ok = geo.valid(clat_all, clon_all)
    if not crew_ok.all():
        warnings.append(f"{int((~crew_ok).sum())} crews skipped: no usable coordinates")
    cdf = cdf.loc[crew_ok].reset_index(drop=True)
    clat, clon = clat_all[crew_ok], clon_all[crew_ok]
    cskill_col = next((c for c in ("skill", "skills") if c in cdf.columns), None)
    csets = _skills(cdf, cskill_col)
    covers = policy["also_covers"]
    if any(t in covers for s in csets for t in s):
        csets = [s | frozenset(x for t in s for x in covers.get(t, ())) for s in csets]
        also: dict[str, list[str]] = {}
        for crew_skill, task_skills in sorted(covers.items()):
            if task_skills:
                also.setdefault(", ".join(task_skills), []).append(crew_skill)
        assumptions.append("crews may also take: " + "; ".join(f"{'/'.join(who)} -> {what}" for what, who in also.items()) + " (policy pack)")
    if cskill_col is None:
        warnings.append("crews has no skill column: every crew is assumed able to do every task")
    else:
        used["crew_skill"] = cskill_col
        unskilled = sum(1 for s in csets if not s)
        if unskilled:
            warnings.append(f"{unskilled} crews list no skill: they are only given tasks that need none")

    ttime, task_time, is_clock = _arrival(tdf, ttime)
    task_secs = task_time if is_clock else None
    avail_col = "available_at" if "available_at" in cdf.columns else None
    crew_secs = crew_minutes = None
    if avail_col:
        used["available_at"] = avail_col
        if pd.api.types.is_numeric_dtype(cdf[avail_col]) and not pd.api.types.is_datetime64_any_dtype(cdf[avail_col]):
            crew_minutes = _num(cdf, avail_col)
            assumptions.append("available_at is numeric: read as minutes after the plan start")
        else:
            try:
                crew_secs = seconds(cdf[avail_col])
            except ToolFail as exc:
                raise ToolFail(
                    "crews column 'available_at' is not a time",
                    hint="Use ISO-8601 UTC times such as 2026-11-13T16:00:00Z, or plain numbers meaning minutes after the plan start.",
                ) from exc
            if (np.isfinite(crew_secs) & ~in_time_range(crew_secs)).any():
                raise ToolFail(
                    "crews column 'available_at' has times outside 1677-2262",
                    hint="Use ISO-8601 times near the event, or numbers meaning minutes after the plan start.",
                )
    start: float | None = None
    if as_of:
        start = parse_time(as_of, "as_of").timestamp()
    else:
        marks = []
        if task_secs is not None and np.isfinite(task_secs).any():
            marks.append(float(np.nanmax(task_secs)))
        if crew_secs is not None and np.isfinite(crew_secs).any():
            marks.append(float(np.nanmin(crew_secs)))
        start = max(marks) if marks else None
    if start is not None and not bool(in_time_range(np.array([start, start + horizon * 60.0])).all()):
        raise ToolFail(
            "the plan start plus horizon_min falls outside 1677-2262",
            hint="Pass as_of= an ISO-8601 time near the event (e.g. 2026-11-13T14:00:00Z), and check the tasks' time column.",
        )
    if crew_minutes is not None:
        ready = np.clip(np.nan_to_num(crew_minutes, nan=0.0), 0, None)
    elif crew_secs is not None and start is not None:
        ready = np.clip(np.nan_to_num((crew_secs - start) / 60.0, nan=0.0), 0, None)
    else:
        ready = np.zeros(len(cdf))
    if storm_track is not None and start is None:
        raise ToolFail(
            "track= needs a plan start time to check wind at each crew's work time",
            hint="Pass as_of= (the plan start as an ISO-8601 time, e.g. 2026-11-13T15:00:00Z), or give tasks a time column or crews available_at times.",
        )

    if task_time is not None and np.isfinite(task_time).any():
        arrival_key = np.where(np.isfinite(task_time), task_time, np.inf)
        used["arrival"] = str(ttime)
    elif "fifo_position" in tdf.columns:
        arrival_key = np.nan_to_num(_num(tdf, "fifo_position"), nan=np.inf)
        used["arrival"] = "fifo_position"
    else:
        arrival_key = np.arange(n_all, dtype=np.float64)
        if baseline:
            warnings.append("tasks has no time column: the baseline takes row order as arrival order")

    reason = np.full(n_all, "", dtype=object)
    reason[~located] = "NO_LOCATION"
    exempt = set(policy["wind_exempt_skills"])
    ground_work = np.array([bool(s) and s <= exempt for s in tsets], dtype=bool)
    wind_col = "wind_mph" if "wind_mph" in tdf.columns else None
    col_wind = _num(tdf, wind_col)
    if storm_track is not None:
        used["wind"] = "track" + (f" ({wind_col} where the track has no estimate)" if wind_col else "")
        warnings.extend(storm_track.warnings)
        if not storm_track.time_is_datetime:
            warnings.append("track times are numbers: read as epoch seconds")
        assumptions.append(
            f"wind limit {wind_limit:g} mph checked with the track at each job's site over its work window (every {WIND_STEP_MIN:g} min); "
            f"exempt: {', '.join(sorted(exempt))}"
        )
    elif wind_col:
        used["wind"] = wind_col
        windy = np.nan_to_num(col_wind, nan=0.0) > wind_limit
        reason[(reason == "") & windy & ~ground_work] = "WIND_LIMIT"
        assumptions.append(f"wind limit {wind_limit:g} mph applies to every skill except {', '.join(sorted(exempt))}")
        if start is not None:
            wind_secs = None
            if "wind_time" in tdf.columns and not pd.api.types.is_numeric_dtype(tdf["wind_time"]):
                try:
                    wind_secs = seconds(tdf["wind_time"])
                except ToolFail:
                    wind_secs = None
            elif task_secs is not None:
                wind_secs = task_secs
            if wind_secs is not None:
                age = (start - wind_secs) / 60.0
                stale = np.isfinite(age) & (age > STALE_WIND_MIN) & np.isfinite(col_wind)
                if stale.any():
                    warnings.append(
                        f"wind_mph is from {age[stale].max():.0f} min before plan start for {int(stale.sum())} tasks: "
                        "pass track= so wind is checked at crew arrival"
                    )
    else:
        assumptions.append("tasks has no wind_mph column: the wind limit was not applied")
    needs = sorted({s for s in tsets if s}, key=lambda s: sorted(s))
    need_of = np.array([needs.index(s) if s else -1 for s in tsets], dtype=np.int64) if needs else np.full(n_all, -1, dtype=np.int64)
    can = np.array([[cskill_col is None or bool(c & t) for t in needs] for c in csets], dtype=bool).reshape(len(csets), len(needs))
    coverable = np.where(need_of >= 0, can[:, np.maximum(need_of, 0)].any(axis=0) if len(needs) else False, len(cdf) > 0)
    if len(cdf):
        reason[(reason == "") & ~coverable] = "NO_SKILL"
    else:
        warnings.append("no usable crews: nothing can be assigned")
    plannable = np.flatnonzero(reason == "")

    tw = policy["tier_weight"]
    w_task = np.array([tw["0"], tw["1"], tw["2"], tw["3"]], dtype=np.float64)[tier.astype(np.int64)]
    w_task = w_task + np.where(tier == 3, np.log(np.clip(customers, 1.0, None)), 0.0)
    m = len(plannable)
    rank_key = _num(tdf, "rank" if "rank" in tdf.columns else None)
    rank_key = np.where(np.isfinite(rank_key), rank_key, np.inf)
    pri = np.lexsort((np.arange(m), arrival_key[plannable], -score[plannable], rank_key[plannable], tier[plannable]))
    all_crews = np.ones(len(cdf), dtype=bool)

    def able(local: int) -> np.ndarray:
        k = need_of[plannable[local]]
        return can[:, k] if k >= 0 else all_crews

    def accept(lead: int, near: np.ndarray) -> np.ndarray:
        """Members a lead's visit can take: some crew must still be able to do every task of the visit, and a
        life-safety lead never loses a crew it could have had (a guard crew may reach a hazard first). A visit holds
        at most VISIT_MAX tasks and its time on site stays within VISIT_SHARE of the horizon, so many tasks stacked on one
        spot become several visits that several crews can share, never one visit no crew can finish."""
        mask = able(lead).copy()
        keep = np.zeros(len(near), dtype=bool)
        longest = float(work[plannable[lead]])
        count = 1
        for n, local in enumerate(near):
            if count >= VISIT_MAX:
                break
            longer = max(longest, float(work[plannable[int(local)]]))
            if setup + longer + EXTRA_TASK_MIN * count > VISIT_SHARE * horizon:
                continue
            both = mask & able(int(local))
            if both.any() and (tier[plannable[lead]] > 0 or bool((both == mask).all())):
                mask, keep[n] = both, True
                longest, count = longer, count + 1
        return keep

    asset_vals = tdf["asset_id"].to_numpy(dtype=object)[plannable] if "asset_id" in tdf.columns else None
    hazard_vals = tdf["hazard"].to_numpy(dtype=object)[plannable] if "hazard" in tdf.columns else None
    lead_local, merge_warning = _same_site(
        tlat[plannable], tlon[plannable], None if task_secs is None else task_secs[plannable], pri,
        policy["same_site_m"], policy["same_site_min"], accept,
        asset=asset_vals, hazard=hazard_vals, asset_m=policy["same_asset_m"], hazard_m=policy["same_hazard_m"],
        incident_min=policy["same_incident_min"],
    )
    if merge_warning:
        warnings.append(merge_warning)
    lead_narrow = None
    if policy["same_asset_m"] > 0 or policy["same_hazard_m"] > 0:
        narrow, _ = _same_site(tlat[plannable], tlon[plannable], None if task_secs is None else task_secs[plannable], pri,
                               policy["same_site_m"], policy["same_site_min"], accept)
        if not np.array_equal(narrow, lead_local):
            lead_narrow = narrow

    def visits(lead_local: np.ndarray) -> dict[str, Any]:
        """The visits a lead assignment makes (one per lead, in priority order) and the planning problem over them."""
        leads, member_of = np.unique(lead_local, return_inverse=True)
        n_vis = len(leads)
        size = np.bincount(member_of, minlength=n_vis).astype(np.int64)
        apart_m = np.zeros(m)
        far = np.zeros(m, dtype=bool)
        joined = lead_local != np.arange(m)
        if joined.any():
            k = np.flatnonzero(joined)
            src = plannable[k]
            dst = plannable[lead_local[k]]
            apart_m[k] = device.numpy(geo.haversine_km(tlat[src], tlon[src], tlat[dst], tlon[dst])) * 1000.0
            far[k] = apart_m[k] > policy["same_site_m"]
        v_walk = np.bincount(member_of, weights=np.where(far, apart_m / 1000.0 * circ * 60.0 / (speed * KM_PER_MILE), 0.0), minlength=n_vis)
        v_far_lives = np.bincount(member_of, weights=(far & (tier[plannable] == 0)).astype(np.float64), minlength=n_vis)
        v_work = np.full(n_vis, -np.inf)
        np.maximum.at(v_work, member_of, work[plannable])
        v_tier = np.full(n_vis, 3.0)
        np.minimum.at(v_tier, member_of, tier[plannable])
        v_cust = np.zeros(n_vis)
        np.add.at(v_cust, member_of, customers[plannable])
        v_weight = np.zeros(n_vis)
        np.add.at(v_weight, member_of, w_task[plannable])
        v_weight = np.round(v_weight, 9)
        v_arrival = np.full(n_vis, np.inf)
        np.minimum.at(v_arrival, member_of, arrival_key[plannable])
        v_lives = np.bincount(member_of, weights=(tier[plannable] == 0).astype(np.float64), minlength=n_vis)
        v_score = np.full(n_vis, -np.inf)
        np.maximum.at(v_score, member_of, score[plannable])
        v_need = np.zeros((n_vis, len(needs)))
        has_need = need_of[plannable] >= 0
        v_need[member_of[has_need], need_of[plannable][has_need]] = 1.0
        v_exempt = np.ones(n_vis, dtype=bool)
        np.logical_and.at(v_exempt, member_of, ground_work[plannable])
        v_colwind = np.full(n_vis, np.nan)
        np.fmax.at(v_colwind, member_of, col_wind[plannable])
        v_row = plannable[leads]
        merged_visits = int((size > 1).sum())

        by_arrival = np.argsort(v_arrival, kind="stable")
        arrival_rank = np.empty(n_vis, dtype=np.int64)
        arrival_rank[by_arrival] = np.arange(n_vis)
        order = np.lexsort((arrival_rank, -v_score, -v_weight, v_tier))
        v_row, size, v_tier, v_cust, v_weight, v_lives = v_row[order], size[order], v_tier[order], v_cust[order], v_weight[order], v_lives[order]
        v_walk, v_far_lives = v_walk[order], v_far_lives[order]
        v_work, v_need, v_exempt, v_colwind, arrival_rank = v_work[order], v_need[order], v_exempt[order], v_colwind[order], arrival_rank[order]
        visit_of = np.full(n_all, -1, dtype=np.int64)
        rank_of = np.empty(n_vis, dtype=np.int64)
        rank_of[order] = np.arange(n_vis)
        visit_of[plannable] = rank_of[member_of]
        problem = _Problem(
            tlat=device.tensor(tlat[v_row]),
            tlon=device.tensor(tlon[v_row]),
            service=device.tensor(v_work + EXTRA_TASK_MIN * (size - 1) + v_walk + setup),
            weight=device.tensor(v_weight),
            customers=device.tensor(v_cust),
            tier0=device.tensor(v_tier == 0, dtype=None),
            tier3=device.tensor(v_tier == 3, dtype=None),
            arrival=device.tensor(arrival_rank, dtype=None),
            need=device.tensor(v_need),
            size=device.tensor(size, dtype=None),
            lives=device.tensor(v_lives),
            clat=device.tensor(clat),
            clon=device.tensor(clon),
            ready=device.tensor(ready),
            lack=device.tensor((~can).astype(np.float64)),
            min_per_km=60.0 / (speed * KM_PER_MILE),
            circuity=circ,
            horizon=horizon,
            max_tasks=max_tasks,
            max_entries=PLAN_ENTRIES,
        )
        far_row = np.zeros(n_all, dtype=bool)
        far_row[plannable] = far
        apart_row = np.full(n_all, np.nan)
        apart_row[plannable] = np.where(joined, apart_m, np.nan)
        return {"n_vis": n_vis, "size": size, "v_tier": v_tier, "v_lives": v_lives, "v_far_lives": v_far_lives, "v_row": v_row, "v_exempt": v_exempt,
                "far_row": far_row, "apart_row": apart_row,
                "v_colwind": v_colwind, "visit_of": visit_of, "problem": problem, "merged_visits": merged_visits}

    solvers_used: set[str] = set()

    def wind_safe(ctx: dict[str, Any], picker: Callable[[_Problem, _State], tuple[torch.Tensor, torch.Tensor]]) -> dict[str, Any]:
        """Run the planner; with a track, defer every job whose work window is too windy and plan again (WIND_PASSES at most)."""
        n_vis, problem, v_row, visit_of = ctx["n_vis"], ctx["problem"], ctx["v_row"], ctx["visit_of"]
        v_colwind, v_exempt = ctx["v_colwind"], ctx["v_exempt"]
        active = np.arange(n_vis)
        blocked = np.zeros(n_vis, dtype=bool)
        wind = np.full(n_vis, np.nan)
        blind = np.zeros(n_vis, dtype=bool)
        dropped = 0
        for attempt in range(WIND_PASSES):
            wind[~blocked] = np.nan
            blind[~blocked] = False
            run = _run(problem if len(active) == n_vis else problem.subset(active), picker)
            if storm_track is None:
                break
            got = active[device.numpy(run["task"])]
            top, gap = _wind_max(
                tlat[v_row[got]], tlon[v_row[got]], start + device.numpy(run["eta"]) * 60.0, start + device.numpy(run["done"]) * 60.0, storm_track
            )
            wind[got], blind[got] = top, gap
            too_windy = ((top > wind_limit) | (gap & (v_colwind[got] > wind_limit))) & ~v_exempt[got]
            if not too_windy.any():
                break
            blocked[got[too_windy]] = True
            if attempt == WIND_PASSES - 1:
                keep = device.tensor(np.flatnonzero(~too_windy), dtype=None)
                run = {**run, **{k: run[k][keep] for k in ("task", "crew", "order", "eta", "done", "km")}}
                dropped = int(too_windy.sum())
                break
            if attempt == WIND_PASSES - 2:
                rest = np.setdiff1d(active, np.flatnonzero(blocked))
                rest = rest[~v_exempt[rest]]
                if len(rest):
                    ever, _ = _wind_max(
                        tlat[v_row[rest]], tlon[v_row[rest]], np.full(len(rest), start), np.full(len(rest), start + horizon * 60.0), storm_track
                    )
                    blocked[rest[ever > wind_limit]] = True
            active = np.flatnonzero(~blocked)
        whole = {**run, "task": device.tensor(active, dtype=None)[run["task"]]}
        blocked_rows = (visit_of >= 0) & np.isin(visit_of, np.flatnonzero(blocked))
        return {"run": run, "active": active, "blocked": blocked, "wind": wind, "blind": blind, "dropped": dropped,
                "totals": _totals(problem, whole, n_all, life_excluded), "blocked_rows": blocked_rows}

    life_excluded = int(((reason != "") & (tier == 0)).sum())

    def plan_round(p: _Problem, st: _State) -> tuple[torch.Tensor, torch.Tensor]:
        return _plan_round(p, st, solver, solvers_used)

    def lives_reached(ctx: dict[str, Any], run: dict[str, Any]) -> tuple[float, float]:
        """(life-safety tasks reached on their own spot, those only covered from another site of the visit)."""
        got = run["active"][device.numpy(run["run"]["task"])]
        far_lives = float(ctx["v_far_lives"][got].sum())
        return float(ctx["v_lives"][got].sum()) - far_lives, far_lives

    ctx = visits(lead_local)
    planned = wind_safe(ctx, plan_round)
    wide_merges = True
    if lead_narrow is not None:
        narrow_ctx = visits(lead_narrow)
        narrow_plan = wind_safe(narrow_ctx, plan_round)
        if lives_reached(narrow_ctx, narrow_plan) >= lives_reached(ctx, planned):
            ctx, planned, wide_merges = narrow_ctx, narrow_plan, False
            assumptions.append("same-asset and same-hazard visits not used: on separate visits the crews reach as many life-safety tasks")
    n_vis, size, v_tier, v_row, v_exempt, visit_of = ctx["n_vis"], ctx["size"], ctx["v_tier"], ctx["v_row"], ctx["v_exempt"], ctx["visit_of"]
    merged_visits = ctx["merged_visits"]
    if merged_visits:
        assumptions.append(
            f"tasks within {policy['same_site_m']:g} m and {policy['same_site_min']:g} min of a more urgent task"
            + (f" (or within {policy['same_incident_min']:g} min and {policy['same_asset_m']:g} m on the same asset, {policy['same_hazard_m']:g} m with the same hazard)"
               if wide_merges and (policy["same_asset_m"] > 0 or policy["same_hazard_m"] > 0) else "")
            + f" are done on its visit by a crew able to do all of them; work = longest + {EXTRA_TASK_MIN:g} min per extra task (policy pack)"
        )
    plan, active, wind_blocked = planned["run"], planned["active"], planned["blocked"]
    v_wind, unknown_wind, dropped_for_wind = planned["wind"], planned["blind"], planned["dropped"]
    reason[planned["blocked_rows"]] = "WIND_LIMIT"
    raw = planned["totals"]
    raw_base = None
    vs = None
    if baseline:
        raw_base = wind_safe(ctx, _fifo_round)["totals"]
        vs = {k: _change(raw[k], raw_base[k]) for k in raw}
        assumptions.append(
            "baseline: tasks in arrival order, each to the nearest free crew, tiers ignored; same constraints"
            + (" (its jobs wind-checked the same way)" if storm_track is not None else "")
        )
    if cust_col is None:
        raw.pop("customer_minutes")
        if raw_base:
            raw_base.pop("customer_minutes")
        if vs:
            vs.pop("customer_minutes")
    totals = {k: (v if isinstance(v, int) else sig(v, 5)) for k, v in raw.items() if v is not None}
    if vs:
        vs = {k: v for k, v in vs.items() if v is not None}

    p_vis = active[device.numpy(plan["task"])]
    p_crew = device.numpy(plan["crew"])
    eta, done, km, seq = device.numpy(plan["eta"]), device.numpy(plan["done"]), device.numpy(plan["km"]), device.numpy(plan["order"])
    still_open = device.numpy(plan["open"])
    blocked = device.numpy(plan["horizon_blocked"])
    v_reason = np.full(n_vis, "", dtype=object)
    v_reason[wind_blocked] = "WIND_LIMIT"
    v_reason[active[still_open & blocked]] = "HORIZON"
    v_reason[active[still_open & ~blocked]] = "NO_CAPACITY"
    in_plan = visit_of >= 0
    reason[in_plan] = v_reason[visit_of[in_plan]]
    task_ids = np.asarray(tdf[tid].tolist(), dtype=object)
    crew_ids = np.asarray(cdf[cidc].tolist(), dtype=object)
    skill_text = np.asarray([", ".join(sorted(s)) or None for s in tsets], dtype=object)
    lead_row = np.full(n_all, -1, dtype=np.int64)
    lead_row[in_plan] = v_row[visit_of[in_plan]]
    member = in_plan & (lead_row != np.arange(n_all))
    slot = np.full(n_vis + 1, -1, dtype=np.int64)
    slot[p_vis] = np.arange(len(p_vis))
    show = np.lexsort((eta, v_tier[p_vis]))
    show_pos = np.empty(len(show), dtype=np.int64)
    show_pos[show] = np.arange(len(show))
    task_slot = slot[np.where(in_plan, visit_of, n_vis)]
    served_rows = np.flatnonzero(task_slot >= 0)
    served_rows = served_rows[np.lexsort((served_rows, member[served_rows], show_pos[task_slot[served_rows]]))]
    left = np.flatnonzero(reason != "")
    left = left[np.lexsort((-customers[left], tier[left]))]
    shown, more = cap(show, top_k)
    members_of: dict[int, list[Any]] = {}
    for r in np.flatnonzero(member):
        members_of.setdefault(int(visit_of[r]), []).append(task_ids[r])
    assignments = []
    for i in shown:
        row = {
            "task_id": task_ids[v_row[p_vis[i]]],
            "crew_id": crew_ids[p_crew[i]],
            "order": int(seq[i]),
            "tier": int(v_tier[p_vis[i]]),
            "eta_min": sig(eta[i], 3),
            "done_min": sig(done[i], 3),
            "travel_km": sig(km[i], 3),
        }
        with_ids = members_of.get(int(p_vis[i]))
        if with_ids:
            row["with"] = with_ids[:5] + ([f"+{len(with_ids) - 5} more"] if len(with_ids) > 5 else [])
        if storm_track is not None and math.isfinite(v_wind[p_vis[i]]):
            row["wind_mph_max"] = sig(v_wind[p_vis[i]], 3)
        assignments.append(row)
    left_life = left[tier[left] == 0]
    left_other = left[tier[left] != 0]
    listed = np.concatenate([left_life[:LIFE_LIST_MAX], left_other[: max(top_k - min(len(left_life), LIFE_LIST_MAX), 0)]])
    n_life_listed = min(len(left_life), LIFE_LIST_MAX)

    def unserved_row(i: int) -> dict[str, Any]:
        out_row = {"task_id": task_ids[i], "reason": str(reason[i])}
        if member[i]:
            out_row["covered_by"] = task_ids[lead_row[i]]
        return out_row

    unserved = [unserved_row(int(i)) for i in listed]
    by_reason = {r: int((reason == r).sum()) for r in REASONS if (reason == r).any()}
    life_total = int((tier == 0).sum())
    life_left = int(((reason != "") & (tier == 0)).sum())
    if life_left:
        warnings.insert(0, f"{life_left} life-safety tasks are unserved in this plan: they need a dispatcher decision now")
    covered = (reason == "") & member & ctx["far_row"] & (tier == 0)
    n_covered = int(covered.sum())
    covered_m = ctx["apart_row"][covered]
    if n_covered:
        span = f"{covered_m.min():.0f}-{covered_m.max():.0f} m" if covered_m.max() - covered_m.min() >= 1 else f"{covered_m.max():.0f} m"
        warnings.append(
            f"{n_covered} life-safety tasks ride on the visit of a task {span} away (same asset or hazard, not the same spot): "
            "not counted as reached; the crew must go to each site, or a dispatcher sends another crew (plan column with_m)"
        )
    missing_skills = sorted({t for i in np.flatnonzero(reason == "NO_SKILL") for t in tsets[i]})
    if missing_skills:
        warnings.append(f"no crew has skill {missing_skills[:6]}: {by_reason['NO_SKILL']} tasks unserved")
    if storm_track is not None:
        n_windy = int((reason == "WIND_LIMIT").sum())
        if n_windy:
            warnings.append(f"{n_windy} tasks deferred: the track gives wind above {wind_limit:g} mph during their work window")
        blind = unknown_wind[p_vis] & ~v_exempt[p_vis]
        if blind.any():
            warnings.append(f"wind at work time unknown for {int(blind.sum())} assigned jobs (outside the track's time span): check wind before dispatch")
        if dropped_for_wind:
            warnings.append(f"{dropped_for_wind} jobs removed for wind after {WIND_PASSES} planning passes: their crews' later times are upper bounds; re-plan before dispatch")

    rows = np.concatenate([served_rows, left])
    s_slot = task_slot[served_rows]
    blank = np.full(len(left), np.nan)
    status = np.where(member[served_rows], WITH, "ASSIGNED").astype(object)
    table = pd.DataFrame(
        {
            "task_id": task_ids[rows],
            "crew_id": np.concatenate([crew_ids[p_crew[s_slot]], np.full(len(left), None, dtype=object)]),
            "order": pd.array(np.concatenate([seq[s_slot].astype(np.float64), blank]), dtype="Int64"),
            "eta_min": np.concatenate([np.round(eta[s_slot], 2), blank]),
            "done_min": np.concatenate([np.round(done[s_slot], 2), blank]),
            "travel_km": np.concatenate([np.where(member[served_rows], 0.0, np.round(km[s_slot], 3)), blank]),
            "status": np.concatenate([status, reason[left]]),
            "covered_by": np.where(member[rows], task_ids[np.where(member[rows], lead_row[rows], 0)], None),
            "with_m": np.where(member[rows], np.round(ctx["apart_row"][rows], 0), np.nan),
            "tier": tier[rows].astype(np.int64),
            "customers": _num(tdf, cust_col)[rows],
            "skill": skill_text[rows],
            "work_min": work[rows],
            "lat": tlat[rows],
            "lon": tlon[rows],
        }
    )
    if storm_track is not None:
        table["wind_mph_max"] = np.where(visit_of[rows] >= 0, np.round(v_wind[np.where(visit_of[rows] >= 0, visit_of[rows], 0)], 1), np.nan)
    if start is not None:
        t0 = pd.Timestamp(start, unit="s", tz="UTC")
        table["eta_time"] = t0 + pd.to_timedelta(table["eta_min"], unit="m")
        table["done_time"] = t0 + pd.to_timedelta(table["done_min"], unit="m")
    handle = save(
        table, save_as=save_as, source=tasks, suffix="plan", kind="plan",
        note=f"proposed crew plan ({STATUS}): {totals['served']} assigned, {totals['unserved']} unserved",
        roles_map={"id": "task_id", "lat": "lat", "lon": "lon"},
    )

    crews_used = int(np.unique(p_crew).size)
    served = totals["served"]
    parts = [f"Proposal: {served:,} of {n_all:,} task{'s' if n_all != 1 else ''} to {crews_used:,} crew{'s' if crews_used != 1 else ''}"]
    shared = f" (+{n_covered:,} on a shared visit up to {covered_m.max():.0f} m away)" if n_covered else ""
    if life_total and life_left:
        parts.append(f"life safety {life_total - life_left - n_covered:,}/{life_total:,} reached{shared}, {life_left:,} UNSERVED")
    elif life_total:
        text = f"life safety {life_total - n_covered:,}/{life_total:,} reached{shared}, max ETA {sig(raw['life_safety_max_eta_min'], 3):g} min"
        if raw_base:
            text += f" (baseline {sig(raw_base['life_safety_max_eta_min'], 3):g})"
        parts.append(text)
    merged = None
    if merged_visits:
        merged = {"tasks": int(size[size > 1].sum()), "visits": merged_visits}
        parts.append(f"{merged['tasks']:,} tasks merged into {merged_visits:,} visit" + ("s" if merged_visits != 1 else ""))
    if served and vs and vs.get("weighted_response_min") is not None:
        change = vs["weighted_response_min"]
        parts.append(f"weighted response {change:+g}% vs first-come baseline" if change else "weighted response same as first-come baseline")
    if totals["unserved"]:
        parts.append(f"{totals['unserved']:,} unserved" + (" (" + ", ".join(f"{r} {c:,}" for r, c in by_reason.items()) + ")" if not served else ""))
    while len("; ".join(parts)) > 160 and len(parts) > 1:
        parts.pop()
    no_skill_fix = "add a crew holding the task's skill"
    if missing_skills:
        held = sorted({t for c in csets for t in c})
        no_skill_fix = (
            f"no crew holds {', '.join(missing_skills[:4])}" + (f" (crews hold {', '.join(held[:6])})" if held else "")
            + ": add such a crew, or re-run triage with a policy whose skills your crews hold (packs: "
            + ", ".join(packs.available("policy")[:6]) + "; or inline policy={'skills': {'<hazard>': '<crew skill>', 'life_safety': '<crew skill>'}})"
        )
    fixes = {
        "NO_LOCATION": "give the tasks coordinates (lat, lon)",
        "WIND_LIMIT": "wind is above wind_limit_mph, so a dispatcher must decide",
        "NO_SKILL": no_skill_fix,
        "NO_CAPACITY": "raise max_tasks_per_crew or add crews",
        "HORIZON": "raise horizon_min",
    }
    hint = None
    if not served:
        hint = "No task could be assigned. " + "; ".join(f"{r}: {fixes[r]}" for r in by_reason) + "."
    elif life_left:
        why_left = [r for r in REASONS if ((reason == r) & (tier == 0)).any()]
        hint = "Life-safety tasks left unserved. " + "; ".join(f"{r}: {fixes[r]}" for r in why_left) + "."
    result = ok(
        "; ".join(parts),
        status=STATUS,
        assignments=assignments,
        more=more,
        unserved=unserved or None,
        unserved_more=(len(left) - len(listed)) or None,
        unserved_life_safety_more=(len(left_life) - n_life_listed) or None,
        unserved_by_reason=by_reason or None,
        totals=totals,
        merged=merged,
        vs_baseline=vs,
        solver="+".join(sorted(solvers_used)) if solvers_used else None,
        rounds=plan["rounds"],
        start=iso(pd.Timestamp(start, unit="s", tz="UTC")) if start is not None else None,
        handle=handle,
        used=used,
        assumptions=assumptions,
        warnings=warnings or None,
        hint=hint,
    )
    if top_k <= 10:
        for rows_key, more_key, floor in (("unserved", "unserved_more", max(3, n_life_listed)), ("assignments", "more", 3)):
            while len(result.get(rows_key) or []) > floor and len(dumps(result)) > SIZE_BUDGET:
                result[rows_key].pop()
                result[more_key] = (result.get(more_key) or 0) + 1
    while len(result.get("unserved") or []) > max(3, top_k) and len(dumps(result)) > HARD_BUDGET:
        dropped = result["unserved"].pop()
        result["unserved_more"] = (result.get("unserved_more") or 0) + 1
        if tier[np.flatnonzero(task_ids == dropped["task_id"])[:1]].tolist() == [0.0]:
            result["unserved_life_safety_more"] = (result.get("unserved_life_safety_more") or 0) + 1
    return result
