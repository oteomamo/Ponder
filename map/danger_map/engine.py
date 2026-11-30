"""Fetch due sources, judge freshness, score every cell, keep the result in memory + on disk.

One ``tick()`` = refresh the sources that are due, then recompute all cells. The scheduler calls
it every RECOMPUTE_SECONDS whether or not any source succeeded, so the map keeps updating with
whatever is fresh and says so.

Freshness (wall clock): a source is fresh when its most recent fetch succeeded and is no older
than 3 x its poll interval. A failed fetch makes it stale at once; its last good value is kept for
/health ("last ok at") but never handed to the scorer.
"""
from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import httpx

from . import config
from .grid import Grid, default_grid
from .scoring import MODIFIERS, PRIMARY, Scorer, cell_feature, confidence_label
from .sources.base import Context, FetchResult, ReplaySource, Source, iso, make_client, parse_time, utcnow

SCENARIO_META = "scenario.json"


@dataclass
class SourceState:
    source: Source
    last: FetchResult | None = None
    last_ok: FetchResult | None = None
    attempts: int = 0
    failures: int = 0

    def age_s(self, now: datetime) -> float | None:
        t = parse_time(self.last.fetched_at) if self.last else None
        return None if t is None else max(0.0, (now - t).total_seconds())

    def fresh(self, now: datetime) -> bool:
        if not self.last or not self.last.ok:
            return False
        age = self.age_s(now)
        return age is not None and age <= self.source.stale_after_s

    def due(self, now: datetime) -> bool:
        if self.last is None or not self.last.ok:
            return True
        age = self.age_s(now)
        return age is None or age >= self.source.poll_seconds


def load_scenario_meta(name: str, scenario_dir: Path = config.SCENARIO_DIR) -> dict:
    p = scenario_dir / name / SCENARIO_META
    meta = json.loads(p.read_text())
    meta.setdefault("name", name)
    return meta


class Engine:
    def __init__(self, sources: list[Source], grid: Grid | None = None, mode: str = "live",
                 scenario: str | None = None, snapshot_path: Path | None = None,
                 scenario_dir: Path = config.SCENARIO_DIR, client_factory=make_client):
        self.grid = grid or default_grid()
        self.mode = mode
        self.scenario_dir = scenario_dir
        if mode == "replay":
            sources = [s if isinstance(s, ReplaySource) else ReplaySource(s, scenario_dir) for s in sources]
        else:
            sources = [s for s in sources if s.live_enabled]
        self.sources = {s.name: s for s in sources}
        self.states = {s.name: SourceState(s) for s in sources}
        self.scorer = Scorer(self.grid)
        self.scenario = scenario
        self.scenario_info: dict | None = load_scenario_meta(scenario, scenario_dir) if scenario else None
        self.snapshot_path = snapshot_path
        self.client_factory = client_factory
        self.killed: set[str] = set()
        self.cells: dict | None = None
        self.last_tick: dict | None = None
        self.ticks = 0
        self._lock = asyncio.Lock()
        self._views: dict = {}
        self.next_tick_at: str | None = None
        self._cell_labels: dict[str, dict] | None = None
        self._raw: dict[int, tuple[dict, dict]] = {}
        self._public: dict = {}
        self._reports = None

    def data_now(self) -> datetime:
        if self.mode == "replay" and self.scenario_info:
            t = parse_time(self.scenario_info.get("time"))
            if t:
                return t
        return utcnow()

    def context(self) -> Context:
        if self.mode == "replay":
            return Context.replay(self.grid, self.scenario or "", self.data_now())
        return Context.live(self.grid)

    def set_scenario(self, name: str) -> None:
        if self.mode != "replay":
            raise ValueError("not in replay mode")
        self.scenario_info = load_scenario_meta(name, self.scenario_dir)
        self.scenario = name

    def kill(self, name: str) -> None:
        if name not in self.sources:
            raise KeyError(name)
        self.killed.add(name)

    def revive(self, name: str) -> None:
        if name not in self.sources:
            raise KeyError(name)
        self.killed.discard(name)

    async def _fetch_one(self, src: Source, client: httpx.AsyncClient, ctx: Context) -> FetchResult:
        if src.name in self.killed:
            return src.failed("source disabled for the resilience demo (simulated failure)")
        try:
            return await src.fetch(client, ctx)
        except Exception as e:  # noqa: BLE001
            return src.failed(e)

    async def refresh(self, force: bool = False) -> list[str]:
        """Fetch every source that is due (all of them in replay). Returns the names fetched."""
        now = utcnow()
        ctx = self.context()
        due = [st for st in self.states.values()
               if force or self.mode == "replay" or st.due(now) or st.source.name in self.killed]
        if not due:
            return []
        async with self.client_factory() as client:
            results = await asyncio.gather(*(self._fetch_one(st.source, client, ctx) for st in due))
        for st, res in zip(due, results):
            st.attempts += 1
            st.last = res
            if res.ok:
                st.last_ok = res
            else:
                st.failures += 1
        return [st.source.name for st in due]

    def source_status(self, now: datetime | None = None) -> dict[str, dict]:
        now = now or utcnow()
        out = {}
        for name, st in self.states.items():
            s = st.source
            age = st.age_s(now)
            out[name] = {
                **s.describe(),
                "ok": bool(st.last and st.last.ok),
                "fresh": st.fresh(now),
                "fetched_at": st.last.fetched_at if st.last else None,
                "age_s": None if age is None else round(age),
                "last_ok_at": st.last_ok.fetched_at if st.last_ok else None,
                "error": st.last.error if st.last else "not fetched yet",
                "source_url": (st.last.source_url if st.last else None) or s.url,
                "attempts": st.attempts,
                "failures": st.failures,
                "killed": name in self.killed,
            }
        return out

    def check_exclude(self, names) -> frozenset:
        """Validate a viewer's unchecked sources. Raises KeyError naming the unknown ones.
        With resident reports on, the pseudo-source "reports" is a valid name too."""
        ex = frozenset(n for n in (names or ()) if n)
        known = set(self.sources) | ({config.REPORTS_KEY} if self.reports is not None else set())
        unknown = sorted(ex - known)
        if unknown:
            raise KeyError(", ".join(unknown))
        return ex

    def compute(self, exclude: frozenset = frozenset(), store: bool = True) -> dict:
        """Score every cell from the fresh source values, leaving out ``exclude`` (the viewer's
        unchecked sources). ``store=False`` builds a one-off view without touching the shared state."""
        now = utcnow()
        data_now = self.data_now()
        status = self.source_status(now)
        values = {n: st.last.value for n, st in self.states.items()
                  if n not in exclude and st.fresh(now) and st.last.value is not None}
        statuses = self.context().alert_statuses
        results = self.scorer.score(values, data_now, statuses, excluded=exclude)

        cell_sources = []
        for name in _scored_sources(self.states):
            s = status[name]
            cell_sources.append({"name": name, "title": s["title"], "url": s["source_url"],
                                 "fetched_at": s["fetched_at"], "fresh": s["fresh"], "age_s": s["age_s"],
                                 "used_for": _used_for(name), "excluded": name in exclude})
        features = [cell_feature(self.grid, r, cell_sources) for r in results]
        self.label_cells(features)
        scores =[f["properties"]["score"] for f in features if f["properties"]["score"] is not None]
        confs = [f["properties"]["confidence"]["value"] for f in features]
        conf = min(confs) if confs else 0.0
        meta = {
            "computed_at": iso(now),
            "data_time": iso(data_now),
            "mode": self.mode,
            "scenario": self.scenario,
            "scenario_title": (self.scenario_info or {}).get("title"),
            "simulated": self.mode == "replay",
            "recompute_seconds": config.RECOMPUTE_SECONDS,
            "next_recompute_at": self.next_tick_at,
            "cells": len(features),
            "max_score": max(scores) if scores else None,
            "confidence": {"value": conf, "label": confidence_label(conf)},
            "stale_sources": sorted(n for n, s in status.items() if not s["fresh"]),
            "excluded": sorted(exclude),
            "excluded_scored": sorted(n for n in exclude if _used_for(n)),
            "sources": [{"name": n, "title": s["title"], "kind": s["kind"], "fresh": s["fresh"],
                         "used_for": _used_for(n) or ["map layer"], "scored": bool(_used_for(n)),
                         "excluded": n in exclude}
                        for n, s in status.items()],
            "h3_resolution": self.grid.res,
            "bbox": [round(x, 6) for x in self.grid.bbox],
            "evacuation_orders": self._evacuation(now, exclude),
        }
        payload = {"type": "FeatureCollection", "meta": meta, "features": features}
        if store:
            self.cells = payload
            self._views.clear()
            self._raw.clear()
            self._public.clear()
        if len(self._raw) >= 80:
            self._raw.clear()
        self._raw[id(payload)] = (payload, {r.h3: r for r in results})
        return payload

    def _evacuation(self, now: datetime, exclude: frozenset) -> dict:
        """Official evacuation orders (county list). known=False means we cannot say either way."""
        st = self.states.get("evacuation_orders")
        if st is None or "evacuation_orders" in exclude or not st.fresh(now):
            return {"known": False, "orders": None, "verified_at": None, "source": None, "url": None}
        v = st.last.value or {}
        return {"known": True, "orders": v.get("orders") or [], "verified_at": st.last.fetched_at,
                "data_as_of": v.get("updated_at"), "source": v.get("source") or st.source.title,
                "url": st.last.source_url}

    def cells_for(self, exclude: frozenset = frozenset()) -> dict | None:
        """/cells for one viewer's source selection; the full selection is the shared result."""
        if self.cells is None:
            return None
        if not exclude:
            return self.cells
        key = (self.ticks, frozenset(exclude))
        hit = self._views.get(key)
        if hit is None:
            if len(self._views) >= 64:
                self._views.clear()
            hit = self._views[key] = self.compute(frozenset(exclude), store=False)
        return hit

    @property
    def reports(self):
        """Resident reports (live app only): an object with ``version`` and
        ``overlay(payload, raw, excluded)``, or None. self.cells stays OFFICIAL-ONLY; public_cells() adds them."""
        return self._reports

    @reports.setter
    def reports(self, layer) -> None:
        self._reports = layer
        self._public.clear()

    def raw_results(self, payload: dict | None) -> dict | None:
        """{h3: CellResult} behind a payload this engine computed, or None (e.g. a snapshot payload)."""
        hit = self._raw.get(id(payload)) if payload is not None else None
        return hit[1] if hit is not None and hit[0] is payload else None

    def public_cells(self, exclude: frozenset = frozenset()) -> dict | None:
        """The public /cells payload: official data plus active resident reports.
        "reports" in ``exclude`` gives the official-only payload (with the pseudo-source listed as
        unchecked). self.cells itself is never changed: detect, the help layer, the evidence step and
        the snapshot keep reading official data only. Cached by (official payload, reports version, exclude)."""
        exclude = frozenset(exclude)
        base = self.cells_for(exclude - {config.REPORTS_KEY})
        if base is None or self.reports is None:
            return base
        key = (id(base), self.reports.version, exclude)
        hit = self._public.get(key)
        if hit is None or hit[0] is not base:
            if len(self._public) >= 64:
                self._public.clear()
            out = self.reports.overlay(base, self.raw_results(base), config.REPORTS_KEY in exclude)
            hit = self._public[key] = (base, out)
        return hit[1]

    def recompute(self) -> dict | None:
        """Rebuild the public payload after a resident report changed (added, marked, restored,
        expired). Compute only: nothing is fetched and the official payload (self.cells) is untouched."""
        self._public.clear()
        return self.public_cells()

    async def tick(self, force: bool = False) -> dict:
        async with self._lock:
            fetched = await self.refresh(force=force)
            cells = self.compute()
            self.ticks += 1
            self.last_tick = {"at": cells["meta"]["computed_at"], "fetched": fetched}
            self.save_snapshot()
            return cells

    def health(self) -> dict:
        now = utcnow()
        status = self.source_status(now)
        scored = _scored_sources(self.states)
        stale_scored = [n for n in scored if not status[n]["fresh"]]
        return {
            "status": "ok" if not stale_scored else "degraded",
            "mode": self.mode,
            "scenario": self.scenario,
            "now": iso(now),
            "data_time": iso(self.data_now()),
            "last_recompute_at": self.last_tick["at"] if self.last_tick else None,
            "next_recompute_at": self.next_tick_at,
            "recompute_seconds": config.RECOMPUTE_SECONDS,
            "ticks": self.ticks,
            "stale_sources": sorted(n for n, s in status.items() if not s["fresh"]),
            "sources": list(status.values()),
        }

    def layers(self, exclude: frozenset = frozenset()) -> dict:
        """Point overlays from fresh context and scoring sources (incidents, outages, gauges, reports)."""
        now = utcnow()
        feats = []
        for name, st in self.states.items():
            if name in exclude or not st.fresh(now):
                continue
            v = st.last.value or {}
            for key in ("incidents", "outages", "reports", "gauges", "storms"):
                for item in v.get(key) or []:
                    geom = item.get("geometry")
                    if geom is None and item.get("lat") is not None and item.get("lon") is not None:
                        geom = {"type": "Point", "coordinates": [item["lon"], item["lat"]]}
                    if not geom:
                        continue
                    props = {k: x for k, x in item.items() if k != "geometry" and not isinstance(x, (list, dict))}
                    feats.append({"type": "Feature", "geometry": geom,
                                  "properties": {"layer": key, "source": name, **props}})
        return {"type": "FeatureCollection", "features": feats}

    def save_snapshot(self) -> None:
        if not self.snapshot_path:
            return
        states = {}
        for n, st in self.states.items():
            if st.source.kind == "static":
                states[n] = {"last": st.last.to_dict(with_value=False) if st.last else None}
                continue
            states[n] = {"last": st.last.to_dict() if st.last else None,
                         "last_ok": st.last_ok.to_dict(with_value=False) if st.last_ok else None}
        snap = {"saved_at": iso(utcnow()), "mode": self.mode, "scenario": self.scenario,
                "cells": self.cells, "sources": states}
        p = self.snapshot_path
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap, separators=(",", ":")))
        os.replace(tmp, p)

    def load_snapshot(self) -> bool:
        """Restore source results from disk (live mode). Freshness is still judged by age."""
        if not self.snapshot_path or not self.snapshot_path.exists() or self.mode != "live":
            return False
        try:
            snap = json.loads(self.snapshot_path.read_text())
        except (OSError, ValueError):
            return False
        for n, d in (snap.get("sources") or {}).items():
            st = self.states.get(n)
            if st is None or st.source.kind == "static" or not d.get("last"):
                continue
            last = FetchResult.from_dict(d["last"])
            if last.ok and last.value is None:
                continue
            st.last = last
            if last.ok:
                st.last_ok = last
            elif d.get("last_ok"):
                st.last_ok = FetchResult.from_dict({**d["last_ok"], "value": None})
        if snap.get("cells"):
            self.cells = snap["cells"]
            self.cells.setdefault("meta", {})["restored_from_snapshot"] = True
            self.label_cells(self.cells.get("features"))
        return True

    def label_cells(self, features) -> None:
        """Add location_code / location_codes / street to each /cells feature (in place, idempotent).
        Codes come from the demo zone registry (fixtures/demo/zones.json); a cell it does not cover
        gets null / [] / null."""
        if not isinstance(features, list):
            return
        if self._cell_labels is None:
            try:
                from .demo.zones import Zones
                z = Zones(self.grid)
                self._cell_labels = {c.h3: z.cell_props(c.h3) for c in self.grid.cells}
            except Exception:  # noqa: BLE001
                self._cell_labels = {}
        blank = {"location_code": None, "location_codes": [], "street": None}
        for f in features:
            p = f.get("properties") if isinstance(f, dict) else None
            if not isinstance(p, dict):
                continue
            lab = self._cell_labels.get(p.get("h3")) or blank
            p.update(location_code=lab["location_code"], location_codes=list(lab["location_codes"]),
                     street=lab["street"])


def _used_for(name: str) -> list[str]:
    """Sub-scores (and 'vulnerability') a source feeds; [] for context layers."""
    used = {k for k, v in PRIMARY.items() if name in v} | {k for k, v in MODIFIERS.items() if name in v}
    if name == "svi":
        used.add("vulnerability")
    return sorted(used)


def _scored_sources(states: dict[str, SourceState]) -> list[str]:
    used = set()
    for v in PRIMARY.values():
        used |= set(v)
    for v in MODIFIERS.values():
        used |= set(v)
    used.add("svi")
    return [n for n in states if n in used]
