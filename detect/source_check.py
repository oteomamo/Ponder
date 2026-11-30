"""Step 3: source check over recent posts. difflib only, no model.

For the posts that share this post's topic and claimed zone within 30 minutes (either side):
  local            the post's ip_code zone equals the claimed zone
  independent      distinct ip_code, distinct author and text similarity < 0.8 to every source
                   already counted (greedy, oldest first)
  copy-paste       10+ posts with similarity >= 0.9 to this one (they count as one source)
  non-local        70%+ of the posts come from outside the claimed zone (needs 3+ posts)
  single point     only one independent source

A post is checked against the window and kept in it, so later posts can corroborate it.
Re-sending a post with the same id re-checks it against everything seen so far (it is not counted
twice), which is how earlier tags catch up with later corroboration.
"""
from __future__ import annotations

import bisect
import re
import threading
from dataclasses import dataclass, field
from difflib import SequenceMatcher

WINDOW_S = 30 * 60
INDEPENDENT_BELOW = 0.8
COPY_AT_LEAST = 0.9
COPY_CLUSTER_MIN = 10
NON_LOCAL_SHARE = 0.7
NON_LOCAL_MIN_POSTS = 3
MAX_COUNTED = 50
MAX_PER_GROUP = 5000
MAX_TEXT = 600
_SIM_CACHE_MAX = 200_000

_URL_RX = re.compile(r"https?://\S+|www\.\S+", re.I)
_NONWORD_RX = re.compile(r"[^\w\s]+")
_SPACE_RX = re.compile(r"\s+")


def normalize(text: str) -> str:
    t = _URL_RX.sub(" link ", (text or "").lower())
    t = _NONWORD_RX.sub(" ", t)
    return _SPACE_RX.sub(" ", t).strip()[:MAX_TEXT]


def similarity(a: str, b: str) -> float:
    """difflib ratio. The cheap upper bounds come first: when one is already under 0.8 it is
    returned instead, which can only change a number that is below both thresholds anyway."""
    if a == b:
        return 1.0
    sm = SequenceMatcher(None, a, b, autojunk=False)
    ub = sm.real_quick_ratio()
    if ub < INDEPENDENT_BELOW:
        return ub
    ub = sm.quick_ratio()
    if ub < INDEPENDENT_BELOW:
        return ub
    return sm.ratio()


@dataclass
class Entry:
    id: str
    author: str
    ip: str
    ip_zone: str
    topic: str
    zone: str
    ts: float
    text: str

    @property
    def local(self) -> bool:
        return self.ip_zone == self.zone

    @property
    def key(self) -> tuple:
        return (self.ts, self.id)


@dataclass
class SourceResult:
    posts: int
    local: bool
    local_posts: int
    non_local_share: float
    independent: int
    independent_local: int
    copies: int
    copy_paste: bool
    non_local_cluster: bool
    single_point: bool
    window_min: int = WINDOW_S // 60
    ids: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        d = {k: getattr(self, k) for k in ("posts", "local", "local_posts", "non_local_share", "independent",
                                           "independent_local", "copies", "copy_paste", "non_local_cluster",
                                           "single_point")}
        d["non_local_share"] = round(self.non_local_share, 2)
        return d


class SourceWindow:
    def __init__(self, window_s: int = WINDOW_S):
        self.window_s = window_s
        self._groups: dict[tuple, list[Entry]] = {}
        self._by_id: dict[str, Entry] = {}
        self._sim: dict[tuple, float] = {}
        self._lock = threading.RLock()

    def __len__(self) -> int:
        return len(self._by_id)

    def clear(self) -> None:
        with self._lock:
            self._groups.clear()
            self._by_id.clear()
            self._sim.clear()

    def add(self, e: Entry) -> None:
        """Insert or replace (same id) an entry."""
        with self._lock:
            old = self._by_id.get(e.id)
            if old is not None:
                if (old.topic, old.zone, old.ts, old.text, old.author, old.ip) == \
                        (e.topic, e.zone, e.ts, e.text, e.author, e.ip):
                    return
                self._remove(old)
            g = self._groups.setdefault((e.topic, e.zone), [])
            bisect.insort(g, e, key=lambda x: x.key)
            if len(g) > MAX_PER_GROUP:
                self._remove(g[0])
            self._by_id[e.id] = e

    def discard(self, post_id: str) -> bool:
        """Forget one post (the map's admin marked it false or resolved, so it corroborates nothing).
        -> True when it was in the window."""
        with self._lock:
            e = self._by_id.get(str(post_id))
            if e is None:
                return False
            self._remove(e)
            return True

    def _remove(self, e: Entry) -> None:
        g = self._groups.get((e.topic, e.zone), [])
        i = bisect.bisect_left(g, e.key, key=lambda x: x.key)
        if i < len(g) and g[i].id == e.id:
            g.pop(i)
        self._by_id.pop(e.id, None)
        if len(self._sim) > _SIM_CACHE_MAX:
            self._sim.clear()

    def group(self, e: Entry) -> list[Entry]:
        g = self._groups.get((e.topic, e.zone), [])
        lo = bisect.bisect_left(g, (e.ts - self.window_s, ""), key=lambda x: x.key)
        hi = bisect.bisect_right(g, (e.ts + self.window_s, "￿"), key=lambda x: x.key)
        out = g[lo:hi]
        if not any(x.id == e.id for x in out):
            out = sorted(out + [e], key=lambda x: x.key)
        return out

    def sim(self, a: Entry, b: Entry) -> float:
        if a.id == b.id:
            return 1.0
        k = (a.id, b.id) if a.id < b.id else (b.id, a.id)
        v = self._sim.get(k)
        if v is None:
            v = similarity(a.text, b.text)
            if len(self._sim) > _SIM_CACHE_MAX:
                self._sim.clear()
            self._sim[k] = v
        return v

    def _independent(self, posts: list[Entry]) -> int:
        chosen: list[Entry] = []
        ips, authors = set(), set()
        for p in posts:
            if p.ip in ips or p.author in authors:
                continue
            if any(self.sim(p, s) >= INDEPENDENT_BELOW for s in chosen):
                continue
            chosen.append(p)
            ips.add(p.ip)
            authors.add(p.author)
            if len(chosen) >= MAX_COUNTED:
                break
        return len(chosen)

    def check(self, e: Entry) -> SourceResult:
        with self._lock:
            g = self.group(e)
            n = len(g)
            local_posts = [p for p in g if p.local]
            share = 1.0 - len(local_posts) / n if n else 0.0
            copies = sum(1 for p in g if self.sim(e, p) >= COPY_AT_LEAST)
            independent = self._independent(g)
            independent_local = self._independent(local_posts)
            return SourceResult(
                posts=n, local=e.local, local_posts=len(local_posts), non_local_share=share,
                independent=independent, independent_local=independent_local, copies=copies,
                copy_paste=copies >= COPY_CLUSTER_MIN,
                non_local_cluster=n >= NON_LOCAL_MIN_POSTS and share >= NON_LOCAL_SHARE,
                single_point=independent == 1, window_min=self.window_s // 60, ids=[p.id for p in g])
