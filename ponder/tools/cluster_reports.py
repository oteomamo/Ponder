"""cluster_reports: collapse duplicate and near-duplicate reports into incidents with honest source counts."""

from __future__ import annotations

import contextvars
import hashlib
import os
import re
import threading
import unicodedata
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, arrival_seconds, cap, cut_as_of, device, dumps, ensure_id, fit_summary, geo, get_store, iso, models, ok, require, resolve, roles, save, schema, seconds, sig, sim, snippet, texts, tool
from ..core import evidence, safety
from ..core import lexicon as lexicon_engine
from ..core.result import current_call
from ..core.store import handle_name
from ..core.text import STOPWORDS, states_count, states_scope
from ..core.text import id_tokens as text_ids

MAX_REPORTS = 200_000
MAX_CELLS = 1_500_000_000
BLOCK_CELLS = 8_000_000
BLOCK_ROWS = 4096
FOLD_AT = 2_000_000
HOLD_PAIRS = 32_000_000
MAX_DENIALS = 5_000_000
BUDGET_CHARS = 3900
RELAX = 0.15
FOREIGN = 0.10
DUP_SIM = 0.97
NEURAL_SIM, LEXICAL_SIM = 0.72, 0.45
GUARD_ROUNDS, RELINK_ROUNDS, RELINK_DEPTH = 8, 4, 3
PLACE_ROUNDS = 5_000
PLACE_REPEATS = 16
MAX_NAMES = 4
EPS = 3e-6
TIGHT = 1e-6
MARGIN = 1e-4
TIE = 1e-9
STEADY_ROUNDS = 3
STEADY_MAX = 5000
STEADY_WORKERS = 8
STEADY_KEEP = 50_000
SECOND_HAND = ("repost", "hearsay", "official_quote")
DESK = frozenset({"shutdown", "etr", "price"})
PHYSICAL = frozenset({"outage", "damage", "hazard", "restored"})
ASSERTING = frozenset({"damage", "hazard", "shutdown", "price", "etr"})

_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_REPOST = re.compile(r"^\s*(?:rt\s+)?(?:@\w+[:,]?\s*)+", re.I)
_QUOTED = r"(?i)^\s*rt\s+@(\w+)"
_SPACE = re.compile(r"\s+")
_BLANK = ("", "none", "null", "nan", "na", "n/a")
_TAGS = re.compile(r"[@#]\w+")
_PUNCT = re.compile(r"[^\w\s]|_")
_LEAD_RT = re.compile(r"^(?:rt )+")
_SHARE_TAIL = re.compile(r"(?: (?:(?:pls|plz|please) (?:rt|share|retweet)|share|retweet|rt|pasen la voz|compartan|compartir))+$")


def _strings(series: pd.Series) -> pd.Series:
    """A column as trimmed strings with <NA> for missing or blank; whole numbers lose their '.0' so ids match."""
    if pd.api.types.is_float_dtype(series):
        vals = series.dropna()
        if len(vals) and (vals == vals.round()).all():
            series = series.astype("Int64")
    s = series.astype("string").str.strip()
    return s.mask(s.str.lower().isin(_BLANK))


def _codes(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Integer code per row (-1 for missing) and the value behind each code."""
    codes, values = pd.factorize(_strings(series))
    return codes.astype(np.int64), np.asarray(values, dtype=object)


def _read_languages(raw: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Language code per report read from its marker words (core.lexicon.languages, default pack), for a table without
    sig_lang: -1 where none is recognised, so only a text that reads as another language counts as foreign."""
    codes, distinct = pd.factorize(pd.Series(raw, dtype=object))
    if not len(distinct):
        return np.full(len(raw), -1, dtype=np.int64), np.empty(0, dtype=object)
    _, detected = lexicon_engine.languages([lexicon_engine._norm(t) for t in distinct], lexicon_engine.lexicon_for(None))
    per_row = np.asarray(detected, dtype=object)[np.clip(codes, 0, None)]
    return _lower_codes(pd.Series(np.where(codes >= 0, per_row, ""), dtype=object), ("",))


def _lower_codes(series: pd.Series, missing: tuple[str, ...] = ()) -> tuple[np.ndarray, np.ndarray]:
    """Codes of the lower-cased values; `missing` values count as missing too."""
    s = _strings(series).str.lower()
    if missing:
        s = s.mask(s.isin(missing).fillna(False))
    codes, values = pd.factorize(s)
    return codes.astype(np.int64), np.asarray(values, dtype=object)


def _hazard_codes(series: pd.Series, keep_none: bool) -> tuple[np.ndarray, np.ndarray, int]:
    """Hazard code per row (-1 missing), the value behind each code, and the code of 'none' (-1 when absent).

    In sig_hazard (written by extract_signals) 'none' means 'read, no hazard' and is a value of its own;
    in any other column 'none', 'unknown' and blanks are missing.
    """
    s = series.astype("string").str.strip()
    low = s.str.lower()
    blank = (low.isin(_BLANK + ("unknown", "<na>")) | low.isna()).fillna(True)
    if keep_none:
        is_none = (low == "none").fillna(False)
        blank &= ~is_none
        s = s.mask(is_none, "none")
    codes, values = pd.factorize(s.mask(blank))
    values = np.asarray(values, dtype=object)
    hit = np.flatnonzero(values == "none") if keep_none else np.empty(0, dtype=np.int64)
    return codes.astype(np.int64), values, int(hit[0]) if len(hit) else -1


def _clean_text(values: list[str]) -> list[str]:
    """Text as embedded: links and leading 'RT @name:' removed so a repost matches its original."""
    return [_SPACE.sub(" ", _REPOST.sub("", _URL.sub(" ", v))).strip() for v in values]


def _dupe_key(text: str) -> str | None:
    """The words of a copy-paste post: lower case without links, @mentions, #tags, a leading 'RT', share calls at
    the end, emoji and punctuation. None when fewer than four words remain (too generic to call a copy)."""
    s = _URL.sub(" ", text.lower())
    s = _TAGS.sub(" ", s)
    s = _SPACE.sub(" ", _PUNCT.sub(" ", s)).strip()
    s = _SHARE_TAIL.sub("", _LEAD_RT.sub("", s)).strip()
    return s if len(s.split()) >= 4 else None


_ROAD_AFTER = frozenset(
    "st street ave avenue av rd road blvd boulevard dr drive ln lane ct court hwy highway pkwy parkway cir circle ter terrace "
    "trl trail pl plaza sq square".split()
)
_ROAD_BEFORE = frozenset("calle avenida av carretera camino paseo".split())
_FACILITY = frozenset(
    "substation substations subestacion plant reservoir station hospital school shelter tower dam bridge park mall center centre "
    "church clinic tank marina airport library stadium campus apartments condos refugio escuela".split()
)
_AT = frozenset("in at near around across along behind outside en cerca".split())
_EITHER_AT = frozenset("at near along behind outside en cerca".split())
_FUNCTION = frozenset(
    "the a an of and or to on in at near by for from with la el los las de del en y o un una al que se lo mi su "
    "this that my our your their his her its is are was were be there here all every some any".split()
) | STOPWORDS
_CALENDAR = frozenset(
    "monday tuesday wednesday thursday friday saturday sunday january february march april may june july august september "
    "october november december today tonight tomorrow lunes martes miercoles jueves viernes sabado domingo".split()
)
_TOKEN = re.compile(r"[^\W_][\w'’-]*")
ASSET, STREET, AREA, EITHER = 0, 1, 2, 3
FACILITY = ASSET
NAME_KINDS = 4
_SENTENCE_END = re.compile(r"[.!?:;\n]\s*$")


def _plain_word(word: str) -> str:
    w = word.lower()
    if not w.isascii():
        w = unicodedata.normalize("NFKD", w.replace("’", "'"))
        w = "".join(ch for ch in w if not unicodedata.combining(ch))
    if w.endswith("'s"):
        w = w[:-2]
    return w.strip("'-")


def _place_key(words: list[str]) -> str | None:
    """A place written as words, as one key: lower case, accents and road / facility words dropped ('Palm St' = 'palm')."""
    kept = [_plain_word(w) for w in words]
    kept = [w for w in kept if w and w not in _ROAD_AFTER and w not in _FACILITY and w not in _FUNCTION]
    return " ".join(kept) or None


def _same_spelling(keys: list[str]) -> dict[str, str]:
    """Place key -> the key it is a misspelling of: keys of five or more letters one deletion, insertion, change or
    swap of neighbours apart are one place ('Sandpiepr' is 'Sandpiper'), through chains; the smallest key stands for
    the group. Shorter keys are left alone ('Bay' and 'Ray' are two streets)."""
    parent = {k: k for k in keys}

    def top(k: str) -> str:
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    def join(a: str, b: str) -> None:
        a, b = top(a), top(b)
        if a != b:
            parent[max(a, b)] = min(a, b)

    seen: dict[str, str] = {}
    for k in sorted(keys):
        word = k[1:]
        parts = word.split(" ")
        for cut in range(1, len(parts)):
            tail = k[0] + " ".join(parts[cut:])
            if tail in parent:
                join(tail, k)
        if len(word.replace(" ", "")) < 5:
            continue
        for v in {word} | {word[:i] + word[i + 1 :] for i in range(len(word))}:
            other = seen.setdefault(k[0] + v, k)
            if other != k:
                join(other, k)
    return {k: top(k) for k in keys if top(k) != k}


def _lower_words(texts: list[str]) -> frozenset[str]:
    """Words the reports also write in lower case ('massive explosion'): as a sentence's first word they are not a name."""
    return frozenset(_plain_word(w) for t in texts for w in _TOKEN.findall(str(t)) if w.islower())


def _text_places(text: str, common: frozenset[str] = frozenset()) -> set[str]:
    """Places and ids a report's own words name (see the section comment), as keys; empty when it names none.
    `common`: words the corpus writes in lower case (see _lower_words)."""
    clean = _TAGS.sub(" ", _URL.sub(" ", text))
    toks = [(m.group(0), m.start()) for m in _TOKEN.finditer(clean)]
    if not toks:
        return set()
    low = [_plain_word(w) for w, _ in toks]
    ends = [at + len(w) for w, at in toks]
    first = [i == 0 or bool(_SENTENCE_END.search(clean[ends[i - 1] : at])) for i, (_, at) in enumerate(toks)]

    def title(i: int) -> bool:
        w = toks[i][0]
        return w[:1].isupper() and not w.isupper() and not first[i] and low[i] not in _FUNCTION and low[i] not in _CALENDAR

    def cap(i: int) -> bool:
        w = toks[i][0]
        return (w[:1].isupper() and not w.isupper() and low[i] not in _FUNCTION and low[i] not in _CALENDAR
                and not (first[i] and low[i] in common))

    def name_word(i: int) -> bool:
        return low[i] not in _FUNCTION and low[i] not in _CALENDAR and not low[i].isdigit() and low[i] not in _ROAD_AFTER

    def modifier(i: int) -> bool:
        w = toks[i][0]
        return w[:1].islower() and name_word(i) and low[i] not in _FACILITY and not any(ch.isdigit() for ch in w)

    def facility_name(i: int) -> int | None:
        """Where the capitalised name of the facility noun at i starts (up to two modifiers between), or None."""
        e = i - 1
        while e >= 0 and e > i - 3 and modifier(e):
            e -= 1
        if e < 0 or not cap(e):
            return None
        j = e
        while j > 0 and j > e - 3 and cap(j - 1):
            j -= 1
        return j

    out: set[str] = set()
    for i, (w, _) in enumerate(toks):
        tier, either = STREET, False
        word = low[i]
        if word in _ROAD_AFTER and i > 0 and name_word(i - 1):
            nxt_title = i + 1 < len(toks) and toks[i + 1][0][:1].isupper() and not toks[i + 1][0].isupper()
            if word in ("st", "dr") and nxt_title and not toks[i - 1][0][:1].isupper():
                continue
            j = i - 1
            while j > 0 and toks[i - 1][0][:1].isupper() and cap(j - 1):
                j -= 1
            key = _place_key([t for t, _ in toks[j:i]])
        elif word in _ROAD_BEFORE and i + 1 < len(toks) and (name_word(i + 1) or low[i + 1].isdigit()):
            j = i + 2
            while j < len(toks) and j < i + 4 and title(j):
                j += 1
            key = _place_key([t for t, _ in toks[i + 1 : j]]) if not low[i + 1].isdigit() else low[i + 1]
        elif word in _FACILITY and i > 0 and (j := facility_name(i)) is not None:
            tier = FACILITY
            key = _place_key([t for t, _ in toks[j:i] if t[:1].isupper()])
        elif (word in _AT or word == "on") and i + 1 < len(toks):
            tier = STREET if word == "on" else AREA
            either = word in _EITHER_AT
            k = i + 1
            if low[k] in ("the", "la", "el", "los", "las") and k + 1 < len(toks):
                k += 1
            j = k
            while j < len(toks) and j < k + 3 and title(j) and low[j] not in _ROAD_AFTER and low[j] not in _FACILITY:
                j += 1
            m = j
            while m < len(toks) and m < j + 2 and modifier(m):
                m += 1
            ahead = low[m] if m < len(toks) and m > j and low[m] in _FACILITY else low[j] if j < len(toks) else ""
            key = _place_key([t for t, _ in toks[k:j]]) if j > k and ahead not in _ROAD_AFTER and ahead not in _FACILITY else None
        else:
            continue
        if key:
            out.add(chr(tier) + key if tier else "\x04" + key)
            if tier == AREA and either:
                out.add(chr(EITHER) + key)
    return out | {t.lower() for t in text_ids(clean)}


_extent_kept: "OrderedDict[str, bool]" = OrderedDict()
EXTENT_KEEP = 200_000
_DIGIT = re.compile(r"\d")


def _extent(raw: list[str]) -> np.ndarray:
    """Per report: its text states an extent or a count no single local report can confirm (core.text.states_scope
    or states_count: 'the whole grid is destroyed', '14,900 customers dark'). Kept per wording between calls."""
    codes, distinct = pd.factorize(pd.Series(raw, dtype=object))
    flags = np.zeros(len(distinct), dtype=bool)
    for c, t in enumerate(distinct):
        t = str(t)
        hit = _extent_kept.get(t)
        if hit is None:
            hit = bool(states_scope(t) or (_DIGIT.search(t) is not None and states_count(t)))
            _extent_kept[t] = hit
            if len(_extent_kept) > EXTENT_KEEP:
                _extent_kept.popitem(last=False)
        flags[c] = hit
    return np.where(codes >= 0, flags[np.clip(codes, 0, None)], False)


def _origins(df: pd.DataFrame, id_col: str, source_col: str | None, raw: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Per row: independent-origin code, first-hand flag, row of the original it leads back to; and rows with no known source.

    A repost counts with the source of the original it leads back to; reposts of
    an original that is not in the table share one origin. A text that opens
    with 'RT @name:' and has no repost_of counts with the account it names.
    Rows with no source all share one 'unknown' origin, because their
    independence cannot be shown.
    """
    n = len(df)
    none = pd.Series(pd.NA, index=df.index, dtype="string")
    src = _strings(df[source_col]) if source_col else none
    rep = _strings(df["repost_of"]) if "repost_of" in df.columns else none
    is_repost = rep.notna().to_numpy().copy()
    parent = np.full(n, -1, dtype=np.int64)
    wanted = pd.Index(rep.dropna().unique())
    if len(wanted):
        seen, hits = None, 0
        for col in [id_col] + [c for c in df.columns if c not in (id_col, "repost_of") and str(c).lower().endswith("id")]:
            values = _strings(df[col])
            found = int(wanted.isin(values.dropna().unique()).sum())
            if found > hits:
                seen, hits = values, found
            if hits == len(wanted):
                break
        if seen is not None:
            where = pd.Series(np.arange(n), index=seen.to_numpy(dtype=object, na_value=None))
            where = where[where.index.notna() & ~where.index.duplicated()]
            parent = where.reindex(rep.to_numpy(dtype=object, na_value=None)).fillna(-1).to_numpy(dtype=np.int64)
        parent = np.where(is_repost, parent, -1)
        own = parent == np.arange(n)
        parent[own], is_repost[own] = -1, False
    child = np.flatnonzero(parent >= 0)
    family = device.tensor(sim.components(n, child, parent[child]), dtype=None)
    row = torch.arange(n, device=family.device)
    top = device.tensor(parent < 0, dtype=None)
    k = int(family.max()) + 1
    root = torch.full((k,), n, dtype=torch.long, device=family.device)
    root.scatter_reduce_(0, family[top], row[top], reduce="amin")
    first = torch.full((k,), n, dtype=torch.long, device=family.device).scatter_reduce_(0, family, row, reduce="amin")
    root_of = device.numpy(torch.where(root == n, first, root)[family])
    own = src.to_numpy(dtype=object, na_value=None)
    named = pd.Series(raw, dtype="string").str.extract(_QUOTED, expand=False).str.lower()
    quoted = named.notna().to_numpy() & ~is_repost
    if quoted.any():
        known = src.dropna()
        by_name = dict(zip(known.str.lstrip("@").str.lower().to_numpy(dtype=object)[::-1], known.to_numpy(dtype=object)[::-1]))
        own = own.copy()
        own[quoted] = [by_name.get(name, "\x00@" + name) for name in named.to_numpy(dtype=object)[quoted]]
    token = own[root_of]
    unseen = is_repost[root_of]
    token[unseen] = "\x00" + rep.to_numpy(dtype=object, na_value="")[root_of][unseen]
    codes = pd.factorize(token)[0].astype(np.int64)
    unknown = codes < 0
    codes[unknown] = codes.max() + 1
    return codes, ~is_repost & ~quoted, root_of, int(unknown.sum())


@dataclass(frozen=True)
class _Rule:
    text_sim: float
    low_sim: float
    radius_km: float
    window_s: float
    none: int = -1
    foreign_sim: float = 2.0


@dataclass
class _Feat:
    """Per-report features on the compute device, rows sorted by time with missing times last."""

    x: torch.Tensor
    x32: torch.Tensor
    word: torch.Tensor
    fixed: torch.Tensor
    t: torch.Tensor
    lat: torch.Tensor
    lon: torch.Tensor
    hazard: torch.Tensor
    family: torch.Tensor
    side: torch.Tensor
    desk: torch.Tensor
    kind: torch.Tensor
    danger: torch.Tensor
    physical: torch.Tensor
    foreign: torch.Tensor
    dupe: torch.Tensor
    keys: torch.Tensor
    names: torch.Tensor
    extent: torch.Tensor
    root: torch.Tensor
    wx: torch.Tensor

    def take(self, idx: torch.Tensor) -> "_Feat":
        own = torch.arange(idx.numel(), device=idx.device)
        return _Feat(**{f.name: getattr(self, f.name)[idx] for f in fields(self) if f.name not in ("root", "wx")}, root=own, wx=self.wx)


class _Watch:
    """Distinct wordings whose vectors decide a comparison by less than EPS.

    CPU and GPU embed a text a few 1e-7 apart, so a cosine that close to a threshold, or two candidates that close
    to each other, can be decided one way on one device and the other way on the other. Those wordings are
    re-embedded one by one on the CPU (the same vector whatever the device, see _steady) and the clustering runs
    again, so both devices decide every close call from identical numbers.
    """

    def __init__(self, n_words: int, dev: torch.device) -> None:
        self.marks = torch.zeros(n_words, dtype=torch.bool, device=dev)

    def mark(self, words: torch.Tensor) -> None:
        if words.numel():
            words = words[words >= 0]
            self.marks[words] = True


def _close_to(s: torch.Tensor, grades: tuple[int, ...], within: float = EPS) -> torch.Tensor:
    """Cosines within `within` of where a ten-thousandths grade threshold flips."""
    out = torch.zeros(s.shape, dtype=torch.bool, device=s.device)
    for g in grades:
        out |= (s - (g - 0.5) / 1e4).abs() < within
    return out


class _Forest:
    """Links folded into component labels as they arrive, so memory stays proportional to the rows."""

    def __init__(self, n: int) -> None:
        self.n, self.i, self.j, self.held = n, [], [], 0

    def add(self, i: np.ndarray, j: np.ndarray) -> None:
        if len(i):
            self.i.append(i)
            self.j.append(j)
            self.held += len(i)
        if self.held > FOLD_AT:
            lab = self.labels()
            head = np.unique(lab, return_index=True)[1]
            self.i, self.j, self.held = [np.arange(self.n)], [head[lab]], self.n

    def labels(self) -> np.ndarray:
        if not self.i:
            return np.arange(self.n, dtype=np.int64)
        return sim.components(self.n, np.concatenate(self.i), np.concatenate(self.j))


def _cells(t: np.ndarray, window_s: float) -> tuple[np.ndarray, int, int]:
    """Where each row's time window ends, the number of timed rows, and the similarity cells the scan needs."""
    n = len(t)
    nt = int(np.isfinite(t).sum())
    ends = np.full(n, n, dtype=np.int64)
    ends[:nt] = np.searchsorted(t[:nt], t[:nt] + window_s, side="right")
    return ends, nt, int((ends - np.arange(n)).sum()) + nt * (n - nt)


def _ten_thousandths(value: float) -> int:
    return int(round(value * 1e4))


def _named_assets(df: pd.DataFrame, entity_col: str | None, raw: list[str] | None = None) -> np.ndarray:
    """[n, NAME_KINDS x MAX_NAMES] codes of the names each report gives, MAX_NAMES columns per kind, -1 padding.

    Kinds: assets (its entity column, sig_asset_ids and, with `raw`, ids and named facilities in its text), then with
    `raw` streets and areas (sig_places and what its text names, see _text_places). A report giving more than MAX_NAMES
    names of one kind (a whole area resolved to many assets) counts as giving none of that kind: it is too broad to
    tell incidents apart. An entity that resolve_assets picked as the nearest asset (resolve_method 'geo') is not named by
    the report: two reports metres apart can be nearest to two poles of one incident.
    """
    n = len(df)
    kinds: list[list[set[str]]] = [[set() for _ in range(n)] for _ in range(NAME_KINDS)]
    sets = kinds[ASSET]
    if raw is not None:
        codes, distinct = pd.factorize(pd.Series(raw, dtype=object))
        common = _lower_words(list(distinct))
        said = [_text_places(str(t), common) for t in distinct]
        for r, c in enumerate(codes.tolist()):
            for key in said[c] if c >= 0 else ():
                if key[0] == chr(EITHER):
                    kinds[EITHER][r].add(chr(STREET) + key[1:])
                else:
                    kinds[ord(key[0]) if ord(key[0]) < NAME_KINDS else ASSET][r].add(key)
        if "sig_places" in df.columns:
            for r, value in enumerate(df["sig_places"].tolist()):
                for item in list(value) if isinstance(value, (list, tuple, np.ndarray)) else []:
                    words = _TOKEN.findall(str(item))
                    last = _plain_word(words[-1]) if words else ""
                    tier = STREET if last in _ROAD_AFTER else FACILITY if last in _FACILITY else AREA
                    key = _place_key(words)
                    if key:
                        kinds[tier][r].add((chr(tier) if tier else "\x04") + key)
    cols = ([entity_col] if entity_col else []) + (["sig_asset_ids"] if "sig_asset_ids" in df.columns else [])
    guessed = np.zeros(n, dtype=bool)
    if entity_col and "resolve_method" in df.columns:
        guessed = (df["resolve_method"].astype("string").str.strip().str.lower() == "geo").fillna(False).to_numpy(dtype=bool)
    for col in cols:
        column = _strings(df[col]).tolist() if col == entity_col and pd.api.types.is_float_dtype(df[col]) else df[col].tolist()
        for r, value in enumerate(column):
            if col == entity_col and guessed[r]:
                continue
            if isinstance(value, (list, tuple, np.ndarray)):
                items = list(value)
            elif isinstance(value, str):
                items = re.split(r"[,;|]", value.strip().strip("[]")) if col == "sig_asset_ids" else [value]
            elif value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
                items = []
            else:
                items = [value]
            for item in items:
                if isinstance(item, float) and item.is_integer():
                    item = int(item)
                s = str(item).strip().strip("'\"").strip().lower()
                if s and s not in _BLANK:
                    sets[r].add(s)
    worded = {s for rows in kinds[1:] for row in rows for s in row} | {s for row in kinds[ASSET] for s in row if s[:1] == "\x04"}
    spelt = _same_spelling(sorted(worded))
    if spelt:
        kinds = [[{spelt.get(s, s) for s in row} for row in rows] for rows in kinds]
    out = np.full((n, NAME_KINDS * MAX_NAMES), -1, dtype=np.int64)
    flat = sorted({s for rows in kinds for row in rows for s in row})
    if not flat:
        return out[:, :0]
    index = {s: c for c, s in enumerate(flat)}
    for tier, rows in enumerate(kinds):
        col = tier * MAX_NAMES
        for r, row in enumerate(rows):
            if 0 < len(row) <= MAX_NAMES:
                out[r, col : col + len(row)] = sorted(index[s] for s in row)
    return out


def _disjoint(names: torch.Tensor | None, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """Pairs where both reports give names of one kind (asset or facility, street, area) and share none of it, unless
    they share a name of a more specific kind."""
    out = torch.zeros(i.shape, dtype=torch.bool, device=i.device)
    if names is None or not names.shape[1]:
        return out
    finer = torch.zeros(i.shape, dtype=torch.bool, device=i.device)
    for col in range(0, names.shape[1], MAX_NAMES):
        kind = names[:, col : col + MAX_NAMES]
        has = kind[:, 0] >= 0
        both = torch.nonzero(has[i] & has[j]).flatten()
        if not both.numel():
            continue
        ni, nj = kind[i[both]], kind[j[both]]
        share = ((ni[:, :, None] == nj[:, None, :]) & (ni[:, :, None] >= 0)).any(dim=2).any(dim=1)
        out[both] |= ~share & ~finer[both]
        finer[both] |= share
    return out


def _refused(hazard: torch.Tensor, family: torch.Tensor, side: torch.Tensor, desk: torch.Tensor, danger: torch.Tensor,
             physical: torch.Tensor, none: int, i: torch.Tensor, j: torch.Tensor, near: torch.Tensor,
             names: torch.Tensor | None = None, kind: torch.Tensor | None = None,
             extent: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The one pair rule, used wherever two reports could be linked: (refused, opposite sides).

    Refused: a desk claim (shutdown, etr, price) with a danger report, or with a report of another known claim type
    on the same side ('ETR on Oak St is 1 PM' is not 'power is out on Oak St'); two known hazards of different families;
    a 'none' report with a known hazard unless both are located within the radius and both claim something on
    site; two different hazards of one family unless both are located within the radius; two reports that both
    name assets and share none (substation SUB02 is not SUB04, Oak St is not Elm St), or places (see _disjoint); a
    report that states an extent or a count ('14,900 customers dark across the county', 'every pole is down') and
    one that does not: the extent is a claim of its own, which evidence of one local fault cannot confirm. Opposite sides (a report
    that denies a problem or says things are back to normal, and one that does not) are returned apart, so the
    caller can keep them as denials.
    """
    hi, hj = hazard[i], hazard[j]
    if none >= 0:
        none_i, none_j = hi == none, hj == none
    else:
        none_i = none_j = torch.zeros_like(near)
    known_i, known_j = (hi >= 0) & ~none_i, (hj >= 0) & ~none_j
    fi, fj = family[i], family[j]
    bad = (desk[i] & danger[j]) | (desk[j] & danger[i])
    both = known_i & known_j
    bad |= both & (fi != fj)
    bad |= both & (hi != hj) & ~near
    bad |= ((none_i & known_j) | (none_j & known_i)) & ~(near & physical[i] & physical[j])
    bad |= _disjoint(names, i, j)
    if extent is not None:
        bad |= extent[i] != extent[j]
    opposite = (side[i] < 0) != (side[j] < 0)
    if kind is not None:
        ki, kj = kind[i], kind[j]
        bad |= (desk[i] | desk[j]) & (ki >= 0) & (kj >= 0) & (ki != kj) & ~opposite
    return bad, opposite


class _PairMemo:
    """The links one whole-table run found, block by block, kept for the next round of re-embedding close calls.

    Between rounds only the vectors of re-embedded wordings change (by about 1e-7), so the next run finds and judges
    again only the pairs that touch one of them (`changed`) and keeps every other block result as it was: the same
    links a full run would find, at a fraction of the work. Dropped (None) when the links are too many to keep.
    """

    def __init__(self) -> None:
        self.blocks: list[tuple[torch.Tensor, ...]] | None = None
        self.changed: torch.Tensor | None = None


def _above(x: torch.Tensor, y: torch.Tensor, threshold: float) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(i, j, cosine) of every pair of rows of x and y with cosine >= threshold, on the device (x is one block)."""
    if not x.shape[0] or not y.shape[0]:
        empty = torch.empty(0, dtype=torch.long, device=x.device)
        return empty, empty, torch.empty(0, dtype=x.dtype, device=x.device)
    block = x @ y.T
    i, j = torch.nonzero(block >= threshold, as_tuple=True)
    return i, j, block[i, j]


def _pairs(f: _Feat, rule: _Rule, watch: _Watch | None = None, memo: _PairMemo | None = None):
    """Candidate links, one time block at a time: (i, j, cosine, strong, denial) with i before j.

    Candidates come from a block of rows compared with the rows up to the end
    of its time window plus the rows that have no time, never with the whole
    table. A link is `strong` when place, a shared key or a
    copy-paste key backs it (both reports located within the radius at
    text >= low_sim; one value shared in a key column at low_sim when the
    hazards agree, else at text_sim; the same copy-paste words not located
    apart); otherwise it rests on text alone, which needs the full text_sim
    (more for non-English text with an English-only embedder) and at least one
    report without coordinates. Candidates are found on float32 vectors with a
    margin, then every cosine is computed in float64 and compared in whole
    ten-thousandths; a pair within EPS of a threshold is reported to `watch`.
    Pairs the pair rule refuses are dropped, except strong pairs refused only
    for opposite sides: those come back as denials. With a `memo` holding the
    previous round's blocks, only pairs touching a changed wording are found again.
    """
    n = f.x.shape[0]
    ends, nt, _ = _cells(device.numpy(f.t), rule.window_s)
    tail = n - nt
    relaxed = f.keys.shape[1] or not bool(torch.isnan(f.lat).all()) or bool((f.dupe >= 0).any())
    floor = rule.low_sim if relaxed else rule.text_sim
    low_g, text_g, foreign_g = _ten_thousandths(rule.low_sim), _ten_thousandths(rule.text_sim), _ten_thousandths(rule.foreign_sim)
    blank = (f.hazard < 0) | (f.hazard == rule.none) if rule.none >= 0 else f.hazard < 0
    edges = (low_g, text_g, foreign_g, _ten_thousandths(DUP_SIM))
    reuse = memo is not None and memo.blocks is not None and memo.changed is not None
    moved = memo.changed[f.word] if reuse else None
    kept: list[tuple[torch.Tensor, ...]] | None = [] if memo is not None else None
    held = 0

    def judge(ti: torch.Tensor, tj: torch.Tensor, ts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ts = ts.double()
        exact = torch.nonzero(_close_to(ts, edges, MARGIN) | f.fixed[ti] | f.fixed[tj]).flatten()
        if exact.numel():
            ts[exact] = _word_dot(f, ti[exact], tj[exact])
        grade = _grade(ts)
        keep = (tj > ti) & ~((f.t[ti] - f.t[tj]).abs() > rule.window_s)
        km = geo.haversine_km(f.lat[ti], f.lon[ti], f.lat[tj], f.lon[tj])
        near = km <= rule.radius_km
        refused, opposite = _refused(f.hazard, f.family, f.side, f.desk, f.danger, f.physical, rule.none, ti, tj, near, f.names, f.kind, f.extent)
        differ = ~blank[ti] & ~blank[tj] & (f.hazard[ti] != f.hazard[tj])
        strong = near & (grade >= torch.where(differ, text_g, low_g))
        if f.keys.shape[1]:
            shared = ((f.keys[ti] >= 0) & (f.keys[ti] == f.keys[tj])).any(dim=1)
            agree = ((f.hazard[ti] == f.hazard[tj]) & (f.hazard[ti] >= 0)) | (blank[ti] & blank[tj])
            strong |= shared & (grade >= torch.where(agree, low_g, text_g))
        strong |= (f.dupe[ti] >= 0) & (f.dupe[ti] == f.dupe[tj]) & ~(km > rule.radius_km)
        bar = torch.where(f.foreign[ti] | f.foreign[tj], foreign_g, text_g)
        linked = strong | (torch.isnan(km) & (grade >= bar))
        keep &= ~refused
        if watch is not None:
            edge = keep & _close_to(ts, edges)
            watch.mark(f.word[ti[edge]])
            watch.mark(f.word[tj[edge]])
        deny = keep & opposite & strong
        keep &= ~opposite & linked
        sel = keep | deny
        return ti[sel], tj[sel], ts[sel], strong[sel], deny[sel]

    a, block_no = 0, 0
    while a < n:
        timed = a < nt
        b = min(nt if timed else n, a + BLOCK_ROWS)
        while b - a > 1 and (b - a) * (int(ends[b - 1]) - a + (tail if timed else 0)) > BLOCK_CELLS:
            b = a + (b - a) // 2
        spans = [(a, int(ends[b - 1]))] + ([(nt, n)] if timed and tail else [])
        for lo, hi in spans:
            if reuse:
                old, memo.blocks[block_no] = memo.blocks[block_no], ()
                stay = ~(moved[old[0]] | moved[old[1]])
                mi, mj = moved[a:b], moved[lo:hi]
                ri, rj = torch.nonzero(mi).flatten(), torch.nonzero(~mi).flatten()
                i1, j1, s1 = _above(f.x32[a:b][ri], f.x32[lo:hi], floor - 1e-4)
                cj = torch.nonzero(mj).flatten()
                i2, j2, s2 = _above(f.x32[a:b][rj], f.x32[lo:hi][cj], floor - 1e-4)
                fresh = judge(torch.cat([ri[i1], rj[i2]]) + a, torch.cat([j1, cj[j2]]) + lo, torch.cat([s1, s2]))
                out = tuple(torch.cat([o[stay], v]) for o, v in zip(old, fresh))
            else:
                i, j, s1 = _above(f.x32[a:b], f.x32[lo:hi], floor - 1e-4)
                out = judge(i + a, j + lo, s1)
            if kept is not None:
                held += int(out[0].numel())
                if held > HOLD_PAIRS:
                    kept = None
                else:
                    kept.append(out)
            block_no += 1
            yield out
        a = b
    if memo is not None:
        memo.blocks, memo.changed = kept, None
    device.mark()


def _word_dot(f: _Feat, i: torch.Tensor, j: torch.Tensor) -> torch.Tensor:
    """float64 cosine of rows i and j, computed once per pair of distinct wordings (near-copies repeat a lot)."""
    nw = f.wx.shape[0]
    pair, back = torch.unique(f.word[i] * nw + f.word[j], return_inverse=True)
    return _row_dot(f.wx, pair // nw, f.wx, pair % nw)[back]


def _grade(s: torch.Tensor) -> torch.Tensor:
    """Cosine as whole ten-thousandths (for comparing with a threshold)."""
    return (s.double() * 1e4).round().long()


def _close_calls(row: torch.Tensor, other: torch.Tensor, s: torch.Tensor, best: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Of candidate links (row, other, s) where `best` is each row's strongest: the rows whose runner-up is within EPS
    (but not tied), and for every candidate within EPS of its row's best, (row, other) to mark when the row is close."""
    gap = best[row] - s
    near = gap < EPS
    close = torch.zeros(n, dtype=torch.bool, device=row.device)
    close[row[near & (gap > TIE)]] = True
    return close, torch.stack([row[near], other[near]])


def _link(f: _Feat, rule: _Rule, collect: bool = False, watch: _Watch | None = None,
          memo: _PairMemo | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple[np.ndarray, np.ndarray] | None]:
    """Component label per row over every link, the same over links between two located reports only,
    for each report without coordinates the located report it links to most strongly (-1 if none), and
    (with `collect`) the denial pairs.

    Strong links (see _pairs) always count. A report that has neither
    coordinates nor a key-backed link is placed by text alone, and text alone
    cannot tell 'wire down on Oak St' from 'wire down on Elm St': such a report
    keeps only its strongest text link (ties within TIE kept), so it joins the one report
    it most resembles instead of gluing every look-alike incident together.
    Two un-located near-copies (cosine >= DUP_SIM) always link. A repost is
    always linked to the original it leads back to, unless the pair rule refuses them.
    """
    n = f.x.shape[0]
    dev = f.x.device
    nowhere = torch.isnan(f.lat)
    top = torch.full((n,), float("-inf"), dtype=torch.float64, device=dev)
    backed = torch.zeros(n, dtype=torch.bool, device=dev)
    held: list | None = []
    count = 0
    if bool(nowhere.any()):
        for ti, tj, ts, strong, deny in _pairs(f, rule, watch, memo):
            link = ~deny
            weak = ~strong & link
            top.scatter_reduce_(0, ti[weak], ts[weak], reduce="amax")
            top.scatter_reduce_(0, tj[weak], ts[weak], reduce="amax")
            backed[ti[strong & link]] = True
            backed[tj[strong & link]] = True
            if held is not None:
                held.append((ti, tj, ts, strong, deny))
                count += int(ti.numel())
                if count > HOLD_PAIRS:
                    held = None
    else:
        held = None
    free = nowhere & ~backed
    copy_g = _ten_thousandths(DUP_SIM)
    every, located = _Forest(n), _Forest(n)
    best = torch.full((n,), -1, dtype=torch.long, device=dev)
    close_top = torch.zeros(n, dtype=torch.bool, device=dev)
    close_best = torch.zeros(n, dtype=torch.bool, device=dev)
    close_pairs: list[torch.Tensor] = []
    best_seen: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    den_i: list[np.ndarray] = []
    den_j: list[np.ndarray] = []
    kept_denials = 0
    first = not bool(nowhere.any())
    for ti, tj, ts, strong, deny in held if held is not None else _pairs(f, rule, watch if first else None, memo if first else None):
        if collect and bool(deny.any()) and kept_denials < MAX_DENIALS:
            den_i.append(device.numpy(ti[deny]))
            den_j.append(device.numpy(tj[deny]))
            kept_denials += len(den_i[-1])
        link = ~deny
        ti, tj, ts, strong = ti[link], tj[link], ts[link], strong[link]
        grade = _grade(ts)
        pick = strong | (free[ti] & (ts >= top[ti] - TIE)) | (free[tj] & (ts >= top[tj] - TIE))
        pick |= nowhere[ti] & nowhere[tj] & (grade >= copy_g)
        if watch is not None:
            weak = ~strong
            for end, other in ((ti, tj), (tj, ti)):
                w = weak & free[end]
                c, cp = _close_calls(end[w], other[w], ts[w], top, n)
                close_top |= c
                close_pairs.append(cp)
        ti, tj, ts = ti[pick], tj[pick], ts[pick]
        every.add(device.numpy(ti), device.numpy(tj))
        ui, uj = nowhere[ti], nowhere[tj]
        both = ~ui & ~uj
        located.add(device.numpy(ti[both]), device.numpy(tj[both]))
        one = ui ^ uj
        row, other, s1 = torch.where(ui, ti, tj)[one], torch.where(ui, tj, ti)[one], ts[one]
        packed = (s1 * 1e9).round().long() * n + (n - 1 - other)
        best.scatter_reduce_(0, row, packed, reduce="amax")
        if watch is not None:
            near = s1 >= (best[row] // n).double() / 1e9 - EPS
            best_seen.append((row[near], other[near], s1[near]))
    kid = torch.nonzero(f.root != torch.arange(n, device=dev)).flatten()
    if kid.numel():
        mum = f.root[kid]
        near = geo.haversine_km(f.lat[kid], f.lon[kid], f.lat[mum], f.lon[mum]) <= rule.radius_km
        refused, opposite = _refused(f.hazard, f.family, f.side, f.desk, f.danger, f.physical, rule.none, kid, mum, near, f.names, f.kind, f.extent)
        same = ~refused & ~opposite
        kid, mum = kid[same], mum[same]
        every.add(device.numpy(kid), device.numpy(mum))
        both = ~nowhere[kid] & ~nowhere[mum]
        located.add(device.numpy(kid[both]), device.numpy(mum[both]))
    partner = torch.where(best >= 0, n - 1 - best % n, -1)
    if watch is not None:
        if best_seen:
            row, other, s1 = (torch.cat(v) for v in zip(*best_seen))
            close_best, cp = _close_calls(row, other, s1, (best // n).double() / 1e9, n)
            close_pairs.append(cp)
        close = close_top | close_best
        for cp in close_pairs:
            hit = close[cp[0]]
            watch.mark(f.word[cp[0][hit]])
            watch.mark(f.word[cp[1][hit]])
    denials = (np.concatenate(den_i), np.concatenate(den_j)) if den_i else None
    return device.tensor(every.labels(), dtype=None), device.tensor(located.labels(), dtype=None), partner, denials


def _compact(lab: torch.Tensor) -> torch.Tensor:
    """Relabel to 0..k-1 in the order of each cluster's first row."""
    uniq, inv = torch.unique(lab, return_inverse=True)
    n, k = lab.numel(), uniq.numel()
    first = torch.full((k,), n, dtype=torch.long, device=lab.device)
    first.scatter_reduce_(0, inv, torch.arange(n, device=lab.device), reduce="amin")
    rank = torch.empty_like(first)
    rank[torch.argsort(first)] = torch.arange(k, device=lab.device)
    return rank[inv]


def _group_sum(x: torch.Tensor, rows: torch.Tensor, group: torch.Tensor, k: int) -> torch.Tensor:
    """Sum of x[rows] per group as [k, d], gathered in row blocks."""
    out = torch.zeros((k, x.shape[1]), dtype=x.dtype, device=x.device)
    step = device.row_chunk(x.shape[1] * 2, itemsize=x.element_size())
    for s in range(0, rows.numel(), step):
        out.index_add_(0, group[s : s + step], x[rows[s : s + step]])
    return out


def _row_dot(x: torch.Tensor, rows: torch.Tensor, y: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """x[rows] . y[other] row by row, in row blocks."""
    out = torch.empty(rows.numel(), dtype=x.dtype, device=x.device)
    step = device.row_chunk(x.shape[1] * 3, itemsize=x.element_size())
    for s in range(0, rows.numel(), step):
        out[s : s + step] = (x[rows[s : s + step]] * y[other[s : s + step]]).sum(dim=1)
    return out


def _mixed(lab: torch.Tensor, value: torch.Tensor) -> bool:
    """Whether some cluster's members carry more than one known `value`."""
    known = value >= 0
    if not bool(known.any()):
        return False
    width = int(value.max()) + 1
    home = torch.unique(lab[known] * width + value[known]) // width
    return bool(home.numel() != torch.unique(home).numel())


def _split(lab: torch.Tensor, value: torch.Tensor, x: torch.Tensor, partner: torch.Tensor | None = None,
           word: torch.Tensor | None = None, watch: _Watch | None = None) -> torch.Tensor:
    """Split every cluster whose members carry more than one known `value` (negative = unknown).

    Members with a known value form one cluster per value. A member without one
    follows its `partner` (a row with a known value in the same cluster) when it
    has one, else joins the value group whose mean text embedding is nearest
    (scores within TIE of the best count as tied: the first wins). When the
    runner-up is within EPS, the member and both groups are reported to `watch`.
    Called with the located-only components as the value, this is what stops a
    report with no coordinates from bridging two places into one incident.
    """
    known = value >= 0
    if not bool(known.any()):
        return lab
    k, width = int(lab.max()) + 1, int(value.max()) + 1
    gkey, ginv = torch.unique(lab[known] * width + value[known], return_inverse=True)
    home = gkey // width
    per = torch.bincount(home, minlength=k)
    mixed = per[lab] > 1
    if not bool(mixed.any()):
        return lab
    group = torch.full_like(lab, -1)
    group[known] = ginv
    lost = torch.nonzero(mixed & ~known).flatten()
    if partner is not None and lost.numel():
        mate = partner[lost]
        safe = mate.clamp(min=0)
        led = (mate >= 0) & (lab[safe] == lab[lost]) & known[safe]
        group[lost[led]] = group[mate[led]]
        lost = lost[~led]
    if lost.numel():
        pick = torch.nonzero(per[home] > 1).flatten()
        slot = torch.full((gkey.numel(),), -1, dtype=torch.long, device=lab.device)
        slot[pick] = torch.arange(pick.numel(), device=lab.device)
        rows = torch.nonzero(mixed & known).flatten()
        centre = torch.nn.functional.normalize(_group_sum(x, rows, slot[group[rows]], pick.numel()), dim=1)
        step = device.row_chunk(pick.numel() * 2, itemsize=8)
        close_slots = torch.zeros(pick.numel(), dtype=torch.bool, device=lab.device)
        for s in range(0, lost.numel(), step):
            r = lost[s : s + step]
            score = x[r] @ centre.T
            score.masked_fill_(lab[r][:, None] != home[pick][None, :], float("-inf"))
            top = score.max(dim=1, keepdim=True).values
            group[r] = pick[torch.argmax((score >= top - TIE).to(torch.uint8), dim=1)]
            if watch is not None and word is not None and pick.numel() > 1:
                near = (top - score < EPS) & torch.isfinite(score)
                close = (near & (top - score > TIE)).any(dim=1)
                if bool(close.any()):
                    watch.mark(word[r[close]])
                    close_slots |= near[close].any(dim=0)
        if bool(close_slots.any()):
            watch.mark(word[rows[close_slots[slot[group[rows]]]]])
    out = lab.clone()
    out[mixed] = k + group[mixed]
    return _compact(out)


def _stray(lab: torch.Tensor, x: torch.Tensor, low_sim: float, word: torch.Tensor | None = None, watch: _Watch | None = None,
           fixed: torch.Tensor | None = None) -> torch.Tensor:
    """The chaining guard: members whose cosine to their cluster's medoid is below `low_sim` (whole ten-thousandths).

    The medoid is the member with the highest mean cosine to all members (means within TIE are tied: the earliest
    wins). A cluster whose runner-up medoid is within EPS, and a member within EPS of the bar, go to `watch`.
    """
    n = lab.numel()
    bad = torch.zeros(n, dtype=torch.bool, device=lab.device)
    rows = torch.nonzero(torch.bincount(lab)[lab] > 1).flatten()
    if not rows.numel():
        return bad
    _, g = torch.unique(lab[rows], return_inverse=True)
    k = int(g.max()) + 1
    size = torch.bincount(g, minlength=k)
    total = _row_dot(x, rows, _group_sum(x, rows, g, k), g)
    mean = total / size[g]
    best = torch.full((k,), float("-inf"), dtype=mean.dtype, device=lab.device).scatter_reduce_(0, g, mean, reduce="amax")
    pos = torch.arange(rows.numel(), device=lab.device)
    at = torch.full((k,), rows.numel(), dtype=torch.long, device=lab.device)
    at.scatter_reduce_(0, g, torch.where(mean >= best[g] - TIE, pos, rows.numel()), reduce="amin")
    medoid = rows[at][g]
    s = _row_dot(x, rows, x, medoid)
    bad[rows[_grade(s) < _ten_thousandths(low_sim)]] = True
    if watch is not None and word is not None:
        gap = best[g] - mean
        cand = gap < EPS
        unsure = torch.zeros(k, dtype=torch.bool, device=lab.device)
        unsure[g[cand & (gap > TIE)]] = True
        watch.mark(word[rows[cand & unsure[g]]])
        if fixed is not None:
            loose = torch.zeros(k, dtype=torch.bool, device=lab.device)
            loose[g[cand & ~fixed[rows]]] = True
            tight = torch.zeros(k, dtype=torch.bool, device=lab.device)
            tight[g[(gap > TIE) & (gap < TIGHT)]] = True
            watch.mark(word[rows[(tight & ~loose)[g]]])
        edge = _close_to(s, (_ten_thousandths(low_sim),))
        watch.mark(word[rows[edge]])
        watch.mark(word[medoid[edge]])
    return bad


def _place_groups(lab: torch.Tensor, lat: torch.Tensor, lon: torch.Tensor, key0: torch.Tensor | None, radius_km: float) -> tuple[torch.Tensor, int]:
    """The place guard against chaining: a group value per row (-1 without coordinates) and the clusters cut.

    A cluster is wide when a located member lies more than 2 x radius_km from the cluster's median point and its
    located members do not all name one asset (first key column). The located members of a wide cluster are
    grouped in row (time) order: the earliest unassigned member leads a group of every unassigned member within
    2 x radius_km of it (distances in whole metres, so CPU and GPU agree). Group value = leader row. The guard
    only ever splits, so repeating it after the other splits always ends.
    """
    n = lab.numel()
    out = torch.full((n,), -1, dtype=torch.long, device=lab.device)
    placed = ~torch.isnan(lat)
    if int(placed.sum()) < 2:
        return out, 0
    out[placed] = 0
    k = int(lab.max()) + 1
    limit = int(round(2 * radius_km * 1e3))
    far = placed & (_reach_m(lab, lat, lon, k) > limit)
    if not bool(far.any()):
        return out, 0
    wide = torch.zeros(k, dtype=torch.bool, device=lab.device)
    wide[lab[far]] = True
    if key0 is not None:
        kv = key0[placed]
        big = int(kv.max()) + 1 if kv.numel() else 1
        lo = torch.full((k,), big, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[placed], kv, reduce="amin")
        hi = torch.full((k,), -1, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[placed], kv, reduce="amax")
        wide &= ~((lo >= 0) & (lo == hi))
    rows = torch.nonzero(placed & wide[lab]).flatten()
    if not rows.numel():
        return out, 0
    group = torch.full((n,), -1, dtype=torch.long, device=lab.device)
    todo = rows
    for _ in range(PLACE_ROUNDS):
        if not todo.numel():
            break
        c = lab[todo]
        leader = torch.full((k,), n, dtype=torch.long, device=lab.device).scatter_reduce_(0, c, todo, reduce="amin")[c]
        d = geo.haversine_km(lat[todo], lon[todo], lat[leader], lon[leader])
        take = (d.double() * 1e3).round() <= limit
        take |= todo == leader
        group[todo[take]] = leader[take]
        todo = todo[~take]
    group[todo] = todo
    out[rows] = group[rows]
    pair = torch.unique(lab[rows] * n + group[rows])
    per = torch.bincount(pair // n, minlength=k)
    return out, int((per > 1).sum())


def _reach_m(lab: torch.Tensor, lat: torch.Tensor, lon: torch.Tensor, k: int) -> torch.Tensor:
    """Whole metres from each located row to its cluster's median point (0 for a row without coordinates)."""
    clat, clon = _group_median(lat, lab, k), _group_median(lon, lab, k)
    reach = geo.haversine_km(lat, lon, clat[lab], clon[lab])
    return torch.nan_to_num(reach.double() * 1e3, nan=0.0).round().long()


def _side_value(side: torch.Tensor) -> torch.Tensor:
    """Side as a split value: denying (a denial, or things are back to normal) 1, anything else 0."""
    return (side < 0).long()


def _desk_value(kind: torch.Tensor, desk: torch.Tensor) -> torch.Tensor:
    """Claim-type split value: each desk claim type (shutdown, etr, price) its own value, every other known type one
    shared value, -1 when the type is missing (it follows its partner or the nearest group)."""
    other = int(kind.max()) + 1 if kind.numel() else 0
    return torch.where(desk, kind, torch.where(kind >= 0, other, -1))


def _name_groups(lab: torch.Tensor, names: torch.Tensor, kind: int = ASSET) -> torch.Tensor:
    """Split value per row for names of one kind: members of one cluster that give a name of that kind share a value
    when they share a name of it or of a more specific kind, directly or through a chain of members; -1 for a member
    giving no name of that kind (it follows its partner or the nearest group)."""
    n = lab.numel()
    out = torch.full((n,), -1, dtype=torch.long, device=lab.device)
    own = names[:, kind * MAX_NAMES : (kind + 1) * MAX_NAMES]
    names = names[:, : (kind + 1) * MAX_NAMES]
    if not own.shape[1] or not bool((own >= 0).any()):
        return out
    r, c = torch.nonzero(names >= 0, as_tuple=True)
    width = int(names.max()) + 1
    _, node = torch.unique(lab[r] * width + names[r, c], return_inverse=True)
    comp = device.tensor(sim.components(n + int(node.max()) + 1, device.numpy(r), device.numpy(node + n)), dtype=None)
    has = (own >= 0).any(dim=1)
    out[has] = comp[:n][has]
    return out


def _cluster(f: _Feat, rule: _Rule, depth: int = 0, watch: _Watch | None = None,
             memo: _PairMemo | None = None) -> tuple[torch.Tensor, int, tuple[np.ndarray, np.ndarray] | None]:
    """Incident label per report, the clusters the place guard cut, and (at depth 0) the denial pairs.

    Link, take components, undo bridges between places, cut clusters wider than 2 x radius_km, split by hazard
    family, by side and by named asset, then split off chained members and re-cluster them. Close calls go to `watch`.
    """
    n = f.x.shape[0]
    if n < 2:
        return torch.zeros(n, dtype=torch.long, device=f.x.device), 0, None

    def split(lab: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
        return _split(lab, value, f.x, partner, f.word, watch)

    lab, strict, partner, denials = _link(f, rule, collect=depth == 0, watch=watch, memo=memo if depth == 0 else None)
    lab = split(lab, torch.where(torch.isnan(f.lat), -1, strict))
    place, cut = _place_groups(lab, f.lat, f.lon, f.keys[:, 0] if f.keys.shape[1] else None, rule.radius_km)
    if cut:
        lab = split(lab, place)
    lab = split(lab, f.family)
    lab = split(lab, _desk_value(f.kind, f.desk))
    lab = split(lab, _side_value(f.side))
    for kind in range(f.names.shape[1] // MAX_NAMES):
        lab = split(lab, _name_groups(lab, f.names, kind))
    for round_no in range(GUARD_ROUNDS):
        idx = torch.nonzero(_stray(lab, f.x, rule.low_sim, f.word, watch, f.fixed)).flatten()
        if not idx.numel():
            break
        if round_no < RELINK_ROUNDS and depth < RELINK_DEPTH and idx.numel() > 1:
            fresh, more, _ = _cluster(f.take(idx), rule, depth + 1, watch)
            cut += more
        else:
            fresh = torch.arange(idx.numel(), device=lab.device)
        lab = lab.clone()
        lab[idx] = int(lab.max()) + 1 + fresh
        lab = _compact(lab)
    key0 = f.keys[:, 0] if f.keys.shape[1] else None
    for _ in range(PLACE_REPEATS):
        place, more = _place_groups(lab, f.lat, f.lon, key0, rule.radius_km)
        if not more:
            break
        cut += more
        lab = split(lab, place)
    return lab, cut, denials


_steady_kept: "OrderedDict[tuple[str, str], np.ndarray]" = OrderedDict()
_steady_lock = threading.Lock()


def _steady_file(backend: str, texts: list[str]) -> Path | None:
    """Where a persisted workspace keeps the re-embedded vectors of these texts (beside the embedding cache)."""
    store = get_store()
    if not getattr(store, "persist", False) or getattr(store, "root", None) is None:
        return None
    h = hashlib.blake2b(digest_size=16)
    for t in [backend, *texts]:
        h.update(t.encode("utf-8", "replace") + b"\x00")
    return Path(store.root) / ".embeddings" / f"steady-{re.sub(r'[^A-Za-z0-9._-]+', '_', backend)[:60]}-{h.hexdigest()}.npy"


def _steady_read(path: Path | None, rows: int) -> np.ndarray | None:
    try:
        if path is None or not path.is_file():
            return None
        arr = np.load(path, allow_pickle=False)
        return arr if arr.dtype == np.float32 and arr.ndim == 2 and arr.shape[0] == rows and np.isfinite(arr).all() else None
    except Exception:
        return None


def _steady_write(path: Path | None, arr: np.ndarray) -> None:
    if path is None:
        return
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.save(fh, np.ascontiguousarray(arr, dtype=np.float32), allow_pickle=False)
        os.replace(tmp, path)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def _encode_alone(texts: list[str], backend: str) -> np.ndarray | None:
    """Each text embedded alone on the CPU on one thread: the same numbers on every device (a batch of one has no
    padding and no batch-mates to change the arithmetic). Encodes run side by side in STEADY_WORKERS threads; each
    still runs on one thread, so its numbers do not change. None when the CPU model differs."""

    def one(t: str) -> np.ndarray | None:
        with device.use("cpu"):
            v, b = models.embed([t])
        return device.numpy(v[0].float()) if b == backend else None

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        first = one(texts[0])
        if first is None:
            return None
        out: list[np.ndarray | None] = [first] + [None] * (len(texts) - 1)
        rest = list(range(1, len(texts)))
        workers = max(1, min(STEADY_WORKERS, (os.cpu_count() or 2) // 2, len(rest)))
        if rest and workers > 1:
            def safe(i: int) -> np.ndarray | None:
                try:
                    return one(texts[i])
                except RuntimeError:
                    return None

            contexts = [contextvars.copy_context() for _ in rest]
            with ThreadPoolExecutor(max_workers=workers) as pool:
                got = list(pool.map(lambda ctx, i: ctx.run(safe, i), contexts, rest))
            for i, v in zip(rest, got):
                out[i] = v
        for i in rest:
            if out[i] is None:
                out[i] = one(texts[i])
                if out[i] is None:
                    return None
    finally:
        torch.set_num_threads(threads)
    return np.stack(out)


def _steady(texts: list[str], backend: str) -> torch.Tensor | None:
    """Device-independent vectors for these texts (see _encode_alone), as unit float64 on the compute device; None
    when the CPU model differs. Kept in memory and, in a persisted workspace, on disk: a repeat call re-uses them."""
    vecs: list[np.ndarray | None] = [None] * len(texts)
    with _steady_lock:
        for i, t in enumerate(texts):
            v = _steady_kept.get((backend, t))
            if v is not None:
                _steady_kept.move_to_end((backend, t))
                vecs[i] = v
    todo = [i for i, v in enumerate(vecs) if v is None]
    if todo:
        wanted = [texts[i] for i in todo]
        path = _steady_file(backend, wanted)
        fresh = _steady_read(path, len(wanted))
        if fresh is None:
            fresh = _encode_alone(wanted, backend)
            if fresh is None:
                return None
            _steady_write(path, fresh)
        with _steady_lock:
            for i, v in zip(todo, fresh):
                vecs[i] = v
                _steady_kept[(backend, texts[i])] = v
            while len(_steady_kept) > STEADY_KEEP:
                _steady_kept.popitem(last=False)
    device.mark()
    x = torch.from_numpy(np.stack(vecs)).double()
    return torch.nn.functional.normalize(x, dim=1).to(device.get())


def _group_median(v: torch.Tensor, lab: torch.Tensor, k: int) -> torch.Tensor:
    """Median of the finite values of `v` per group; NaN for a group with none."""
    keep = torch.isfinite(v)
    v, lab = v[keep], lab[keep]
    order = torch.argsort(v, stable=True)
    order = order[torch.argsort(lab[order], stable=True)]
    v = v[order]
    count = torch.bincount(lab, minlength=k)
    start = torch.cumsum(count, 0) - count
    some = count > 0
    out = torch.full((k,), float("nan"), dtype=v.dtype, device=v.device)
    out[some] = (v[(start + (count - 1) // 2)[some]] + v[(start + count // 2)[some]]) / 2
    return out


def _group_counts(code: torch.Tensor, lab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(group, code, count) for every non-missing code that occurs in a group."""
    keep = code >= 0
    width = int(code.max()) + 1 if code.numel() else 1
    pair, count = torch.unique(lab[keep] * max(width, 1) + code[keep], return_counts=True)
    return pair // max(width, 1), pair % max(width, 1), count


def _group_mode(code: torch.Tensor, lab: torch.Tensor, k: int) -> torch.Tensor:
    """Most frequent non-missing code per group (-1 when a group has none); ties go to the lower code."""
    g, c, count = _group_counts(code, lab)
    out = torch.full((k,), -1, dtype=torch.long, device=lab.device)
    if not g.numel():
        return out
    best = torch.zeros(k, dtype=count.dtype, device=lab.device).scatter_reduce_(0, g, count, reduce="amax")
    top = count == best[g]
    big = int(c.max()) + 1
    low = torch.full((k,), big, dtype=torch.long, device=lab.device).scatter_reduce_(0, g[top], c[top], reduce="amin")
    return torch.where(low == big, out, low)


def _group_any(flag: torch.Tensor, lab: torch.Tensor, k: int) -> torch.Tensor:
    return torch.zeros(k, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab, flag.long(), reduce="amax") > 0


def _same_code_pairs(code: torch.Tensor, limit: int = 5_000_000) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Index pairs (i < j in sorted order) of rows sharing a code; None when there would be more than `limit`."""
    order = torch.argsort(code, stable=True)
    c = code[order]
    count = torch.bincount(c)
    end = torch.cumsum(count, 0)[c]
    pos = torch.arange(c.numel(), device=code.device)
    reps = end - pos - 1
    total = int(reps.sum())
    if total > limit:
        return None
    i = torch.repeat_interleave(pos, reps)
    j = i + 1 + torch.arange(total, device=code.device) - torch.repeat_interleave(torch.cumsum(reps, 0) - reps, reps)
    return order[i], order[j]


def _conflicts(lat: torch.Tensor, lon: torch.Tensor, first: torch.Tensor, last: torch.Tensor, hazard: torch.Tensor,
               asset: torch.Tensor, rule: _Rule) -> tuple[torch.Tensor, bool]:
    """Incidents that share a place and a time with an incident of a different hazard; and whether the check was complete."""
    k = hazard.numel()
    conflict = torch.zeros(k, dtype=torch.bool, device=hazard.device)
    idx = torch.nonzero(hazard >= 0).flatten()
    if idx.numel() < 2:
        return conflict, True
    pairs, complete = [], True
    try:
        i, j, _ = geo.pairs_within(device.numpy(lat[idx]), device.numpy(lon[idx]), rule.radius_km, max_pairs=5_000_000)
        pairs.append((idx[device.tensor(i, dtype=None)], idx[device.tensor(j, dtype=None)]))
    except ToolFail:
        complete = False
    named = idx[asset[idx] >= 0]
    same = _same_code_pairs(asset[named]) if named.numel() > 1 else (named[:0], named[:0])
    if same is None:
        complete = False
    else:
        pairs.append((named[same[0]], named[same[1]]))
    for i, j in pairs:
        hit = (hazard[i] != hazard[j]) & ~(first[i] - last[j] > rule.window_s) & ~(first[j] - last[i] > rule.window_s)
        conflict[i[hit]] = True
        conflict[j[hit]] = True
    return conflict, complete


def _tristate(any_true: np.ndarray, any_unknown: np.ndarray) -> pd.arrays.BooleanArray:
    """True where any member is true, else empty (unknown) where any member is unknown, else False."""
    return pd.array(np.where(any_true, True, np.where(any_unknown, None, False)).astype(object), dtype="boolean")


def _changed_ids(name: str | None, table: pd.DataFrame) -> int:
    """Incidents whose id changed since the handle `name` was last written (merged or split)."""
    store = get_store()
    if not name or not store.has(name):
        return 0
    try:
        old = store.get(name)
    except ToolFail:
        return 0
    if "member_ids" not in old.columns or "claim_id" not in old.columns:
        return 0

    def owner(frame: pd.DataFrame) -> dict[str, str]:
        out: dict[str, str] = {}
        for cid, ms in zip(frame["claim_id"].tolist(), frame["member_ids"].tolist()):
            for m in ms if isinstance(ms, (list, tuple, np.ndarray)) else []:
                out[str(m)] = str(cid)
        return out

    before, after = owner(old), owner(table)
    old_ids, new_ids = set(before.values()), set(after.values())
    gone = {before[m] for m in before if m in after and before[m] not in new_ids}
    fresh = {after[m] for m in after if m in before and after[m] not in old_ids}
    return len(gone) + len(fresh)


@tool
def cluster_reports(
    reports: Annotated[
        str | list[dict[str, Any]],
        Field(description='Reports with a text column.'),
    ],
    text_field: Annotated[str | None, Field(description='Report text column.')] = None,
    time_field: Annotated[str | None, Field(description='Report time column.')] = None,
    lat_field: Annotated[str | None, Field(description='Latitude column.')] = None,
    lon_field: Annotated[str | None, Field(description='Longitude column.')] = None,
    source_field: Annotated[
        str | None,
        Field(description='Column naming who reported (account, caller, crew).'),
    ] = None,
    key_fields: Annotated[
        list[str] | None,
        Field(description='Columns whose shared value marks the same thing; such reports link at text_sim - 0.15 with no distance test. Default: the asset column; [] turns it off.'),
    ] = None,
    hazard_field: Annotated[
        str | None,
        Field(description="Category column whose different values never share an incident, even through a report with no value. Default: 'sig_hazard', else 'hazard'."),
    ] = None,
    text_sim: Annotated[
        float | None,
        Field(description='Minimum text cosine to link, 0.15 lower when both are within radius_km; an unlocated report joins only its closest match. Default: 0.72 (neural embedder), 0.45 (hash-ngram fallback).', gt=0, le=1),
    ] = None,
    radius_km: Annotated[float, Field(description='Most km between two located reports of one incident; no incident grows wider than 2 x this.', gt=0)] = 0.3,
    window_min: Annotated[float, Field(description='Most minutes between two timed reports of one incident.', gt=0)] = 60,
    as_of: Annotated[str | None, Field(description='Use only reports received by this time.')] = None,
    min_size: Annotated[
        int,
        Field(description='Keep incidents with at least this many reports; life-safety and unknown-status incidents are always kept.', ge=1),
    ] = 1,
    top_k: Annotated[int, Field(description='Incidents to return.', ge=1, le=50)] = 10,
    save_as: Annotated[
        str | None,
        Field(description="Handle for the incidents table; members go to '<name>.members'."),
    ] = None,
) -> dict[str, Any]:
    """Cluster duplicate and near-duplicate reports of the same thing into incidents (similar text, nearby in place
    and time), counting independent sources after collapsing reposts and repeat posters; denials form their own
    incidents.

    Returns the top incidents (claim_id, text, n_reports, n_sources, first, lat, lon, conflict, life_safety),
    `handle` (the claims table) and `members_handle` (report id to claim_id). Not for finding accounts that post
    in sync (use detect_coordination).
    """
    df = resolve(reports, what="reports")
    source_frame = df
    found = roles(df, text=text_field, time=time_field, lat=lat_field, lon=lon_field, source=source_field)
    if not found.text:
        raise ToolFail("no text column found in reports", hint=f"Set text_field to the column holding the report text. Columns: {list(map(str, df.columns))[:30]}")
    if not 0 < float(text_sim if text_sim is not None else 0.5) <= 1:
        raise ToolFail(f"text_sim={text_sim} is out of range", hint="Use a cosine between 0 and 1, e.g. 0.72, or leave it unset.")
    if radius_km <= 0 or window_min <= 0 or min_size < 1:
        raise ToolFail("radius_km and window_min must be positive and min_size at least 1", hint="Example: radius_km=0.3, window_min=60, min_size=1.")
    if isinstance(key_fields, str):
        key_fields = [key_fields]
    key_cols = [require(df, c, "key_fields") for c in key_fields] if key_fields is not None else ([found.entity] if found.entity else [])
    hazard_col = require(df, hazard_field, "hazard_field") if hazard_field else next((c for c in ("sig_hazard", "hazard") if c in df.columns), None)
    type_col = next((c for c in ("sig_claim_type", "claim_type") if c in df.columns), None)
    neg_col = next((c for c in ("sig_negated", "negated") if c in df.columns), None)
    lang_col = "sig_lang" if "sig_lang" in df.columns else None
    has_place = bool(found.lat and found.lon)
    noun = "claim" if "claim_id" in df.columns else "report"
    top_k = max(1, min(int(top_k), 50))

    had_id = "_id" in df.columns
    df, id_col = ensure_id(df)
    df = cut_as_of(df, as_of, found.time)
    used = {"id": id_col, **{k: v for k, v in found.as_dict().items() if k in ("text", "time", "lat", "lon", "source", "source_type")}}
    if key_cols:
        used["key_fields"] = key_cols
    if hazard_col:
        used["hazard"] = hazard_col
    flag_cols = [c for c in ("sig_life_safety", "life_safety") if c in df.columns]
    extras = {"repost_of": "repost_of", "life_safety": "+".join(flag_cols), "claim_type": type_col, "negated": neg_col, "first_hand": "sig_evidentiality"}
    used.update({k: v for k, v in extras.items() if v and all(c in df.columns for c in v.split("+"))})
    if not len(df):
        return ok(f"0 {noun}s received by {as_of}", rows=[], total=0, used=used, hint="No report is that early; use a later as_of.")
    if len(df) > MAX_REPORTS:
        raise ToolFail(
            f"{len(df):,} reports is more than cluster_reports handles in one call ({MAX_REPORTS:,})",
            hint="Narrow the reports first with query_data (a time range, an area or a hazard), then cluster each part.",
        )

    t = seconds(df[found.time]) if found.time else np.full(len(df), np.nan)
    order = np.argsort(np.where(np.isfinite(t), t, np.inf), kind="stable")
    df, t = df.iloc[order].reset_index(drop=True), t[order]
    n = len(df)
    lat = pd.to_numeric(df[found.lat], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) if has_place else np.full(n, np.nan)
    lon = pd.to_numeric(df[found.lon], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan) if has_place else np.full(n, np.nan)
    placed = geo.valid(lat, lon)
    lat, lon = np.where(placed, lat, np.nan), np.where(placed, lon, np.nan)
    if hazard_col:
        hazard, hazard_names, none_code = _hazard_codes(df[hazard_col], keep_none=hazard_col == "sig_hazard")
    else:
        hazard, hazard_names, none_code = np.full(n, -1, dtype=np.int64), np.empty(0, dtype=object), -1
    keys = np.column_stack([_codes(df[c])[0] for c in key_cols]) if key_cols else np.empty((n, 0), dtype=np.int64)
    raw = texts(df, found.text)
    wording = _clean_text(raw)
    worded = np.array([bool(w) for w in wording], dtype=bool)
    origin, first_hand, root, no_source = _origins(df, id_col, found.source, raw)
    if "sig_evidentiality" in df.columns:
        first_hand &= ~df["sig_evidentiality"].astype("string").str.lower().isin(SECOND_HAND).fillna(False).to_numpy(dtype=bool)

    lexicon_ref = source_frame.attrs.get("lexicon") if isinstance(source_frame.attrs.get("lexicon"), str) else None
    lexicon_note = None
    try:
        families = lexicon_engine.hazard_families(None if lexicon_ref in (None, "", "default", "inline") else lexicon_ref)
    except ToolFail:
        families = dict(schema.HAZARD_FAMILIES)
        lexicon_note = f"lexicon '{lexicon_ref}' could not be read: hazard families from the default lexicon"
    norm_names = [re.sub(r"[\s-]+", "_", str(v).strip().lower()) for v in hazard_names]
    fam_names = [families.get(name, "\x00" + name) for name in norm_names]
    fam_of_code = pd.factorize(pd.Series(fam_names, dtype=object))[0].astype(np.int64) if fam_names else np.empty(0, dtype=np.int64)
    fam_of_code = np.where(np.arange(len(fam_of_code)) == none_code, -1, fam_of_code)
    deadly_code = safety.hazard_is_life_safety(pd.Series(hazard_names, dtype=object)) if len(hazard_names) else np.zeros(0, dtype=bool)
    if type_col:
        kind_code, kind_names = _lower_codes(df[type_col])
    else:
        kind_code, kind_names = np.full(n, -1, dtype=np.int64), np.empty(0, dtype=object)
    negated_row = (safety.flag_state(df[neg_col])[0] == 1) if neg_col else np.zeros(n, dtype=bool)
    lang_code, lang_names = _lower_codes(df[lang_col], ("unknown", "und", "?")) if lang_col else (np.full(n, -1, dtype=np.int64), np.empty(0, dtype=object))
    dupe_code = pd.factorize(pd.Series([_dupe_key(w) if w else None for w in wording], dtype=object))[0].astype(np.int64)
    arrival = arrival_seconds(df, found.time)
    arrival = np.where(np.isfinite(arrival), arrival, t)

    def rows_side(kind: np.ndarray) -> np.ndarray:
        name = np.asarray(kind_names, dtype=object)[np.clip(kind, 0, None)] if len(kind_names) else np.full(n, "", dtype=object)
        name = np.where(kind >= 0, name, "")
        asserting = np.isin(name, list(ASSERTING))
        return np.where(name == "outage", 1, np.where(name == "restored", -1, np.where(negated_row, -1, np.where(asserting, 1, 0)))).astype(np.int64)

    def kind_flags(kind: np.ndarray, haz: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        name = np.asarray(kind_names, dtype=object)[np.clip(kind, 0, None)] if len(kind_names) else np.full(n, "", dtype=object)
        name = np.where(kind >= 0, name, "")
        deadly = (haz >= 0) & deadly_code[np.clip(haz, 0, None)] if len(deadly_code) else np.zeros(n, dtype=bool)
        return np.isin(name, list(DESK)), deadly | (name == "hazard"), np.isin(name, list(PHYSICAL))

    link_lat, link_lon = lat[root], lon[root]
    own_hazard = (hazard >= 0) & (hazard != none_code) if none_code >= 0 else hazard >= 0
    link_hazard, link_keys = np.where(~own_hazard & (hazard[root] >= 0), hazard[root], hazard), np.where(keys >= 0, keys, keys[root])
    names = _named_assets(df, found.entity, raw)
    extent = _extent(raw)
    link_extent = np.where(root != np.arange(n), extent | extent[root], extent)
    link_names = np.where((names >= 0).any(axis=1, keepdims=True), names, names[root]) if names.shape[1] else names
    other_code = np.flatnonzero(np.asarray(kind_names, dtype=object) == "other")
    own_kind = (kind_code >= 0) & ~np.isin(kind_code, other_code)
    link_kind = np.where(~own_kind & (kind_code[root] >= 0), kind_code[root], kind_code)
    link_family = np.where(link_hazard >= 0, fam_of_code[np.clip(link_hazard, 0, None)] if len(fam_of_code) else -1, -1)
    side = rows_side(kind_code)
    link_side = np.where(side != 0, side, side[root])
    desk, danger, physical = kind_flags(link_kind, link_hazard)

    rows = np.flatnonzero(worded)
    cells = _cells(t[rows], float(window_min) * 60.0)[2]
    if cells > MAX_CELLS:
        raise ToolFail(
            f"{len(rows):,} reports need {cells:,} text comparisons inside a {window_min:g}-minute window, more than one call allows",
            hint=("Lower window_min, or narrow the reports with query_data (a time range, an area or a hazard) and cluster each part."
                  if found.time else "Set time_field so reports are compared only inside the time window, or narrow the reports with query_data."),
        )

    word_code, distinct = pd.factorize(np.asarray(wording, dtype=object)[rows])
    vectors, backend = models.embed(list(distinct))
    if text_sim is None:
        text_sim = LEXICAL_SIM if backend == "hash-ngram" else NEURAL_SIM
    english_only = "-en" in backend.lower()
    if not lang_col and english_only:
        lang_code, lang_names = _read_languages(raw)
    foreign = (lang_code >= 0) & english_only
    if len(lang_names):
        foreign &= np.asarray(lang_names, dtype=object)[np.clip(lang_code, 0, None)] != "en"
    rule = _Rule(float(text_sim), float(text_sim) - RELAX, float(radius_km), float(window_min) * 60.0, none_code, float(text_sim) + FOREIGN)
    slot = np.full(n, -1, dtype=np.int64)
    slot[rows] = np.arange(len(rows))
    sub_root = slot[root[rows]]

    def flag(v: np.ndarray) -> torch.Tensor:
        return device.tensor(np.asarray(v, dtype=bool), dtype=None)

    def code(v: np.ndarray) -> torch.Tensor:
        return device.tensor(np.asarray(v, dtype=np.int64), dtype=None)

    word_t = device.tensor(word_code, dtype=None)
    vec64 = torch.nn.functional.normalize(vectors.double(), dim=1)
    feat = _Feat(
        x=vec64[word_t],
        x32=vectors[word_t],
        word=word_t,
        fixed=torch.zeros(len(rows), dtype=torch.bool, device=word_t.device),
        t=device.tensor(t[rows]),
        lat=device.tensor(link_lat[rows]),
        lon=device.tensor(link_lon[rows]),
        hazard=code(link_hazard[rows]),
        family=code(link_family[rows]),
        side=code(link_side[rows]),
        desk=flag(desk[rows]),
        kind=code(link_kind[rows]),
        danger=flag(danger[rows]),
        physical=flag(physical[rows]),
        foreign=flag(foreign[rows]),
        dupe=code(dupe_code[rows]),
        keys=code(link_keys[rows]),
        names=code(link_names[rows]),
        extent=flag(link_extent[rows]),
        root=code(np.where(sub_root >= 0, sub_root, np.arange(len(rows)))),
        wx=vec64,
    )
    word_full = torch.full((n,), -1, dtype=torch.long, device=word_t.device)
    word_full[code(rows)] = word_t

    memo = _PairMemo()

    def run(watch: _Watch | None) -> tuple[torch.Tensor, int, tuple[np.ndarray, np.ndarray] | None, np.ndarray]:
        lab = torch.arange(n, device=device.get()) + n
        sub_lab, n_cut, denials = _cluster(feat, rule, watch=watch, memo=memo)
        lab[device.tensor(rows, dtype=None)] = sub_lab
        kid = np.flatnonzero(root != np.arange(n))
        if len(kid):
            tk, tm = code(kid), code(root[kid])
            near = geo.haversine_km(device.tensor(link_lat)[tk], device.tensor(link_lon)[tk], device.tensor(link_lat)[tm], device.tensor(link_lon)[tm]) <= rule.radius_km
            refused, opposite = _refused(code(link_hazard), code(link_family), code(link_side), flag(desk), flag(danger), flag(physical), none_code, tk, tm, near,
                                         code(link_names), code(link_kind), flag(link_extent))
            kid = kid[device.numpy(~refused & ~opposite)]
        if len(kid):
            lab[code(kid)] = lab[code(root[kid])]
            fam_t, side_t = code(link_family), _side_value(code(link_side))
            partner = code(np.where(root != np.arange(n), root, -1))
            names_t = code(link_names)
            desk_t = _desk_value(code(link_kind), flag(desk))
            kinds_t = range(names_t.shape[1] // MAX_NAMES)
            if _mixed(lab, fam_t) or _mixed(lab, desk_t) or _mixed(lab, side_t) or any(_mixed(lab, _name_groups(_compact(lab), names_t, v)) for v in kinds_t):
                x_full = torch.zeros((n, feat.x.shape[1]), dtype=feat.x.dtype, device=feat.x.device)
                x_full[code(rows)] = feat.x

                def split(lab: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
                    return _split(_compact(lab), value, x_full, partner, word_full, watch)

                lab = split(lab, fam_t)
                lab = split(lab, desk_t)
                lab = split(lab, side_t)
                for v in kinds_t:
                    lab = split(lab, _name_groups(lab, names_t, v))
                key0 = code(link_keys[:, 0]) if link_keys.shape[1] else None
                for _ in range(PLACE_REPEATS):
                    place, more = _place_groups(_compact(lab), device.tensor(link_lat), device.tensor(link_lon), key0, rule.radius_km)
                    if not more:
                        break
                    n_cut += more
                    lab = split(lab, place)
        return lab, n_cut, denials, kid

    steady = torch.zeros(len(distinct), dtype=torch.bool, device=word_t.device)
    unsettled = 0
    for round_no in range(STEADY_ROUNDS + 1):
        watch = _Watch(len(distinct), word_t.device) if backend != "hash-ngram" and round_no < STEADY_ROUNDS else None
        lab, n_cut, denials, kid = run(watch)
        if watch is None:
            break
        fresh = torch.nonzero(watch.marks & ~steady).flatten()
        if not fresh.numel():
            break
        if int(steady.sum()) + fresh.numel() > STEADY_MAX:
            unsettled = fresh.numel()
            break
        again = _steady([str(distinct[i]) for i in device.numpy(fresh).tolist()], backend)
        if again is None:
            unsettled = fresh.numel()
            break
        vec64[fresh] = again
        steady[fresh] = True
        changed = torch.zeros(len(distinct), dtype=torch.bool, device=word_t.device)
        changed[fresh] = True
        memo.changed = changed
        feat.x, feat.x32, feat.fixed, feat.wx = vec64[word_t], vec64[word_t].float(), steady[word_t], vec64
    lab = _compact(lab)
    k = int(lab.max()) + 1

    row = torch.arange(n, device=lab.device)
    tt, la, lo = device.tensor(t), device.tensor(lat), device.tensor(lon)
    side_t = code(side)
    pos = torch.bincount(lab[side_t > 0], minlength=k)
    neg = torch.bincount(lab[side_t < 0], minlength=k)
    inc_side = torch.where((pos > 0) & (pos >= neg), 1, torch.where(neg > 0, -1, 0))
    on_side = (side_t == 0) | (side_t == inc_side[lab])
    n_reports = torch.bincount(lab[on_side], minlength=k)
    origin_t = code(origin)
    width = int(origin.max()) + 1
    n_sources = torch.bincount(torch.unique(lab[on_side] * width + origin_t[on_side]) // width, minlength=k)
    n_denying = torch.zeros(k, dtype=torch.long, device=lab.device)
    n_reports_denying = torch.zeros(k, dtype=torch.long, device=lab.device)
    if denials is not None and len(denials[0]):
        di, dj = code(rows[denials[0]]), code(rows[denials[1]])
        inc, other = torch.cat([lab[di], lab[dj]]), torch.cat([dj, di])
        apart = inc != lab[other]
        inc, other = inc[apart], other[apart]
        if inc.numel():
            n_reports_denying = torch.bincount(torch.unique(inc * n + other) // n, minlength=k)
            n_denying = torch.bincount(torch.unique(inc * width + origin_t[other]) // width, minlength=k)
    timed = ~torch.isnan(tt)
    first_at = torch.full((k,), n, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[timed], row[timed], reduce="amin")
    last_at = torch.full((k,), -1, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[timed], row[timed], reduce="amax")
    dated = last_at >= 0
    first = torch.where(dated, tt[first_at.clamp(max=n - 1)], float("nan"))
    last = torch.where(dated, tt[last_at.clamp(min=0)], float("nan"))
    arrive = torch.nan_to_num(device.tensor(arrival).double(), nan=float("inf"))
    known_s = torch.full((k,), float("inf"), dtype=torch.float64, device=lab.device).scatter_reduce_(0, lab, arrive, reduce="amin")
    clat, clon = _group_median(la, lab, k), _group_median(lo, lab, k)
    reach = torch.nan_to_num(geo.haversine_km(la, lo, clat[lab], clon[lab]), nan=0.0)
    spread = torch.zeros(k, dtype=reach.dtype, device=lab.device).scatter_reduce_(0, lab, reach, reduce="amax")
    spread = torch.where(torch.isnan(clat), float("nan"), spread)
    lang_t = code(lang_code)
    lang_mode = _group_mode(lang_t, lab, k)
    off_side = (side_t != 0) & (side_t != inc_side[lab])
    off_lang = (lang_mode[lab] >= 0) & (lang_t != lang_mode[lab])
    en_at = [i for i, v in enumerate(lang_names) if str(v) == "en"] if english_only and len(lang_names) else []
    if en_at:
        is_en = lang_t == int(en_at[0])
        has_en = _group_any(is_en & ~off_side, lab, k)
        off_lang = torch.where(has_en[lab], ~is_en, off_lang)
    tier = code(np.where(worded & first_hand & placed, 0, np.where(worded, 1, 2)))
    in_text = _named_assets(df, None)
    says_name = flag((in_text >= 0).any(axis=1)) if in_text.shape[1] else torch.zeros(n, dtype=torch.bool, device=lab.device)
    unnamed = _group_any(says_name, lab, k)[lab] & ~says_name
    rank = off_side.long() * 12 + off_lang.long() * 6 + unnamed.long() * 3 + tier
    canon = torch.full((k,), 24 * n, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab, rank * n + row, reduce="amin") % n
    ls = safety.life_safety(df)
    state = ls.state.copy()
    if hazard_col and hazard_col not in safety.HAZARD_COLUMNS:
        state[safety.hazard_is_life_safety(df[hazard_col])] = 1
    life_t = flag(state == 1)
    life = _group_any(life_t, lab, k)
    unsure = _group_any(flag(state == -1), lab, k) & ~life
    n_life_reports = torch.bincount(lab[life_t], minlength=k)
    ph = safety.public_health(df)
    ph_true = _group_any(flag(ph == 1), lab, k)
    ph_unknown = _group_any(flag(ph == -1), lab, k)
    own_desk, own_danger, _ = kind_flags(kind_code, hazard)
    hazard_kind = _group_any(flag(own_danger), lab, k)
    kind = _group_mode(code(kind_code), lab, k)
    kind_np = np.asarray(kind_names, dtype=object)
    member_neg = negated_row & ~np.isin(np.where(kind_code >= 0, kind_np[np.clip(kind_code, 0, None)] if len(kind_np) else "", ""), ["outage", "restored"])
    negated = torch.bincount(lab[flag(member_neg)], minlength=k) * 2 > torch.bincount(lab, minlength=k)
    asset_code, asset_names = _codes(df[found.entity]) if found.entity else (np.full(n, -1, dtype=np.int64), np.empty(0, dtype=object))
    asset_t = code(asset_code)
    asset = _group_mode(asset_t, lab, k)
    haz_t = code(hazard)
    named_haz = (haz_t >= 0) & (haz_t != none_code) if none_code >= 0 else haz_t >= 0
    severity = np.full(len(hazard_names), len(schema.LIFE_SAFETY_HAZARDS) + 1, dtype=np.int64)
    for c, name in enumerate(norm_names):
        if deadly_code[c]:
            severity[c] = schema.LIFE_SAFETY_HAZARDS.index(name) if name in schema.LIFE_SAFETY_HAZARDS else len(schema.LIFE_SAFETY_HAZARDS)
    peril = torch.full((k,), -1, dtype=torch.long, device=lab.device)
    if len(hazard_names):
        sev_t = code(severity)
        wide_w = len(hazard_names) + 1
        dang = named_haz & (sev_t[haz_t.clamp(min=0)] <= len(schema.LIFE_SAFETY_HAZARDS))
        worst = torch.full((k,), (len(schema.LIFE_SAFETY_HAZARDS) + 2) * wide_w, dtype=torch.long, device=lab.device)
        worst.scatter_reduce_(0, lab[dang], sev_t[haz_t[dang]] * wide_w + haz_t[dang], reduce="amin")
        common = _group_mode(torch.where(named_haz, haz_t, -1), lab, k)
        peril = torch.where(worst < (len(schema.LIFE_SAFETY_HAZARDS) + 2) * wide_w, worst % wide_w, common)
        if none_code >= 0:
            peril = torch.where((peril < 0) & _group_any(haz_t == none_code, lab, k), none_code, peril)
    plain_peril = torch.where(peril == none_code, -1, peril) if none_code >= 0 else peril
    conflict, checked = _conflicts(clat, clon, first, last, plain_peril, asset, rule)
    conflict |= n_denying > 0
    channel_code, channel_names = _codes(df[found.source_type]) if found.source_type else (np.full(n, -1, dtype=np.int64), np.empty(0, dtype=object))
    cg, cc, cn = (device.numpy(v) for v in _group_counts(code(channel_code), lab))

    lab_np, canon_np = device.numpy(lab), device.numpy(canon)
    life_np, unknown = device.numpy(life), device.numpy(unsure)
    ids = df[id_col].to_numpy(dtype=object)
    anchors = (
        pd.DataFrame({"lab": lab_np, "at": arrival, "id": [str(v) for v in ids], "row": np.arange(n)})
        .sort_values(["lab", "at", "id", "row"], na_position="last", kind="stable")
        .drop_duplicates("lab")
    )
    anchor_np = ids[anchors["row"].to_numpy()]
    claim_ids = np.array(evidence.stable_claim_id(anchor_np.tolist()), dtype=object)
    by_incident = np.argsort(lab_np, kind="stable")
    member_ids = [m.tolist() for m in np.split(ids[by_incident], np.cumsum(np.bincount(lab_np, minlength=k))[:-1])]
    channels: list[dict[str, int]] = [{} for _ in range(k)]
    for g, c, count in zip(cg.tolist(), cc.tolist(), cn.tolist()):
        channels[g][str(channel_names[c])] = int(count)

    def named(code_t: torch.Tensor, names: np.ndarray, missing: Any = None) -> list[Any]:
        return [names[c] if c >= 0 else missing for c in device.numpy(code_t).tolist()]

    def moment(at: torch.Tensor, secs: torch.Tensor) -> Any:
        """The time column's own value at each incident's first or last report (exact, not rebuilt from seconds)."""
        col = df[found.time] if found.time else None
        if col is None or not (pd.api.types.is_datetime64_any_dtype(col) or pd.api.types.is_numeric_dtype(col)):
            return pd.to_datetime(device.numpy(secs), unit="s", utc=True) if found.time else np.full(k, np.nan)
        return col.iloc[np.clip(device.numpy(at), 0, n - 1)].reset_index(drop=True).where(device.numpy(dated))

    known_np = device.numpy(known_s)
    known_at = pd.to_datetime(np.where(np.isfinite(known_np), known_np, np.nan), unit="s", utc=True)
    kind_named = named(kind, kind_np, "other")
    table = pd.DataFrame(
        {
            "claim_id": claim_ids,
            "text": np.asarray(raw, dtype=object)[canon_np],
            "claim_type": np.where(device.numpy(hazard_kind), "hazard", np.asarray(kind_named, dtype=object)),
            "asset_id": named(asset, asset_names),
            "lat": np.round(device.numpy(clat), 6),
            "lon": np.round(device.numpy(clon), 6),
            "time": moment(first_at, first),
            "life_safety": _tristate(life_np, unknown),
            "n_reports": device.numpy(n_reports),
            "n_sources": device.numpy(n_sources),
            "known_at": known_at,
            "anchor_id": anchor_np,
            "public_health": _tristate(device.numpy(ph_true), device.numpy(ph_unknown)),
            "negated": device.numpy(negated),
            "n_denying": device.numpy(n_denying),
            "n_reports_denying": device.numpy(n_reports_denying),
            "n_life_safety_reports": device.numpy(n_life_reports),
            "canonical_id": ids[canon_np],
            "last": moment(last_at, last),
            "spread_km": np.round(device.numpy(spread), 3),
            "conflict": device.numpy(conflict),
        }
    )
    if hazard_col:
        table["hazard"] = named(peril, hazard_names)
    table["source_types"] = channels
    table["member_ids"] = member_ids
    member_col = id_col if id_col != "claim_id" else "member_id"
    sides = np.where(side > 0, "asserts", np.where(side < 0, "denies", "neutral")).astype(object)
    members = pd.DataFrame({member_col: ids, "claim_id": claim_ids[lab_np], "side": sides}).iloc[np.argsort(order, kind="stable")]

    ph_np = device.numpy(ph_true)
    small = table["n_reports"].to_numpy() < min_size
    kept = table[~small | life_np | unknown | ph_np]
    spared = int((small & unknown & ~life_np).sum())
    spared_ph = int((small & ph_np & ~life_np & ~unknown).sum())
    kept = kept.sort_values(["n_sources", "n_reports", "time", "claim_id"], ascending=[False, False, True, True], kind="stable", na_position="last")

    source_handle = handle_name(reports) if isinstance(reports, str) and len(reports) <= 70 else None
    target = save_as or (f"{source_handle}.clusters"[:64] if source_handle and get_store().has(source_handle) else None)
    changed = _changed_ids(target, kept) if target else 0
    handle = save(
        kept, save_as=save_as, source=reports, suffix="clusters", kind="claims",
        note=f"incidents from {n:,} reports",
        roles_map={"id": "claim_id", "text": "text", "time": "time", "lat": "lat", "lon": "lon", "entity": "asset_id"},
        inherit=(source_frame,),
    )
    call = current_call()
    if call is not None:
        call.reads[handle] = get_store().version(handle)
    members_handle = save(
        members, save_as=f"{save_as[:56]}.members" if save_as else None, source=reports, suffix="members", kind="members",
        note=f"report to incident map for {handle}", roles_map={"id": member_col}, inherit=(source_frame,),
    )

    head, more = cap(kept.index.tolist(), top_k)

    def known_flag(value: Any) -> bool | None:
        return None if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)) else bool(value)

    shown = [
        {
            key: value
            for key, value in {
                "claim_id": r.claim_id,
                "text": snippet(r.text, 120),
                "n_reports": int(r.n_reports),
                "n_sources": int(r.n_sources),
                "n_denying": int(r.n_denying) or None,
                "first": iso(r.time) if isinstance(r.time, pd.Timestamp) else sig(r.time, 10),
                "lat": sig(r.lat, 7),
                "lon": sig(r.lon, 7),
                "conflict": bool(r.conflict),
                "negated": True if bool(r.negated) else None,
                "life_safety": known_flag(r.life_safety),
            }.items()
            if value is not None
        }
        for r in kept.loc[head].itertuples(index=False)
    ]
    total, multi = len(kept), int((kept["n_sources"] >= 3).sum())
    has_sides = bool(type_col or neg_col)
    head_line = f"{n:,} {noun}{'s' if n != 1 else ''} -> {total:,} incident{'s' if total != 1 else ''} ({sig(n / max(total, 1), 3)}x), {multi:,} with 3+ independent sources"
    if hazard_col or has_sides:
        head_line += f", {int(kept['conflict'].sum()):,} conflicts"
    dropped = k - total
    summary = fit_summary(head_line, [f"{dropped:,} under min_size left out" if dropped else ""])

    warnings = []
    alone = ~worded
    alone[kid] = False
    blank = int(alone.sum())
    if blank:
        warnings.append(f"{blank} reports have no text: each kept as its own incident")
    if has_place and int((~placed).sum()):
        warnings.append(f"{int((~placed).sum())} reports have no coordinates: each joins only the report it most resembles (and names no other place)")
    if not has_place:
        warnings.append("no lat/lon columns: place is read from the text only, each report joins only the report it most resembles; set lat_field and lon_field")
    if not found.time:
        warnings.append("no time column: reports of any age can merge; set time_field")
    elif int((~np.isfinite(t)).sum()):
        warnings.append(f"{int((~np.isfinite(t)).sum())} reports have no time: linked without the time test")
    if not found.source:
        warnings.append("no source column: n_sources is 1 for every incident; set source_field")
    elif no_source:
        warnings.append(f"{no_source} reports have no source: counted as one unknown source per incident")
    if not had_id and id_col == "_id":
        id_like = [str(c) for c in df.columns if str(c).lower() in ("id", "report_id", "post_id", "message_id", "record_id")]
        warnings.append(
            f"reports have no unique id column ('{id_like[0]}' repeats or misses values): claim ids are stable only while row order is unchanged; pass one id per report"
            if id_like else "reports have no id column: claim ids are stable only while row order is unchanged; pass an id column"
        )
    if not hazard_col:
        warnings.append("no hazard column: conflicts not assessed; run extract_signals or set hazard_field")
    elif not checked:
        warnings.append("too many incidents share one place: conflict flags are incomplete")
    if not has_sides:
        warnings.append("no sig_negated column: denials cannot be told from support; run extract_signals first")
    if backend == "hash-ngram":
        warnings.append("hash-ngram text backend: rewordings and other languages will not merge")
    if lexicon_note:
        warnings.append(lexicon_note)
    if unsettled:
        warnings.append(f"{unsettled:,} close text matches were not re-checked on the CPU: another device may group a few of those reports differently; narrow the reports with query_data")
    two_r = 2 * float(radius_km)
    if n_cut:
        warnings.append(f"{n_cut} oversized clusters were cut by place (dense reporting) into groups lying within {two_r:g} km of each group's first report; check spread_km")
    l_lat, l_lon = device.tensor(link_lat), device.tensor(link_lon)
    l_placed = torch.isfinite(l_lat)
    wide_t = _group_any(l_placed & (_reach_m(lab, l_lat, l_lon, k) > int(round(two_r * 1e3))), lab, k)
    one_asset = torch.zeros(k, dtype=torch.bool, device=lab.device)
    if link_keys.shape[1]:
        kv = code(link_keys[:, 0])
        big = int(kv.max()) + 1 if n else 1
        lo_k = torch.full((k,), big, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[l_placed], kv[l_placed], reduce="amin")
        hi_k = torch.full((k,), -1, dtype=torch.long, device=lab.device).scatter_reduce_(0, lab[l_placed], kv[l_placed], reduce="amax")
        one_asset = (lo_k >= 0) & (lo_k == hi_k)
    kept_rows = kept.index.to_numpy()
    wide_np, one_np = device.numpy(wide_t)[kept_rows], device.numpy(one_asset)[kept_rows]
    if int((wide_np & one_np).sum()):
        warnings.append(f"{int((wide_np & one_np).sum())} incidents spread more than {two_r:g} km through a shared {key_cols[0]}: check them")
    if int((wide_np & ~one_np).sum()):
        warnings.append(f"{int((wide_np & ~one_np).sum())} incidents spread more than {two_r:g} km around their centre: check spread_km")
    ls_rows = life_t & torch.isfinite(la)
    ls_far = torch.zeros(k, dtype=torch.bool, device=lab.device)
    if bool(ls_rows.any()):
        nan = torch.full_like(la, float("nan"))
        ls_lat, ls_lon = _group_median(torch.where(ls_rows, la, nan), lab, k), _group_median(torch.where(ls_rows, lo, nan), lab, k)
        ls_reach = geo.haversine_km(la, lo, ls_lat[lab], ls_lon[lab])
        ls_far = _group_any(ls_rows & (ls_reach > float(radius_km)), lab, k)
    ls_assets = torch.zeros(k, dtype=torch.long, device=lab.device)
    named_asset = life_t & (asset_t >= 0)
    if bool(named_asset.any()):
        a_width = int(asset_t.max()) + 1
        ls_assets = torch.bincount(torch.unique(lab[named_asset] * a_width + asset_t[named_asset]) // a_width, minlength=k)
    several = device.numpy((n_life_reports >= 2) & (ls_far | (ls_assets >= 2)))
    many_places = int(several[kept.index.to_numpy()].sum())
    if many_places:
        warnings.append(f"{many_places} incidents merge life-safety reports from several places: review before acting")
    if changed:
        warnings.append(f"{changed} incidents changed id since the last '{target}' (merged or split); evidence keyed by the old ids is dropped by verify_claims")
    if unknown.any():
        why = "no sig_life_safety / life_safety column" if not flag_cols else "some reports carry no life-safety flag"
        warnings.append(f"{why}: life_safety is left empty (unknown, not false) for {int(unknown.sum()):,} incidents; run extract_signals first")
    override = safety.override_warning(ls)
    if override:
        warnings.append(override)
    if spared:
        warnings.append(f"{spared:,} incidents under min_size kept: their life-safety status is unknown")
    if spared_ph:
        warnings.append(f"{spared_ph:,} incidents under min_size kept: they claim a public-health hazard")

    relaxed = (["both located within the radius"] if has_place else []) + ([f"sharing {'/'.join(key_cols)}"] if key_cols else [])
    link = f"same incident = text cosine >= {sig(rule.text_sim, 3)} ({backend}), within {radius_km:g} km and {window_min:g} min"
    if relaxed:
        link += f"; >= {sig(rule.low_sim, 3)} when {' or '.join(relaxed)}"
    link += "; a report with no coordinates joins only its closest match" + ("; a repost joins its original" if "repost_of" in df.columns else "")
    link += "; never across unrelated hazards or named assets / places, nor shutdown/etr/price with a danger or another claim type"
    assumptions = [
        link,
        "n_sources = distinct sources after collapsing reposts and repeat posters; copied wording from other accounts still counts",
        "claim_id follows the incident's first-received report (stable across runs and batches)",
        "conflict = another incident with a different hazard, or a denying incident, at the same place and time; claim_type is 'hazard' when any member names a danger",
    ]
    if has_sides:
        assumptions.append("reports that deny the incident (sig_negated, or restored vs a problem) form their own incident and are counted in n_denying of the incident they deny, never in its n_sources")
    if has_place:
        assumptions.append("a cluster spread over 2 x radius_km from its centre is split into groups within 2 x radius_km of each group's first report (unless all members name one asset)")
    urgent = int(life_np[kept.index.to_numpy()].sum())

    def hint_for(rows_shown: list[dict[str, Any]]) -> str | None:
        hints = []
        unseen = urgent - sum(r.get("life_safety") is True for r in rows_shown)
        if unseen:
            hints.append(f"{unseen} life-safety incidents are not in the rows shown: read them from the handle with query_data (life_safety is true).")
        if spared:
            hints.append("min_size only drops incidents shown not to be life-safety: run extract_signals on the reports first, then cluster again.")
        if n > 1 and k == n:
            hints.append("Nothing merged: lower text_sim or widen radius_km / window_min if duplicates are expected.")
        return " ".join(hints) or None

    out = ok(
        summary,
        rows=shown,
        more=more,
        total=total,
        n_life_safety=urgent or None,
        handle=handle,
        members_handle=members_handle,
        used=used,
        backend=backend,
        warnings=warnings or None,
        assumptions=assumptions,
        hint=hint_for(shown),
    )
    while top_k <= 10 and len(out["rows"]) > 1 and len(dumps(out)) > BUDGET_CHARS:
        out["rows"] = out["rows"][:-1]
        out["more"] = total - len(out["rows"])
        if hint_for(out["rows"]):
            out["hint"] = hint_for(out["rows"])
    return out
