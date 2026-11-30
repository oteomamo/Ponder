"""The lexicon engine: messy report text -> hazard, claim type, life safety, cues, ids, places, numbers, times.

Shared by extract_signals, assess_stance, check_authenticity, compose_brief and cluster_reports so that every
tool reads the same text the same way. The vocabulary lives in editable packs (ponder/packs/lexicon.*.json).

Main entry points
- lexicon_for(ref) -> _Lex: the compiled pack ('default', 'water', a path, an inline object or its JSON string).
- extract(raw, lex, ...) -> (cols, meta): one value per text for every name in COLUMNS.
  sig_life_safety is three-valued: True, False or None (unknown: the lexicon matched nothing, or only the
  lexicon read a non-English text). sig_public_health marks a claimed hazard to many people's health.
- read_sides(texts, lexicon) -> what each text asserts (assess_stance).
- life_safety_texts(texts, lexicon) -> int8 1 / 0 / -1 per text.
- hazard_families(lexicon) -> hazard -> family (schema.HAZARD_FAMILIES overlaid with pack 'family' keys).

Pack keys read here (besides the sections documented in lexicon.default.json): hazards[*].generic (a
domain-independent life-safety hazard a domain pack inherits), public_health, embed_needs, if_cleared, family;
top-level inherit_generic_hazards; classify.min_similarity_over_term.

String and regex work runs on the CPU (per distinct text, in worker processes for very large inputs); the
language choice, the embedding comparison and the score and time arithmetic run on the compute device.
"""

from __future__ import annotations

import atexit
import copy
import functools
import hashlib
import json
import logging
import multiprocessing
import os
import pickle
import re
import sys
import threading
import unicodedata
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from . import device, models, safety, schema, sim
from . import text as coretext
from .data import resolve, roles, snippet
from .data import texts as column_texts
from .packs import pack
from .result import ToolFail

log = logging.getLogger(__name__)

CLAIM_TYPES = ("outage", "restored", "damage", "hazard", "etr", "price", "shutdown", "other")
EVIDENTIALITY = ("first_hand", "hearsay", "repost", "official_quote", "unknown")
COLUMNS = (
    "sig_hazard", "sig_claim_type", "sig_life_safety", "sig_public_health", "sig_urgency", "sig_certainty", "sig_evidentiality",
    "sig_negated", "sig_asset_ids", "sig_places", "sig_numbers", "sig_times", "sig_lang", "sig_why",
)
MAX_LIST = 8
CAP = 3.0

_QUOTES = str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "`": "'"})
_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
_WORD = re.compile(r"[a-z]+")
_FIRST = re.compile(r"\w+")
_LONG = re.compile(r"[a-z]{5,}")
_LEAD_GROUP = re.compile(r"^\\b\(([^()\\\[\]]*(?:\\[wd][+*][^()\\\[\]]*)*)\)")
_LEAD_WORD = re.compile(r"^\\b([a-z0-9 ]{3,})")
_LITERAL = re.compile(r"[A-Za-z0-9 ]*")
_RUN = re.compile(r"(.)\1+")
_NEG_WORDS = frozenset({"no", "not", "nor", "never", "none", "sin", "ni", "nunca", "pa"})
_CLAUSE = re.compile(r"[.!?;:,]|\b(?:but|however|although|pero|aunque|sino)\b")
_SENTENCE = re.compile(r"[.!?;]|\b(?:but|pero)\b")
_STOP = re.compile(r"[.!?;]")
_LAST_WORD = re.compile(r"([a-z]+)\s+$")
_FOUR = re.compile(r"(?<![a-z])[a-z]{4}(?![a-z])")
_RISK_CLAUSE = re.compile(
    r"[.!?;:,()\n\u2013\u2014]|\s-+\s|\b(?:but|however|although|though|yet|and|while|whereas|plus|then|so|pero|aunque|sino|y|mientras|ak|epi)\b"
)
_NEXT_WORD = re.compile(r"[ ]?([a-z0-9@#]+)")
_MOVED = frozenset({"a", "an", "the", "not", "was", "will", "is", "has", "had", "would", "should", "on", "my", "our", "this", "that", "all"})
_DETERMINERS = frozenset({"my", "our", "your", "her", "his", "their", "the", "a", "an", "whose", "mi", "su", "el"})
_CONTRACTION = re.compile(r"'(?:s|m|re|ve|ll|d)\b")
_PRONOUNS = frozenset({"i", "he", "she", "we", "they", "you", "it"})
_RISK_BARE = re.compile(r"[\s,&]*(?:(?:and|y|e|or|me|i|we|us|yo|my|our|the|mi|mis|el|la|los|las|both|all|two|three)\s+)*")


def _sentence(text: str, at: int) -> tuple[int, int]:
    """(start, end) of the sentence ([.!?;] or a line break) holding text[at]."""
    start = max((m.end() for m in re.finditer(r"[.!?;\n]", text[:at])), default=0)
    stop = re.compile(r"[.!?;\n]").search(text, at)
    return start, stop.start() if stop is not None else len(text)


_NOT_SERVICE = frozenset({"damage", "hazard"})
_RISK_JOIN = re.compile(
    r"\s*(?:,|&|\band\b|\by\b|\be\b|\bor\b)\s*(?:(?P<self>i|me|we|us|yo|nosotros|eu|mwen)\b|(?:(?:my|our|the|his|her|their|mi|mis|su|sus|el|la|los|las|minha|meu)\s+)?)"
)
_RISK_FILL = re.compile(
    r"(?:\s+(?:is|are|was|were|has|have|had|got|gets|also|still|just|too|now|already|all|been|being|"
    r"currently|here|does|did|do|will|would|can|could|should|may|might|must|be|not|never|wont|won't|cant|can't|"
    r"cannot|doesnt|doesn't|dont|don't|didnt|didn't|isnt|isn't|arent|aren't|esta|estan|tiene|tienen|ya|sigue|siguen|tambien|todavia|m|li|yo))*\s*"
)
_AND = re.compile(r"\b(?:and|y|e)\s+(?:then\s+|now\s+|the\s+|el\s+|la\s+)?$")
_FINITE = re.compile(r"\b(?:is|are|was|were|has|have|had|went|goes|keeps|esta|estan|hay|se)\b")
_DENIAL_END = re.compile(
    r"\s*(?:$|[.!;,:)\"'–—-]"
    r"|(?:information|info|news|claims?|rumou?rs?|posts?|reports?|story|stories|video|photo|picture|image"
    r"|informacion|noticia|rumor|rumores|publicacion|mensaje)\b\s*(?:$|[.!;,:)\"'–—-]|(?:spreading|going around|online|circulating)\b))"
)
_OWN_NEG = re.compile(r"n'\??t\b|\b(?:cannot|can not|not|no|never|unable|without|sin|nunca)\b")
PROBLEM_TYPES = frozenset({"outage", "damage", "hazard", "shutdown", "price"})


def _norm(text: Any) -> str:
    """Lower-case, accent-free, single-spaced text. All matching runs on this form (CPU string work)."""
    s = unicodedata.normalize("NFKC", "" if text is None else str(text)).translate(_QUOTES).lower()
    s = "".join(ch for ch in unicodedata.normalize("NFD", s) if unicodedata.category(ch) != "Mn")
    return re.sub(r"\s+", " ", s).strip()


def _term_rx(terms: Any) -> re.Pattern[str] | None:
    """Plain phrases -> one alternation: whole words, flexible spaces and hyphens, trailing * as a wildcard."""
    alts = []
    for term in sorted({_norm(t) for t in (terms or []) if str(t).strip()}, key=lambda s: (-len(s), s)):
        words = [re.escape(w.rstrip("*")) + (r"\w*" if w.endswith("*") else "") for w in term.split(" ")]
        head = r"(?<!\w)" if re.match(r"\w", term) else ""
        tail = r"(?!\w)" if re.search(r"[\w*]$", term) else ""
        alts.append(head + r"[\s\-]+".join(words) + tail)
    return re.compile("|".join(alts)) if alts else None


def _rx(pattern: Any, where: str) -> re.Pattern[str]:
    try:
        return re.compile(str(pattern), re.I)
    except re.error as exc:
        raise ToolFail(f"lexicon {where}: bad regex {str(pattern)!r}: {exc}", hint="Fix the pattern in the lexicon pack.") from exc


def _stems(pattern: str) -> tuple[str, ...] | None:
    """Literal starts of a regex that opens with plain alternatives, e.g. '\\b(wires?|lines?)' -> ('wire', 'line').

    Every match must begin with one of them, so a text holding none cannot match and the scan is skipped.
    None when the pattern opens any other way, or has a second branch at the top level ('a...|b...'): it is
    then always scanned.
    """
    depth, escaped, in_class = 0, False, False
    for ch in pattern:
        if escaped:
            escaped = False
        elif ch == "\\":
            escaped = True
        elif in_class:
            in_class = ch != "]"
        elif ch == "[":
            in_class = True
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "|" and depth == 0:
            return None
    group = _LEAD_GROUP.match(pattern)
    word = _LEAD_WORD.match(pattern)
    if group is None and word is None:
        return None
    stems = []
    for alt in (group.group(1).split("|") if group else [word.group(1)]):
        stem = _LITERAL.match(alt).group(0)
        if alt[len(stem) : len(stem) + 1] == "?":
            stem = stem[:-1]
        if len(stem.strip()) < 2:
            return None
        stems.append(stem.lower())
    return tuple(stems)


def _section(lex: dict[str, Any], key: str) -> dict[str, Any]:
    value = lex.get(key) or {}
    if not isinstance(value, dict):
        raise ToolFail(f"lexicon section '{key}' must be an object", hint="See ponder/packs/lexicon.default.json.")
    return {k: v for k, v in value.items() if not str(k).startswith("_")}


def _vocabulary(node: Any, key: str = "") -> set[str]:
    """Every word the pack uses: plain words of its phrases, and the literal words inside its regular expressions."""
    words: set[str] = set()
    if isinstance(node, dict):
        for name, value in node.items():
            if not str(name).startswith("_"):
                words |= _vocabulary(value, str(name))
    elif isinstance(node, list):
        for value in node:
            words |= _vocabulary(value, key)
    elif isinstance(node, str) and key == "regex":
        for word, optional in re.findall(r"([a-z]{4,})(\??)", node):
            words |= {word, word[:-1]} if optional else {word}
    elif isinstance(node, str):
        words |= set(_WORD.findall(_norm(node)))
    return words


def _weight(value: Any, default: float) -> float:
    try:
        return float(min(max(float(value), 0.0), 0.99))
    except (TypeError, ValueError):
        return default


class _Cue:
    """The phrases and patterns that signal one label."""

    def __init__(self, spec: Any, where: str) -> None:
        spec = spec if isinstance(spec, dict) else {"terms": spec}
        terms = [_norm(t) for t in spec.get("terms") or [] if str(t).strip()]
        self.terms = _term_rx(terms)
        self.regex = [(_rx(p, where), _stems(str(p)), not _OWN_NEG.search(re.sub(r"\\.", " ", str(p).lower()))) for p in spec.get("regex") or []]
        self.skip = _term_rx(spec.get("except"))
        firsts = [_FIRST.match(t) for t in terms]
        wild = [m is not None and m.end() < len(t) and t[m.end()] == "*" for m, t in zip(firsts, terms)]
        self.always = any(m is None for m in firsts)
        self.firsts = frozenset(m.group(0) for m, w in zip(firsts, wild) if m is not None and not w)
        self.prefixes = tuple(sorted({m.group(0) for m, w in zip(firsts, wild) if w}))

    def hits(self, text: str, words: frozenset[str] | None = None) -> list[tuple[int, int, bool]]:
        """(start, end, spans a gap) of every match; `except` phrases are blanked first.

        'spans a gap' is true for a regex match that may hold a negation between its two ends ('power is not out').
        """
        scan = self.terms is not None and (
            words is None or self.always or not self.firsts.isdisjoint(words) or (bool(self.prefixes) and any(w.startswith(self.prefixes) for w in words))
        )
        if not scan and not self.regex:
            return []
        if self.skip is not None:
            text = self.skip.sub(lambda m: " " * (m.end() - m.start()), text)
        out = [(m.start(), m.end(), False) for m in self.terms.finditer(text)] if scan else []
        for rx, stems, gap in self.regex:
            if stems is None or any(stem in text for stem in stems):
                out += [(m.start(), m.end(), gap) for m in rx.finditer(text)]
        return out

    def count(self, text: str, words: frozenset[str] | None = None) -> int:
        return len(self.hits(text, words))


class _Lex:
    def __init__(self, lex: dict[str, Any]) -> None:
        self.blob: str | None = None
        hazards = _section(lex, "hazards")
        if not hazards:
            raise ToolFail("lexicon has no hazards", hint="A lexicon pack needs a 'hazards' object; see lexicon.default.json.")
        self.hazards: list[dict[str, Any]] = []
        for name, spec in hazards.items():
            if not isinstance(spec, dict):
                raise ToolFail(f"lexicon hazard '{name}' must be an object", hint="Give it terms, life_safety and describe.")
            claim, flip, cleared = str(spec.get("claim_type") or "hazard"), spec.get("if_negated"), spec.get("if_cleared")
            if claim not in CLAIM_TYPES or (flip and flip not in CLAIM_TYPES) or (cleared and cleared not in CLAIM_TYPES):
                raise ToolFail(
                    f"lexicon hazard '{name}' has claim_type '{claim}' (if_negated={flip}, if_cleared={cleared})",
                    hint=f"Valid claim types: {list(CLAIM_TYPES)}",
                )
            needs = spec.get("embed_needs")
            if needs is not None and not isinstance(needs, list):
                raise ToolFail(f"lexicon hazard '{name}': embed_needs must be a list of terms", hint="Example: \"embed_needs\": [\"hospital\", \"clinic\"].")
            self.hazards.append({
                "name": str(name), "ls": bool(spec.get("life_safety")), "ph": bool(spec.get("public_health")),
                "claim": claim, "flip": flip, "cleared": cleared or None,
                "describe": str(spec.get("describe") or "").strip(), "cue": _Cue(spec, f"hazard {name}"),
                "needs": _term_rx(needs) if needs else None,
                "family": str(spec["family"]) if spec.get("family") else None,
            })
        self.inherited: list[str] = [str(h) for h in lex.get("_inherited") or []]
        self.needy = [h for h in self.hazards if h["needs"] is not None]
        calm = _section(lex, "not_danger")
        self.not_danger = [p for p in [_term_rx(calm.get("terms"))] + [_rx(p, "not_danger") for p in calm.get("regex") or []] if p is not None]
        self.cue_skip = self.not_danger + [h["cue"].skip for h in self.hazards if h["cue"].skip is not None]
        risk = _section(lex, "at_risk") if isinstance(lex.get("at_risk"), dict) else _section(pack("lexicon", "default"), "at_risk")
        self.risk_words = _vocabulary(risk)
        states = risk.get("states")
        self.risk_states = _Cue(states if isinstance(states, dict) else {"terms": states or []}, "at_risk states")
        self.risk_people = _Cue({"terms": risk.get("people") or []}, "at_risk people") if risk.get("people") else None

        def alternation(key: str) -> str | None:
            rx = _term_rx(risk.get(key))
            return rx.pattern if rx is not None else None

        sources, before, calm = alternation("sources"), alternation("source_before"), alternation("calm")
        self.risk_source = re.compile(rf"\s+(?:(?:just|also|has|have|had|already|me|then|now|ya|me)\s+){{0,2}}(?:{sources})") if sources else None
        self.risk_calm = re.compile(
            rf"\s+(?:(?:is|are|was|were|seems?|looks?|stays?|still|all|doing|feeling|esta|estan|sigue|siguen|todos|todas)\s+){{0,3}}(?:{calm})"
        ) if calm else None
        before = "|".join(p for p in (before, sources) if p)
        self.risk_before = re.compile(rf"(?:{before})\s+(?:(?:my|our|a|an|the|his|her|their|mi|mis|su|sus|el|la|los|las)\s+)?$") if before else None
        self.risk_owners = frozenset(_norm(w) for w in risk.get("possessives") or ["his", "her", "their", "its", "su", "sus"])
        owned = alternation("owned")
        self.risk_owned = re.compile(rf"\s+(?:{owned})") if owned else None
        self.claims: list[dict[str, Any]] = []
        for name, spec in _section(lex, "claim_types").items():
            spec = spec if isinstance(spec, dict) else {"terms": spec}
            flip = spec.get("if_negated")
            if name not in CLAIM_TYPES or (flip and flip not in CLAIM_TYPES):
                raise ToolFail(f"lexicon claim type '{name}' (if_negated={flip}) is not valid", hint=f"Valid claim types: {list(CLAIM_TYPES)}")
            self.claims.append({"name": name, "cue": _Cue(spec, f"claim type {name}"), "flip": flip, "not_yet": _term_rx(spec.get("not_yet"))})
        order = [str(t) for t in lex.get("claim_type_order") or []]
        self.rank = {t: order.index(t) if t in order else len(order) for t in CLAIM_TYPES}

        neg = _section(lex, "negation")
        self.window = max(1, int(neg.get("window_words", 4)))
        self.carry = frozenset(_norm(w) for w in neg.get("carry") or ())
        self.neg_before = _term_rx(neg.get("before"))
        self.neg_after = _term_rx(neg.get("after"))
        self.neg_alone = _term_rx(list(neg.get("after") or []) + list(neg.get("alone") or []))
        self.neg_ignore = _term_rx(neg.get("ignore"))
        self.neg_next = _term_rx(neg.get("next_sentence"))

        self.all_clear = _Cue(_section(lex, "all_clear"), "all_clear")

        urg = _section(lex, "urgency")
        self.levels = [(_weight(v.get("weight") if isinstance(v, dict) else None, 0.3), _Cue(v, f"urgency {k}")) for k, v in _section(urg, "levels").items()]
        self.urg_weights = [w for w, _ in self.levels] + [_weight(urg.get(k), d) for k, d in (("life_safety", 0.6), ("exclamation", 0.1), ("all_caps", 0.2))]

        cer = _section(lex, "certainty")
        self.base, self.hedge, self.boost = _weight(cer.get("base"), 0.6), _weight(cer.get("hedge"), 0.35), _weight(cer.get("boost"), 0.5)
        self.question = bool(cer.get("question_mark", True))
        self.hedges, self.boosters = _Cue(cer.get("hedges"), "certainty hedges"), _Cue(cer.get("boosters"), "certainty boosters")

        evid = _section(lex, "evidentiality")
        kinds = [k for k in evid.get("order") or [] if k in EVIDENTIALITY and k != "unknown"]
        self.evid = [(k, _Cue(evid.get(k), f"evidentiality {k}")) for k in kinds]

        self.assets = [_rx(rf"(?<![a-z0-9])(?:{p})(?![a-z0-9])", f"asset_ids {k}") for k, p in _section(lex, "asset_ids").items()]
        langs = _section(lex, "languages")
        report = langs.pop("report", None)
        self.langs = [(str(k), frozenset(_norm(w) for w in v)) for k, v in langs.items() if isinstance(v, list)]
        self.lang_report = frozenset(str(k) for k in report) if isinstance(report, list) else frozenset(k for k, _ in self.langs)
        self.lang_min_hits = max(1, int(langs.get("min_hits", 2)))
        self.lang_short = max(0, int(langs.get("short_text_words", 4)))
        alone = langs.get("min_hits_alone", 1)
        self.lang_alone = max(0, int(alone)) if alone is not None and alone is not False else 0
        try:
            self.offset_s = float(_section(lex, "times").get("utc_offset_hours", 0)) * 3600.0
        except (TypeError, ValueError) as exc:
            raise ToolFail("lexicon times.utc_offset_hours must be a number", hint="Example: -5 for US Eastern standard time.") from exc
        cls = _section(lex, "classify")
        self.min_sim = float(cls.get("min_similarity", 0.66))
        self.min_margin = float(cls.get("min_margin", 0.02))
        self.min_sim_over_term = float(cls.get("min_similarity_over_term", self.min_sim))
        self.skip_types = frozenset(cls.get("skip_claim_types") or ())

        typos = _section(lex, "typos")
        source = {k: v for k, v in lex.items() if k not in ("typos", "languages", "at_risk")}
        source["languages"] = {k: sorted(words) for k, words in self.langs if k in self.lang_report}
        vocabulary = _vocabulary(source)
        self.known = vocabulary | self.risk_words | {_norm(w) for w in typos.get("never") or []}
        self.vocab = vocabulary
        self.doubled: dict[str, str | None] = {}
        self.variant: dict[str, str | None] = {}
        danger = {
            w
            for spec in hazards.values() if isinstance(spec, dict) and spec.get("life_safety")
            for t in (spec.get("terms") or []) if isinstance(t, str)
            for w in _WORD.findall(_norm(t)) if 6 <= len(w) <= 7
        }
        mapping = typos.get("map") or {}
        if not isinstance(mapping, dict):
            raise ToolFail("lexicon typos.map must be an object", hint="Example: \"map\": {\"nto\": \"not\"}.")
        self.typo_map = {_norm(k): _norm(v) for k, v in mapping.items() if str(k).strip() and not str(k).startswith("_")}
        self.typo_rx = _term_rx(list(self.typo_map)) if self.typo_map else None
        self.loose: dict[str, str | None] = {}
        self.short: dict[str, str | None] = {}
        self.four: dict[str, str] = {}
        self.long: dict[str, str | None] = {}
        self.stems: dict[str, str | None] = {}
        self.swap4: dict[str, str | None] = {}
        self.swap_single: dict[str, str | None] = {}
        if typos.get("correct", True):
            for word in sorted(vocabulary):
                if len(word) >= 5:
                    key = _RUN.sub(r"\1", word)
                    self.doubled[key] = word if self.doubled.get(key, word) == word else None
                swaps = [word[:i] + word[i + 1] + word[i] + word[i + 2 :] for i in range(len(word) - 1)] if len(word) >= 5 else []
                drops = [word[:i] + word[i + 1 :] for i in range(1, len(word) - 1)] if len(word) >= 8 or word in danger else []
                for other in swaps + drops:
                    if other not in self.known:
                        self.variant[other] = word if self.variant.get(other, word) == word else None
                if len(word) >= 10:
                    for other in (word[:i] + ch + word[i + 1 :] for i in range(len(word)) for ch in "abcdefghijklmnopqrstuvwxyz" if ch != word[i]):
                        if other not in self.known:
                            self.long[other] = word if self.long.get(other, word) == word else None
            for spec in hazards.values():
                if not (isinstance(spec, dict) and spec.get("life_safety")):
                    continue
                for term in spec.get("terms") or []:
                    stem = _norm(term) if isinstance(term, str) else ""
                    if not stem.endswith("*") or " " in stem or len(stem) < 7:
                        continue
                    stem = stem[:-1]
                    forms = [stem[:i] + stem[i + 1] + stem[i] + stem[i + 2 :] for i in range(len(stem) - 1)]
                    forms += [stem[:i] + stem[i + 1 :] for i in range(1, len(stem) - 1)]
                    if len(stem) >= 10:
                        forms += [stem[:i] + ch + stem[i + 1 :] for i in range(len(stem)) for ch in "abcdefghijklmnopqrstuvwxyz" if ch != stem[i]]
                    for other in forms:
                        if other != stem and other not in self.known:
                            self.stems[other] = stem if self.stems.get(other, stem) == stem else None
            ls_specs = [spec for spec in hazards.values() if isinstance(spec, dict) and spec.get("life_safety")]
            single = {_norm(t).rstrip("*") for spec in ls_specs for t in (spec.get("terms") or []) if isinstance(t, str) and " " not in _norm(t)}
            phrase_words = {
                w
                for spec in ls_specs
                for w in _vocabulary({"terms": spec.get("terms") or [], "regex": spec.get("regex") or []})
                if len(w) >= 6 and w not in single and not any(w.startswith(t) for t in single if len(t) >= 4) and not _danger(w)
            }
            for word in sorted(phrase_words):
                for i in range(len(word)):
                    for ch in "abcdefghijklmnopqrstuvwxyz":
                        other = word[:i] + ch + word[i + 1 :]
                        if ch != word[i] and other not in self.known and other not in self.variant and _RUN.sub(r"\1", other) not in self.doubled:
                            self.loose[other] = word if self.loose.get(other, word) == word else None
            for word in sorted(w for w in vocabulary if len(w) == 4 and not _RUN.search(w)):
                self.four[word] = word
            for word in sorted(w for w in vocabulary if len(w) == 5):
                for i in range(1, 4):
                    other = word[:i] + word[i + 1 :]
                    if other not in self.known:
                        self.short[other] = word if self.short.get(other, word) == word else None
            ls_four = {w for spec in ls_specs for w in _vocabulary({"terms": spec.get("terms") or [], "regex": spec.get("regex") or []}) if len(w) == 4}
            for word in sorted(ls_four):
                for i in range(3):
                    other = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
                    if other != word and other not in self.known:
                        self.swap4[other] = word if self.swap4.get(other, word) == word else None
            for word in sorted(w for w in single if len(w) == 4 and w.isalpha()):
                for i in range(3):
                    other = word[:i] + word[i + 1] + word[i] + word[i + 2 :]
                    if other != word and other not in self.known:
                        self.swap_single[other] = word if self.swap_single.get(other, word) == word else None
        self.all_cues = [(h["cue"], h["ls"]) for h in self.hazards] + [(c["cue"], False) for c in self.claims]

    def fix(self, text: str) -> str:
        """The text with recognisable typos of pack words corrected (CPU string work).

        In order: typos.map entries; doubled letters, swapped neighbours and dropped letters (see __init__); two
        neighbouring words with one letter on the wrong side of the space ('no sal eagua' -> 'no sale agua') when
        both rejoined words are pack words and one of the two written words is not; then, for a word still unknown,
        a swap in a four-letter life-safety term ('frie' -> fire), one changed letter in a word of ten letters or more,
        a dropped final g, and a misspelt wildcard stem of a life-safety term. These come after the rejoin, so
        'saggin gto' still becomes 'sagging to'.
        """
        if self.typo_rx is not None:
            text = self.typo_rx.sub(lambda m: self.typo_map.get(m.group(0), m.group(0)), text)
        if not self.doubled and not self.variant and not self.stems and not self.long:
            return text

        def repair(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in self.known:
                return token
            return self.doubled.get(_RUN.sub(r"\1", token)) or self.variant.get(token) or token

        def repair_more(match: re.Match[str]) -> str:
            token = match.group(0)
            if token in self.known or token in self.vocab:
                return token
            fixed = self.long.get(token)
            if fixed:
                return fixed
            if len(token) >= 6 and token.endswith("in") and token + "g" in self.vocab:
                return token + "g"
            for k in range(len(token), 5, -1):
                stem = self.stems.get(token[:k])
                if stem and not token.startswith(stem):
                    return stem + token[k:]
            return token

        text = self._rejoin(_LONG.sub(repair, text))
        if self.swap_single:
            text = _FOUR.sub(lambda m: m.group(0) if m.group(0) in self.known else (self.swap_single.get(m.group(0)) or m.group(0)), text)
        return _LONG.sub(repair_more, text) if (self.long or self.stems) else text

    def _rejoin(self, text: str) -> str:
        words = list(_WORD.finditer(text))
        if len(words) < 2:
            return text
        out, last = [], 0
        i = 0
        while i < len(words) - 1:
            a, b = words[i], words[i + 1]
            wa, wb = a.group(0), b.group(0)
            if b.start() == a.end() + 1 and text[a.end()] == " " and not (wa in self.known and wb in self.known) and _NEG_WORDS.isdisjoint((wa, wb)):
                for x, y in ((wa + wb[:1], wb[1:]), (wa[:-1], wa[-1:] + wb)):
                    if min(len(x), len(y)) >= 2 and max(len(x), len(y)) >= 4 and x in self.known and y in self.known and _NEG_WORDS.isdisjoint((x, y)):
                        out.append(text[last : a.start()] + x + " " + y)
                        last = b.end()
                        i += 1
                        break
            i += 1
        return "".join(out) + text[last:] if out else text

    def _candidates(self, text: str) -> list[tuple[int, int, str, bool]]:
        """(start, end, corrected word, life-safety only) for every word a whole phrase could confirm (see confirm)."""
        if not self.loose and not self.short and not self.four and not self.swap4:
            return []
        changed = []
        for m in _WORD.finditer(text):
            token = m.group(0)
            if token in self.known:
                continue
            if len(token) >= 6 and self.loose.get(token):
                changed.append((m.start(), m.end(), self.loose[token], True))
            elif len(token) == 4 and self.short.get(token):
                changed.append((m.start(), m.end(), self.short[token], False))
            elif len(token) == 4 and self.swap4.get(token):
                changed.append((m.start(), m.end(), self.swap4[token], True))
            elif len(token) >= 5 and _RUN.search(token) and _RUN.sub(r"\1", token) in self.four:
                changed.append((m.start(), m.end(), self.four[_RUN.sub(r"\1", token)], False))
        return changed

    def loosened(self, text: str) -> str:
        """text with every phrase-confirmable typo corrected, confirmed or not ('the grownd is wet' -> ground). The
        embedding reads this as well as the written text, so a typo can add a danger reading but never remove one."""
        changed = self._candidates(text)
        if not changed:
            return text
        out, at = [], 0
        for s, e, word, _ in changed:
            out.append(text[at:s] + word)
            at = e
        return "".join(out) + text[at:]

    def confirm(self, text: str, calm: list[re.Pattern[str]]) -> tuple[str, list[str]]:
        """text with typos corrected that only a whole phrase can confirm. Returns (text, ['grownd->ground', ...]).

        Two kinds, both corrected only when a term or regex then matches across the corrected word AND at least one
        other word, never for one word alone:
        - one changed letter in a 6+ letter context word of a life-safety phrase ('a wire is on the grownd' ->
          wire_down), confirmed by a life-safety hazard only;
        - one dropped inner letter in a 5-letter pack word ('tap wter unsafe' -> tap water unsafe, 'no wter') or a
          doubled letter in a 4-letter one ('se fue el aguua'), confirmed by any hazard or claim type;
        - two swapped letters in a 4-letter word of a life-safety phrase ('live wrie'), confirmed by a life-safety
          hazard only.
        """
        changed = self._candidates(text)
        if not changed:
            return text, []
        pieces, spans, at, shift = [], [], 0, 0
        for s, e, word, _ in changed:
            pieces.append(text[at:s] + word)
            spans.append((s + shift, s + shift + len(word)))
            shift += len(word) - (e - s)
            at = e
        after = _blank("".join(pieces) + text[at:], calm)
        before = _blank(text, calm)
        keep = set()
        for cue, life in self.all_cues:
            old = {text[s:e] for s, e, _ in cue.hits(before)}
            for s, e, _ in cue.hits(after):
                if after[s:e] in old:
                    continue
                for k, ((cs, ce), (_, _, _, ls_only)) in enumerate(zip(spans, changed)):
                    if (life or not ls_only) and s <= cs and ce <= e and (e - s) > (ce - cs):
                        keep.add(k)
        if not keep:
            return text, []
        notes, out, at = [], [], 0
        for k, (s, e, word, _) in enumerate(changed):
            if k in keep:
                notes.append(f"{text[s:e]}->{word}")
                out.append(text[at:s] + word)
                at = e
        return "".join(out) + text[at:], notes

    def negated(self, text: str, start: int, end: int, inside: bool, extra: re.Pattern[str] | None = None) -> bool:
        """Does a negation govern the cue at text[start:end]? Looks a few words back within the clause, and just after."""
        if start and text[start - 1] == "#":
            return False
        left = _CLAUSE.split(text[max(0, start - 80) : start])[-1]
        joined = _AND.search(left)
        if joined is not None and _FINITE.search(text[start:end]):
            left = left[joined.end() :]
        middle = text[start:end] if inside else ""
        if self.neg_ignore is not None:
            left, middle = self.neg_ignore.sub(" ", left), self.neg_ignore.sub(" ", middle)
        before = left.split()
        reach = self.window * (2 if self.carry.intersection(before[-self.window :]) else 1)
        scope = " ".join(before[-reach:]) + " " + middle
        if self.neg_before is not None and self.neg_before.search(scope):
            return True
        if "n't" in scope or (extra is not None and extra.search(scope)):
            return True
        right = _SENTENCE.split(text[end : end + 40])[0]
        if self.neg_after is not None and self.neg_after.search(right):
            return True
        if self.neg_next is not None:
            stop = _STOP.search(text, end)
            if stop is not None:
                following = text[stop.end() : stop.end() + 80].lstrip(" .!?;:\"'-")
                found = self.neg_next.match(following)
                return bool(found and _DENIAL_END.match(following, found.end()))
        return False

    def best_hit(
        self, text: str, words: frozenset[str], cue: _Cue, extra: re.Pattern[str] | None = None, read: list[tuple[int, int]] | None = None,
    ) -> tuple[bool, str, int, int, bool] | None:
        """(negated, phrase, position, end, spans a gap) for a cue: negated only when every occurrence is; the first
        asserted one decides. read, when given, collects the (start, end) of every occurrence."""
        hits = sorted(cue.hits(text, words))
        if not hits:
            return None
        if read is not None:
            read.extend((s, e) for s, e, _ in hits)
        states = [self.negated(text, s, e, inside, extra) for s, e, inside in hits]
        s, e, inside = hits[states.index(False)] if not all(states) else hits[0]
        while e < len(text) and text[e].isdigit() and text[e - 1].isdigit():
            e += 1
        return all(states), text[s:e], s, e, inside

    def _split(self, word: str, text: str, ps: int, pe: int) -> bool:
        """A short person word that is a word split at the wrong place, not a person: 'ont he line' (the),
        'i twas' / 'i s3' / 'i snot real' (it was, is 3, is not), 'power line son elm' (lines on), 'b us stop'."""
        prev = _LAST_WORD.search(text, 0, ps)
        after = _NEXT_WORD.match(text, pe)
        p = prev.group(1) if prev is not None and prev.end() == ps else ""
        if p and len(p) == 1 and p not in "ai" or after is not None and not after.group(0).startswith(" "):
            return True
        if word == "he":
            return p.endswith("t") and (p not in self.known or len(p) == 1)
        if word == "i" and after is not None:
            n = after.group(1)
            return "i" + n[0] in ("is", "in", "it", "if") and (len(n) <= 2 or n[1:].isdigit() or n[1:] in _MOVED)
        if word == "son":
            return bool(p) and p not in _DETERMINERS and p + "s" in self.known
        return False

    def at_risk(
        self, text: str, read: list[tuple[int, int]], words: frozenset[str] | None = None, service: list[tuple[int, int]] | None = None,
    ) -> str | None:
        """Why a text the terms read as not life safety must stay unknown, or None when it may be written false.

        A word of at_risk.states anywhere in the text ('shivering', 'wheelchair', 'ventilater'), or a word of
        at_risk.people that no term explains. A person is explained when it is only a source ('my neighbor says'),
        an owner ('my mom's house') or said to be fine, or when what the text says about it is a service term
        (service: the spans of outage, restoration, etr, price, shutdown and all-clear terms): the words right after
        the person ('my mom has no power', 'my mom and dad have no power'), or, for a person that ends its clause
        or a possessive ('no power for my kids', 'at her house'), any service term in that clause. Damage terms
        never explain a person ('a pole fell on my dad'), and neither do terms elsewhere in the text ('no power
        since 6 my mom cant get up'). Returns the word, quoted.
        """
        for s, e, _ in self.risk_states.hits(text, words):
            return f"'{text[s:e]}'"
        if self.risk_people is None:
            return None
        people = sorted(self.risk_people.hits(text, words))
        if not people:
            return None
        service = read if service is None else service
        starts = {ps for ps, _, _ in people}
        cuts = [0] + [p for m in _RISK_CLAUSE.finditer(text) for p in (m.start(), m.end())] + [len(text)]

        def clause(at: int) -> tuple[int, int]:
            k = max(j for j in range(0, len(cuts), 2) if cuts[j] <= at)
            return cuts[k], cuts[k + 1] if k + 1 < len(cuts) else len(text)

        for ps, pe, _ in people:
            word = text[ps:pe]
            if self._split(word, text, ps, pe):
                continue
            pos = pe
            short = _CONTRACTION.match(text, pe)
            if short is not None and word in _PRONOUNS:
                pos = short.end()
            elif (short is not None and short.group(0) == "'s") or (self.risk_owned is not None and self.risk_owned.match(text, pe)):
                continue
            if self.risk_source is not None and self.risk_source.match(text, pos):
                continue
            if self.risk_before is not None and self.risk_before.search(text[max(0, ps - 40) : ps]):
                continue
            join = _RISK_JOIN.match(text, pos)
            if join is not None and join.end() in starts:
                continue
            if join is not None and join.group("self"):
                pos = join.end()
            if self.risk_calm is not None and self.risk_calm.match(text, pos):
                continue
            pos = _RISK_FILL.match(text, pos).end()
            if pos in starts:
                continue
            if any(s <= pos < e for s, e in service):
                continue
            start, end = clause(ps)
            if not text[pos:end].strip(" '\"") and _RISK_BARE.fullmatch(text, start, ps):
                start, end = _sentence(text, ps)
            if (word in self.risk_owners or not text[pos:end].strip(" '\"")) and any(s < end and start < e for s, e in service):
                continue
            return f"'{word}'"
        return None


def _generic(spec: Any) -> bool:
    return isinstance(spec, dict) and spec.get("generic") is True


def _default_blob() -> str:
    return json.dumps(pack("lexicon", "default"), sort_keys=True, default=str)


def _is_default_pack(ref: Any, lex: dict[str, Any]) -> bool:
    """True for the default pack itself (by name, or a copy of its content): it has nothing to extend."""
    if ref is None or (isinstance(ref, str) and ref.strip() in ("", "default")):
        return True
    try:
        return json.dumps(lex, sort_keys=True, default=str) == _default_blob()
    except (TypeError, ValueError):
        return False


def _lexicon(ref: Any, depth: int = 0) -> dict[str, Any]:
    """The pack with its 'extends' chain merged: the child's top-level sections replace the parent's.

    One exception keeps domain packs safe: when the child brings its own 'hazards', the parent's generic
    life-safety hazards ("generic": true: entrapment, injury, fire, ...) that the child does not name are
    appended after the child's own (the child wins a name clash), unless the merged pack sets
    "inherit_generic_hazards": false. Their names are kept under '_inherited'.

    A pack that does not say "extends" at all (an inline object or a file other than the default pack) extends
    'default': it keeps the languages, negation and generic life-safety hazards it does not replace, so a
    Spanish report it matches is not read as English. "extends": null (or "" / false) makes it stand alone.
    """
    lex = copy.deepcopy(pack("lexicon", ref))
    if "extends" not in lex and not _is_default_pack(ref, lex):
        lex["extends"] = "default"
    parent = lex.get("extends")
    if parent and depth < 3:
        base = _lexicon(parent, depth + 1)
        child = {k: v for k, v in lex.items() if k not in ("extends", "_inherited")}
        merged = {**base, **child}
        inherited = list(base.get("_inherited") or [])
        own, theirs = child.get("hazards"), base.get("hazards")
        if isinstance(own, dict):
            inherited = []
            if isinstance(theirs, dict):
                extra = {k: v for k, v in theirs.items() if not str(k).startswith("_") and _generic(v) and k not in own}
                if extra:
                    merged["hazards"] = {**own, **extra}
                    inherited = list(extra)
        merged["_inherited"] = inherited
        lex = merged
    if lex.get("inherit_generic_hazards") is False and lex.get("_inherited") and isinstance(lex.get("hazards"), dict):
        drop = set(lex["_inherited"])
        lex["hazards"] = {k: v for k, v in lex["hazards"].items() if k not in drop}
        lex["_inherited"] = []
    return lex


@functools.lru_cache(maxsize=8)
def _compile(blob: str) -> _Lex:
    try:
        lex = _Lex(json.loads(blob))
        lex.blob = blob
        return lex
    except ToolFail:
        raise
    except (TypeError, ValueError, AttributeError, KeyError) as exc:
        raise ToolFail(
            f"lexicon pack is malformed: {type(exc).__name__}: {exc}",
            hint="Compare the section with ponder/packs/lexicon.default.json: weights and limits are numbers, term lists are lists of strings.",
        ) from exc


def lexicon_for(ref: Any) -> _Lex:
    """The compiled lexicon for a pack reference: a name, a path, an inline object, or that object as a JSON string."""
    if isinstance(ref, str) and ref.strip()[:1] == "{":
        try:
            ref = json.loads(ref)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"lexicon looks like JSON but does not parse: {exc}", hint="Pass a pack name such as 'water', a path to a .json file, or an object.") from exc
    return _compile(json.dumps(_lexicon(ref), default=str))


def lexicon_name(ref: Any) -> str:
    """How a lexicon reference is recorded on a handle: 'default', the pack name or path, or 'inline' for an object."""
    if ref is None or isinstance(ref, dict):
        return "default" if ref is None else "inline"
    text = str(ref).strip()
    if not text or text == "default":
        return "default"
    return "inline" if text[:1] == "{" else text


def hazard_families(lexicon: Any = None) -> dict[str, str]:
    """hazard -> family: schema.HAZARD_FAMILIES overlaid with the 'family' keys of the lexicon's hazards."""
    out = dict(schema.HAZARD_FAMILIES)
    for hz in lexicon_for(lexicon).hazards:
        if hz["family"]:
            out[hz["name"]] = hz["family"]
    return out


_UNIT_S = {"m": 60.0, "h": 3600.0, "d": 86400.0, "w": 604800.0, "s": 604800.0}
_QTY_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "half an": 0.5, "half a": 0.5, "a couple of": 2, "un": 1, "una": 1, "dos": 2, "tres": 3, "cuatro": 4,
    "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10, "media": 0.5,
}
_QTY = r"(?:\d+(?:\.\d+)?|half an?|a couple of|an?|one|two|three|four|five|six|seven|eight|nine|ten|una?|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|media)"
_UNIT = r"(?:minutes?|mins?|minutos?|hours?|hrs?|h|horas?|days?|dias?|weeks?|semanas?)"
_WEEKDAY = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3, "friday": 4, "saturday": 5, "sunday": 6,
    "lunes": 0, "martes": 1, "miercoles": 2, "jueves": 3, "viernes": 4, "sabado": 5, "domingo": 6,
}
_DAY = {
    "today": 0, "tonight": 0, "this morning": 0, "this afternoon": 0, "this evening": 0, "tomorrow": 1, "yesterday": -1,
    "last night": -1, "hoy": 0, "esta noche": 0, "esta tarde": 0, "esta manana": 0, "manana": 1, "ayer": -1, "anoche": -1,
}
_TIME = re.compile(
    r"(?P<iso>\b\d{4}-\d{2}-\d{2}(?:[t ]\d{2}:\d{2}(?::\d{2})?z?)?(?![\w-]))"
    rf"|(?P<fut>\b(?:in|within|en|dentro de)\s+(?:the next\s+|about\s+|unos\s+|unas\s+)?{_QTY}\s*{_UNIT}\b)"
    rf"|(?P<past>\b{_QTY}\s*{_UNIT}\s+ago\b|\bhace\s+(?:unos\s+|unas\s+)?{_QTY}\s*{_UNIT}\b)"
    r"|(?P<clock>\b\d{1,2}(?::[0-5]\d)?\s*(?:a\.m\.|p\.m\.|am\b|pm\b)|\b\d{1,2}(?::[0-5]\d)?\s+de la (?:manana|tarde|noche)\b"
    r"|\b(?:[01]?\d|2[0-3]):[0-5]\d\b|\b(?:noon|midnight|mediodia|medianoche)\b)"
    r"|(?P<skip>\b(?:por|en|de) la (?:manana|tarde|noche)\b)"
    rf"|(?P<day>\b(?:{'|'.join(sorted(_DAY, key=len, reverse=True))})\b)"
    rf"|(?P<wd>\b(?:(?:last|next|proximo|pasado)\s+)?(?:{'|'.join(_WEEKDAY)})\b)"
)
_PARTS = re.compile(rf"({_QTY})\s*({_UNIT})")
_DEADLINE = re.compile(r"\b(?:by|until|till|before|antes de(?: las?)?|hasta(?: las?)?|para las?)\s*$")
_SINCE = re.compile(r"\b(?:since|desde(?: las?| el)?)\s*$")
_GLUE = re.compile(r"^[\s,]*(?:(?:at|by|around|a las?|a eso de las?|en la|on)\s*)?$")
REL, CAL, ABS = 0, 1, 2
MAX_SPAN_S = 5 * 366 * 86400.0


def _clock(phrase: str) -> float:
    """Seconds after local midnight for '6pm', '18:30', '6 de la tarde', 'noon'."""
    if phrase in ("noon", "mediodia"):
        return 12 * 3600.0
    if phrase in ("midnight", "medianoche"):
        return 0.0
    m = re.match(r"(\d{1,2})(?::(\d{2}))?", phrase)
    hour, minute = int(m.group(1)), int(m.group(2) or 0)
    late = bool(re.search(r"p\.?m|tarde|noche", phrase))
    early = bool(re.search(r"a\.?m|manana", phrase))
    if late and hour < 12:
        hour += 12
    if hour == 12 and (early or "noche" in phrase):
        hour = 0
    return float((hour % 24) * 3600 + minute * 60)


def _time_items(text: str) -> list[dict[str, Any]]:
    """Time expressions in one text, in reading order, with what is needed to resolve each (CPU regex work)."""
    found: list[dict[str, Any]] = []
    for m in _TIME.finditer(text):
        kind, phrase = m.lastgroup, m.group(0)
        item: dict[str, Any] = {"phrase": phrase, "span": m.span(), "kind": CAL, "delta": 0.0, "tod": np.nan, "shift": 0.0, "wd": np.nan, "dir": 0.0, "abs": np.nan, "roll": False}
        item["since"] = kind in ("clock", "day", "wd") and bool(_SINCE.search(text[max(0, m.start() - 16) : m.start()]))
        if kind == "skip":
            item["kind"] = None
        elif kind == "iso":
            try:
                stamp = pd.Timestamp(phrase.replace(" ", "t").upper())
            except ValueError:
                continue
            item.update(kind=ABS, abs=float(stamp.timestamp()), dated=len(phrase) <= 10, utc=phrase.endswith("z"))
        elif kind in ("fut", "past"):
            qty, unit = _PARTS.search(phrase).groups()
            amount = float(_QTY_WORDS[qty]) if qty in _QTY_WORDS else float(qty)
            delta = (1 if kind == "fut" else -1) * amount * _UNIT_S[unit[0]]
            item.update(kind=REL, delta=delta if abs(delta) <= MAX_SPAN_S else np.nan)
        elif kind == "clock":
            item.update(tod=_clock(phrase), roll=bool(_DEADLINE.search(text[max(0, m.start() - 16) : m.start()])))
        elif kind == "day":
            item["shift"] = float(_DAY[phrase])
        else:
            words = phrase.split()
            item.update(wd=float(_WEEKDAY[words[-1]]), dir={"last": -1.0, "pasado": -1.0, "next": 1.0, "proximo": 1.0}.get(words[0], 0.0))
        found.append(item)
    out: list[dict[str, Any]] = []
    for item in found:
        prev = out[-1] if out else None
        if prev is not None and item["kind"] == CAL and prev["kind"] == CAL and _GLUE.match(text[prev["span"][1] : item["span"][0]]):
            clock, day = (item, prev) if np.isnan(prev["tod"]) else (prev, item)
            if not np.isnan(clock["tod"]) and np.isnan(day["tod"]):
                prev.update(tod=clock["tod"], shift=day["shift"], wd=day["wd"], dir=day["dir"], roll=False, phrase=text[prev["span"][0] : item["span"][1]], span=(prev["span"][0], item["span"][1]))
                continue
        out.append(item)
    return out[:MAX_LIST]


def _resolve_times(items: list[dict[str, Any]], rows: list[int], record_s: np.ndarray | None, offset_s: float) -> tuple[list[str], int]:
    """One string per time expression: an ISO time or date when it can be resolved, else the phrase as written.

    The arithmetic (record time + duration, local calendar day + clock time, next weekday) runs on the compute device.
    """
    if not items:
        return [], 0
    col = lambda key: device.tensor(np.array([float(it[key]) for it in items], dtype=np.float64))  # noqa: E731
    kind = device.tensor(np.array([-1 if it["kind"] is None else it["kind"] for it in items]), dtype=None)
    base = device.tensor(record_s[rows] if record_s is not None else np.full(len(items), np.nan))
    delta, tod, shift, wd, direction, absolute = (col(k) for k in ("delta", "tod", "shift", "wd", "dir", "abs"))
    roll = device.tensor(np.array([bool(it["roll"]) for it in items]), dtype=None)
    since = device.tensor(np.array([bool(it.get("since")) for it in items]), dtype=None)
    local_day = torch.floor((base + offset_s) / 86400.0)
    today = torch.remainder(local_day + 3.0, 7.0)
    ahead = torch.remainder(wd - today, 7.0)
    back = -torch.remainder(today - wd, 7.0)
    coming = torch.where((direction > 0) & (ahead == 0), torch.full_like(ahead, 7.0), ahead)
    coming = torch.where(since & (direction == 0), back, coming)
    weekday_shift = torch.where(direction < 0, torch.where(back == 0, torch.full_like(back, -7.0), back), coming)
    day = (local_day + torch.where(torch.isnan(wd), shift, weekday_shift)) * 86400.0
    clock = day + torch.nan_to_num(tod, nan=0.0) - offset_s
    clock = torch.where(roll & (clock < base), clock + 86400.0, clock)
    bare = torch.isnan(wd) & (shift == 0)
    clock = torch.where(since & bare & (clock > base), clock - 86400.0, clock)
    utc = device.tensor(np.array([bool(it.get("utc")) for it in items]), dtype=None)
    stated = torch.where(utc, absolute, absolute - offset_s)
    when = torch.where(kind == REL, base + delta, torch.where(kind == ABS, stated, clock))
    dated = torch.where(kind == ABS, absolute, day)
    when, dated = device.numpy(when), device.numpy(dated)

    stamp = pd.to_datetime(np.where(np.isfinite(when), np.round(when), 0.0), unit="s", utc=True).strftime("%Y-%m-%dT%H:%M:%SZ")
    date = pd.to_datetime(np.where(np.isfinite(dated), dated, 0.0), unit="s", utc=True).strftime("%Y-%m-%d")
    out, local = [], 0
    for i, it in enumerate(items):
        date_only = it.get("dated") if it["kind"] == ABS else (it["kind"] == CAL and np.isnan(it["tod"]))
        if date_only and np.isfinite(dated[i]):
            out.append(str(date[i]))
        elif not date_only and np.isfinite(when[i]):
            out.append(str(stamp[i]))
        else:
            out.append(it["phrase"])
            continue
        local += int(it["kind"] == CAL or (it["kind"] == ABS and not it.get("utc") and not it.get("dated")))
    return out, local


def gazetteer(ref: Any) -> tuple[dict[str, list[Any]], int, dict[str, str]]:
    """name tokens -> [name as registered, asset id or None when the name is ambiguous]; longest name in tokens; columns used."""
    table = resolve(ref, what="gazetteer")
    lower = {str(c).lower(): str(c) for c in table.columns}
    name_col = next((lower[n] for n in ("name", "facility_name", "asset_name", "place", "place_name", "label") if n in lower), None)
    if name_col is None:
        raise ToolFail("gazetteer has no name column", hint=f"It needs a 'name' column and ideally 'asset_id'. Columns: {list(map(str, table.columns))[:30]}")
    found = roles(table)
    id_col = lower.get("asset_id") or found.entity or found.id
    ids = column_texts(table, id_col) if id_col else [""] * len(table)
    index: dict[str, list[Any]] = {}
    for name, asset in zip(column_texts(table, name_col), ids):
        key = " ".join(_TOKEN.findall(_norm(name)))
        if len(key) < 4:
            continue
        if key in index:
            if index[key][1] != (asset or None):
                index[key][1] = None
        else:
            index[key] = [name.strip(), asset or None]
    if not index:
        raise ToolFail(f"gazetteer column '{name_col}' has no usable names", hint="Names need at least 4 characters.")
    used = {"name": name_col, **({"asset_id": id_col} if id_col else {})}
    return index, max(len(k.split()) for k in index), used


def _places(text: str, index: dict[str, list[Any]], longest: int) -> tuple[list[str], list[str]]:
    tokens = _TOKEN.findall(text)
    names: list[str] = []
    assets: list[str] = []
    i = 0
    while i < len(tokens):
        for size in range(min(longest, len(tokens) - i), 0, -1):
            hit = index.get(" ".join(tokens[i : i + size]))
            if hit is not None:
                if hit[0] not in names:
                    names.append(hit[0])
                    if hit[1]:
                        assets.append(str(hit[1]))
                i += size - 1
                break
        i += 1
    return names, assets


def _dedupe(items: list[str]) -> list[str]:
    return list(dict.fromkeys(items))[:MAX_LIST]


def languages(norm: list[str], lex: _Lex) -> tuple[list[str], list[str]]:
    """Language of each normalised text: (what sig_lang reports, what was detected).

    Detected is the language whose marker words occur most, provided there are enough of them to mean something
    (one stray 'in' does not make a German sentence English), '' when none is recognised, and 'other-script'
    when most letters are not Latin. Enough is min_hits marker words; or one in a short text; or, when no other
    language has any marker at all, min_hits_alone of them with at least one of 3 or more letters (a long English
    report holding only 'home'). 0 turns that last rule off. sig_lang keeps only the languages the pack reports; the rest is 'other',
    except a text in Latin letters with no marker word at all ('ok', 'zxq blorp'), which is reported 'unknown'.
    """
    names = [k for k, _ in lex.langs]
    table = np.zeros((len(norm), max(1, len(names)) + 2))
    unread = np.zeros(len(norm), dtype=bool)
    alone = np.zeros(len(norm), dtype=bool)
    for i, text in enumerate(norm):
        words = _WORD.findall(text)
        long_hit = []
        for j, (_, markers) in enumerate(lex.langs):
            hits = [w for w in words if w in markers]
            table[i, j] = len(hits)
            long_hit.append(any(len(w) >= 3 for w in hits))
        if lex.lang_alone and names:
            with_hits = [j for j in range(len(names)) if table[i, j] > 0]
            alone[i] = len(with_hits) == 1 and table[i, with_hits[0]] >= lex.lang_alone and long_hit[with_hits[0]]
        letters = [ch for ch in text if ch.isalpha()]
        table[i, -2] = len(words)
        table[i, -1] = float(2 * sum(ch > "ɏ" for ch in letters) > len(letters))
        unread[i] = bool(letters) and not table[i, -1] and not table[i, : len(names)].any()
    counts = device.tensor(table)
    marks, n_words, other_script = counts[:, :-2], counts[:, -2], counts[:, -1] > 0
    tie_break = torch.arange(marks.shape[1], device=marks.device, dtype=marks.dtype) * 1e-6
    top_hits, choice = torch.max(marks - tie_break, dim=1)
    enough = (top_hits > lex.lang_min_hits - 0.5) | ((top_hits > 0.5) & (n_words <= lex.lang_short)) | device.tensor(alone, dtype=None)
    choice = device.numpy(torch.where(enough & ~other_script, choice, torch.full_like(choice, -1)))
    found = [names[int(c)] if c >= 0 and names else "" for c in choice]
    reported = [d if d in lex.lang_report else ("unknown" if u else "other") for d, u in zip(found, unread)]
    return reported, ["other-script" if flag else d for d, flag in zip(found, device.numpy(other_script))]


@dataclass
class _Row:
    """Everything pass 1 finds in one text. Rows are shared by identical texts: copy the lists before writing."""

    plain: str
    hazard: str
    claim: str
    life: bool
    cue: bool
    public_health: bool
    needs_ok: tuple[str, ...]
    negated: bool
    evid: str
    assets: list[str]
    places: list[str]
    numbers: list[str]
    why: list[str]
    seen: bool
    kept: int
    side: tuple[int, str | None, dict[str, bool], bool]
    urgency: np.ndarray
    doubt: np.ndarray
    times: list[dict[str, Any]]
    risk: str | None = None
    embed: str | None = None


def _blank(text: str, patterns: Sequence[re.Pattern[str]]) -> str:
    """text with every match of patterns replaced by spaces (positions unchanged)."""
    for rx in patterns:
        text = rx.sub(lambda m: " " * (m.end() - m.start()), text)
    return text


def _danger(text: str) -> bool:
    """core.safety's danger words (the reading every tool shares) for one normalised text."""
    if not text.strip():
        return False
    one = getattr(safety, "_cue", None)
    if one is not None:
        return bool(one(text))
    return bool(safety.text_cue([text])[0])


def _leans_english(plain: list[str], detected: list[str], lex: _Lex) -> list[bool]:
    """Per distinct text: no language was recognised (detected ''), yet the few marker words it has are English
    only ('Checked TX01-03: transformer failed, oil on ground'). Such a text is read as English; one with no marker
    word at all, or with a marker of another language ('no sale agua de ninguna llave'), is not."""
    markers = dict(lex.langs)
    if "en" not in markers:
        return [False] * len(plain)
    others = [m for k, m in lex.langs if k != "en"]
    out = []
    for text, found in zip(plain, detected):
        if found != "":
            out.append(False)
            continue
        words = set(_WORD.findall(text))
        out.append(bool(words & markers["en"]) and not any(words & m for m in others))
    return out


def _sentence_of(text: str, position: int) -> int:
    """Index of the _SENTENCE segment holding text[position]."""
    return len(_SENTENCE.findall(text[:position]))


def _read_one(raw_text: Any, is_repost: bool, lex: _Lex, gazetteer: tuple[dict[str, list[Any]], int] | None) -> _Row:
    """Pass 1 for one text: a pure function of the text, whether it is a repost, the lexicon and the gazetteer."""
    plain = _norm(raw_text)
    text, typo_notes = lex.confirm(lex.fix(plain), lex.not_danger)
    why: list[str] = []
    found = []
    vocab = frozenset(_FIRST.findall(text))
    calm = _blank(text, lex.not_danger) if lex.not_danger else text
    read: list[tuple[int, int]] = []
    service: list[tuple[int, int]] = []
    for pos, hz in enumerate(lex.hazards):
        hit = lex.best_hit(calm, vocab, hz["cue"], read=service if hz["claim"] not in _NOT_SERVICE else read)
        if hit is not None:
            found.append((hit[0], not hz["ls"], hit[2] if hz["ls"] else pos, hz, hit[1], hit[2], hit[3]))
    found.sort(key=lambda f: f[:3])
    top = found[0] if found else None
    by_term = any(f[3]["ls"] for f in found)
    by_cue = not by_term and (_danger(_blank(plain, lex.cue_skip)) or (text != plain and _danger(_blank(text, lex.cue_skip))))
    life = by_term or by_cue
    public_health = any(f[3]["ph"] for f in found)

    cands = []
    cues = {f[3]["name"]: f[0] for f in found}
    where: dict[str, tuple[str, int, int, bool]] = {}
    if top is not None:
        cands.append((top[0], not (top[3]["ls"] and not top[0]), lex.rank[top[3]["claim"]], top[3]["claim"], top[0], None, False, top[3]["name"]))
    unflipped = []
    for ct in lex.claims:
        hit = lex.best_hit(text, vocab, ct["cue"], ct["not_yet"], read=service if ct["name"] not in _NOT_SERVICE else read)
        if hit is None:
            continue
        cues["type:" + ct["name"]] = hit[0]
        where["type:" + ct["name"]] = (hit[1], hit[2], hit[3], hit[4])
        if hit[0] and ct["flip"]:
            cands.append((False, True, lex.rank[ct["flip"]], ct["flip"], True, hit[1], True, "type:" + ct["name"]))
        else:
            cands.append((hit[0], True, lex.rank[ct["name"]], ct["name"], hit[0], hit[1], False, "type:" + ct["name"]))
            if hit[0]:
                unflipped.append((hit[2], hit[3]))
    for f in found:
        if f[0] and f[3]["flip"] and not any(s < f[6] and f[5] < e for s, e in unflipped):
            cands.append((False, True, lex.rank[f[3]["flip"]], f[3]["flip"], True, f[4], True, f[3]["name"]))
    cands.sort(key=lambda c: c[:3])
    claim = cands[0] if cands else None

    cleared = None
    lifted = cues.get("type:restored") is False
    if top is not None and top[0] and top[3]["cleared"] and cues.get("type:restored") is True and where["type:restored"][2] > top[6]:
        _, s, e, gap = where["type:restored"]
        not_yet = next((c["not_yet"] for c in lex.claims if c["name"] == "restored"), None)
        lifted = not lex.negated(" " * top[5] + text[top[5] :], s, e, gap, not_yet)
    if top is not None and top[3]["cleared"] and lifted and cues.get("type:etr") is not False:
        phrase, at = where["type:restored"][:2]
        stop = _STOP.search(text, at)
        if (not top[0] or at > top[5]) and _sentence_of(text, at) == _sentence_of(text, top[5]) and not (stop is not None and stop.group(0) == "?"):
            cleared = top[3]["cleared"]
            claim = (False, True, lex.rank[cleared], cleared, False, phrase, False, "type:restored")

    alone = lex.neg_alone.search(text) if (top is None and claim is None and lex.neg_alone is not None) else None
    clear_hits = lex.all_clear.hits(text, vocab)
    service.extend((s, e) for s, e, _ in clear_hits)
    normal = any(not lex.negated(text, s, e, gap) for s, e, gap in clear_hits)
    if cleared is not None:
        side, normal = -1, True
    elif top is not None and not top[0]:
        side = 1
    elif claim is not None and (claim[0] or claim[3] == "restored"):
        side = -1
    elif claim is not None and claim[3] in PROBLEM_TYPES:
        side = 1
    else:
        side = -1 if (normal or alone is not None) else 0
    normal = normal or (claim is not None and claim[3] == "restored" and not claim[0])
    side_row = (side, top[3]["name"] if top is not None else (claim[7] if claim is not None else None), cues, normal)

    hazard = "none"
    if top is not None and (cleared is not None or not (top[0] and claim is not None and not claim[0])):
        hazard = top[3]["name"]
        why.append(f"hazard:{'not ' if top[0] else ''}'{top[4]}'")
    if claim is not None and claim[5] is not None:
        tail = f" -> {claim[3]} ({hazard} cleared)" if cleared is not None else (f" -> {claim[3]}" if claim[6] else "")
        why.append(f"claim:{'not ' if claim[4] else ''}'{claim[5]}'" + tail)
    shown = top[3]["name"] if hazard != "none" else None
    spare = next((f for f in found if f[3]["ls"] and f[3]["name"] != shown), None)
    if spare is not None:
        why.append(f"life-safety:{'not ' if spare[0] else ''}'{spare[4]}'")
    kept = 0
    if by_term and all(f[0] for f in found if f[3]["ls"]):
        kept = 1
        why.append("flag kept")
    if alone is not None:
        why.append(f"denial:'{alone.group(0)}'")
    if by_cue:
        why.append("life-safety cue")
    if typo_notes:
        why.append("typo:" + ",".join(typo_notes))
    needs_ok = tuple(h["name"] for h in lex.needy if h["needs"].search(text))

    evid = "repost" if is_repost else next((k for k, cue in lex.evid if cue.count(text, vocab)), "unknown")
    spans = sorted(m.span() for rx in lex.assets for m in rx.finditer(plain) if any(ch.isdigit() for ch in m.group(0)))
    assets = [plain[s:e].upper().strip("-") for s, e in spans]
    places: list[str] = []
    if gazetteer is not None:
        places, resolved = _places(plain, *gazetteer)
        assets += resolved
    items = [it for it in _time_items(plain) if it["kind"] is not None]
    masked = plain
    for s, e in spans + [it["span"] for it in items]:
        masked = masked[:s] + " " * (e - s) + masked[e:]

    urgency = np.zeros(len(lex.levels) + 3)
    for j, (_, cue) in enumerate(lex.levels):
        urgency[j] = cue.count(text, vocab)
    letters = [ch for ch in str(raw_text) if ch.isalpha()]
    urgency[-3] = float(life)
    urgency[-2] = text.count("!")
    urgency[-1] = float(len(letters) >= 8 and sum(ch.isupper() for ch in letters) / len(letters) > 0.6)
    doubt = np.zeros(2)
    doubt[0] = lex.hedges.count(text, vocab) + (1 if lex.question and "?" in text else 0)
    doubt[1] = sum(not lex.negated(text, s, e, inside) for s, e, inside in lex.boosters.hits(text, vocab))
    risk = None if life else lex.at_risk(calm, read + service, vocab, service)
    loose = lex.loosened(text)
    embed = loose if loose != plain else None

    return _Row(
        plain=plain, hazard=hazard, claim=claim[3] if claim else "other", life=life, cue=by_cue, public_health=public_health,
        needs_ok=needs_ok, negated=bool(claim[4]) if claim else alone is not None,
        evid=evid, assets=_dedupe(assets), places=places[:MAX_LIST],
        numbers=[x.rstrip(",") for x in coretext.numbers(masked)][:MAX_LIST], why=why, seen=top is not None, kept=kept,
        side=side_row, urgency=urgency, doubt=doubt, times=items, risk=risk, embed=embed,
    )


POOL_AT = 5_000
CHUNK = 2_000
_POOL: tuple[tuple[Any, ...], ProcessPoolExecutor] | None = None
_W: tuple[_Lex, Any] | None = None
_POOL_LOCK = threading.RLock()


def _workers() -> int:
    """PONDER_WORKERS (default min(8, cpu_count // 4), never more than cpu_count); 1 or less switches the pool off."""
    cores = os.cpu_count() or 1
    default = min(8, cores // 4)
    try:
        return min(int(os.environ.get("PONDER_WORKERS", default)), cores)
    except ValueError:
        return default


def _pool_init(blob: str, gazetteer: Any) -> None:
    """Worker start: stdout is the MCP channel, so point it at stderr before anything can print; compile the lexicon."""
    global _W
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    _W = (_compile(blob), gazetteer)


def _pool_chunk(keys: list[tuple[Any, bool]]) -> list[_Row]:
    lex, gaz = _W  # type: ignore[misc]
    return [_read_one(t, r, lex, gaz) for t, r in keys]


def shutdown_pool() -> None:
    """Stop the worker processes (registered atexit; safe to call any time)."""
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            return
        _, executor = _POOL
        _POOL = None
    executor.shutdown(wait=True, cancel_futures=True)


def _executor(lex: _Lex, gazetteer: Any, workers: int) -> ProcessPoolExecutor:
    global _POOL
    key = (hashlib.blake2b(lex.blob.encode("utf-8"), digest_size=16).hexdigest(),
           hashlib.blake2b(pickle.dumps(gazetteer), digest_size=16).hexdigest(), workers)
    with _POOL_LOCK:
        if _POOL is not None and _POOL[0] == key:
            return _POOL[1]
        shutdown_pool()
        executor = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"),
                                       initializer=_pool_init, initargs=(lex.blob, gazetteer))
        if not getattr(_executor, "registered", False):
            atexit.register(shutdown_pool)
            _executor.registered = True  # type: ignore[attr-defined]
        _POOL = (key, executor)
        return executor


def _read_many(keys: list[tuple[Any, bool]], lex: _Lex, gazetteer: Any) -> list[_Row]:
    """_read_one for every distinct (text, is_repost), in input order; identical output with or without the pool."""
    workers = _workers()
    if len(keys) > POOL_AT and workers > 1 and getattr(lex, "blob", None):
        try:
            executor = _executor(lex, gazetteer, workers)
            futures = [executor.submit(_pool_chunk, keys[s : s + CHUNK]) for s in range(0, len(keys), CHUNK)]
            out: list[_Row] = []
            for future in futures:
                out.extend(future.result())
            return out
        except Exception as exc:
            log.warning("lexicon worker pool failed (%s: %s); reading texts in this process", type(exc).__name__, exc)
            try:
                shutdown_pool()
            except Exception:  # noqa: BLE001
                pass
    return [_read_one(t, r, lex, gazetteer) for t, r in keys]


def _key(value: Any, is_repost: bool) -> tuple[str | None, bool]:
    """What pass 1 depends on: the text as str() spells it (None stays None: no text), and the repost flag.

    Keyed by the string, not the value: 1, 1.0 and True are equal as dict keys but read as '1', '1.0' and 'true'.
    A missing cell (None, NaN, pd.NA, NaT) has no text: it is not read as the word 'nan'.
    """
    missing = value is None or value is pd.NA or value is pd.NaT or (isinstance(value, (float, np.floating)) and value != value)
    return (None if missing else str(value), bool(is_repost))


def extract(
    raw: list[str],
    lex: _Lex,
    *,
    record_s: np.ndarray | None = None,
    repost: np.ndarray | None = None,
    gazetteer: tuple[dict[str, list[Any]], int] | None = None,
    classify: bool = True,
) -> tuple[dict[str, list[Any]], dict[str, Any]]:
    """Signals for every text: (cols, meta). cols holds one list per name in COLUMNS, aligned with raw.

    Identical texts (with the same repost flag) are read once; every row still gets its own lists.
    meta: classified, kept, warnings, local_times, sides (side, topic, cues, normal per row), detected (language
    found per row), has_text, backend / english_only when the embedding ran.
    """
    n = len(raw)
    index: dict[tuple[Any, bool], int] = {}
    keys: list[tuple[Any, bool]] = []
    inv = np.empty(n, dtype=np.int64)
    for i, value in enumerate(raw):
        k = _key(value, bool(repost[i]) if repost is not None else False)
        j = index.get(k)
        if j is None:
            j = index[k] = len(keys)
            keys.append(k)
        inv[i] = j
    rows = _read_many(keys, lex, gazetteer)

    cols: dict[str, list[Any]] = {c: [None] * n for c in COLUMNS}
    hazard_seen = np.zeros(n, dtype=bool)
    kept = 0
    sides: list[tuple[int, str | None, dict[str, bool], bool]] = [(0, None, {}, False)] * n
    time_items: list[dict[str, Any]] = []
    time_rows: list[int] = []
    width = len(lex.levels) + 3
    urgency = np.stack([r.urgency for r in rows])[inv] if rows else np.zeros((0, width))
    doubt = np.stack([r.doubt for r in rows])[inv] if rows else np.zeros((0, 2))
    for i in range(n):
        r = rows[inv[i]]
        hazard_seen[i] = r.seen
        kept += r.kept
        side, topic, cues, normal = r.side
        sides[i] = (side, topic, dict(cues), normal)
        for item in r.times:
            time_items.append(item)
            time_rows.append(i)
        cols["sig_hazard"][i] = r.hazard
        cols["sig_claim_type"][i] = r.claim
        cols["sig_life_safety"][i] = r.life
        cols["sig_public_health"][i] = r.public_health
        cols["sig_negated"][i] = r.negated
        cols["sig_evidentiality"][i] = r.evid
        cols["sig_asset_ids"][i] = list(r.assets)
        cols["sig_places"][i] = list(r.places)
        cols["sig_numbers"][i] = list(r.numbers)
        cols["sig_times"][i] = []
        cols["sig_why"][i] = list(r.why)

    meta: dict[str, Any] = {"classified": 0, "kept": kept, "warnings": [], "local_times": 0, "sides": sides}
    has_text = np.array([bool(rows[j].plain) for j in inv], dtype=bool)

    reported, detected = languages([r.plain for r in rows], lex)
    cols["sig_lang"] = [reported[j] for j in inv]
    meta["detected"] = [detected[j] for j in inv]

    described = [h for h in lex.hazards if h["describe"]]
    todo = [i for i in range(n) if has_text[i] and (not cols["sig_life_safety"][i] or rows[inv[i]].cue)]
    by_embedding: set[int] = set()
    if classify and described and todo:
        _, backend = models.embed([])
        meta["backend"] = backend
        if "-en" in backend:
            todo = [i for i in todo if meta["detected"][i] in ("en", "")]
            meta["english_only"] = True
        if backend == "hash-ngram":
            meta["warnings"].append(f"embedding model unavailable: classify skipped ({models.unavailable_hint('embed')})")
        elif todo:
            read_as = {i: str(raw[i]) for i in todo}
            alt = {i: rows[inv[i]].embed for i in todo if rows[inv[i]].embed}
            unique = list(dict.fromkeys([read_as[i] for i in todo] + list(alt.values())))
            vectors, _ = models.embed(unique)
            anchors, _ = models.embed([h["describe"] for h in described])
            scores, top = sim.topk(vectors, anchors, 2)
            best = device.tensor(scores[:, 0])
            runner = device.tensor(scores[:, 1]) if scores.shape[1] > 1 else torch.full_like(best, -1.0)
            accept = device.numpy((best >= lex.min_sim) & (best - runner >= lex.min_margin))
            strong = device.numpy(best >= lex.min_sim_over_term)
            where = {t: j for j, t in enumerate(unique)}
            for i in todo:
                options = [where[read_as[i]]] + ([where[alt[i]]] if i in alt else [])
                taken = [j for j in options if accept[j]]
                if not taken:
                    continue
                j = next((j for j in taken if described[int(top[j, 0])]["ls"]), taken[0])
                hz = described[int(top[j, 0])]
                if not hz["ls"] and (hazard_seen[i] or cols["sig_claim_type"][i] in lex.skip_types):
                    continue
                if hz["needs"] is not None and hz["name"] not in rows[inv[i]].needs_ok:
                    continue
                if hz["ls"] and hazard_seen[i] and not strong[j]:
                    continue
                if not hz["ls"] and cols["sig_hazard"][i] == "none" and cols["sig_claim_type"][i] == "other":
                    by_embedding.add(i)
                cols["sig_hazard"][i] = hz["name"]
                cols["sig_why"][i].append(f"hazard~embedding {float(scores[j, 0]):.2f}")
                if hz["ph"]:
                    cols["sig_public_health"][i] = True
                if hz["ls"]:
                    cols["sig_life_safety"][i] = True
                    cols["sig_claim_type"][i], cols["sig_negated"][i] = hz["claim"], False
                    urgency[i, -3] = 1.0
                elif cols["sig_claim_type"][i] == "other":
                    cols["sig_claim_type"][i] = hz["claim"]
                meta["classified"] += 1

    unknown = life_cue = 0
    skip = lex.skip_types
    english = _leans_english([r.plain for r in rows], detected, lex)
    for i in range(n):
        if cols["sig_life_safety"][i] is True:
            life_cue += int(rows[inv[i]].cue)
            continue
        if not has_text[i]:
            cols["sig_life_safety"][i] = None
            continue
        lang = meta["detected"][i]
        risk = rows[inv[i]].risk
        if (cols["sig_hazard"][i] == "none" and cols["sig_claim_type"][i] == "other") or i in by_embedding:
            cols["sig_why"][i].append("life-safety unknown: no term matched")
        elif risk:
            cols["sig_why"][i].append(f"life-safety unknown: {risk} not read by the terms")
        elif lang != "en" and not english[inv[i]] and cols["sig_claim_type"][i] not in skip:
            cols["sig_why"][i].append(f"life-safety unknown: lang {lang or cols['sig_lang'][i]}, lexicon only")
        else:
            continue
        cols["sig_life_safety"][i] = None
        unknown += 1
    meta["unknown"] = unknown
    meta["life_cue"] = life_cue
    meta["public_health"] = sum(1 for v in cols["sig_public_health"] if v)
    meta["inherited"] = list(lex.inherited)

    present = device.tensor(has_text.astype(np.float64))
    counts = torch.clamp(device.tensor(urgency), max=CAP)
    weights = device.tensor(np.array(lex.urg_weights, dtype=np.float64))
    urgent = (1.0 - torch.exp((counts * torch.log1p(-weights)).sum(dim=1))) * present
    hedges, boosts = torch.clamp(device.tensor(doubt), max=CAP).unbind(dim=1)
    hedged = lex.base * (1.0 - lex.hedge) ** hedges
    certain = (hedged + (1.0 - hedged) * (1.0 - (1.0 - lex.boost) ** boosts)) * present
    cols["sig_urgency"] = np.round(device.numpy(urgent), 3).tolist()
    cols["sig_certainty"] = np.round(device.numpy(certain), 3).tolist()
    resolved, meta["local_times"] = _resolve_times(time_items, time_rows, record_s, lex.offset_s)
    for i, value in zip(time_rows, resolved):
        if value not in cols["sig_times"][i]:
            cols["sig_times"][i].append(value)
    cols["sig_why"] = [snippet("; ".join(w), 140) for w in cols["sig_why"]]
    meta["has_text"] = has_text
    return cols, meta


def assumptions(meta: dict[str, Any], lex: _Lex, negated: int = 0) -> list[str]:
    """The assumptions a tool reporting these signals should state."""
    out = ["sig_urgency and sig_certainty are cue-word scores from the lexicon weights, not probabilities"]
    if negated:
        out.append("sig_negated: outage and restored already show the net reading (NOT back = outage, NOT out = restored); for any other claim type the text denies it")
    if meta["kept"]:
        out.append(f"{meta['kept']} negated life-safety mentions keep sig_life_safety=true (never cleared)")
    if meta["classified"]:
        out.append("hazards set by embedding are topical: whether the thing happened or was denied is not checked")
    if meta.get("english_only"):
        out.append("the embedding model is English: texts in other languages rely on the lexicon alone")
    if meta["local_times"]:
        out.append(f"clock times and day words read as UTC{lex.offset_s / 3600:+g}h (times.utc_offset_hours in the lexicon pack); a weekday without 'last' or 'since' is the coming one")
    if meta.get("unknown"):
        out.append(
            "sig_life_safety is empty (unknown, not false) where the lexicon matched nothing, only the lexicon read a text "
            "not recognised as English, or a person or harm word sits outside what the terms read: downstream tools never dismiss, drop or demote those"
        )
    if meta.get("life_cue"):
        out.append(f"{meta['life_cue']} texts are life-safety from danger words alone (person plus harm, cables, gas smell): no hazard term matched")
    if meta.get("public_health"):
        out.append("sig_public_health marks a claimed hazard to many people's health (contaminated water, sewage): held for review, but unlike life safety it can be refuted")
    inherited = meta.get("inherited") if "inherited" in meta else lex.inherited
    if inherited:
        out.append(f"generic life-safety hazards inherited from the default pack: {', '.join(inherited)}")
    return out


def read_sides(texts: list[str], lexicon: Any = None) -> list[dict[str, Any]]:
    """What each text asserts, for tools that compare two texts (assess_stance).

    Per text: side (+1 asserts a problem, -1 denies one or says things are normal, 0 neither), topic (the hazard
    or claim-type cue the text is about), cues (every cue found -> whether the text negates it), normal (it says
    all is well: 'intact', 'power is back'), life_safety (true unless the text is known not to be life
    safety: unknown counts as true here, so a guard built on it never lets an unread text through) and
    life_state (1 life safety, 0 known not to be, -1 unknown: lets a caller give an explicit false flag of its
    own precedence over an unknown text, as core.safety does).
    """
    lex = lexicon_for(lexicon)
    cols, meta = extract([str(t) for t in texts], lex, classify=False)
    return [
        {"side": side, "topic": topic, "cues": cues, "normal": normal, "life_safety": flag is not False,
         "life_state": 1 if flag is True else (0 if flag is False else -1)}
        for (side, topic, cues, normal), flag in zip(meta["sides"], cols["sig_life_safety"])
    ]


def life_safety_texts(texts: Sequence[Any], lexicon: Any = None) -> np.ndarray:
    """int8 per text: 1 life safety, 0 known not to be, -1 unknown (the lexicon could not read it). No embedding."""
    if len(texts) == 0:
        return np.zeros(0, dtype=np.int8)
    cols, _ = extract(list(texts), lexicon_for(lexicon), classify=False)
    return np.array([1 if v is True else (0 if v is False else -1) for v in cols["sig_life_safety"]], dtype=np.int8)


norm = _norm
_extract = extract
_gazetteer = gazetteer
_assumptions = assumptions
