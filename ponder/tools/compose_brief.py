"""compose_brief: draft, or audit, one short message for a named audience and channel.

The message is built from verified findings with editable templates, or a
drafted text is audited against them. Either way the same six checks run:
LENGTH, REQUIRED, WORDING, NO_INVENTED_TIME, SUPPORTED and PII, plus PAIRING
when the text pairs facts with rumours and VERIFY_CODE when a code is given.

Where the work runs: the wording ladder, the ranking of findings, sentence
embeddings, the relevance gate, natural-language inference and the reranker
that checks a fact answers its rumour run on the compute device (GPU when
present). Template filling, sentence splitting, the GSM-7 alphabet test, the
regular expressions for times and personal data and the word alignment that
tells "another street" from "the opposite" are string work and stay on the CPU.

Fixed in code, whatever the pack, the kind or the audience: a life-safety
finding (core.safety.life_safety: a flag, a life-safety hazard, tier 0 or danger
words in its text; a flag can add a finding to the class, never take one out)
is never worded below Unverified, never has a fact led against it, leads every
update and internal list, and is named in a warning when a message leaves it
out. A public-health claim (contaminated water) is held like any claim but may
be corrected once refuted, with a warning that the health authority signs off.
"""

from __future__ import annotations

import difflib
import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, device, ensure_id, get_store, models, ok, pack, parse_time, resolve, roles, seconds, sig, sim, snippet, tool
from ..core import registry, safety, signing
from ..core import text as textlib
from ..core.data import _ROLE_NAMES, DATA_EXT, looks_like_path
from ..core.lexicon import languages as _languages
from ..core.lexicon import extract as _extract_signals
from ..core.lexicon import lexicon_for
from ..core.packs import merged
from ..core.store import handle_name
from ..core.text import sentences as _core_sentences

READ_ONLY = True

AUDIENCES = ("public", "crew", "operator", "pio", "executive")
CHANNELS = ("sms", "wea", "social", "ivr", "email", "console")
KINDS = ("update", "correction", "rumor_control", "holding", "retraction")
LANGUAGES = ("en", "es")
_DENIES = re.compile(r"\b(?:not|no|never|none|fake|false|untrue|hoax|denies|denied|isn't|aren't|hasn't|haven't|won't|doesn't|didn't|falso|nunca|no es)\b", re.I)
RUNGS = ("refuted", "unlikely", "unverified", "probable", "confirmed")
COUNTS = ("n_false", "n_unlikely", "n_unverified", "n_likely", "n_confirmed")
CORRECTIVE = ("correction", "rumor_control", "retraction")
ELEMENT_PARTS = ("source", "where", "time", "code")
PART_NAMES = {"source": "sender", "where": "area", "time": "next_update", "code": "code"}
AUTH_VERDICTS = frozenset({"verified_official", "matches_official_unverified_channel", "altered_from_official", "no_official_match"})
AUTH_OFFICIAL = frozenset({"verified_official", "matches_official_unverified_channel"})
TEXT_SHOWN = 2500
PLACE_COLUMNS = ("area", "area_id", "zone", "zone_id", "pressure_zone", "pressure_zone_id", "dma", "dma_id", "district", "district_id",
                 "region", "service_area", "sig_places")
ASSET_PLACE_COLUMNS = ("asset_id", "feeder_id", "feeder")
NLI_LANGS = frozenset({"en", ""})

_CAUTION = {"en": "Treat it as dangerous until a crew has checked.", "es": "Trátelo como peligroso hasta que una cuadrilla lo revise."}

_GSM = frozenset(
    "@£$¥èéùìòÇ\nØø\rÅåΔ_ΦΓΛΩΠΨΣΘΞÆæßÉ !\"#¤%&'()*+,-./0123456789:;<=>?¡ABCDEFGHIJKLMNOPQRSTUVWXYZÄÖÑÜ§¿abcdefghijklmnopqrstuvwxyzäöñüà"
)
_GSM_EXT = frozenset("^{}\\[~]|€\f")
_GSM_FOLD = str.maketrans({"’": "'", "‘": "'", "´": "'", "`": "'", "“": '"', "”": '"', "«": '"', "»": '"', "–": "-", "—": "-", "…": "...", " ": " ", "•": "-"})

_ES_STOP = frozenset(
    "a al algo como con de del el ella en es esta este esto la las le lo los más muy no nos o para pero por que se si sin su sus un una uno y ya".split()
)
_GENERIC_LABELS = frozenset(
    "update alert notice note advisory important reminder fact facts again correction top "
    "actualización alerta aviso nota importante recordatorio dato datos repetimos corrección".split()
)


_SPLIT = textlib._SPLIT
_sentences = _core_sentences


def _lead_text(text: str) -> str:
    """A fact as it leads a correction: one sentence as one clause, a whole short statement as its sentences."""
    parts = [_stop(p.strip()) for p in _sentences(re.sub(r"\s+", " ", str(text or ""))) if p.strip()]
    return " ".join(parts) if len(parts) > 1 else _stop(_one_sentence(text))


def _one_sentence(text: Any) -> str:
    """A finding as one clause with no closing stop, so a template can label it and end it."""
    parts = [s.strip().rstrip(".!?…;: ") for s in _sentences(re.sub(r"\s+", " ", str(text or "")))]
    return "; ".join(p for p in parts if p)


def _clean(value: Any) -> str:
    """The value as text with a broken emoji half (a lone surrogate, as a client that cuts a string mid-emoji
    sends) replaced: it cannot be measured in UTF-16, sent as SMS or written as JSON."""
    text = str(value)
    try:
        text.encode("utf-8")
        return text
    except UnicodeEncodeError:
        return text.encode("utf-16", "surrogatepass").decode("utf-16", "replace")


def _stop(text: str) -> str:
    """The text as a full sentence."""
    text = text.strip()
    return text if not text or text[-1] in ".!?" else text + "."


_CLIP_STOP = frozenset("the a an and or of in on at to for with by from near de del la el los las y o en al".split())


def _clip(text: str, width: int) -> str:
    """Cut at a word boundary. Ends in three ASCII dots: the one-character ellipsis is not GSM-7 and would cut an SMS to 70."""
    if len(text) <= width:
        return text
    room = max(1, width - 3)
    cut = text.rfind(" ", 0, room + 1)
    head = text[: cut if cut > room // 2 else room].rstrip(" ,;:-(")
    words = head.split(" ")
    while len(words) > 2 and words[-1].lower() in _CLIP_STOP:
        words.pop()
    return " ".join(words).rstrip(" ,;:-(") + "..."


def _tidy(text: str) -> str:
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" ?\n ?", "\n", text)
    text = re.sub(r"\.{3}\.+", "...", text)
    text = re.sub(r"(?<!\.)([!?.])\.(?!\.)", r"\1", text)
    return re.sub(r" +([.,;])", r"\1", text).strip()


_TOKEN = re.compile(r"\[([^\[\]]*)\]|\{(\w+)\}")
_PLACE = re.compile(r"\{(\w+)\}")


def _fill(pattern: str, values: dict[str, Any], strict: bool = True) -> str | None:
    """Fill {placeholders}. A [bracketed] stretch is left out when one of its placeholders is missing;
    with strict, a missing placeholder outside brackets drops the whole pattern (returns None).
    Inserted values are never scanned again, so braces inside a finding's text are harmless."""
    missing = False

    def have(key: str) -> bool:
        return values.get(key) is not None and values.get(key) != ""

    def put(match: re.Match[str]) -> str:
        nonlocal missing
        if match.group(1) is not None:
            inner = match.group(1)
            if all(have(k) for k in _PLACE.findall(inner)):
                return _PLACE.sub(lambda p: str(values[p.group(1)]), inner)
            return ""
        if have(match.group(2)):
            return str(values[match.group(2)])
        missing = True
        return ""

    out = _TOKEN.sub(put, pattern)
    return None if (missing and strict) else out


def _strings(obj: Any):
    """Every string in a pack block, skipping _about style keys."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for key, value in obj.items():
            if not str(key).startswith("_"):
                yield from _strings(value)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            yield from _strings(value)


def _phrase_rx(phrase: str) -> re.Pattern[str] | None:
    core = textlib.norm(phrase).strip(" .,;:!?¡¿()[]|-\"'")
    if len(re.findall(r"[^\W\d_]", core)) < 2:
        return None
    return re.compile(r"(?<!\w)" + re.escape(core) + r"(?!\w)")


def _measure(text: str, spec: dict[str, Any]) -> tuple[int, int | None, str]:
    """(size, limit, note) in the channel's own unit. SMS counts septets, or UTF-16 units once any character is outside GSM-7."""
    limit = spec.get("limit")
    if spec.get("unit") == "words":
        return len(text.split()), limit, ""
    if spec.get("limit_non_gsm"):
        odd = sorted({c for c in text if c not in _GSM and c not in _GSM_EXT})
        if odd:
            note = f"non-GSM characters {' '.join(odd[:6])} cut the limit to {spec['limit_non_gsm']}"
            return len(text.encode("utf-16-le", "surrogatepass")) // 2, int(spec["limit_non_gsm"]), note
        return len(text) + sum(c in _GSM_EXT for c in text), limit, ""
    return len(text), limit, ""


def _within(text: str, spec: dict[str, Any]) -> bool:
    size, limit, _ = _measure(text, spec)
    return limit is None or size <= limit


def _segments(text: str, spec: dict[str, Any]) -> int | None:
    """SMS parts needed to send `text` whole."""
    if not spec.get("limit_non_gsm"):
        return None
    size, limit, _ = _measure(text, spec)
    if size <= (limit or size):
        return 1
    part = spec.get("segment_non_gsm", 67) if limit == spec["limit_non_gsm"] else spec.get("segment", 153)
    return int(-(-size // int(part)))


def _trim(text: str, spec: dict[str, Any]) -> str:
    """The longest run of whole leading sentences that fits; failing that, a word-boundary cut ending in '...'."""
    if _within(text, spec):
        return text
    ends = sorted({m.start() for m in _SPLIT.finditer(text)} | {m.start() for m in re.finditer(r"\n", text)})
    for end in reversed(ends):
        cand = text[:end].rstrip()
        if cand and _within(cand, spec):
            return cand
    for end in reversed([m.start() for m in re.finditer(r"\s+", text)]):
        cand = text[:end].rstrip(" ,;:-") + "..."
        if _within(cand, spec):
            return cand
    lo, hi = 1, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        lo, hi = (mid, hi) if _within(text[:mid], spec) else (lo, mid - 1)
    return text[:lo]


_EN_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_EN_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ES_ONES = {"un": 1, "una": 1, "uno": 1, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9}
_ES_TENS = {"treinta": 30, "cuarenta": 40, "cincuenta": 50, "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90}
_NUM = {
    "a": 1, "an": 1, **_EN_ONES, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19, **_EN_TENS, **_ES_ONES, "diez": 10, "once": 11, "doce": 12,
    "trece": 13, "catorce": 14, "quince": 15, "dieciseis": 16, "dieciséis": 16, "diecisiete": 17, "dieciocho": 18, "diecinueve": 19,
    "veinte": 20, "veintiun": 21, "veintiún": 21, "veintiuno": 21, "veintiuna": 21, "veintidos": 22, "veintidós": 22, "veintitres": 23,
    "veintitrés": 23, "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26, "veintiséis": 26, "veintisiete": 27, "veintiocho": 28,
    "veintinueve": 29, **_ES_TENS,
}


def _alts(words: Any) -> str:
    return "|".join(sorted(words, key=len, reverse=True))


_HOUR_WORD = _alts(["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"])
_VAGUE = "few|couple|several|many|multiple|some|varios|varias|algunos|algunas|pocos|pocas|unos|unas"
_UNITS = (
    ("s", r"seconds?|secs?|segundos?"), ("min", r"minutes?|mins?|minutos?"), ("h", r"hours?|hrs?|horas?"),
    ("d", r"days?|d[ií]as?"), ("wk", r"weeks?|semanas?"), ("mo", r"months?|mes(?:es)?"), ("y", r"years?|años?"),
)
_UNIT = "|".join(u for _, u in _UNITS)
_UNIT_PLURAL = r"seconds|segundos|minutes|minutos|hours|horas|days|d[ií]as|weeks|semanas|months|meses|years|años"
_MINUTES = {"s": 1 / 60, "min": 1.0, "h": 60.0, "d": 1440.0, "wk": 10080.0}
_DURATION_KEY = re.compile(r"(?:([\d.]+)(?:-([\d.]+))?|some) (s|min|h|d|wk|mo|y)")
_NOT_A_MOMENT = frozenset({"soon", "yesterday"})
_WORDNUM = rf"(?:{_alts(_EN_TENS)})[-\s](?:{_alts(_EN_ONES)})|(?:{_alts(_ES_TENS)})\s+y\s+(?:{_alts(_ES_ONES)})|{_alts(_NUM)}"
_DIG = r"\d+(?:[.,]\d+)?"
_MORE = r"(?:\s+(?:more|additional|extra|full|whole|long|business|working|calendar|más|mas|otros|otras))?"
_AND_HALF = r"(\s+and\s+a\s+half|\s+y\s+medi[ao])?"
_MONTHS = {
    1: "january|jan|enero|ene", 2: "february|feb|febrero", 3: "march|mar|marzo", 4: "april|apr|abril|abr",
    5: "may|mayo", 6: "june|jun|junio", 7: "july|jul|julio", 8: "august|aug|agosto|ago",
    9: "september|sept|sep|septiembre|setiembre", 10: "october|oct|octubre", 11: "november|nov|noviembre",
    12: "december|dec|diciembre|dic",
}
_MONTH = "|".join(sorted((n for names in _MONTHS.values() for n in names.split("|")), key=len, reverse=True))
_MONTH_NO = {name: no for no, names in _MONTHS.items() for name in names.split("|")}
_MONTH_AFTER_DAY = "|".join(m for m in _MONTH.split("|") if m != "may")
_DAYS = {
    "mon": "monday|lunes", "tue": "tuesday|martes", "wed": "wednesday|mi[eé]rcoles", "thu": "thursday|jueves",
    "fri": "friday|viernes", "sat": "saturday|s[aá]bado", "sun": "sunday|domingo",
}
_RELATIVE = (
    ("tomorrow+1", r"day after tomorrow|pasado mañana"), ("this morning", r"this morning|esta mañana"),
    ("this afternoon", r"this afternoon|esta tarde"), ("this evening", r"this evening"),
    ("tonight", r"tonight|esta noche"), ("this weekend", r"this weekend|the weekend|(?:este |el )?fin de semana"),
    ("next week", r"next week|la pr[oó]xima semana|la semana que viene"), ("next month", r"next month|el pr[oó]ximo mes|el mes que viene"),
    ("this week", r"this week|esta semana"), ("this month", r"this month|este mes"),
    ("eod", r"(?:the )?end of (?:the )?(?:business )?day|close of business|eod|cob|fin(?:al)? del d[ií]a"),
    ("eow", r"(?:the )?end of (?:the )?week|fin(?:al)? de la semana"), ("eom", r"(?:the )?end of (?:the )?month|fin(?:al)? del? mes"),
    ("morning", r"(?:by|in|during|until|before) (?:the )?morning|by (?:sunrise|dawn|daybreak|first light)|(?:por|en|durante) la mañana|al amanecer"),
    ("afternoon", r"(?:by|in|during|until|before) (?:the )?afternoon|(?:por|en|durante) la tarde"),
    ("evening", r"(?:by|in|during|until|before) (?:the )?evening|by (?:sunset|dusk|nightfall)|al (?:atardecer|anochecer)"),
    ("night", r"overnight|(?:by|during|through|until|before) (?:the )?night|(?:por|en|durante) la noche|de madrugada"),
    ("today", r"today|hoy"), ("yesterday", r"yesterday|last night|ayer|anoche"), ("tomorrow", r"tomorrow|mañana"),
    ("soon", r"(?<!as )soon(?! as)|shortly(?! (?:after|before))|momentarily|imminently|any (?:minute|moment|time) now|(?<!tan )pronto(?! como)|en breve|en cualquier momento"),
)
_B = r"(?<![\w.,:/-])"
_STOP = r"(?:[;!?)]|[.,](?!\d)|$)"
_END = rf"(?=\s*{_STOP}|\s+(?:today|tonight|tomorrow|this (?:morning|afternoon|evening)|sharp|local time|hoy|mañana|esta (?:tarde|noche))(?!\w))"
_TIME_RX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("iso", re.compile(r"(?<!\d)\d{4}-(\d{2})-(\d{2})(?:[T ](\d{2}):(\d{2})(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")),
    ("ampm", re.compile(_B + r"(1[0-2]|0?[1-9])(?:[:.]([0-5]\d))?\s?([ap])\.?\s?m\b\.?", re.I)),
    ("part", re.compile(_B + r"(1[0-2]|0?[1-9])(?::([0-5]\d))?\s+de\s+la\s+(mañana|madrugada|tarde|noche)", re.I)),
    ("inthe", re.compile(_B + r"(1[0-2]|0?[1-9])(?::([0-5]\d))?(?:\s?o['’]?\s?clock)?\s+(?:in\s+the\s+(morning|afternoon|evening)|at\s+(night))(?!\w)", re.I)),
    ("oclock", re.compile(_B + r"(1[0-2]|0?[1-9])\s?o['’]?\s?clock(?!\w)", re.I)),
    ("mil", re.compile(_B + r"([01]\d|2[0-3])([0-5]\d)\s?(?:hrs?|hours|h)(?!\w)", re.I)),
    ("mil", re.compile(r"(?<!\w)(?:by|at|until|till|before|after|around|from)\s+(0\d)([0-5]\d)(?![\w:/-]|[.,]\d)", re.I)),
    ("h24", re.compile(_B + r"([01]?\d|2[0-3]):([0-5]\d)(?![\w:])")),
    ("alas", re.compile(r"(?<!\w)a\s+las?\s+([01]?\d|2[0-3])(?::([0-5]\d))?(?![\w:])", re.I)),
    ("past", re.compile(rf"(?<!\w)(half|quarter)\s+(past|after|to|before|of)\s+(1[0-2]|0?[1-9]|{_HOUR_WORD})(?!\w)", re.I)),
    ("noon", re.compile(r"(?<!\w)(noon|midday|mediod[ií]a|midnight|medianoche)(?!\w)", re.I)),
    ("mdy", re.compile(rf"(?<!\w)({_MONTH})\.?\s+([0-3]?\d)(?:st|nd|rd|th)?(?![\w:])", re.I)),
    ("dmy", re.compile(_B + rf"([0-3]?\d)(?:st|nd|rd|th|º)?(?:\s+de|\s+of)?\s+({_MONTH_AFTER_DAY})(?!\w)", re.I)),
    ("slash", re.compile(r"(?<![\w/.,-])([0-3]?\d)/([0-3]?\d)(?:/(?:\d{4}|\d{2}))?(?![\w/])")),
    ("half", re.compile(r"(?<!\w)(?:half\s+an?\s+|half[\s-]|media\s+)(hour|hora|day)(?!\w)", re.I)),
    ("dur", re.compile(_B + rf"({_DIG})(?:\s*(?:-|–|to|a|or|o)\s*({_DIG}))?{_MORE}[\s-]?({_UNIT})(?!\w){_AND_HALF}", re.I)),
    ("durh", re.compile(_B + rf"({_DIG})\s?h(?!\w)", re.I)),
    ("durw", re.compile(rf"(?<!\w)({_WORDNUM})(?:\s+(?:to|or|a|o)\s+({_WORDNUM}))?{_MORE}\s+({_UNIT})(?!\w){_AND_HALF}", re.I)),
    ("within", re.compile(r"(?<!\w)within\s+the\s+(hour|day|week|month)(?!\w)", re.I)),
    ("vague", re.compile(
        rf"(?<!\w)(?:(?:a\s+)?(?:{_VAGUE})(?:\s+of)?(?:\s+(?:more|additional|más))?\s+({_UNIT})"
        rf"|(?:for|in|within|over|another|next|coming|following|take|takes|taking|took|last|lasts|lasting|por|durante|en|tardar\w*|durar\w*|próxim[oa]s|siguientes)\s+({_UNIT_PLURAL})"
        rf"|({_UNIT_PLURAL})\s+(?:away|ago|from\s+now|longer|more))(?!\w)", re.I)),
    ("bare", re.compile(r"(?<!\w)(?:by|at|until|till|before|around)\s+(1[0-2]|0?[1-9])" + _END, re.I)),
    ("day", re.compile(r"(?<!\w)(" + "|".join(_DAYS.values()) + r")(?!\w)", re.I)),
    ("rel", re.compile(r"(?<!\w)(?:" + "|".join(f"(?P<r{i}>{r})" for i, (_, r) in enumerate(_RELATIVE)) + r")(?!\w)", re.I)),
    ("ord", re.compile(
        rf"(?<!\w)(?:(?:by|on|until|before|after|since)\s+the\s+([0-3]?\d)(?:st|nd|rd|th)|(?:para\s+|hasta\s+)?el(?:\s+d[ií]a)?\s+([0-3]?\d))(?=\s*{_STOP})", re.I)),
    ("year", re.compile(rf"(?<!\w)(?:in|by|during|until|since|before|after|en|para|hasta|desde)\s+((?:19|20)\d\d)(?=\s*{_STOP})", re.I)),
)
_RATE_BEFORE = re.compile(r"(?:times|twice|once|customers|homes|people|calls|per|every|each|veces|por)\s+$", re.I)
_SPAN_BEFORE = re.compile(r"(?:in|for|within|just|about|en|por)\s+$", re.I)


def _unit(word: str) -> str:
    return next(key for key, rx in _UNITS if re.fullmatch(rx, word, re.I))


def _value(token: str) -> float:
    """'3', '1,5', 'three', 'twenty-four' or 'cuarenta y ocho' as a number."""
    token = token.lower()
    if token[:1].isdigit():
        return float(token.replace(",", "."))
    return float(sum(_NUM[w] for w in re.split(r"[-\s]+", token) if w != "y"))


def _clock(hour: int, minute: int, sure: bool) -> str:
    """'HH:MM' when the half of the day is known, '?H:MM' (hour mod 12) when it is not."""
    return f"{hour % 24:02d}:{minute:02d}" if sure else f"?{hour % 12}:{minute:02d}"


def _times(text: Any) -> list[tuple[str, str]]:
    """Every duration, date, weekday, relative day and clock time in `text` as (canonical key, as written)."""
    return list(_scan_times(str(text or "")))


@lru_cache(maxsize=65536)
def _scan_times(buf: str) -> tuple[tuple[str, str], ...]:
    found: list[tuple[str, str]] = []
    for kind, rx in _TIME_RX:
        for m in list(rx.finditer(buf)):
            raw, g = m.group(0).strip(), m.groups()
            raw = raw[:-1] if raw.endswith(".") and raw.count(".") == 1 else raw
            key = None
            if kind == "iso":
                found.append((f"date {int(g[0])}-{int(g[1])}", raw))
                key = _clock(int(g[2]), int(g[3]), True) if g[2] else None
            elif kind == "ampm":
                key = _clock(int(g[0]) % 12 + (12 if g[2].lower() == "p" else 0), int(g[1] or 0), True)
            elif kind == "part":
                key = _clock(int(g[0]) % 12 + (0 if g[2].lower() in ("mañana", "madrugada") else 12), int(g[1] or 0), True)
            elif kind == "inthe":
                late = (g[2] or "").lower() in ("afternoon", "evening") or (bool(g[3]) and 6 <= int(g[0]) <= 11)
                key = _clock(int(g[0]) % 12 + (12 if late else 0), int(g[1] or 0), True)
            elif kind in ("oclock", "bare"):
                key = _clock(int(g[0]), 0, False)
            elif kind == "mil":
                key = _clock(int(g[0]), int(g[1]), True)
            elif kind in ("h24", "alas"):
                hour = int(g[0])
                key = _clock(hour, int(g[1] or 0), hour >= 13 or (kind == "h24" and hour == 0))
            elif kind == "past":
                hour = int(g[2]) if g[2].isdigit() else _NUM[g[2].lower()]
                minute = 30 if g[0].lower() == "half" else 15
                before = g[1].lower() in ("to", "before", "of")
                key = _clock(hour - 1 if before else hour, 60 - minute if before else minute, False)
            elif kind == "noon":
                key = _clock(0 if g[0].lower() in ("midnight", "medianoche") else 12, 0, True)
            elif kind in ("mdy", "dmy"):
                month, day = (g[0], g[1]) if kind == "mdy" else (g[1], g[0])
                key = f"date {_MONTH_NO[month.lower()]}-{int(day)}"
            elif kind == "slash":
                key = None if (g[0], g[1]) == ("24", "7") else f"date {int(g[0])}/{int(g[1])}"
            elif kind == "half":
                key = f"0.5 {_unit(g[0])}"
            elif kind in ("dur", "durw"):
                first, second, unit = _value(g[0]), (_value(g[1]) if g[1] else None), _unit(g[2])
                before = buf[: m.start()]
                if kind == "durw" and g[0].lower() in ("a", "an", "un", "una") and second is None and not g[3] and (
                    (unit == "s" and not _SPAN_BEFORE.search(before)) or _RATE_BEFORE.search(before)
                ):
                    key = None
                else:
                    first += 0.5 if g[3] and second is None else 0.0
                    key = f"{first:g}{f'-{second:g}' if second is not None else ''} {unit}"
            elif kind == "durh":
                key = f"{_value(g[0]):g} h"
            elif kind == "within":
                key = f"1 {_unit(g[0])}"
            elif kind == "vague":
                key = f"some {_unit(g[0] or g[1] or g[2])}"
            elif kind == "day":
                key = next(k for k, r in _DAYS.items() if re.fullmatch(r, g[0], re.I))
            elif kind == "rel":
                key = next(_RELATIVE[int(name[1:])][0] for name, value in m.groupdict().items() if value is not None)
            elif kind == "ord":
                key = f"day {int(g[0] or g[1])}"
            elif kind == "year":
                key = f"year {g[0]}"
            if key:
                found.append((key, raw))
            if kind != "slash" or key:
                buf = buf[: m.start()] + " " * (m.end() - m.start()) + buf[m.end() :]
    return tuple(found)


def _span(key: str) -> tuple[float, ...] | None:
    """A duration key as minutes (one value, or two for a range); None for anything that is not a fixed-length duration."""
    m = _DURATION_KEY.fullmatch(key)
    if not m or m.group(1) is None or m.group(3) not in _MINUTES:
        return None
    return tuple(round(float(v) * _MINUTES[m.group(3)], 4) for v in m.groups()[:2] if v)


def _time_known(key: str, allowed: set[str]) -> bool:
    """Is a time from the text also in the facts? '6 PM' matches '18:00'; '6:00' with no am/pm matches either
    half of the day; '48 hours' matches '2 days'; 'the 15th' matches a full date on the 15th."""
    if key in allowed:
        return True
    span = _span(key)
    if span is not None:
        return any(_span(a) == span for a in allowed)
    if key.startswith("day "):
        return any(a.startswith("date ") and a.rsplit("-", 1)[-1] == key[4:] for a in allowed)
    if ":" not in key or key.startswith("date"):
        return False
    if key.startswith("?"):
        return any(":" in a and not a.startswith(("date", "?")) and f"?{int(a[:2]) % 12}:{a[3:]}" == key for a in allowed)
    return f"?{int(key[:2]) % 12}:{key[3:]}" in allowed


_STREET = (
    r"St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Ct|Court|Way|Pl|Place|Pkwy|Parkway|Hwy|Highway|"
    r"Ter|Terrace|Cir|Circle|Trl|Trail|Loop"
)
_STREET_LOW = r"street|st|avenue|ave|road|rd|boulevard|blvd|parkway|pkwy|highway|hwy|lane|ln"
_NOT_A_NAME = (
    r"are|is|was|were|on|at|in|of|the|and|or|to|near|from|by|for|with|along|across|a|an|crews?|customers?|homes?|people|"
    r"feeders?|poles?|lines?|trucks?|reports?|trees?|outages?|mph|kv|mw|miles?|blocks?|hours?|minutes?|days?|weeks?|months?|years?|lanes?|ways?|inch(?:es)?|foot|feet|ft|percent|cars?|vehicles?|units?|"
    r"a\.m|p\.m|am|pm|more|other|new|additional"
)
_COMPASS = r"(?:N|S|E|W|NE|NW|SE|SW|North|South|East|West)"
_PHONE_CUE = r"call|phone|tel|telephone|text|dial|contact|whatsapp|cell|mobile|fax|llame|llamar|llama|tel[eé]fono|celular|m[oó]vil|marque"
_NOT_CLOCK = r"(?!(?:[AaPp]\.?[Mm]\.?)(?=\s|$))"
_ADDR_TOKEN = rf"{_NOT_CLOCK}(?:(?i:st|ave|rd|blvd|dr|ln|ct|pl|pkwy|hwy|ter|cir|trl|av|avda)\.|[A-Z0-9][\w'’-]*)"
_UPPER = "A-ZÁÉÍÓÚÑ"
_LOWER = "a-záéíóúñ"
_HONORIFIC = r"(?:Mr|Mrs|Ms|Miss|Mx|Dr|Sr|Sra|Srta|Don|Doña)"
_CONTACT_CUE = r"(?i:call|contact|ask for|ask|speak to|speak with|talk to|text|home of|house of|llame a|llamar a|hable con|casa de|pregunte por)"
_NAME_WORD = rf"[{_UPPER}](?=[\w'’-]*[{_LOWER}])[\w'’-]+"
_RELATION = (
    r"(?i:neighbou?rs?|son|daughter|wife|husband|partner|mother|father|mom|mum|dad|brother|sister|grand(?:mother|father|ma|pa|son|daughter)|"
    r"aunt|uncle|cousin|niece|nephew|friend|owner|tenant|resident|landlord|landlady|caretaker|caregiver|roommate|patient|child|baby|"
    r"vecin[oa]s?|hij[oa]s?|espos[oa]|madre|padre|mam[aá]|pap[aá]|herman[oa]s?|abuel[oa]s?|t[ií][oa]|prim[oa]|amig[oa]s?|due[ñn][oa]|"
    r"inquilin[oa]|cuidador[a]?|paciente|niñ[oa]|beb[eé])"
)
_ADDRESS_AHEAD = (
    r"(?=(?i:lot|space|spc|apt|apartment|unit|suite|ste|depto|departamento|lote|espacio|trailer|tr[aá]iler)\b|#\s*\d|\d{1,6}[A-Za-z]?\s+[A-Za-z0-9])"
)
_PLACE_WORDS = frozenset(
    "park mall plaza church library station store market hall stadium arena airport bridge dam lake river creek bay beach "
    "island heights hills village estates mobile manor gardens tower towers building apartments motel hotel inn farm ranch "
    "road street avenue lane drive court way place boulevard parkway highway terrace circle trail st ave rd blvd dr ln ct "
    "crew crews downed wire wires line lines tree trees pole poles fire smoke flood water zone area feeder substation".split()
)
_ORG_WORDS = frozenset(
    "county city town village state police fire sheriff emergency management control center centre service services department "
    "office power electric energy utility utilities water gas company co red cross hospital clinic shelter school support desk "
    "line hotline team operations public works authority district agency comisión condado ciudad bomberos policía servicio "
    "oficina centro empresa compañía".split()
)
_PII_RX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("email", re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")),
    ("person name", re.compile(rf"(?<![\w'’-])({_NAME_WORD}(?:\s+{_NAME_WORD}){{1,2}})\s*,?\s+(?:at|in|on|from|of|en|de|del)\s+{_ADDRESS_AHEAD}")),
    ("street address", re.compile(
        rf"(?<![\w,.])\d{{1,6}}[A-Za-z]?\s+(?:{_COMPASS}\.?\s+)?(?:{_ADDR_TOKEN}\s+){{1,4}}?"
        rf"(?:{_STREET})\b\.?(?:\s+{_COMPASS}\b)?(?:,?\s+(?:Apt|Unit|Suite|Ste|Lot|Space|#)\.?\s*\w+)?"
    )),
    ("street address", re.compile(
        rf"(?<![\w,.$])\d{{1,6}}[a-z]?\s+(?:{_COMPASS}\.?\s+)?(?:(?!(?:{_NOT_A_NAME})\b)[a-z0-9][\w'’-]*\.?\s+){{1,3}}?(?:{_STREET_LOW})\b\.?",
        re.I,
    )),
    ("street address", re.compile(
        r"(?<!\w)(?:Calle|Avenida|Av\.|Avda\.|Carrera|Carretera|Paseo|Camino|Pasaje|Bulevar)\s+"
        r"(?:(?:[\w'’.-]+\s+){0,4}?(?:#\s*|No\.?\s*|Núm\.?\s*|número\s+)\d{1,6}|(?:[\w'’.-]+\s+){0,4}?\d{1,6})(?![\w:])",
        re.I,
    )),
    ("account number", re.compile(
        r"(?<!\w)(?:account|acct|a/c|cuenta|customer|cliente|meter|medidor|policy|póliza)\.?\s*(?:number|no\.?|num\.?|número|núm\.?|id|#)?\s*[:#]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9-]{5,}",
        re.I,
    )),
    ("account number", re.compile(r"(?<!\w)(?:account|acct|cuenta)\b(?:\s+\w+){0,3}?\s*[:#]?\s*(?=[A-Z0-9-]*\d)[A-Z0-9-]{5,}", re.I)),
    ("card number", re.compile(r"(?<![\w-])(?:\d{4}[ -]){3}\d{4}(?![\w-])")),
    ("id number", re.compile(r"(?<![\w-])\d{3}-\d{2}-\d{4}(?![\w-])")),
    ("id number", re.compile(r"\bSSN\b(?=[^.\n]{0,12}\d)[^.\n]{0,12}")),
    ("phone number", re.compile(r"(?<![\w.-])(?:\+?1[\s.-]?)?(?:\(\d{3}\)\s?|\d{3}[\s.-])\d{3}[\s.-]\d{4}(?![\w-])|(?<![\w.,-])\d{10}(?![\w.,-])")),
    ("phone number", re.compile(rf"(?<!\w)(?:{_PHONE_CUE})\b[^\n]{{0,25}}?(?<![\d.-])(\d{{3}}[-.]\d{{4}})(?![\w-])", re.I)),
    ("coordinates", re.compile(r"-?\d{1,3}\.\d{3,}\s*,\s*-?\d{1,3}\.\d{3,}")),
    ("coordinates", re.compile(
        r"(?<![\w$€£.,-])(?:(?i:at|near|location|loc|coordinates|coords|gps|lat|latitude|ubicaci[oó]n)[\s:=]+|(?=-|\+?[\d.]+\s*(?:,\s*|\s+)-))"
        r"([-+]?(?:[0-8]?\d|90)\.\d{2}(?:\s*,\s*|\s+(?=[-+])|\s*[,;]?\s*(?i:lon|lng|long|longitude)\.?\s*[:=]?\s*)"
        r"[-+]?(?:1[0-7]\d|0?\d{1,2}|180)\.\d{2})"
        r"(?!\d|\.\d|\s*(?:%|°|(?i:mw|kw|kv|mph|km|mi|ft|inches|in|degrees|grados|psi)\b))"
    )),
    ("unit number", re.compile(
        r"(?<!\w)(?i:apt|apartment|apartamento|apto|unit|suite|ste|depto|departamento|piso|lot|lote|space|spc|espacio|trailer|tr[aá]iler)"
        r"\.?\s*#?\s*(?:(?=[A-Z0-9-]*\d)[A-Z0-9-]{1,6}|[A-Z])(?![\w-])"
    )),
    ("person name", re.compile(rf"(?<!\w){_HONORIFIC}\.?\s+[{_UPPER}][\w'’-]+(?:\s+[{_UPPER}][\w'’-]+)?(?:'s|’s)?")),
    ("person name", re.compile(rf"(?<!\w){_CONTACT_CUE}\s+([{_UPPER}][{_LOWER}'’-]+\s+[{_UPPER}][{_LOWER}'’-]+)")),
    ("person name", re.compile(
        rf"(?<!\w)(?:(?i:my|her|his|their|our|your|mi|su|sus|la|el|los|las)\s+)?{_RELATION}\s*,?\s+({_NAME_WORD}(?:\s+{_NAME_WORD}){{0,2}})"
    )),
)
_NOT_STREET = (
    r"(?i:avoid|stay|use|take|near|on|at|in|the|to|from|and|or|of|by|via|along|across|down|up|off|over|behind|confirmed|unverified|"
    r"likely|false|unlikely|rumou?r|fact|area|zone|is|are|was|pole|poles|wires?|tree|trees|lines?|crews?|fire|closed|open|flooding|blocked)"
)
_PUBLIC_RX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("street name", re.compile(
        rf"(?<![\w@#])(?:(?!{_NOT_STREET}\b)(?:[A-Z][\w'’-]+|\d{{1,3}}(?:st|nd|rd|th))\s+){{1,3}}"
        r"(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Boulevard|Dr|Drive|Ln|Lane|Way|Ct|Court|Pl|Place|Pkwy|Parkway|Ter|Terrace|Cir|Circle|Trl|Trail)\b\.?"
    )),
    ("street name", re.compile(
        rf"(?<!\w)(?i:calle|avenida|avda\.|carrera|camino|paseo|bulevar|callej[oó]n)\s+[{_UPPER}0-9][\w'’-]*(?:\s+[{_UPPER}][\w'’-]*){{0,2}}"
    )),
    ("handle", re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{2,30}\b")),
)
_LEAD_IN = (
    r"(?:\s*(?<!\w)(?:at the corner of|in front of|across from|next to|close to|at|on|near|outside|inside|behind|beside|opposite|around|by|from|of|to|across|along|"
    r"en|cerca de|frente a|junto a|detr[aá]s de|al lado de|call|text|email|e-mail|write to|contact|llame al?|escriba a)\s+(?:(?:the|la|el|los|las)\s+)?)?"
)
_CONTACT_CLAUSE = re.compile(r"^\s*(?:(?:and|or|y|o|please|por favor)\s+)?(?:call|contact|text|ask|speak|talk|llame|llamar|hable|pregunte|comun[ií]quese)\b", re.I)
_DANGLING = frozenset("at on in of the behind near al a en la el de del or o y and call llame for with to her his their my our your su sus mi".split())
_DANGLING_DRAFT = _DANGLING - {"on", "in", "to", "for", "with"}
_SOCIAL = re.compile(r"(?<![\w@.])@[A-Za-z0-9_]{2,30}\b|(?<![\w&])#[A-Za-z_][\w]*|https?://\S+|www\.\S+")


_DOTTED = frozenset("st ave rd blvd dr ln ct pl pkwy hwy ter cir trl av avda".split())


def _digits(text: str) -> str:
    return re.sub(r"\D", "", text)[-10:]


def _official(number: str, official: set[str]) -> bool:
    """A phone number given in the facts or with the sender; a seven-digit form matches the same number with its area code."""
    digits = _digits(number)
    return any(
        digits == o or (min(len(digits), len(o)) >= 7 and (o.endswith(digits) or digits.endswith(o))) for o in official if o.isdigit()
    )


_NAME_LEAD = re.compile(
    rf"(?:{_CONTACT_CUE[4:-1]}|{_RELATION[4:-1]}|ask|please|questions\??|the|a|an|and|or|our|my|her|his|their|your|mi|su|la|el|y|o)", re.I
)


def _not_a_person(name: str, names: Any) -> bool:
    """A capitalised pair after 'call' that names an organisation, a given element or a source in the facts."""
    words = re.findall(r"[^\W\d_]+", name.lower())
    if not words or any(w in _ORG_WORDS or w in _PLACE_WORDS or re.fullmatch(_NOT_A_NAME, w) for w in words):
        return True
    plain = textlib.norm(name)
    return any(plain and plain in n for n in names)


def _pii(text: str, official: set[str], names: Any = (), streets: bool = False) -> list[tuple[str, str]]:
    """(kind, match) for each street address, email, account, card, id or unit number, person name, coordinate pair and
    non-official phone number; with streets (public text) also street names without a house number and @mentions.
    `official` holds the official phone numbers (digits) and @handles (lower case); `names` normalised names that are
    not private (sender, area, sources named in the facts)."""
    hits: list[tuple[str, str]] = []
    buf = text
    for kind, rx in _PII_RX + (_PUBLIC_RX if streets else ()):
        for m in list(rx.finditer(buf)):
            group = 1 if m.lastindex else 0
            start, end = m.start(group), m.end(group)
            if kind == "person name" and group == 1:
                while True:
                    lead = re.match(r"([^\s]+)\s+(?=\S)", buf[start:end])
                    if not lead or not _NAME_LEAD.fullmatch(lead.group(1).lower()):
                        break
                    start += lead.end()
            words = buf[start:end].rstrip(".").split()
            if buf[start:end].endswith(".") and words and words[-1].lower() not in _DOTTED:
                end -= 1
            found = buf[start:end].strip()
            if kind == "phone number" and _official(found, official):
                continue
            if kind == "handle" and found.lower() in official:
                continue
            if kind == "person name" and group == 1 and _not_a_person(found, names):
                continue
            if kind == "street name" and any(textlib.norm(found) in n for n in names if n):
                continue
            hits.append((kind, found))
            buf = buf[:start] + " " * (end - start) + buf[end:]
    return hits


_PII_ORDER = ("person name", "unit number", "street address", "street name", "phone number", "email", "account number",
              "card number", "id number", "coordinates", "handle")


def _pii_kinds(hits: list[tuple[str, str]], n: int = 4) -> str:
    """Each kind of personal data found, once, with up to two examples: a note that names every kind, not the first three hits."""
    first: dict[str, list[str]] = {}
    for what, match in hits:
        seen = first.setdefault(what, [])
        if match not in seen:
            seen.append(match)
    kinds = sorted(first, key=lambda k: _PII_ORDER.index(k) if k in _PII_ORDER else len(_PII_ORDER))
    shown = ", ".join(f"{k} " + ", ".join(f"'{snippet(m.rstrip('.'), 20)}'" for m in first[k][:2]) for k in kinds[:n])
    return shown + (f" (+{len(kinds) - n} more kinds: {', '.join(kinds[n:])})" if len(kinds) > n else "")


def _clause(text: str, at: int, length: int) -> tuple[int, int, int]:
    """(cut_from, clause_start, clause_end) of the clause holding text[at:at+length]: from the preceding ',' or ';'
    (cut_from includes it) or the sentence start, to the next ',' ';' or sentence end."""
    head = text[:at]
    sep = max(head.rfind(","), head.rfind(";"))
    stop = max((m.end() for m in re.finditer(r"[.!?]\s+|\n", head)), default=0)
    if sep >= stop:
        cut_from, start = sep, sep + 1
    else:
        cut_from = start = stop
    tail = re.search(r"[,;\n]|[.!?](?=\s|$)", text[at + length :])
    end = at + length + (tail.start() if tail else len(text) - at - length)
    return cut_from, start, end


def _broken(sentence: str, dangling: frozenset[str] = _DANGLING) -> bool:
    """A sentence a removal left without its object ('Wire down at.', 'llame a María al.') or with a doubled comma."""
    words = re.findall(r"[^\W\d_]+|\d+", sentence.lower())
    return bool(",," in sentence.replace(" ", "") or " ," in sentence or (words and words[-1] in dangling and re.search(r"[^\W\d_]{3}", sentence)))


def _redact(text: str, official: set[str], names: Any = (), streets: bool = False) -> tuple[str, int, int]:
    """Remove personal data from text headed for the public: (text, hits removed, sentences dropped).

    The 'at', 'behind' or 'call' that led into it goes too, a clause that hands the reader a private contact
    ('call John Smith at ...') goes whole, and a sentence the removal left broken is dropped."""
    hits = _pii(text, official, names, streets)
    cut_clauses = 0
    for what, match in hits:
        at = text.find(match)
        if at < 0:
            continue
        cut_from, start, end = _clause(text, at, len(match))
        if _CONTACT_CLAUSE.match(text[start:end]) or (what == "person name" and not text[start:at].strip()):
            text = text[:cut_from] + text[end:]
            cut_clauses += 1
        else:
            m = re.search(_LEAD_IN + re.escape(match), text, flags=re.I)
            if m is None:
                continue
            start = m.start()
            lead = text[m.start() : m.end() - len(match)]
            nxt = re.match(r"\s+([a-záéíóúñ][\w'’-]*)", text[m.end() :])
            if re.search(r"(?i)(?<!\w)(?:the|la|el|los|las)\s*$", lead) and nxt and nxt.group(1) not in textlib.STOPWORDS | _ES_STOP:
                start = m.end() - len(match)
            text = text[:start] + text[m.end() :]
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", re.sub(r"\s{2,}", " ", text))
    text = re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)
    kept, dropped = [], cut_clauses
    for sentence in _sentences(text):
        if not hits:
            kept.append(sentence)
            continue
        end = sentence[-1] if sentence[-1:] in ".!?" else ""
        clauses = [c for c in re.split(r"\s*;\s*", sentence.rstrip(" .!?")) if c.strip()]
        clauses = [re.sub(r"(?i)(?:\s*(?:,|(?<!\w)(?:and|or|y|o)(?!\w)))+\s*$", "", c) if c.strip() else c for c in clauses]
        good = [c for c in clauses if not _broken(c.rstrip(" .!?;:")) and re.search(r"[^\W\d_]{2}", c)]
        dropped += len(clauses) - len(good) if clauses else 1
        if good:
            kept.append("; ".join(good) + end)
    text = " ".join(kept).strip(" ,;:-")
    return (text if re.search(r"[^\W\d_]", text) else ""), len(hits), dropped


def _altered_parts(message: str, official: str) -> tuple[str, str]:
    """(what the altered copy says, what the official text says instead): the sentences of each that the other does not
    have, compared after core.text.norm. A copy that only left a sentence out is quoted whole; the official text is
    given whole when nothing of it was replaced."""
    mine, theirs = _sentences(message), _sentences(official)
    m_norm, o_norm = [textlib.norm(s) for s in mine], [textlib.norm(s) for s in theirs]

    def among(sentence: str, others: list[str]) -> bool:
        plain = textlib.norm(sentence)
        if plain in others:
            return True
        cut = lambda t: re.sub(r"(?:\.\.\.|…)$", "", t).strip()  # noqa: E731
        stem = cut(plain)
        if stem != plain and len(stem) >= 8 and any(o.startswith(stem) for o in others):
            return True
        return any(cut(o) != o and len(cut(o)) >= 8 and plain.startswith(cut(o)) for o in others)

    changed = [s for s in mine if not among(s, o_norm)]
    replaced = [s for s in theirs if not among(s, m_norm)]
    return (" ".join(changed) if changed else message), (" ".join(replaced) if replaced and changed else official)


def _social(text: str) -> str:
    """Text for the public without @mentions, #hashtags and links."""
    return re.sub(r"\s{2,}", " ", _SOCIAL.sub(" ", text)).strip(" ,;:-")


@dataclass
class _Ctx:
    lang: str
    words: list[str]
    rung_rx: list[tuple[int, str, re.Pattern[str]]]
    quote_labels: set[str]
    frame_labels: set[str]
    element_labels: set[str]
    frame_rx: list[re.Pattern[str]]
    actions: list[str]
    cues: dict[str, list[str]]
    given: dict[str, str]
    stop: frozenset[str]
    restoration: list[str]
    verdicts: list[tuple[str, int]]


def _block(tp: dict[str, Any], key: str, lang: str) -> Any:
    return ((tp.get(key) or {}).get(lang)) or {}


def _context(tp: dict[str, Any], lang: str, given: dict[str, str | None]) -> _Ctx:
    ladder = tp.get("ladder") or {}
    words_by_lang = ladder.get("words") or {}
    if lang not in words_by_lang or any(r not in words_by_lang[lang] for r in RUNGS):
        raise ToolFail(
            f"templates pack has no wording ladder for language '{lang}'",
            hint=f"ladder.words.{lang} needs a word for each of {list(RUNGS)}. Languages in this pack: {sorted(words_by_lang)}.",
        )
    words = [str(words_by_lang[lang][r]) for r in RUNGS]
    rung_rx: list[tuple[int, str, re.Pattern[str]]] = []
    for idx, rung in enumerate(RUNGS):
        phrases = list((_block(ladder, "cues", lang) or {}).get(rung, []))
        phrases += [str(w[rung]) for w in words_by_lang.values() if rung in w]
        for phrase in sorted({textlib.norm(p) for p in phrases if p}, key=len, reverse=True):
            rung_rx.append((idx, phrase, re.compile(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)")))

    templates = _block(tp, "templates", lang)
    frame_labels, element_labels, fragments = set(_GENERIC_LABELS), set(), []

    def literals(pattern: str, element: bool) -> None:
        for frag in re.split(r"\{\w+\}|[\[\]\n]", pattern):
            fragments.append(frag)
            if frag.rstrip().endswith(":"):
                label = textlib.norm(frag).strip(" .,;:()|")
                (element_labels if element else frame_labels).add(label)

    for audience in templates.values() if isinstance(templates, dict) else []:
        for tpl in audience.values() if isinstance(audience, dict) else []:
            if not isinstance(tpl, dict):
                continue
            for name, pattern in (tpl.get("parts") or {}).items():
                literals(str(pattern), name in ELEMENT_PARTS)
            for key in ("item", "short"):
                literals(str(tpl.get(key) or ""), False)
    cues = {k: [textlib.norm(c) for c in v] for k, v in (_block(tp, "required", lang) or {}).items() if isinstance(v, list)}
    for cue in cues.get("source", []) + cues.get("where", []):
        if cue.endswith(":"):
            element_labels.add(cue.rstrip(":").strip())
    actions_pack = tp.get("actions") or {}
    actions = [str(r.get(lang)) for r in actions_pack.get("rules", []) if isinstance(r, dict) and r.get(lang)]
    actions += [str(v.get(lang)) for v in (actions_pack.get("default") or {}).values() if isinstance(v, dict) and v.get(lang)]
    if isinstance(actions_pack.get("life_safety"), dict) and actions_pack["life_safety"].get(lang):
        actions.append(str(actions_pack["life_safety"][lang]))
    approved = actions + list(_strings(_block(tp, "phrases", lang))) + list(_strings(_block(tp, "neutral", lang)))
    approved += [_CAUTION.get(lang, _CAUTION["en"])]
    for phrase in list(approved):
        approved += _sentences(phrase)
    shown = {k: str(v).strip() for k, v in given.items() if v is not None and str(v).strip()}
    vocabulary = list(shown.values()) + approved + fragments
    frame_rx = [rx for rx in (_phrase_rx(p) for p in sorted(set(vocabulary), key=len, reverse=True)) if rx is not None]
    return _Ctx(
        lang=lang, words=words, rung_rx=rung_rx,
        quote_labels={textlib.norm(q) for q in _block(ladder, "quote_labels", lang) or []},
        frame_labels=frame_labels, element_labels=element_labels, frame_rx=frame_rx,
        actions=[textlib.norm(a).rstrip(".!") for a in actions], cues=cues, given=shown,
        stop=frozenset(textlib.STOPWORDS | _ES_STOP),
        restoration=[textlib.norm(c) for c in tp.get("restoration_cues") or []],
        verdicts=[
            (textlib.norm(phrase).strip(" .!?¡¿"), RUNGS.index(rung))
            for rung, phrase in ((_block(tp, "phrases", lang) or {}).get("fact_fallback") or {}).items() if rung in RUNGS and phrase
        ],
    )


def _template(tp: dict[str, Any], lang: str, audience: str, kind: str) -> tuple[dict[str, Any], str]:
    block = _block(tp, "templates", lang)
    if not isinstance(block, dict) or not block:
        raise ToolFail(
            f"templates pack has no templates for language '{lang}'",
            hint=f"Languages in this pack: {sorted((tp.get('templates') or {}))}. Set language to one of them or add a '{lang}' block.",
        )
    for a, k in ((audience, kind), (audience, "default"), ("public", kind)):
        tpl = (block.get(a) or {}).get(k) if isinstance(block.get(a), dict) else None
        if isinstance(tpl, dict) and isinstance(tpl.get("parts"), dict) and tpl.get("item"):
            return tpl, f"{lang}.{a}.{k}"
    have = sorted(f"{a}.{k}" for a, v in block.items() if isinstance(v, dict) for k in v)
    raise ToolFail(
        f"templates pack has no template for {lang}/{audience}/{kind}",
        hint=f"Templates for '{lang}': {have}. Each needs 'item' and 'parts'.",
    )


def _rung_in(text_norm: str, ctx: _Ctx) -> int | None:
    """The rung a label or phrase names, most doubtful first."""
    return next((rung for rung, _, rx in ctx.rung_rx if rx.search(text_norm)), None)


@dataclass
class _Findings:
    ids: list[str]
    texts: list[str]
    norms: list[str]
    rung: np.ndarray
    raw: np.ndarray
    life: np.ndarray
    p: np.ndarray
    reach: np.ndarray
    tier: np.ndarray
    cols: dict[str, list[Any]]
    used: dict[str, str]
    warnings: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    health: np.ndarray | None = None
    guard: np.ndarray | None = None
    auth: list[str] | None = None
    places: list[set[tuple[str, bool, bool]]] | None = None
    have: np.ndarray | None = None
    flag_no: np.ndarray | None = None
    flag_unknown: np.ndarray | None = None
    rows: np.ndarray | None = None
    E: torch.Tensor | None = None

    @property
    def n(self) -> int:
        return len(self.ids)


def _texty(s: pd.Series) -> bool:
    return not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_bool_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))


def _present(v: Any) -> bool:
    if v is None or isinstance(v, (list, tuple, dict, np.ndarray)):
        return v is not None and len(v) > 0
    try:
        return not pd.isna(v) and str(v).strip() != ""
    except (TypeError, ValueError):
        return True


def _show(name: str, v: Any) -> Any:
    """A table value as it should read inside a message."""
    if not _present(v):
        return None
    if isinstance(v, (list, tuple, np.ndarray)):
        return snippet("; ".join(str(x) for x in v), 120)
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v)).lower()
    if isinstance(v, (int, float, np.integer, np.floating)):
        f = float(v)
        if name in ("lat", "lon"):
            return f"{f:.5f}"
        return f"{int(f):,}" if f == int(f) and name == "customers" else str(sig(f, 4))
    return snippet(v, 120)


_EXAMPLE = "[{'claim_id': 'c1', 'text': 'Power is out in Brightwater', 'verdict': 'confirmed'}]"


class _NoFindings(ToolFail):
    """findings is a table with no rows (e.g. verify_claims early in an as_of replay): nothing to draft from yet."""


def _table(source: Any, what: str) -> pd.DataFrame:
    """core.resolve, plus two cases it mishandles: a JSON string of records (it tries the text as a file
    name and the operating system rejects the length) and any other long string that is not a handle."""
    if isinstance(source, str) and source.strip()[:1] in ("[", "{"):
        try:
            source = json.loads(source)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"{what} looks like JSON but does not parse: {exc}", hint=f"Pass {what} as a list of records, a handle or a file path.") from exc
    hint = f"Pass {what} as a handle such as 'claims.verified', a file path, or records, e.g. {_EXAMPLE}."
    if isinstance(source, str) and len(source.split()) > 3 and not get_store().has(handle_name(source)):
        try:
            exists = Path(source.strip()).expanduser().exists() or Path(source.strip()).suffix.lower() in DATA_EXT
        except OSError:
            exists = False
        if not exists:
            raise ToolFail(f"{what} is text, not a table: '{snippet(source, 60)}'", hint=hint)
    try:
        return resolve(source, what=what)
    except OSError as exc:
        raise ToolFail(f"{what} is not a handle, a file path or records", hint=hint) from exc


def _codeish(value: str) -> bool:
    """A place value that is an identifier ('n2', 'fdr-12', 'pz-a'), not a name ('brightwater', 'zone a'): it holds a digit,
    or short letter groups joined by a hyphen or underscore. Names and codes are only compared with their own kind."""
    return bool(re.search(r"\d", value) or re.fullmatch(r"[^\W\d_]{1,4}(?:[-_][^\W\d_]{1,4})+", value.strip()))


_ZONE_WORD = re.compile(r"(?<!\w)(?:zone|zona|sector|district|distrito|dma|pz|pressure zone)[\s_-]*([a-z0-9]{1,6})(?![\w])")


def _area_codes(plain: str) -> set[str]:
    """The codes an area names: the token after a zone word ('zone b lakeview' -> b, 'pz_a' -> a) and every token with a
    digit ('zone n2' -> n2, 'pin-e102' -> e102 and pin-e102)."""
    out = {m.group(1) for m in _ZONE_WORD.finditer(plain)}
    out |= {t for t in re.split(r"[\s_]+", plain) if re.search(r"\d", t)}
    out |= {seg for t in list(out) for seg in re.split(r"-", t) if re.search(r"\d", seg)}
    return {c for c in out if c}


def _shape(code: str) -> tuple[int, int] | None:
    m = re.fullmatch(r"([^\W\d_]+)(\d+)", code)
    return (len(m.group(1)), len(m.group(2))) if m else None


def _area_mismatch(area: str, places: list[set[tuple[str, bool, bool]]]) -> list[str]:
    """The findings' places that show area= is somewhere else, or [] (CPU string work). An area name is compared with
    place names from the area or zone columns; an area code ('Zone N2', 'PZ-C', or the 'B' of 'Zone B Lakeview') with
    the zone codes, segment by segment ('pz-a' holds the 'a' of 'Zone A'); an asset id only through a segment shaped
    like the area's code ('e1' of 'DMA-E1-B' against 'n2'). Nothing comparable, or any one place that agrees: no warning."""
    plain = textlib.norm(area)
    codes, coded = _area_codes(plain), _codeish(plain)
    squash = lambda t: re.sub(r"[-_\s]+", "", t)  # noqa: E731
    within = lambda a, b: bool(re.search(rf"(?<!\w){re.escape(a)}(?!\w)", b))  # noqa: E731
    shapes = {_shape(c) for c in codes} - {None}
    compared, agree = [], False
    for row in places:
        for v, mentioned, asset in row:
            if not v:
                continue
            segs = set(re.split(r"[-_\s]+", v))
            if asset:
                if not codes or not any(_shape(x) in shapes for x in segs):
                    continue
                compared.append(v)
                agree |= bool(segs & codes)
            elif _codeish(v):
                if not (coded or codes):
                    continue
                compared.append(v)
                agree |= within(v, plain) or within(plain, v) or squash(v) == squash(plain) or bool(segs & codes) or squash(v) in {squash(c) for c in codes}
            elif not coded and not mentioned:
                compared.append(v)
                agree |= within(v, plain) or within(plain, v)
    return [] if agree or not compared else sorted(set(compared))


def _place_values(v: Any) -> set[str]:
    if isinstance(v, (list, tuple, np.ndarray)):
        return {textlib.norm(x) for x in v if _present(x)}
    if not _present(v):
        return set()
    text = str(v).strip()
    if text[:1] == "[":
        try:
            return {textlib.norm(x) for x in json.loads(text) if _present(x)}
        except (json.JSONDecodeError, TypeError):
            pass
    return {textlib.norm(text)}


def _load_findings(findings: Any, tp: dict[str, Any], words: list[str]) -> _Findings:
    df = _table(findings, "findings")
    if not len(df):
        raise _NoFindings("findings has no rows", hint=f"Pass at least one finding, e.g. {_EXAMPLE}.")
    had_id = "_id" in df.columns
    lower = {str(c).lower(): str(c) for c in df.columns}
    df, id_col = ensure_id(df)
    warnings: list[str] = []
    if id_col == "_id" and not had_id:
        named = next((lower[n] for n in _ROLE_NAMES["id"] if n in lower), None)
        warnings.append(
            f"'{named}' has duplicate or missing values: rows are cited as r1, r2, ..." if named
            else "findings have no id column: rows are cited as r1, r2, ..."
        )
    columns = [str(c) for c in df.columns][:30]

    def col(*names: str, texty: bool | None = None) -> str | None:
        for name in names:
            c = lower.get(name)
            if c is not None and c != id_col and (texty is None or _texty(df[c]) == texty):
                return c
        return None

    def labels(c: str) -> bool:
        s = df[c]
        return pd.api.types.is_bool_dtype(s) or not (pd.api.types.is_numeric_dtype(s) or pd.api.types.is_datetime64_any_dtype(s))

    verdict_col = next((lower[n] for n in ("verdict", "authenticity", "status", "decision") if n in lower and lower[n] != id_col and labels(lower[n])), None)
    p_col = next((lower[n] for n in ("p", "p_true", "prob", "probability", "posterior") if n in lower and lower[n] != id_col), None)
    p = np.full(len(df), np.nan)
    if p_col:
        p = pd.to_numeric(df[p_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        if df[p_col].notna().any() and not np.isfinite(p).any():
            raise ToolFail(
                f"'{p_col}' is not numeric", hint=f"p is a probability between 0 and 1, e.g. 0.92. First values: {[snippet(v, 20) for v in df[p_col].dropna().tolist()[:3]]}"
            )

    verdict_words = (
        {str(v).strip().lower() for v in df[verdict_col].tolist() if _present(v)} if verdict_col else set()
    )
    auth = bool(verdict_words) and verdict_words <= AUTH_VERDICTS or {"reply", "signature", "nearest"} <= set(lower)
    if auth:
        if "message" not in lower:
            raise ToolFail(
                "findings is a check_authenticity table without message text",
                hint="Run check_authenticity again (it now saves message and official_text), or pass findings with the circulating text in a text column.",
            )
        text_col = lower["message"]
    else:
        saved = (df.attrs.get("roles") or {}).get("text")
        text_col = saved if saved in df.columns and str(saved).lower() != "reply" else col(*_ROLE_NAMES["text"], "hazard", "label", "name", "finding", "issue", texty=True)
        if text_col is None:
            guess = roles(df).text
            text_col = guess if guess not in (None, id_col, verdict_col, lower.get("reply")) else None
    if text_col is None:
        raise ToolFail(
            "findings have no text or label column",
            hint=f"Add a 'text' column holding each finding in one sentence (or 'hazard' for task rows). Columns: {columns}",
        )
    if verdict_col is None and p_col is None:
        raise ToolFail(
            "findings have no 'verdict' or 'p' column",
            hint=f"Pass rows from verify_claims (triage keeps its columns), or add verdict ({'|'.join(RUNGS[::-1])}) or p (0-1) to each record. Columns: {columns}",
        )

    n = len(df)
    ids = [str(v) for v in df[id_col].tolist()]
    raw_text = ["" if not _present(v) else _clean(v) for v in df[text_col].tolist()]
    auth_fact: list[Any] | None = None
    if auth:
        verdict_list = [str(v).strip().lower() if _present(v) else "" for v in df[verdict_col].tolist()] if verdict_col else [""] * n
        off_col = lower.get("official_text")
        off_list = df[off_col].tolist() if off_col else [None] * n
        auth_fact = [None] * n
        for i in range(n):
            if verdict_list[i] == "altered_from_official" and _present(off_list[i]) and raw_text[i]:
                raw_text[i], auth_fact[i] = _altered_parts(raw_text[i], str(off_list[i]))
        flag_col = lower.get("flags")
        unsigned = [bool(flag_col) and _present(v) and "UNSIGNED_STATEMENT" in str(v) for v in (df[flag_col].tolist() if flag_col else [None] * n)]
        for i in range(n):
            if unsigned[i]:
                auth_fact[i] = None
    texts = [_one_sentence(t) for t in raw_text]
    empty = sum(1 for t in texts if not t)
    if empty:
        warnings.append(f"{empty} findings skipped: no text")
    used = {"id": id_col, "text": text_col}

    ladder = tp.get("ladder") or {}
    aliases = {str(k).lower(): str(v).lower() for k, v in (ladder.get("aliases") or {}).items()}
    v_idx = np.full(n, -1, dtype=np.int64)
    verdict_vals: list[str] = [""] * n
    if verdict_col:
        used["verdict"] = verdict_col
        unknown: set[str] = set()
        for i, v in enumerate(df[verdict_col].tolist()):
            if not _present(v):
                continue
            name = re.sub(r"[\s-]+", "_", str(v).strip().lower())
            verdict_vals[i] = name
            name = name if name in RUNGS else aliases.get(name, "")
            if name in RUNGS:
                v_idx[i] = RUNGS.index(name)
            else:
                unknown.add(str(v))
        if unknown:
            warnings.append(
                f"verdict values {sorted(unknown)[:4]} are not on the ladder ({'|'.join(RUNGS[::-1])}): worded from p, or Unverified without p"
            )
    if p_col:
        used["p"] = p_col
    if auth and any(unsigned):
        weak = [i for i in range(n) if unsigned[i] and verdict_vals[i] in AUTH_OFFICIAL]
        for i in weak:
            verdict_vals[i], v_idx[i] = "unsigned_statement", RUNGS.index("unverified")
        if weak:
            warnings.append(
                f"{len(weak)} messages match only an unsigned registry row ({', '.join(ids[i] for i in weak[:3])}): worded Unverified, "
                "never used as an official fact; sign the statement with sign_message"
            )

    bands = ladder.get("bands") or {}
    try:
        bounds = [float(bands[r]) for r in ("unlikely", "unverified", "probable", "confirmed")]
    except (KeyError, TypeError, ValueError) as exc:
        raise ToolFail("templates pack ladder.bands is incomplete", hint="ladder.bands needs numbers for unlikely, unverified, probable, confirmed.") from exc
    if any(b >= a for b, a in zip(bounds, bounds[1:])) or not (0 <= bounds[0] and bounds[-1] <= 1):
        raise ToolFail("templates pack ladder.bands must rise from unlikely to confirmed within 0-1", hint="Example: unlikely 0.1, unverified 0.3, probable 0.7, confirmed 0.9.")
    p_t = device.tensor(p)
    if bool(((p_t < 0) | (p_t > 1)).any()):
        raise ToolFail(f"'{p_col}' holds values outside 0-1", hint="p is a probability between 0 and 1; divide percentages by 100.")
    no_p = torch.isnan(p_t)
    rung_p = torch.bucketize(torch.nan_to_num(p_t, nan=0.5), device.tensor(bounds), right=True)
    v_t = device.tensor(v_idx, dtype=None)
    raw = device.numpy(torch.where(v_t >= 0, v_t, torch.where(no_p, torch.full_like(rung_p, 2), rung_p))).astype(np.int64)

    action_col = col("action", texty=True)
    actions = [str(v).strip().lower() if _present(v) else "" for v in df[action_col].tolist()] if action_col else [""] * n
    p_rung = device.numpy(rung_p).astype(np.int64)
    conflicts: list[str] = []
    for i in np.flatnonzero(v_idx >= 0):
        v, why, cands = int(v_idx[i]), [], [int(v_idx[i])]
        if np.isfinite(p[i]) and abs(v - int(p_rung[i])) >= 2:
            why.append(f"p {sig(p[i], 2)}")
            cands.append(int(p_rung[i]))
        if (v >= 3 and actions[i] == "auto_dismiss") or (v == 0 and actions[i] == "auto_confirm"):
            why.append(f"action {actions[i]}")
            cands.append(2)
        if not why:
            continue
        cautious = 2 if min(cands) <= 2 <= max(cands) else min(cands, key=lambda r: abs(r - 2))
        if cautious == v:
            continue
        raw[i] = cautious
        conflicts.append(f"finding {ids[i]}: verdict {RUNGS[v]} disagrees with {' / '.join(why)}: worded {words[cautious]}")
    if conflicts:
        warnings += conflicts[:3] + ([f"{len(conflicts) - 3} more findings whose verdict disagrees with p or action: worded closer to Unverified"] if len(conflicts) > 3 else [])

    ls = safety.life_safety(df, text_col=text_col)
    life = ls.state == 1
    flag_states = [safety.flag_state(df[c])[0] for c in safety.FLAG_COLUMNS if c in df.columns]
    flag_no = (np.any([f == 0 for f in flag_states], axis=0) & ~np.any([f == 1 for f in flag_states], axis=0)) if flag_states else np.zeros(n, dtype=bool)
    guard = life.copy()
    if any(c in df.columns for c in safety.FLAG_COLUMNS):
        unknown = (ls.state == -1) & ~life & (raw <= 1)
        if unknown.any():
            warnings.append(
                f"{int(unknown.sum())} findings worded False or Unlikely have no life-safety status "
                f"({', '.join(ids[i] for i in np.flatnonzero(unknown)[:3])}): confirm none is a danger to life before sending"
            )
    tier_col = col("tier", texty=False)
    tier = np.full(n, 99.0)
    if tier_col:
        tier_val = pd.to_numeric(df[tier_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        tier = np.where(np.isfinite(tier_val), tier_val, 99.0)
        used["tier"] = tier_col
    flag_cols = [c for c in ls.cols if c in safety.FLAG_COLUMNS]
    flagged_by = ", ".join(flag_cols) or ("tier = 0" if "tier" in ls.cols else "")
    if not flagged_by:
        used["life_safety"] = f"keyword scan of '{text_col}'"
    else:
        used["life_safety"] = flagged_by + (f"; plus {ls.by_text} rows by hazard words in '{text_col}'" if ls.by_text else "")
    health = safety.public_health(df) == 1

    rung = np.where(guard & (raw < 2), 2, raw).astype(np.int64)

    reach_col = col("n_reports", "reports", "n_sources", texty=False)
    if reach_col:
        reach = np.nan_to_num(pd.to_numeric(df[reach_col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan))
    else:
        reach = np.nan_to_num(device.numpy(torch.abs(p_t - 0.5)))

    cols: dict[str, list[Any]] = {}
    found = roles(df)
    hazard_col = col("hazard", "sig_hazard", texty=True)
    fact_names = ("official_text", "fact", "correction", "correct_text") if auth else ("fact", "correction", "correct_text")
    for name, source in (
        ("asset", col("asset_id", "asset")), ("lat", found.lat), ("lon", found.lon), ("tier", tier_col),
        ("customers", col("customers")), ("skill", col("skill")), ("work_min", col("work_min")), ("hazard", hazard_col),
        ("n_evidence", col("n_evidence")), ("n_independent", col("n_independent")), ("drivers", col("drivers")),
        ("next_check", col("next_check")), ("fact", col(*fact_names, texty=True)),
        ("claim_type", col("claim_type", "sig_claim_type")),
    ):
        if source and source != text_col:
            cols[name] = df[source].tolist()
    if auth_fact is not None:
        cols["fact"] = auth_fact
    places: list[set[tuple[str, bool, bool]]] = [set() for _ in range(n)]
    for name in PLACE_COLUMNS + ASSET_PLACE_COLUMNS:
        if name in lower and lower[name] not in (id_col, text_col):
            for i, v in enumerate(df[lower[name]].tolist()):
                places[i] |= {(x, name == "sig_places", name in ASSET_PLACE_COLUMNS) for x in _place_values(v)}
    assumptions = []
    if bool(((v_t < 0) & ~no_p).any()):
        assumptions.append(
            f"wording from p uses the pack's bands: Confirmed >= {bounds[3]:g}, Likely >= {bounds[2]:g}, Unverified >= {bounds[1]:g}, Unlikely >= {bounds[0]:g}"
        )
    missing = int(((v_t < 0) & no_p).sum())
    if missing:
        warnings.append(f"{missing} findings have no usable verdict or p: worded Unverified")
    return _Findings(
        ids=ids, texts=texts, norms=[textlib.norm(t) for t in texts], rung=rung, raw=raw, life=life, p=p, reach=reach, tier=tier,
        cols=cols, used=used, warnings=warnings, assumptions=assumptions, health=health, guard=guard,
        auth=verdict_vals if auth else None, places=places, flag_no=flag_no,
        flag_unknown=(ls.state == -1) if flag_states else np.zeros(n, dtype=bool),
    )


_SIGNATURE_VERBS = frozenset("is are was has have will must leave stay use go".split())


def _signature(sentence: str, names: list[str]) -> bool:
    plain = sentence.strip().rstrip(".!")
    if not plain:
        return True
    if textlib.norm(plain) in names:
        return True
    words = plain.split()
    return (
        len(words) <= 5 and not re.search(r"\d", plain) and bool(_NAME.fullmatch(plain))
        and not any(w.lower().strip(",;:") in _SIGNATURE_VERBS for w in words)
    )


def _load_facts(
    facts: Any, limit: int, as_of: float | None = None, sender: str | None = None
) -> tuple[list[dict[str, Any]], list[str], dict[str, str], list[str]]:
    """Facts as sentences: [{text, tag, source}], the full fact texts, columns used, warnings.

    A statement table (supersedes or expires_at column) keeps only the rows in force at as_of (default: its newest
    time; core.registry); rows issued after as_of are left out of any table with times."""
    if facts is None:
        return [], [], {}, []
    if isinstance(facts, str) and facts.strip()[:1] in ("[", "{"):
        try:
            facts = json.loads(facts)
        except json.JSONDecodeError as exc:
            raise ToolFail(f"facts looks like JSON but does not parse: {exc}", hint="Pass facts as a handle, a file path, records with a text column, or plain sentences.") from exc
    if isinstance(facts, str):
        text = facts.strip()
        known = get_store().has(handle_name(text)) or text.startswith(("@", "ds:"))
        try:
            is_file = looks_like_path(text) and Path(text).expanduser().exists()
        except OSError:
            is_file = False
        if " " in text and not known and not is_file:
            df = pd.DataFrame({"text": [text]})
        else:
            df = _table(text, "facts")
    elif isinstance(facts, (list, tuple)) and facts and all(isinstance(f, str) for f in facts):
        df = pd.DataFrame({"text": [str(f) for f in facts]})
    else:
        df = _table(facts, "facts")
    found = roles(df)
    if not found.text:
        raise ToolFail(
            "facts have no text column",
            hint=f"Pass official statements with a 'text' column, or plain sentences. Columns: {[str(c) for c in df.columns][:30]}",
        )
    warnings: list[str] = []
    statement = registry.statement_columns(df)
    time_col = (statement or {}).get("time") or found.time
    if statement is not None or (as_of is not None and time_col):
        times = seconds(df[time_col]) if time_col else np.full(len(df), np.nan)
        at = as_of if as_of is not None else (float(np.nanmax(times)) if np.isfinite(times).any() else float("nan"))
        cur = registry.table_currency(df, at)
        stale = int(np.isin(cur.status, (registry.SUPERSEDED, registry.EXPIRED)).sum())
        early = int((cur.status == registry.NOT_ISSUED).sum())
        if stale:
            warnings.append(f"{stale} superseded or expired statements left out of the facts")
        if early:
            warnings.append(f"{early} statements issued after as_of left out of the facts")
        df = df[cur.status == registry.CURRENT].reset_index(drop=True)
    df, id_col = ensure_id(df)
    source_col = found.source if found.source and found.source != found.text and found.source in df.columns else None
    rows, full = [], []
    scope = registry.scopes(df)
    topic_col = next((c for c in df.columns if str(c).lower() in ("topic", "subject")), None)
    topics = df[topic_col].tolist() if topic_col is not None else [None] * len(df)
    for fid, text, source, where, topic in zip(df[id_col].tolist(), df[found.text].tolist(), df[source_col].tolist() if source_col else [None] * len(df),
                                               scope, topics):
        if not _present(text):
            continue
        text = _clean(text)
        full.append(text)
        names = [textlib.norm(x) for x in (source, sender) if _present(x)]
        own = []
        for sentence in _sentences(text):
            if _signature(sentence, names):
                continue
            own.append(sentence)
            rows.append({"text": sentence, "tag": str(fid), "source": str(source) if _present(source) else None, "scope": where,
                         "topic": str(topic).strip() if _present(topic) else None})
        if 2 <= len(own) <= 4 and sum(map(len, own)) <= 400:
            rows.append({**rows[-1], "text": " ".join(own), "whole": True})
    if not rows and len(df):
        warnings.append(f"facts hold no text in '{found.text}': only the findings were used for the support check")
    if len(rows) > limit:
        warnings.append(f"facts cut to the first {limit:,} of {len(rows):,} sentences for the support check")
        rows = rows[:limit]
    used = {"facts_text": found.text, **({"facts_source": source_col} if source_col else {})}
    return rows, full, used, warnings


def _order(fd: _Findings, use: list[str], corrective: bool) -> list[int]:
    """Row indices that may be reported, most important first.

    Updates, holding statements and every internal list: life safety first and always eligible, then tier,
    then the template's rung order, then reach. Correction, rumor-control and retraction templates: tier,
    then rung order (what is established false first), then life safety FIRST within a rung, then reach.
    A life-safety finding is never worded below Unverified, so a template that only reports False and
    Unlikely never lists one. Four stable sorts on the compute device, least significant key first, so
    ties keep table order on CPU and GPU alike.
    """
    rank = np.full(len(RUNGS), len(use), dtype=np.int64)
    for i, name in enumerate(use):
        rank[RUNGS.index(name)] = i
    use_rank = device.tensor(rank, dtype=None)[device.tensor(fd.rung, dtype=None)]
    life = device.tensor(fd.life, dtype=None)
    has_text = device.tensor(np.array([bool(t) for t in fd.texts], dtype=bool), dtype=None)
    always = life if not corrective else torch.zeros_like(life)
    eligible = has_text & ((use_rank < len(use)) | always)
    reach, rung_key, tier, not_life = device.tensor(-fd.reach), use_rank.to(device.F64), device.tensor(fd.tier), (~life).to(device.F64)
    keys = (reach, not_life, rung_key, tier) if corrective else (reach, rung_key, tier, not_life)
    order = torch.arange(fd.n, device=device.get())
    for key in keys:
        order = order[torch.argsort(key[order], stable=True)]
    return device.numpy(order[eligible[order]]).tolist()


@dataclass
class _Seg:
    text: str
    core: str
    claim: bool
    rung: int | None = None
    quoted: bool = False
    cues: tuple[tuple[int, str], ...] = ()
    finding: int | None = None
    sure: bool = False
    quote: bool = False
    given: bool = False
    tag: str | None = None


_LABEL = re.compile(r"^\s*([A-Za-zÀ-ÿ¿¡][^:.!?\n]{0,44}?)\s*:\s+(?=\S)")
_NAME = re.compile(r"(?:(?:[A-ZÁÉÍÓÚÑ][\w&.'’-]*|of|the|and|de|del|la|y|&)\s+){0,4}[A-ZÁÉÍÓÚÑ][\w&.'’-]*")


def _is_frame(core: str, ctx: _Ctx) -> bool:
    """True when nothing is left once given elements, approved phrases and template wording are removed."""
    left = textlib.norm(core)
    for rx in ctx.frame_rx:
        left = rx.sub(" ", left)
    return not [t for t in re.findall(r"[^\W_]+", left) if t not in ctx.stop]


_DENIAL = re.compile(
    r"(?:this|that|it|the (?:claim|rumou?r|report|message|post))(?: (?:claim|rumou?r|report|message|post))? (?:is|was) "
    r"(?:false|not true|untrue|fake|a hoax|incorrect|wrong|a lie)|not true|false|untrue|fake|"
    r"(?:esto|eso|este rumor|esta afirmaci[oó]n|el rumor|la afirmaci[oó]n) (?:es|era) (?:falso|falsa|mentira|incorrecto|incorrecta|un bulo)|"
    r"(?:esto |eso )?no es (?:cierto|verdad)|falso|mentira"
)


def _clauses_supported(core: str, premises: list[str], ent_min: float) -> bool:
    """True when a sentence of two to four clauses has every clause entailed by one of `premises` with the same
    identifiers and figures (inference on the compute device, one batch)."""
    parts = [x.strip(" ,;.") for x in re.split(r",\s+|;\s+|\s+(?:and|y)\s+", core) if textlib.tokens(x)]
    if not (2 <= len(parts) <= 4) or not premises:
        return False
    premises = [x[:500] for x in premises]
    probs, _ = models.nli([x for _ in parts for x in premises], [part for part in parts for _ in premises])
    if probs is None:
        return False
    k = len(premises)
    return all(any(float(probs[i * k + m, 0]) >= ent_min and _covers(part, premises[m]) for m in range(k)) for i, part in enumerate(parts))


_CALL_TO_ACTION = re.compile(
    r"^\s*(?:please\s+|pls\s+)?(?:share|forward|repost|retweet|spread|tell|stock up|buy|withdraw|text|call|go|get|comparta|comparte|"
    r"reenv[ií]e|reenvia|difunda|compre|llame)(?!\w)", re.I)


def _without_calls(text: str) -> str:
    """The claim without the clauses that tell the reader to act on it; the whole text when nothing else is left."""
    parts = [x for x in re.split(r";\s+|(?<=[.!?])\s+", text) if x.strip()]
    kept = [x for x in parts if not _CALL_TO_ACTION.match(x)]
    return re.sub(r"[.!?;]+$", "", "; ".join(x.rstrip(" .!?;") for x in kept)) if kept and len(kept) < len(parts) else text


_JUDGING = frozenset("rumour rumor rumours rumors claim claims report reports reported story stories post posts message messages saying says said".split())


def _names_finding(sentence: str, finding: str, ctx: _Ctx) -> bool:
    """Does a hedged or judging sentence restate a finding in the finding's own words? Its words, without ladder cues
    ('false', 'unverified') and words for a report ('rumour', 'claim'), are at least two and three quarters of them are
    in the finding (five-letter stems), with the same identifiers (CPU string work)."""
    cue_words = {w for _, phrase, _ in ctx.rung_rx for w in phrase.split()} | _JUDGING
    stems = lambda t: [w[:5] for w in textlib.tokens(t) if w not in cue_words]  # noqa: E731
    mine, theirs = stems(sentence), set(stems(finding))
    return len(set(mine)) >= 2 and sum(w in theirs for w in set(mine)) >= 0.75 * len(set(mine)) and _covers(sentence, finding)


def _part_of_action(core: str, ctx: _Ctx) -> bool:
    """An instruction made only of the words of one approved action ('Stay away from downed lines.' from 'Stay away from
    downed lines and call 911.'): it asserts nothing, as the whole action does not. A negation or a turning word the
    action does not have makes it another instruction ('Do not call 911.')."""
    if not _instructs(core):
        return False
    mine, every = set(textlib.tokens(core)), set(textlib.tokens(core, drop_stop=False))
    if not mine:
        return False
    for action in ctx.actions:
        theirs = set(textlib.tokens(action, drop_stop=False))
        if mine <= theirs and not ((every & (_NEG_WORDS | _TURNING)) - theirs):
            return True
    return False


def _draft_segments(text: str, ctx: _Ctx, limit: int, known: Any = None) -> list[_Seg]:
    """Split a draft into sentences and read their labels. `known(core)` says whether the content of a short
    'Source:' or 'Area:' line is one of the given elements or appears in the facts or findings."""
    segs: list[_Seg] = []
    verdicts: list[int | None] = []
    for sentence in _sentences(text)[:limit]:
        core, rung, quoted, element = sentence.strip(), None, False, False
        for _ in range(3):
            m = _LABEL.match(core)
            if not m or len(m.group(1).split()) > 5:
                break
            label = textlib.norm(m.group(1)).strip(" ()")
            named = None if label in ctx.quote_labels else _rung_in(label, ctx)
            if named is not None:
                rung = named
            elif label in ctx.quote_labels:
                quoted = True
            elif label in ctx.element_labels:
                element = True
            elif label not in ctx.frame_labels and label != textlib.norm(ctx.given.get("sender", "\0")) and not _NAME.fullmatch(m.group(1).strip()):
                break
            core = core[m.end() :]
        named_element = element and len(core.split()) <= 8 and (known is None or known(core))
        claim = bool(re.search(r"\w", core)) and not named_element and not _is_frame(core, ctx) and not _part_of_action(core, ctx)
        plain = textlib.norm(core).strip(" .!?¡¿")
        verdict = next((r for phrase, r in ctx.verdicts if plain == phrase), 0 if _DENIAL.fullmatch(plain) else None)
        if verdict is not None and rung is None and not quoted:
            claim = False
        else:
            verdict = None
        cues: tuple[tuple[int, str], ...] = ()
        if claim and rung is None:
            low = textlib.norm(core if quoted else sentence)
            cues = tuple((r, phrase) for r, phrase, rx in ctx.rung_rx if rx.search(low))
        segs.append(_Seg(sentence, core, claim, rung, quoted, cues))
        verdicts.append(verdict)
    for i, verdict in enumerate(verdicts):
        if verdict is None:
            continue
        before = segs[i - 1] if i > 0 and segs[i - 1].claim else None
        after = segs[i + 1] if i + 1 < len(segs) and segs[i + 1].claim else None
        target = before if before is not None and before.quoted else after if after is not None and after.quoted else before
        if target is not None:
            target.rung = verdict if target.rung is None else min(target.rung, verdict)
    return segs


def _same(a: str, b: str) -> bool:
    return textlib.norm(a).rstrip(".!? ") == textlib.norm(b).rstrip(".!? ")


_KEY = re.compile(r"(?<![\w.])(?:[^\W\d_]+[-_]?)?\d\w*(?:[.,-]\d+)*%?")


@lru_cache(maxsize=8192)
def _keys(text: str) -> tuple[frozenset[str], tuple[str, ...]]:
    """Identifiers and figures in a text (FDR0004, 4,200, 40%), times aside: (canonical keys, as written in lower case).

    Embeddings and inference blur these (they read FDR1904 as FDR0004), so they are matched exactly on the CPU.
    """
    for _, raw in _times(text):
        text = text.replace(raw, " ")
    raws = tuple(k.lower().rstrip(".,-") for k in _KEY.findall(text))
    return frozenset(re.sub(r"(?<=\d)[.,](?=\d)", "", k) for k in raws), raws


def _covers(sentence: str, other: str, names_only: bool = False) -> bool:
    """True when every identifier or figure in the sentence is also in the other text ('feeder 12' matches 'FDR-12').

    With names_only, plain figures are ignored: two texts about the same feeder may well contradict on a number.
    """
    mine, theirs = _keys(sentence)[0], _keys(other)[0]
    digits = {re.sub(r"\D", "", k).lstrip("0") for k in theirs}

    def figure(key: str) -> bool:
        return bool(re.fullmatch(r"\d[\d.,]*%?", key))

    return all(k in theirs or (figure(k) and (names_only or re.sub(r"\D", "", k).lstrip("0") in digits)) for k in mine)


_WORD_RAW = re.compile(r"[^\W_]+(?:[-'’][^\W_]+)*")
_PLACE_PREP = frozenset("on in at near across along behind beside outside inside off by en cerca sobre frente junto tras".split())
_ARTICLES = frozenset("the a an el la los las un una de del".split())
_ASSET_NOUN = frozenset(
    "feeder circuit substation transformer pole unit line lateral zone district route highway road shelter "
    "alimentador circuito subestación subestacion transformador poste línea linea zona distrito ruta carretera refugio".split()
)


def _elsewhere(a: str, b: str) -> bool:
    """True when two texts say a like thing about DIFFERENT places or things: 'Wire down on Main Street' and
    'Wire down on Oak Street'. The inference model calls such pairs contradictory in both directions with
    near certainty, so they are told apart here, on the CPU: the texts are aligned word by word and a stretch
    that was swapped counts as a name when it is capitalised mid-sentence, is an identifier (letters and
    digits), or follows a word of place ('on', 'near the', 'en') or an asset noun ('feeder 12'). Times, plain
    figures and predicates ('safe' against 'contaminated', 'out' against 'restored', '9 PM' against '10 PM')
    are not names, so real contradictions are kept."""
    for text in (a, b):
        for _, raw in _times(text):
            a, b = a.replace(raw, " "), b.replace(raw, " ")
    ta, tb = _WORD_RAW.findall(a), _WORD_RAW.findall(b)
    la, lb = [t.lower() for t in ta], [t.lower() for t in tb]

    def name(tokens: list[str], lower: list[str], start: int, stop: int) -> bool:
        proper = all(
            (t[:1].isupper() and start + k > 0) or (any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t))
            for k, t in enumerate(tokens[start:stop])
        )
        at = start - 1
        while at >= 0 and lower[at] in _ARTICLES:
            at -= 1
        ident = any(ch.isdigit() or ch.isupper() for t in tokens[start:stop] for ch in t[:1] + "".join(c for c in t if c.isdigit()))
        return proper or (at >= 0 and (lower[at] in _PLACE_PREP or (lower[at] in _ASSET_NOUN and ident)))

    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, la, lb, autojunk=False).get_opcodes():
        if tag == "replace" and name(ta, la, i1, i2) and name(tb, lb, j1, j2):
            return True
    return False


def _ranked(pairs: list[tuple[int, float]], eps: float = 1e-4) -> list[tuple[int, float]]:
    """(index, score) pairs, highest score first. Scores within `eps` of each other count as tied and go by index:
    a CPU and a GPU differ in the last digits of a cosine or a probability, and look-alike rows (the same outage
    on forty feeders) sit that close together, so the raw order would not be the same on both."""
    pairs = sorted(pairs, key=lambda p: (-p[1], p[0]))
    out: list[tuple[int, float]] = []
    start = 0
    while start < len(pairs):
        stop = start + 1
        while stop < len(pairs) and pairs[start][1] - pairs[stop][1] <= eps:
            stop += 1
        out += sorted(pairs[start:stop], key=lambda p: p[0])
        start = stop
    return out


_DANGER_WORD = (
    r"(?:danger\w*|risk\w*|hazard\w*|threat\w*|emergenc\w*|injur\w*|hurt|harm\w*|(?:en)?trap\w*|stuck|pinned|rescue\w*|"
    r"victims?|casualt\w*|fires?|flames?|smoke|burning|explo\w*|live|energi[sz]ed|spark\w*|arcing|electrocut\w*|wires?|"
    r"lines?|cables?|poles?|down|fallen|gas|leak\w*|flood\w*|collaps\w*|peligr\w*|riesgo\w*|herid\w*|atrapad\w*|"
    r"emergencia\w*|incendio\w*|fuego|humo|explot\w*|fuga\w*|inunda\w*|victimas?|lesionad\w*|caid[oa]s?)"
)
_STRONG_DENIAL = re.compile(
    r"(?<!\w)(?:false|not true|untrue|incorrect|unfounded|baseless|debunked|fake|hoax|false alarm|all clear|harmless|"
    r"unhurt|unharmed|uninjured|did not happen|didn't happen|never happened|not happening|ignore|disregard|"
    r"(?:do not|don't|dont) (?:believe|trust|share)|nothing to worry about|no cause for (?:concern|alarm)|out of danger|"
    r"safe and sound|back to normal|falso|falsa|mentira|bulo|no es cierto|no es verdad|no crea[ns]?|ignore[ns]?|"
    r"fuera de peligro|a salvo|sin novedad|ilesos?|ilesas?)(?!\w)"
)
_NEGATED_DANGER = re.compile(
    r"(?<!\w)(?:(?:no one|no-one|noone|nobody|nadie|not anyone|none of (?:them|us|the \w+))\s+(?:[\w']+\s+){0,2}"
    r"|(?:no|(?<!do )(?<!does )not|never|without|sin|ning[uú]n\w*|nunca)\s+(?:[\w']+\s+)?)" + _DANGER_WORD + r"(?!\w)"
)
_ALL_CLEAR = re.compile(
    r"(?<!\w)(?:is|are|was|were|be|been|remain|remains|remained|stays?|now|all|everyone|everybody|everything|esta|estan|"
    r"estaba|estaban|sigue|siguen|todos|todo)\s+(?:now\s+|all\s+|completely\s+|perfectly\s+|totally\s+|still\s+|ya\s+|"
    r"muy\s+)?(?:safe|fine|ok|okay|clear|intact|normal|empty|unharmed|under control|bien|segur[oa]s?|vaci[oa]s?|"
    r"bajo control|intact[oa]s?)(?!\w)"
)
_BLANKET = frozenset(
    "everyone everybody anyone anybody nobody noone one people person persons resident residents customers family families "
    "there here area areas zone neighborhood neighbourhood community town city place places risk danger dangerous safe safely "
    "fine ok okay all clear hurt harmed harm injured injuries injury unhurt unharmed nothing everything else false untrue fake "
    "hoax rumor rumors rumour rumours true report reports claim claims story stories incorrect wrong happened happening "
    "anywhere everywhere needs need needed rescue rescued help normal intact well "
    "nadie todos todas todo nada peligro peligroso seguro seguros segura seguras salvo salvos bien aqui alli ahi zona falso "
    "falsa mentira bulo cierto verdad riesgo corre corren ninguno ninguna".split()
)
_DANGER_KINDS = tuple((kind, re.compile(rf"(?<!\w)(?:{rx})(?!\w)")) for kind, rx in (
    ("wire", r"wires?|lines?|cables?|poles?|cables?\s+ca[ií]dos?|wire_down"),
    ("trap", r"(?:en)?trap\w*|stuck|pinned|atrapad\w*"),
    ("expl", r"explo\w*|explot\w*|blast\w*"),
    ("fire", r"fires?|flames?|burn\w*|smok\w*|incendi\w*|fuego|humo|llamas?"),
    ("live", r"live|energi[sz]ed|spark\w*|arcing|chispas?"),
    ("gas", r"gas|gas_leak"),
    ("flood", r"flood\w*|inunda\w*"),
))
_NOT_ANCHOR = frozenset(
    (_STREET + "|" + _STREET_LOW).lower().split("|")
    + "calle avenida north south east west norte sur este oeste i we our you".split()
) | _ASSET_NOUN | _ORG_WORDS


_INSTRUCTION = re.compile(
    r"^\s*(?:please\s+|por favor\s+)?(?:do not|don't|dont|never|avoid|stay|keep|call|go|leave|use|move|report|check|turn|"
    r"unplug|evacuate|seek|follow|stop|wait|watch|treat|assume|be|get|text|dial|if|when|until|si|cuando|hasta que|"
    r"no (?:toque|toquen|se acerque|se acerquen|salga|use)|"
    r"evite|eviten|llame|llamen|alejese|alejense|mantengase|mantenganse|salga|salgan|vaya|vayan|tenga|tengan)(?!\w)"
    r"|(?<!\w)(?:should|must|shall|ought to|needs? to|has to|have to|debe|deben|tiene que|tienen que)(?!\w)"
)


_CLAUSE = re.compile(r"[,;:]|(?<!\w)(?:and|but|so|y|pero|asi que)(?!\w)")


def _clauses(core: str) -> list[tuple[str, bool]]:
    """(clause, is an instruction) for each clause of the folded sentence."""
    return [(c, bool(_INSTRUCTION.search(c))) for c in (x.strip() for x in _CLAUSE.split(safety.fold(core))) if c]


def _instructs(core: str) -> bool:
    """Every clause tells the reader what to do ('If you see a wire, do not go near it.'): the sentence asserts nothing."""
    parts = _clauses(core)
    return bool(parts) and all(is_ins for _, is_ins in parts)


def _denial(core: str) -> str | None:
    """The words with which a sentence says there is no danger, or None. Read clause by clause: an instruction ('Do not
    touch the wire', 'nobody should go near it') asserts nothing, except when it tells the reader to dismiss a report
    ('Ignore ...', 'Do not believe ...'); 'There is no fire on Oak Street, so residents should stay home' still denies."""
    low = safety.fold(core)
    strong = _STRONG_DENIAL.search(low)
    if strong:
        return strong.group(0)
    for clause, is_ins in _clauses(core):
        if is_ins:
            continue
        hit = _NEGATED_DANGER.search(clause) or _ALL_CLEAR.search(clause)
        if hit:
            return hit.group(0)
    return None


def _kinds(text: str) -> set[str]:
    low = safety.fold(text)
    return {kind for kind, rx in _DANGER_KINDS if rx.search(low)}


def _names(text: str, skip: set[str]) -> set[str]:
    """Names and identifiers in a text, folded: a capitalised word that does not open the text ('Oak', 'Pine'), or a
    token of letters and digits ('SUB02'). Street words, asset nouns, organisation words and `skip` are left out."""
    out: set[str] = set()
    for k, tok in enumerate(_WORD_RAW.findall(str(text or ""))):
        low = safety.fold(tok)
        ident = any(ch.isdigit() for ch in tok) and any(ch.isalpha() for ch in tok)
        if (ident or (tok[:1].isupper() and k > 0)) and low not in _NOT_ANCHOR and low not in skip and low not in textlib.STOPWORDS \
                and low not in _ES_STOP and not re.fullmatch(_DANGER_WORD, low):
            out.add(low)
    return out


def _blanket(core: str) -> bool:
    """A danger denial with no subject of its own: nothing is left once stop words, all-clear words and words of
    danger are removed."""
    return not [w for w in textlib.tokens(safety.fold(core)) if w not in _BLANKET and w not in _ES_STOP and not re.fullmatch(_DANGER_WORD, w)]


def _audit(segs: list[_Seg], fd: _Findings, prem: dict[str, Any], ctx: _Ctx, cfg: dict[str, Any]) -> dict[str, Any]:
    """Tie each claim sentence to findings and facts, then judge its wording and its support.

    Relevance is embedding cosine (core.sim.topk on the device); only pairs past the gate go to the
    inference model, because it calls unrelated pairs contradictory. Contradictions are tested before
    support: a sentence that one fact entails but an in-force fact or a Confirmed finding contradicts fails.
    """
    claims = [s for s in segs if s.claim]
    embed_name = prem["embed"]
    es = models.embed([s.core for s in claims])[0] if claims else None
    lexical = embed_name == "hash-ngram"
    by_lang = lambda key: float((cfg.get(key) or {}).get(ctx.lang, (cfg.get(key) or {}).get("en", 0.65)))  # noqa: E731
    gate = float(cfg.get("relevance_min_lexical", 0.3)) if lexical else by_lang("relevance_min")
    gate_con = gate if lexical else by_lang("contradiction_relevance_min")
    ent_min, con_min = float(cfg.get("entail_min", 0.5)), float(cfg.get("contradict_min", 0.8))
    match_min = float(cfg.get("match_min_without_nli_lexical" if lexical else "match_min_without_nli", 0.85))

    cand_f: list[list[tuple[int, float]]] = [[] for _ in claims]
    cand_p: list[list[tuple[int, float]]] = [[] for _ in claims]
    near_f: list[list[tuple[int, float]]] = [[] for _ in claims]
    if claims and fd.E is not None and fd.E.shape[0]:
        scores, index = sim.topk(es, fd.E, 10)
        for c, seg in enumerate(claims):
            near_f[c] = _ranked([(int(fd.rows[j]), float(s)) for s, j in zip(scores[c], index[c]) if s >= gate])[:5]
            cand_f[c] = [(seg.finding, 1.0)] if seg.finding is not None else near_f[c]
    whole = prem.get("whole") or [False] * len(prem["texts"])
    if claims and prem["E"] is not None and prem["E"].shape[0]:
        scores, index = sim.topk(es, prem["E"], 10)
        for c in range(len(claims)):
            cand_p[c] = _ranked([(int(q), float(s)) for s, q in zip(scores[c], index[c]) if s >= gate and not whole[int(q)]])[:4]
    for c, seg in enumerate(claims):
        raws = _keys(seg.core)[1]
        if not raws or seg.finding is not None:
            continue
        for cands, norms, at, E in ((cand_f[c], fd.norms, fd.rows, fd.E), (cand_p[c], prem["norms"], None, prem["E"])):
            seen = {k for k, _ in cands}
            pool = at if at is not None else [q for q in range(len(norms)) if not whole[q]]
            hits = [int(i) for i in pool if all(r in norms[i] for r in raws) and int(i) not in seen][:5]
            for i in hits:
                row = int(np.searchsorted(at, i)) if at is not None else i
                cands.append((i, max(gate, float(es[c] @ E[row]))))

    left, right, where = [], [], []
    for c, seg in enumerate(claims):
        hyp = seg.core[:500]
        for side, cands, source in (("f", cand_f[c], fd.texts), ("p", cand_p[c], prem["texts"])):
            for k, _ in cands:
                left += [source[k][:500], hyp]
                right += [hyp, source[k][:500]]
                where += [(c, side, k, True), (c, side, k, False)]
    probs, nli_name = models.nli(left, right)
    agree: dict[tuple[int, int], float] = {}
    deny: dict[tuple[int, int], float] = {}
    ent_p: dict[tuple[int, int], float] = {}
    con_p: dict[tuple[int, int], float] = {}
    con_any: dict[tuple[int, int], float] = {}
    if probs is not None:
        for (c, side, k, forward), a, b, row in zip(where, left, right, probs):
            ent, con = (1.0, 0.0) if _same(a, b) else (float(row[0]), float(row[1]))
            other = a if forward else b
            exact = _covers(claims[c].core, other)
            con = con if _covers(claims[c].core, other, names_only=True) and not _elsewhere(claims[c].core, other) else 0.0
            if side == "f":
                agree[(c, k)] = max(agree.get((c, k), 0.0), ent if exact else 0.0)
                deny[(c, k)] = min(deny.get((c, k), 1.0), con)
            else:
                con_p[(c, k)] = min(con_p.get((c, k), 1.0), con)
                con_any[(c, k)] = max(con_any.get((c, k), 0.0), con)
                if forward:
                    ent_p[(c, k)] = ent if exact else 0.0

    subject_min = float(cfg.get("pair_subject_min", 0.5))
    approved = set(ctx.actions)
    free = [seg.finding is None and textlib.norm(seg.core).rstrip(".!") not in approved for seg in claims]
    cue_of = [_denial(seg.core) if ok_ else None for seg, ok_ in zip(claims, free)]
    life_rows = [int(j) for j in (fd.have if fd.have is not None else []) if fd.life[j]]
    skip = {safety.fold(w) for v in (ctx.given.get("area"), ctx.given.get("sender")) if v for w in _WORD_RAW.findall(v)}
    hazards = fd.cols.get("hazard") or [None] * fd.n
    life_names = {j: _names(fd.texts[j], skip) | {w for v, _m, _a in (fd.places[j] if fd.places else ()) for w in re.findall(r"[^\W\d_]{3,}", v)
                                                  if w not in _NOT_ANCHOR and w not in skip} for j in life_rows}
    life_kinds = {j: _kinds(f"{fd.texts[j]} {hazards[j] if _present(hazards[j]) else ''}") for j in life_rows}
    stems = lambda t: {w[:5] for w in textlib.tokens(safety.fold(t)) if w not in _BLANKET and len(w) > 2}  # noqa: E731
    life_words = {j: stems(fd.texts[j]) for j in life_rows}
    pools: list[list[int]] = []
    anchored: list[list[int]] = []
    for c, seg in enumerate(claims):
        if not free[c]:
            pools.append([])
            anchored.append([])
            continue
        words = set(re.findall(r"[^\W_]+", safety.fold(seg.text)))
        kinds = _kinds(seg.text)
        anchored.append([j for j in life_rows if life_names[j] & words] or [j for j in life_rows if life_kinds[j] & kinds])
        pool = [j for j, _ in near_f[c] + cand_f[c] if fd.life[j]]
        if cue_of[c]:
            mine = stems(seg.core)
            pool += [j for j in life_rows if mine & life_words[j]]
        pools.append(list(dict.fromkeys(pool)))
    asked = sorted({(c, j) for (c, j), v in deny.items() if v >= con_min} | {(c, j) for c in range(len(claims)) for j in pools[c]})
    subject: dict[tuple[int, int], float] = {}
    if asked:
        rr, _ = models.rerank_pairs([claims[c].core[:500] for c, _ in asked], [fd.texts[j][:500] for _, j in asked])
        if rr is not None:
            subject = {pair: float(r) for pair, r in zip(asked, rr)}
    on_subject = lambda c, j: subject.get((c, j), 1.0) >= subject_min  # noqa: E731
    for (c, j), v in list(deny.items()):
        if v >= con_min and not on_subject(c, j):
            deny[(c, j)] = 0.0

    out: dict[str, Any] = {"wording": [], "unsupported": [], "contradicted": [], "cited": [], "dismissed": [], "claims": len(claims),
                           "linked": 0, "embed": embed_name, "nli": nli_name, "gate": gate, "entail_min": ent_min}
    life_flagged: set[int] = set()
    about_before: list[int] = []
    for c, seg in enumerate(claims):
        links: list[tuple[int, str, float]] = []
        for j, score in cand_f[c]:
            if j == seg.finding:
                links.append((j, "states", 2.0))
            elif probs is None:
                if score >= match_min:
                    flipped = textlib.has_negation(seg.core) != textlib.has_negation(fd.texts[j])
                    links.append((j, "denies" if flipped else "states", score))
            elif agree.get((c, j), 0.0) >= ent_min:
                links.append((j, "states", agree[(c, j)]))
            elif deny.get((c, j), 0.0) >= con_min and score >= gate_con:
                links.append((j, "denies", deny[(c, j)]))
        for q, _ in cand_p[c]:
            j = prem["row"][q]
            if j is not None and seg.finding is None and ent_p.get((c, q), 0.0) >= ent_min and j not in [link[0] for link in links]:
                links.append((j, "states", ent_p[(c, q)]))
        state_of = {j: state for j, state, _ in links}
        links = [(j, state_of[j], score) for j, score in _ranked([(j, score) for j, _, score in links], 1e-3)]
        top_text = fd.norms[links[0][0]] if links else ""
        stated = seg.rung if seg.rung is not None else next((r for r, phrase in seg.cues if phrase not in top_text), None)
        hedged = seg.quoted or (stated is not None and stated <= 2)
        level = 4 if stated is None else stated

        own = (lambda q: prem["row"][q] is not None and prem["row"][q] == seg.finding) if seg.quote else (lambda q: False)
        best_ent = max((ent_p.get((c, q), 0.0) for q, _ in cand_p[c] if not own(q)), default=0.0)
        if seg.sure:
            best_ent = 1.0
        official = max((ent_p.get((c, q), 0.0) for q, _ in cand_p[c] if prem["explicit"][q]), default=0.0)
        official_q = max(((ent_p.get((c, q), 0.0), q) for q, _ in cand_p[c] if prem["explicit"][q] and con_any.get((c, q), 0.0) < con_min),
                         default=(0.0, -1))
        against = max(((con_p.get((c, q), 0.0), q) for q, s in cand_p[c] if s >= gate_con), default=(0.0, -1))
        against_fact = max(((con_p.get((c, q), 0.0), q) for q, s in cand_p[c] if s >= gate_con and prem["explicit"][q]), default=(0.0, -1))
        called_false = stated is not None and stated <= 1
        denied_by_fact = max((con_p.get((c, q), 0.0) for q, _ in cand_p[c] if prem["explicit"][q]), default=0.0) >= con_min
        if probs is not None and not hedged:
            restated = any(state == "states" and fd.rung[j] >= 3 for j, state, _ in links)
            opposed = None if restated or seg.given else next((j for j, s in cand_f[c] if j != seg.finding and fd.rung[j] >= 3 and agree.get((c, j), 0.0) < ent_min
                                                               and deny.get((c, j), 0.0) >= con_min and s >= gate_con), None)
            if seg.tag is not None:
                against_fact = max(((con_p.get((c, q), 0.0), q) for q, s in cand_p[c] if s >= gate_con and prem["explicit"][q]
                                    and prem["tags"][q] != seg.tag), default=(0.0, -1))
            if opposed is not None:
                out["contradicted"].append((seg.text, f"contradicts {fd.ids[opposed]}, which is {ctx.words[int(fd.rung[opposed])]}"))
            elif against_fact[0] >= con_min:
                out["contradicted"].append((seg.text, f"contradicts {prem['tags'][against_fact[1]]}"))
        elif probs is not None and called_false and official_q[0] >= ent_min and not denied_by_fact:
            tag = prem["tags"][official_q[1]]
            out["contradicted"].append((seg.text, f"is called {ctx.words[stated]} but {tag} states it"))
            out["wording"].append(f"'{snippet(seg.core, 40)}' is called {ctx.words[stated]} but {tag} states it")
        already = any(t == seg.text for t, _ in out["contradicted"])
        if already:
            pass
        elif hedged:
            near = max([s for _, s in cand_f[c]] + [s for _, s in cand_p[c]] + [0.0])
            tied = bool(links) or best_ent >= ent_min or near >= match_min if probs is not None else near >= gate
            named = next((j for j, _ in cand_f[c] if _names_finding(seg.core, fd.texts[j], ctx)), None)
            if named is not None and not links:
                links = [(named, "states", 0.0)]
            tied = tied or named is not None
            if seg.finding is None and not tied:
                out["unsupported"].append((seg.text, "is not in the findings"))
        elif probs is not None:
            repeats = next((j for j, state, _ in links if state == "states" and fd.rung[j] <= 1), None)
            props = [q for q, _ in cand_p[c] if not own(q) and ent_p.get((c, q), 0.0) >= ent_min]
            torn = prem.get("scope_conflict") or {}
            if not seg.sure and props and all(q in torn for q in props):
                q = props[0]
                out["contradicted"].append((seg.text, f"rests on {prem['tags'][q]}, which conflicts with in-force {prem['tags'][torn[q]]} "
                                                      "(same topic and area, another kind); settle which statement holds"))
            elif best_ent >= ent_min or any(state == "denies" and fd.rung[j] == 0 for j, state, _ in links):
                pass
            elif seg.quote:
                out["unsupported"].append((seg.text, "unsupported: quotes a report"))
            elif repeats is not None:
                out["contradicted"].append((seg.text, f"repeats {fd.ids[repeats]}, which is {ctx.words[fd.rung[repeats]]}"))
            elif against[0] >= con_min:
                out["contradicted"].append((seg.text, f"contradicts {prem['tags'][against[1]]}"))
            else:
                doubt = max(((con_any.get((c, q), 0.0), q) for q, s in cand_p[c] if s >= gate_con and prem["explicit"][q]), default=(0.0, -1))
                if doubt[0] >= 0.6 or not _clauses_supported(seg.core, [prem["texts"][q] for q, _ in cand_p[c] if not own(q)], ent_min):
                    why = "has no supporting fact" + (f" and may contradict {prem['tags'][doubt[1]]}" if doubt[0] >= 0.6 else "")
                    out["unsupported"].append((seg.text, why))
        elif seg.quote and not seg.sure:
            out["unsupported"].append((seg.text, "unsupported: quotes a report"))

        cue = cue_of[c]
        if free[c]:
            about = list(dict.fromkeys(anchored[c] + [j for j in pools[c] if on_subject(c, j)]))
            if cue is not None and not about and _blanket(seg.core):
                about = about_before or life_rows
            asserts = not _instructs(seg.core)
            hits = [j for j in about if (cue is not None and cue not in safety.fold(fd.texts[j]))
                    or (asserts and deny.get((c, j), 0.0) >= con_min)]
            for hit in hits:
                if hit not in life_flagged:
                    life_flagged.add(hit)
                    how = "calls life-safety finding {} false" if fd.raw[hit] == 0 else "denies life-safety finding {}"
                    said = f" ('{cue}')" if cue is not None else ""
                    out["wording"].append(how.format(fd.ids[hit]) + said + ": never deny a report of danger without a field check")
                if hit not in out["dismissed"]:
                    out["dismissed"].append(hit)
            about_before = about or about_before

        if links:
            out["linked"] += 1
            match = None
            restates = any(state == "states" for _, state, _ in links)
            for j, state, _ in links:
                expected = int(fd.rung[j])
                if state == "states":
                    fits_rung = expected <= 2 if (seg.quoted and stated is None) else expected == level
                else:
                    fits_rung = hedged or expected <= 1 or best_ent >= ent_min
                if fits_rung and match is None:
                    match = j
                flat_denial = state == "denies" and not hedged and not restates
                if fd.life[j] and j not in out["dismissed"] and (flat_denial or (state == "states" and stated is not None and stated < 2)):
                    out["dismissed"].append(j)
            good = match is not None or (not hedged and level == 4 and official >= ent_min)
            if not good:
                j, state, _ = links[0]
                how = "denied" if state == "denies" else ("stated as fact" if stated is None and not seg.quoted else
                                                         "called a rumor" if stated is None else f"worded {ctx.words[level]}")
                out["wording"].append(f"{fd.ids[j]} is {ctx.words[int(fd.rung[j])]} but {how}")
            cite = match if match is not None else links[0][0]
            if cite not in out["cited"]:
                out["cited"].append(cite)
    return out


def _one_of(name: str, value: Any, valid: tuple[str, ...]) -> str:
    if value not in valid:
        raise ToolFail(f"{name}='{value}' is not valid", hint=f"{name} is one of: {', '.join(valid)}.")
    return str(value)


def _action_for(text: str, tp: dict[str, Any], lang: str, kind: str, life: bool = False) -> tuple[str | None, bool]:
    """(what to tell people to do, whether a safety rule chose it). CPU keyword match against the pack's rules; a
    life-safety finding no rule matches gets the pack's life_safety action (a cable on a car with a child inside is
    never left with 'Check official updates', whatever language the report is in)."""
    actions = tp.get("actions") or {}
    low = text.lower()
    for rule in actions.get("rules", []):
        if isinstance(rule, dict) and rule.get(lang) and any(str(w).lower() in low for w in rule.get("when", [])):
            return str(rule[lang]), True
    danger = actions.get("life_safety") if isinstance(actions.get("life_safety"), dict) else {}
    if life and danger.get(lang):
        return str(danger[lang]), True
    default = ((actions.get("default") or {}).get(kind) or {}).get(lang)
    return (str(default) if default else None), False


def _templates(ref: Any) -> tuple[dict[str, Any], str]:
    """The templates pack with its inheritance applied (core.packs.merged): an inline or named pack extends the
    default one key by key, except that a template it gives replaces the default template whole."""
    tp, label = merged("templates", ref)
    over = ref if isinstance(ref, dict) else (pack("templates", ref) if isinstance(ref, str) and ref.strip() not in ("", "default") else None)
    if isinstance(over, dict) and not over.get("replace"):
        for lang, block in (over.get("templates") or {}).items() if isinstance(over.get("templates"), dict) else []:
            for aud, kinds in block.items() if isinstance(block, dict) else []:
                for name, tpl in kinds.items() if isinstance(kinds, dict) else []:
                    if isinstance(tpl, dict):
                        tp.setdefault("templates", {}).setdefault(lang, {}).setdefault(aud, {})[name] = json.loads(json.dumps(tpl))
    return tp, label


def _phrase_forms(pub_phrases: dict[str, Any], lang: str) -> list[tuple[str, re.Pattern[str]]]:
    """(key, pattern) for each public phrase: its one form, or its many form with the count as group 1."""
    out = []
    for key, entry in pub_phrases.items():
        forms = (entry.get(lang) or entry.get("en")) if isinstance(entry, dict) else None
        if not isinstance(forms, (list, tuple)) or not forms:
            continue
        one, many = textlib.norm(forms[0]), textlib.norm(forms[-1])
        many_rx = re.escape(many).replace(re.escape("{n}"), r"(\d+)") if "{n}" in many else r"(\d+) " + re.escape(many)
        out.append((key, re.compile(rf"{re.escape(one)}|{many_rx}")))
    return out


def _read_phrases(segs: list[_Seg], fd: _Findings, keys: dict[int, str | None], pub_phrases: dict[str, Any], lang: str) -> None:
    """A drafted sentence that is the pack's own name for findings ('Confirmed: downed power line.', 'Likely: 3 gas
    leaks.') is tied to them the way a built one is: to the first finding named by that phrase, at the labelled rung
    when one is, and only when the count does not exceed the findings the phrase names."""
    forms = _phrase_forms(pub_phrases, lang)
    if not forms:
        return
    for seg in segs:
        if not seg.claim or seg.finding is not None or seg.quoted:
            continue
        plain = textlib.norm(seg.core).strip(" .!?¡¿")
        for key, rx in forms:
            m = rx.fullmatch(plain)
            if not m:
                continue
            members = [int(j) for j in fd.have if keys.get(int(j)) == key]
            at_rung = [j for j in members if seg.rung is None or int(fd.rung[j]) == seg.rung]
            count = int(m.group(1)) if m.lastindex else 1
            if members and count <= len(at_rung or members):
                j = (at_rung or members)[0]
                seg.finding, seg.sure = j, bool(fd.rung[j] >= 3) and (seg.rung is None or seg.rung >= 3)
            break


_IDENT = re.compile(
    r"(?<![\w-])[A-Za-z][A-Za-z_-]*\d[\w]*(?:-[A-Za-z0-9]+)*(?![\w-])"
    r"|(?<!\w)(?i:feeder|circuit|substation|zone|route|highway|hwy|line|district|sector|zona|ruta|circuito|alimentador)\s+\d{1,5}[A-Za-z]?(?!\w)"
)
_CUSTOMERS = re.compile(r"(?<![\w.,])(\d{1,3}(?:,\d{3})+|\d+)\s+(?i:customers|homes|households|clientes|hogares|casas)(?!\w)")
_PREDICATE = re.compile(
    r"(?<!\w)(?:is|are|was|were|has|have|had|will|been|being|can|cannot|could|may|might|must|remains?|isn't|aren't|"
    r"es|son|est[aá]n?|hay|fue|fueron|ha|han|sigue|siguen|tiene|tienen)(?!\w)", re.I)


def _identifiers(text: str) -> list[str]:
    """Identifiers in a text, as written, times aside."""
    for _, raw in _times(text):
        text = text.replace(raw, " ")
    return list(dict.fromkeys(m.group(0).strip("-_") for m in _IDENT.finditer(text)))


def _lost_predicate(full: str, cut: str) -> bool:
    """A clip that keeps the subject and loses the verb ('The Brightwater Regional Medical Center emergency...')."""
    return cut != full and bool(_PREDICATE.search(full)) and not _PREDICATE.search(re.sub(r"\.\.\.$", "", cut))


def _backed_quotes(rows: list[int], quotes: dict[int, str], prem: dict[str, Any], n_explicit: int, cfg: dict[str, Any],
                   lexical: bool, lang: str) -> set[int]:
    """The rows whose public quote a given fact entails (the SUPPORTED test, run before the text is built): the four
    nearest fact sentences by embedding cosine on the device, then inference fact -> quote with the same identifiers."""
    qs = [q for q in range(n_explicit) if not (prem.get("whole") or [False] * n_explicit)[q]]
    rows = [j for j in rows if quotes.get(j)]
    if not rows or not qs or prem["E"] is None:
        return set()
    texts = [quotes[j] for j in rows]
    verbatim = {rows[n] for n, t in enumerate(texts) if any(textlib.norm(t).strip(" .") in textlib.norm(prem["texts"][q]) for q in qs)}
    rows = [j for j in rows if j not in verbatim]
    texts = [quotes[j] for j in rows]
    if not rows:
        return verbatim
    gate = float(cfg.get("relevance_min_lexical", 0.3)) if lexical else float((cfg.get("relevance_min") or {}).get(lang, 0.62))
    scores, index = sim.topk(models.embed(texts)[0], prem["E"][device.tensor(np.array(qs, dtype=np.int64), dtype=None)], min(4, len(qs)))
    pairs = [(n, qs[int(i)]) for n in range(len(rows)) for sc, i in zip(scores[n], index[n]) if float(sc) >= gate]
    if not pairs:
        return verbatim
    probs, _ = models.nli([prem["texts"][q][:500] for _, q in pairs], [texts[n][:500] for n, _ in pairs])
    if probs is None:
        return verbatim
    ent_min = float(cfg.get("entail_min", 0.5))
    return verbatim | {rows[n] for (n, q), row in zip(pairs, probs) if float(row[0]) >= ent_min and _covers(texts[n], prem["texts"][q])}


def _counted(value: Any, n: int) -> str:
    """A pack phrase for a count: a plain string, or [one, many] where the first form is for exactly 1."""
    if isinstance(value, (list, tuple)):
        return str((value[0] if n == 1 else value[-1]) if value else "")
    return str(value or "")


def _public_phrase(entry: Any, lang: str, n: int) -> str | None:
    """'downed power line' or '3 downed power lines' from a public_phrases entry {en: [one, many], es: [...]}."""
    forms = (entry or {}).get(lang) or (entry or {}).get("en") if isinstance(entry, dict) else None
    if not isinstance(forms, (list, tuple)) or not forms:
        return None
    one, many = str(forms[0]), str(forms[-1])
    if n == 1:
        return one
    return many.replace("{n}", str(n)) if "{n}" in many else f"{n} {many}"


def _readable(texts: list[str]) -> list[bool]:
    """Whether the inference model can read each text (core.lexicon.languages; the model is English-only): English,
    or too short to tell; not a text the lexicon reads as Spanish, Haitian Creole or another script."""
    if not texts:
        return []
    detected = _languages([textlib.norm(t) for t in texts], lexicon_for(None))[1]
    return [lang in NLI_LANGS for lang in detected]


_UNCHECKED = "not checked:"


def _gate_pairs(pairs: list[tuple[str, str]], cfg: dict[str, Any], topics: dict[str, str] | None = None) -> list[str | None]:
    """For each (fact, rumour): None when the fact may answer the rumour, else why not. Both must be in a language the
    inference model reads, the reranker must find them on the same subject (pair_subject_min) and the fact must
    contradict the rumour in both directions (contradict_min), about the same place and thing."""
    if not pairs:
        return []
    texts = [t for pair in pairs for t in pair]
    readable = _readable(texts)
    langs = _languages([textlib.norm(t) for t in texts], lexicon_for(None))[1]
    subject_min, con_min = float(cfg.get("pair_subject_min", 0.5)), float(cfg.get("contradict_min", 0.8))
    facts_, rumours = [f[:500] for f, _ in pairs], [r[:500] for _, r in pairs]
    subject, _ = models.rerank_pairs(rumours, facts_)
    probs, _ = models.nli(facts_ + rumours, rumours + facts_)
    out: list[str | None] = []
    for i, (fact, rumour) in enumerate(pairs):
        if not (readable[2 * i] and readable[2 * i + 1]):
            mixed = readable[2 * i] != readable[2 * i + 1] and "" not in (langs[2 * i], langs[2 * i + 1])
            out.append("the fact and the rumour are in different languages" if mixed else f"{_UNCHECKED} not in a language the inference model reads")
        elif subject is not None and float(subject[i]) < subject_min:
            out.append(f"not about the same subject (reranker {float(subject[i]):.2f} < {subject_min:g})")
        elif probs is None:
            out.append(f"{_UNCHECKED} no inference model installed")
        elif not (_covers(rumour, fact, names_only=True) and not _elsewhere(rumour, fact)):
            out.append("about another place or thing")
        elif (why := _off_subject(rumour, fact, (topics or {}).get(textlib.norm(fact).strip(" .")))) is not None:
            out.append(why)
        elif min(float(probs[i, 1]), float(probs[len(pairs) + i, 1])) < con_min:
            out.append("the fact does not contradict the rumour")
        else:
            out.append(None)
    return out


_ANNOUNCED = re.compile(
    r"(?<!\w)(?:no|not|never|any|ningun\w*|ning[uú]n|sin)\s+(?:[\w'-]+\s+){0,3}?"
    r"(notice|order|advisory|alert|warning|announcement|declaration|aviso|orden|alerta|advertencia|declaraci[oó]n)(?:s|es)?(?!\w)"
)


def _off_subject(claim: str, fact: str, topic: str | None = None) -> str | None:
    """Why a fact that contradicts a claim still does not answer it, or None (CPU string work): (1) the fact's statement
    is about a named topic ('Mill Creek Dam', 'PIN-E102': written with capitals or digits) that the claim does not name;
    (2) the fact denies an announcement ('No boil water notice has been issued') and the claim is not about one of that
    kind ('The tap water is poisoned'): that no notice exists does not show the water is safe."""
    words = lambda t: {w[:5] for w in re.findall(r"[^\W_]+", safety.fold(t)) if len(w) >= 3 and w not in textlib.STOPWORDS and w not in _ES_STOP}  # noqa: E731
    mine = words(claim)
    if topic and re.search(r"[A-Z0-9]", topic):
        named = words(topic) - {w[:5] for w in _ASSET_NOUN | _ORG_WORDS}
        if named and not named & mine:
            return f"its statement is about {snippet(topic, 30)}, which the claim does not name"
    said = _ANNOUNCED.search(safety.fold(fact))
    if said and said.group(1)[:5] not in mine:
        return f"it says no {said.group(1)} was issued, which does not answer the claim"
    return None


_FACT_LABEL = re.compile(r"^\s*(?:the\s+)?(?:facts?|datos?|el\s+dato)\s*:\s*", re.I)
_RUMOR_LABEL = re.compile(r"^\s*(?:the\s+)?(?:rumou?rs?|bulo|myth|mito|false\s+claim|claim|afirmaci[oó]n)\b[^:\n]{0,30}:\s*", re.I)


def _draft_pairs(text: str) -> list[tuple[str, str]]:
    """(fact, rumour) pairs of a drafted card: a 'FACT: ...' sentence and the 'RUMOR: ...' sentence next to it."""
    sents = _sentences(text)
    pairs, used = [], set()
    for i, s in enumerate(sents):
        if not _FACT_LABEL.match(s):
            continue
        for k in (i + 1, i + 2, i + 3, i - 1):
            if 0 <= k < len(sents) and k not in used and _RUMOR_LABEL.match(sents[k]):
                used.add(k)
                fact = _FACT_LABEL.sub("", s, count=1).strip()
                rumour = _RUMOR_LABEL.sub("", sents[k], count=1).strip()
                if fact and rumour:
                    pairs.append((fact, rumour))
                break
    return pairs


def _same_matter(a: str, sa: Any, b: str, sb: Any) -> bool:
    """Two fact sentences can contradict each other when their statements are on the same topic and area
    (core.registry.same_scope), or when one sentence names the other statement's topic ('Highway 9 is not an
    evacuation route' inside an evacuation order, against the Highway 9 closure)."""
    if registry.same_scope(sa, sb):
        return True
    na, nb = textlib.norm(a), textlib.norm(b)
    return bool((sb and sb[0] and sb[0] in na) or (sa and sa[0] and sa[0] in nb))


def _scope_conflicts(qs: Any, prem: dict[str, Any], n_fact: int) -> dict[int, int]:
    """{fact sentence: the first sentence of another in-force statement it conflicts with by the registry's rule}: both
    statements give a kind, they have the same topic and area cells (at least one of the two filled), and their kinds
    differ (core.registry.conflicts). CPU string work over the statements' scopes."""
    scopes, tags = prem.get("scopes") or [], prem["tags"]
    out: dict[int, int] = {}
    for q in qs:
        a = scopes[q] if q < len(scopes) else None
        if not a or not a[2] or not (a[0] or a[1]):
            continue
        q2 = next((k for k in range(n_fact) if tags[k] != tags[q] and scopes[k] and scopes[k][2] and scopes[k][2] != a[2]
                   and (scopes[k][0], scopes[k][1]) == (a[0], a[1])), None)
        if q2 is not None:
            out[q] = q2
    return out


def _clear_refuted(fd: _Findings, fact_rows: list[dict[str, Any]], cfg: dict[str, Any]) -> list[str]:
    """A finding the danger rule made life safety only by its hazard or its words ('Substation SUB02 exploded'), whose
    flag says it is not one, whose evidence calls it False, and which a given official statement contradicts on the
    same subject ('a crew inspected SUB02 at 14:10; it is intact'): the statement is the field check, so it may be
    corrected like any refuted claim. A flag that says life safety, or none at all, is never cleared this way: the
    over-flagging side wins. Embedding cosine on the device picks the four nearest fact sentences; the pair test is
    the PAIRING one (_gate_pairs). Changes fd in place; returns the warnings."""
    if not fact_rows or fd.flag_no is None:
        return []
    cand = [j for j in range(fd.n) if fd.texts[j] and fd.life[j] and fd.flag_no[j] and fd.raw[j] == 0][:50]
    if not cand:
        return []
    facts_, tags = [r["text"] for r in fact_rows], [r["tag"] for r in fact_rows]
    E_c, _ = models.embed([fd.texts[j] for j in cand])
    E_f, _ = models.embed(facts_)
    scores, index = sim.topk(E_c, E_f, min(4, len(facts_)))
    pairs, owner = [], []
    for n, j in enumerate(cand):
        for s, q in zip(scores[n], index[n]):
            pairs.append((facts_[int(q)], fd.texts[j]))
            owner.append((j, tags[int(q)]))
    why = _gate_pairs(pairs, cfg, {textlib.norm(r["text"]).strip(" ."): r["topic"] for r in fact_rows if r.get("topic")})
    cleared: dict[int, str] = {}
    for (j, tag), w in zip(owner, why):
        if w is None and j not in cleared:
            cleared[j] = tag
    for j in cleared:
        fd.life[j], fd.rung[j] = False, fd.raw[j]
        if fd.guard is not None:
            fd.guard[j] = False
    if not cleared:
        return []
    shown = ", ".join(f"{fd.ids[j]} (by {tag})" for j, tag in list(cleared.items())[:3])
    return [f"{shown}: named a danger but is flagged not life safety, refuted, and contradicted by an official statement: "
            "corrected like any false claim; confirm the statement reports a field check before sending"]


def _fact_conflicts(qs: list[int], prem: dict[str, Any], n_fact: int, cfg: dict[str, Any], lexical: bool, lang: str) -> dict[int, int]:
    """{fact sentence: an in-force sentence of another statement that contradicts it} for the candidate lead facts `qs`.

    The audit's contradiction test: relevance past the contradiction gate (embedding cosine on the device), the same
    identifiers, not about another place or thing (nor a statement whose topic or area differs: core.registry.same_scope),
    and inference that contradicts in both directions."""
    if not qs or n_fact < 2 or prem["E"] is None:
        return {}
    texts, tags = prem["texts"], prem["tags"]
    scopes = prem.get("scopes") or [None] * len(texts)
    structural = _scope_conflicts(qs, prem, n_fact)
    gate = float(cfg.get("relevance_min_lexical", 0.3)) if lexical else float(
        (cfg.get("contradiction_relevance_min") or {}).get(lang, (cfg.get("contradiction_relevance_min") or {}).get("en", 0.66)))
    E = prem["E"][:n_fact]
    scores, index = sim.topk(E[device.tensor(np.array(qs, dtype=np.int64), dtype=None)], E, min(9, n_fact))
    pairs = [
        (q, int(q2)) for n, q in enumerate(qs) for s, q2 in zip(scores[n], index[n])
        if float(s) >= gate and tags[int(q2)] != tags[q] and _covers(texts[q], texts[int(q2)], names_only=True)
        and not _elsewhere(texts[q], texts[int(q2)]) and _same_matter(texts[q], scopes[q], texts[int(q2)], scopes[int(q2)])
    ]
    pairs = [(q, q2) for q, q2 in pairs if q not in structural]
    if not pairs:
        return structural
    a, b = [texts[q][:500] for q, _ in pairs], [texts[q2][:500] for _, q2 in pairs]
    probs, _ = models.nli(a + b, b + a)
    if probs is None:
        return structural
    con_min = float(cfg.get("contradict_min", 0.8))
    out: dict[int, int] = dict(structural)
    strength: dict[int, float] = {}
    for k, (q, q2) in enumerate(pairs):
        both = min(float(probs[k, 1]), float(probs[len(pairs) + k, 1]))
        if both >= con_min and round(both, 4) > strength.get(q, -1.0):
            out[q], strength[q] = q2, round(both, 4)
    return out


_TURNING = frozenset("up off out over again before after until without but".split())
_NEG_WORDS = frozenset("no not never none nobody nothing cannot without isn't aren't wasn't weren't won't don't doesn't didn't hasn't haven't can't nunca nadie nada sin".split())


_CONTACT_BITS = re.compile(r"https?://\S+|www\.\S+|[\w.+-]+@[\w-]+(?:\.[\w-]+)+|(?<![\w@.])@[a-z0-9_]{2,30}\b|(?<!\w)[a-z0-9-]+\.(?:com|net|org|info|biz|io|co|us|gov|example)\b")


def _boiler_patterns(pieces: Any, labels: Any = (), given: Any = ()) -> list[re.Pattern[str]]:
    """Patterns (on normalised text) for the pack's own wording, longest first: each template fragment, fixed sentence,
    approved action and given element as a whole phrase ('{n} reports are still being checked.' matches any count), a
    label with or without its colon when it has two words or more ('Next update'), and each ladder word only as a label
    ('Confirmed:', '(False)'), never as a loose word."""
    phrases: set[str] = {textlib.norm(g).strip(" .,;") for g in given if g and textlib.norm(g).strip(" .,;")}
    for piece in pieces:
        plain = textlib.norm(piece).strip(" .,;")
        if len(re.findall(r"[^\W\d_]", plain)) < 3:
            continue
        phrases.add(plain)
        if plain.endswith(":") and len(plain[:-1].split()) >= 2:
            phrases.add(plain[:-1].strip())
    out = []
    for plain in sorted(phrases, key=len, reverse=True):
        body = "".join(r"[\w.,:-]+" if part.startswith("{") else re.escape(part) for part in re.split(r"(\{\w+\})", plain))
        out.append(re.compile(r"(?<!\w)" + body + r"(?:(?<=\W)|(?!\w))\.?"))
    for word in sorted({textlib.norm(w) for w in labels if w}, key=len, reverse=True):
        out.append(re.compile(rf"(?<!\w){re.escape(word)}\s*\)?\s*:|\(\s*{re.escape(word)}\s*\)"))
    return out


def _code_check(code: str, text: str, boiler_text: Any = (), labels: Any = (), false_lines: Any = (), redact: Any = None,
                given: Any = (), stand_ins: Any = ()) -> tuple[bool, str]:
    """VERIFY_CODE: is the code a signed statement of this workspace whose text this message carries, and nothing else?

    The message passes when it carries the statement (half its words, the whole text, or a full sentence of it) and,
    once the pack's own wording (`boiler_text`: template labels and fixed sentences, approved actions, sender, area,
    next update; `labels`: the ladder words as labels) and the lines it labels False (`false_lines`) are set aside,
    adds no word, number, link or handle of its own and no negation the statement does not make: a scam line ('text
    PAY to 55555'), a swapped number ('call 5550100' for 'call 911') or a swapped word ('is up', 'is fixed') is
    something the code does not vouch for. `redact` gives the statement as public text (personal data removed), so a
    public message that left out the statement's street still carries it. `stand_ins` are (pack phrase as written,
    texts of the findings it names): 'downed power line' stands in for 'A power line is down on Elm St' when the
    signed statement says what those findings say, so a hazard named in the pack's words is no word of the message's
    own. Whether the message carries the statement is read on its whole text (a signed compose_brief message carries
    the same template wording); what it adds is read once the pack's wording is set aside. A code that is not in a
    signed registry, or whose registry row fails its signature check, never passes."""
    store = get_store()
    rows: list[dict[str, Any]] = []
    have_registry = False
    for handle in signing.registries():
        try:
            table = store.get(handle)
        except ToolFail:
            continue
        if "verify_code" not in table.columns:
            continue
        have_registry = True
        lower = {str(c).lower(): c for c in table.columns}
        get = lambda name, k: table[lower[name]].iloc[k] if name in lower else None  # noqa: E731
        for k, value in enumerate(table["verify_code"].tolist()):
            if _present(value) and signing.normalize_code(value) == code:
                state = signing.row_state(get("text", k), get("channel", k), get("sender", k), get("time", k), get("signature", k),
                                          get("key_id", k) if _present(get("key_id", k)) else "default", value)
                rows.append({"handle": handle, "statement_id": get("statement_id", k), "text": _clean(get("text", k) or ""), "state": state})
    if not have_registry:
        return False, f"no signed registry in this workspace, so code {code} vouches for nothing: sign the statement with sign_message first"
    if not rows:
        return False, f"code {code} is not in any official registry in this workspace"
    good = [r for r in rows if r["state"] == signing.VALID]
    if not good:
        return False, f"code {code} is on {rows[0]['statement_id']} in '{rows[0]['handle']}', but that row fails its signature check ({rows[0]['state']})"
    body = re.sub(rf"(?i)(?<![A-Z0-9]){re.escape(code)}(?![A-Z0-9])", " ", text)
    plain_body = textlib.norm(body)
    sent_text = re.sub(r"(?<!\w)(?:verify|verificar|verifique)\s*:?", " ", plain_body)
    whole = set(textlib.tokens(sent_text))
    msg_sents = [(set(textlib.tokens(x)), set(textlib.tokens(x, drop_stop=False))) for x in _sentences(body)]
    said_all = " ".join(textlib.norm(r["text"]) for r in good)
    for line in sorted({textlib.norm(x).strip() for x in false_lines if x and str(x).strip()}, key=len, reverse=True):
        numbers = [t for t in textlib.tokens(line) if re.search(r"\d", t) and t not in said_all]
        if line and not _CONTACT_BITS.search(line) and not numbers:
            plain_body = plain_body.replace(line, " ")
    for rx in _boiler_patterns(boiler_text, labels, given):
        plain_body = rx.sub(" ", plain_body)
    plain_body = re.sub(r"(?<!\w)(?:verify|verificar|verifique)\s*:?", " ", plain_body)
    phrases = [(textlib.norm(p).strip(" .,;:"), [str(t) for t in src if t]) for p, src in stand_ins if p and textlib.norm(p).strip(" .,;:")]
    contacts = set(_CONTACT_BITS.findall(plain_body))
    novel_reason = ""
    for row in good:
        said = _sentences(row["text"])
        forms = [row["text"]] + ([" ".join(redact(sent) for sent in said)] if redact is not None else [])
        forms = [f for f in dict.fromkeys(forms) if f and str(f).strip()]
        theirs = set().union(*(set(textlib.tokens(f)) for f in forms))
        their_all = set().union(*(set(textlib.tokens(f, drop_stop=False)) for f in forms))
        their_contacts = set(_CONTACT_BITS.findall(textlib.norm(row["text"])))
        row_body, covered = plain_body, set()
        for phrase, sources in sorted(phrases, key=lambda x: len(x[0]), reverse=True):
            stated = [t for t in sources if (lambda w: w and len(w & theirs) >= 0.5 * len(w))(set(textlib.tokens(t)))]
            if stated and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", row_body):
                row_body = re.sub(rf"(?<!\w){re.escape(phrase)}(?!\w)", " ", row_body)
                covered |= {w for t in stated for w in textlib.tokens(t)}
        mine = set(textlib.tokens(row_body))
        all_words = set(textlib.tokens(row_body, drop_stop=False))
        novel = sorted(mine - theirs) + sorted((all_words & _TURNING) - their_all) + sorted(contacts - their_contacts)
        lost_neg: set[str] = set()
        for sent in said:
            neg = set(textlib.tokens(sent, drop_stop=False)) & _NEG_WORDS
            words = set(textlib.tokens(sent))
            if not neg or not words:
                continue
            echoes = [m for m in msg_sents if len(words & m[0]) >= 0.5 * len(words)]
            if echoes and not any(m[1] & _NEG_WORDS for m in echoes):
                lost_neg |= neg
        negation = sorted((all_words & _NEG_WORDS) - their_all) + sorted(lost_neg)
        sent_with = whole | covered
        carried = any(
            len(set(textlib.tokens(f)) & sent_with) >= 0.5 * max(1, len(set(textlib.tokens(f))))
            or textlib.norm(f).strip(" .") in plain_body
            for f in forms
        ) or any(
            len(textlib.tokens(sent)) >= 3 and textlib.norm(sent).strip(" .!?") in plain_body
            for sent in said + ([redact(x) for x in said] if redact is not None else [])
        )
        if carried and not novel and not negation:
            return True, f"code {code} is statement {row['statement_id']} in '{row['handle']}' and the text carries it and nothing else"
        if carried and not novel_reason:
            added = novel[:4] + [w for w in negation if w not in their_all][:2]
            lost = [w for w in negation if w in their_all]
            novel_reason = "; ".join(
                ([f"the text adds words statement {row['statement_id']} does not say ({', '.join(repr(w) for w in added[:4])})"] if added else [])
                + ([f"the text leaves out the {', '.join(repr(w) for w in lost[:2])} of statement {row['statement_id']}"] if lost else [])
            ) + ": the code vouches only for the signed statement"
    if novel_reason:
        return False, novel_reason
    row = good[0]
    return False, (f"code belongs to {row['statement_id']}, which says \"{snippet(row['text'], 60)}\": the text does not carry that "
                   "statement (a code vouches only for a message that repeats its signed statement)")


@tool
def compose_brief(
    findings: Annotated[
        str | list[dict[str, Any]],
        Field(description='Findings from verify_claims, triage or check_authenticity: id, text (or hazard) and verdict (confirmed|probable|unverified|unlikely|refuted) or p (0-1).'),
    ],
    audience: Annotated[
        Literal["public", "crew", "operator", "pio", "executive"],
        Field(description='public: plain message; pio: rumor-control card; crew: task lines; operator: evidence cards; executive: scoreboard line.'),
    ] = "public",
    channel: Annotated[
        Literal["sms", "wea", "social", "ivr", "email", "console"],
        Field(description='Sets the limit: sms 160 characters (70 with non-GSM characters), wea 360 plus a 90 short form, social 280, ivr 75 words, email and console unlimited.'),
    ] = "sms",
    kind: Annotated[
        Literal["update", "correction", "rumor_control", "holding", "retraction"],
        Field(description='update: confirmed and likely findings; correction / retraction: fact, the false claim once, fact again; rumor_control: Fact / Rumor / Source / What to do; holding: known, unknown, next update. Ignored for crew, operator, executive.'),
    ] = "update",
    draft: Annotated[
        str | None,
        Field(description='A draft to audit against the findings instead of building one (returned unchanged, trimmed to the limit).'),
    ] = None,
    facts: Annotated[
        str | list[dict[str, Any]] | list[str] | None,
        Field(description='Official statements the text must agree with (table or plain sentences); superseded and expired ones are left out. Default: other findings worded Confirmed or Likely.'),
    ] = None,
    language: Annotated[
        Literal["en", "es"],
        Field(description="Language of labels and fixed phrases, e.g. 'es'; finding text is not translated."),
    ] = "en",
    area: Annotated[
        str | None,
        Field(description="Public place name, e.g. 'Brightwater'; street addresses never go to the public."),
    ] = None,
    next_update: Annotated[
        str | None,
        Field(description="When the next update comes, quoted as given, e.g. '6 PM'."),
    ] = None,
    verify_code: Annotated[
        str | None,
        Field(description='Code from sign_message, appended when it fits and checked against the signed registry.'),
    ] = None,
    sender: Annotated[
        str | None,
        Field(description="Official source named in the message, e.g. 'Sunshine Power'."),
    ] = None,
    top_k: Annotated[
        int,
        Field(description='Most findings in the message, most important first; fewer when the limit is reached.', ge=1, le=50),
    ] = 3,
    templates: Annotated[
        str | dict[str, Any] | None,
        Field(description='Templates pack extending the built-in one.'),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='When facts are read: statements issued later, superseded or expired by then are left out. Default: the newest statement time.'),
    ] = None,
) -> dict[str, Any]:
    """Draft a short crisis message (SMS, WEA, social, IVR, email, console card) from verified findings: update,
    correction, rumor-control card or holding statement; or audit a draft.

    Returns text, chars, limit, fits, complete (false when anything was dropped or cut), checks (LENGTH, REQUIRED,
    WORDING, NO_INVENTED_TIME, SUPPORTED, PII, PAIRING, VERIFY_CODE), citations and requires_approval. Wording
    follows verdicts; invented facts, times and personal data are flagged; life-safety reports are never
    dismissed. Not for deciding what is true (use verify_claims).
    """
    audience = _one_of("audience", audience, AUDIENCES)
    sender, area, next_update = (None if v is None else _clean(v) for v in (sender, area, next_update))
    channel = _one_of("channel", channel, CHANNELS)
    kind = _one_of("kind", kind, KINDS)
    language = _one_of("language", language, LANGUAGES)
    top_k = max(1, min(int(top_k), 50))
    if draft is not None and not str(draft).strip():
        raise ToolFail("draft is empty", hint="Pass the drafted text, or omit draft to have the message built from the templates.")
    code: str | None = None
    if verify_code is not None and str(verify_code).strip():
        if not signing.is_code(verify_code):
            raise ToolFail(
                f"verify_code='{snippet(str(verify_code), 40)}' is not a sign_message code",
                hint="Pass the 6-character code returned by sign_message, e.g. K7Q2MX, or leave verify_code out.",
            )
        code = signing.normalize_code(verify_code)
    as_of_s = parse_time(as_of, "as_of").value / 1e9 if as_of is not None and str(as_of).strip() else None

    tp, _ = _templates(templates)
    channels = pack("channels")
    spec = (channels.get("channels") or {}).get(channel)
    if not isinstance(spec, dict):
        raise ToolFail(f"channels pack has no entry for '{channel}'", hint=f"Channels in the pack: {sorted(channels.get('channels') or {})}.")
    cfg = channels.get("audit") or {}
    public = bool(spec.get("broadcast")) or audience in (channels.get("public_audiences") or ["public", "pio"])
    given = {"sender": sender, "area": area, "next_update": next_update, "verify_code": code}
    ctx = _context(tp, language, given)
    tpl, tpl_name = _template(tp, language, audience, kind)
    phrases = _block(tp, "phrases", language)
    caution = str(phrases.get("caution") or _CAUTION[language])

    try:
        fd = _load_findings(findings, tp, ctx.words)
    except _NoFindings:
        if draft is not None:
            raise
        return ok(
            f"findings is empty (0 rows): nothing is confirmed yet; no {audience} {kind} drafted",
            text="", total=0, chars=0, fits=True, complete=True, checks=[], citations=[], requires_approval=public,
            used={"template": tpl_name},
            hint="Nothing to draft from: run compose_brief again once verify_claims has rows (a later as_of), or check the steps that feed findings.",
        )
    fact_rows, fact_full, facts_used, fact_warnings = _load_facts(facts, int(cfg.get("max_facts", 5000)), as_of_s, sender)
    warnings, assumptions = fd.warnings + fact_warnings, list(fd.assumptions)
    warnings += _clear_refuted(fd, fact_rows, cfg)
    used = {**fd.used, **facts_used, "template": tpl_name}
    official = {_digits(match) for source in fact_full + [sender or ""] for what, match in _pii(source, set()) if what == "phone number"}
    official |= {h.lower() for source in fact_full + [sender or ""] for h in re.findall(r"(?<![\w@.])@[A-Za-z0-9_]{2,30}\b", source)}
    names = [textlib.norm(x) for x in [sender, area, *(r["source"] for r in fact_rows), *fact_full] if _present(x)]

    fd.have = np.array([i for i, t in enumerate(fd.texts) if t], dtype=np.int64)
    if not len(fd.have):
        raise ToolFail(f"no finding has text in column '{fd.used['text']}'", hint="Each finding needs its text: the claim or hazard in one sentence.")
    counts = np.bincount(fd.rung[fd.have], minlength=len(RUNGS))
    counts_raw = np.bincount(fd.raw[fd.have], minlength=len(RUNGS))
    life_rows = [int(i) for i in fd.have if fd.life[i]]
    held_back = [i for i in life_rows if fd.raw[i] < 2]
    known_rows = [int(i) for i in fd.have if fd.rung[i] >= 3]
    corrective = kind in CORRECTIVE and not tpl_name.endswith(".default")
    build = draft is None
    pub_phrases = {str(k): v for k, v in (tp.get("public_phrases") or {}).items() if not str(k).startswith("_")}
    structured = build and public and not corrective

    def usable(value: Any) -> str | None:
        key = re.sub(r"[\s-]+", "_", str(value).strip().lower()) if _present(value) else ""
        return key if key in pub_phrases and _public_phrase(pub_phrases[key], language, 1) else None

    def phrase_keys(rows: list[int], lexicon_rows: int = 200) -> dict[int, str | None]:
        """The pack phrase each finding is named by, for reading a draft and as the candidates for a built update:
        its hazard, else its claim type (the generic claim type 'hazard' only when nothing names the danger more
        exactly), else what the lexicon reads in its text, in any language ('Power is out in Brightwater' is a power
        outage), never from a text that denies it ('No wire down on Oak Street'). Fills `col_key` (from the columns),
        `lex_key` (from the lexicon) and `foreign_rows` (another language than the message, no name). The lexicon
        reads the first `lexicon_rows` rows."""
        hazards, types = fd.cols.get("hazard") or [None] * fd.n, fd.cols.get("claim_type") or [None] * fd.n
        out: dict[int, str | None] = {}
        for j in rows:
            named = usable(hazards[j]) or usable(types[j])
            col_key[j] = None if named == "hazard" else named
            generic.update({j} if named == "hazard" else set())
            out[j] = col_key[j]
        bare = [j for j in rows[:lexicon_rows] if out[j] is None]
        if bare:
            detected = _languages([fd.norms[j] for j in bare], lexicon_for(None))[1]
            cols = _extract_signals([fd.texts[j] for j in bare], lexicon_for(None), classify=False)[0]
            negated = cols.get("sig_negated") or [False] * len(bare)
            for j, lang, h, t, neg in zip(bare, detected, cols["sig_hazard"], cols["sig_claim_type"], negated):
                named = None if bool(neg) else (usable(h) or usable(t))
                lex_key[j] = None if named == "hazard" else named
                generic.update({j} if named == "hazard" else set())
                if lang not in ("", language):
                    foreign_rows.add(j)
        danger = usable("danger")
        for j in rows:
            if out[j] is None:
                out[j] = lex_key.get(j) or (danger if danger and fd.life[j] and (j in generic or j in foreign_rows) else None) \
                    or ("hazard" if j in generic and usable("hazard") else None)
        return out

    foreign_rows: set[int] = set()
    col_key: dict[int, str | None] = {}
    lex_key: dict[int, str | None] = {}
    generic: set[int] = set()
    gkey: dict[int, str | None] = {}
    notes: dict[str, str] = {}
    short = code_used = None
    included: list[int] = []
    order: list[int] = []
    chosen: list[int] = []
    dropped_out: list[str] = []
    more = 0
    complete = True
    held_note = (
        f"{len(held_back)} life-safety findings ({', '.join(fd.ids[i] for i in held_back[:4])}) are rated Unlikely or False by the evidence "
        "but are never dismissed here: worded Unverified until a field check clears them"
    )
    if held_back and build and corrective:
        warnings.append(held_note)
    uses_fact = build and "{fact}" in str(tpl["item"])
    not_rumours: set[int] = set()

    if build:
        use = [u for u in (tpl.get("use") or RUNGS[::-1]) if u in RUNGS]
        order = _order(fd, use, corrective)
        if kind == "rumor_control" and fd.auth is not None:
            stated = [int(j) for j in fd.have if fd.auth[j] in AUTH_OFFICIAL]
            if stated:
                warnings.append(f"{len(stated)} messages are official statements: not rumours")
                order = [j for j in order if fd.auth[j] not in AUTH_OFFICIAL]
                not_rumours = set(stated)
        if kind == "rumor_control" and corrective:
            danger = [j for j in order if fd.life[j]]
            if danger:
                order = [j for j in order if not fd.life[j]]
                not_rumours |= set(danger)
                warnings.append(
                    f"{', '.join(fd.ids[j] for j in danger[:3])}{f' (+{len(danger) - 3} more)' if len(danger) > 3 else ''} not in this message: "
                    "a report of danger to life is not a rumour, so a rumor-control card never lists it; send it with kind='update' or 'holding'"
                )
        if not order:
            other = "holding" if counts[2] else ("correction" if counts[0] + counts[1] else "update")
            wanted_words = [ctx.words[RUNGS.index(u)] for u in use]
            return ok(
                f"Nothing to report for kind='{kind}': 0 of {len(fd.have)} findings are {' or '.join(wanted_words)}",
                text="", total=0, chars=0, fits=True, checks=[], citations=[], requires_approval=public, used=used,
                warnings=warnings or None,
                hint=f"This template reports findings worded {', '.join(wanted_words)}. Try kind='{other}', or audience='operator' to list every finding.",
            )
        if public and not corrective:
            kinds = fd.cols.get("claim_type") or [None] * fd.n
            rumoured = [j for j in order if fd.rung[j] == 2 and (str(kinds[j]).lower() == "etr" or (
                any(cue in fd.norms[j] for cue in ctx.restoration) and _times(fd.texts[j])))]
            if rumoured:
                warnings.append(f"{', '.join(fd.ids[j] for j in rumoured[:3])} left out: an unverified restoration time is not repeated to the public")
                gone = set(rumoured)
                order = [j for j in order if j not in gone]
                if not order:
                    return ok(
                        f"Nothing to report for kind='{kind}': the only reportable findings are unverified restoration times",
                        text="", total=0, chars=0, fits=True, checks=[], citations=[], requires_approval=public, used=used, warnings=warnings,
                        hint="A restoration time reaches the public only from a Confirmed or Likely finding or an official statement. Verify it first, or use audience='operator' to list it.",
                    )
        window_n = max(top_k * 4, 12) if uses_fact else top_k
        if structured:
            gkey.update(phrase_keys([int(j) for j in order], max(200, 8 * window_n)))
        if public:
            keep, bare = [], []
            for j in order:
                if len(keep) >= window_n:
                    break
                quoted_text = _redact(_social(fd.texts[j]), official, names, streets=True)[0]
                (keep if gkey.get(j) or fd.life[j] or re.search(r"[^\W\d_]{3}", quoted_text) else bare).append(j)
            if bare:
                warnings.append(f"{', '.join(fd.ids[j] for j in bare[:3])} left out: nothing remains once the address or contact detail is removed")
                gone = set(bare)
                order = [j for j in order if j not in gone]
            if not keep:
                return ok(
                    "No finding can go to the public: each is only an address or a contact detail",
                    text="", total=0, chars=0, fits=True, checks=[], citations=[], requires_approval=public, used=used, warnings=warnings or None,
                    hint="Give the location as area= and describe the event in the finding's text, or use an internal audience such as 'crew'.",
                )
        chosen = order[:window_n]

    if build:
        wanted = set(chosen)
        if uses_fact and not fact_rows and any(fd.rung[j] <= 1 for j in chosen):
            wanted |= {int(i) for i in fd.have if fd.rung[i] == 4}
        fd.rows = np.array(sorted(wanted), dtype=np.int64)
    else:
        fd.rows = fd.have
    fd.E, embed_name = models.embed([fd.texts[i] for i in fd.rows])
    embedded = set(fd.rows.tolist())
    own_facts = [
        (i, _stop(_clean(v))) for i, v in enumerate(fd.cols.get("fact", []))
        if i in embedded and _present(v) and not (fd.guard[i] and fd.raw[i] < 2)
    ]
    positive = [int(i) for i in fd.rows if fd.rung[i] >= 3]
    n_given = len(fact_rows) + len(own_facts)
    prem_texts = [r["text"] for r in fact_rows] + [t for _, t in own_facts] + [fd.texts[i] for i in positive]
    prem = {
        "texts": prem_texts,
        "tags": [r["tag"] for r in fact_rows] + [f"{fd.ids[i]}.fact" for i, _ in own_facts] + [fd.ids[i] for i in positive],
        "sources": [r["source"] for r in fact_rows] + [None] * (len(own_facts) + len(positive)),
        "scopes": [r.get("scope") for r in fact_rows] + [None] * (len(own_facts) + len(positive)),
        "explicit": [True] * n_given + [False] * len(positive),
        "whole": [bool(r.get("whole")) for r in fact_rows] + [False] * (len(own_facts) + len(positive)),
        "row": [None] * n_given + positive,
        "norms": [textlib.norm(t) for t in prem_texts],
        "E": None,
        "embed": embed_name,
    }
    prem["scope_conflict"] = _scope_conflicts(range(len(fact_rows)), prem, len(fact_rows))
    blocks = []
    if n_given:
        blocks.append(models.embed(prem_texts[:n_given])[0])
    if positive:
        blocks.append(fd.E[device.tensor(np.searchsorted(fd.rows, np.array(positive, dtype=np.int64)), dtype=None)])
    if blocks:
        prem["E"] = torch.cat(blocks)

    solid_src: list[str] = fact_full + [next_update or ""]
    allowed_src: list[str] = []
    fact_cites: list[int] = []
    pair_notes: list[str] = []
    pairing: bool | None = None
    lacking: list[str] = []
    stand_ins: list[tuple[str, list[str]]] = []
    sentence_cap: int | None = None
    unnamed_ids: list[str] = []
    if build:
        item_chars = int(tp.get("item_chars", 220))
        item_pat, join, sep = str(tpl["item"]), str(tpl.get("join", " ")), str(tpl.get("sep", " "))
        parts_pat = {str(k): str(v) for k, v in tpl["parts"].items()}
        if code and "code" not in parts_pat:
            parts_pat["code"] = "{verify_code}"

        fact_of: dict[int, tuple[str, str | None, bool, int | None]] = {}
        alts: dict[int, list[int]] = {}
        blocked: dict[int, tuple[str, str]] = {}
        unread: list[int] = []
        if uses_fact:
            own = dict(own_facts)
            pool = [q for q in range(len(prem_texts)) if prem["explicit"][q] or (not fact_rows and fd.rung[positive[q - n_given]] == 4)]
            need = [j for j in chosen if j not in own and fd.rung[j] <= 1 and pool]
            best: dict[int, int] = {}
            if need:
                readable = _readable([fd.texts[j] for j in need] + [prem_texts[q] for q in pool])
                unread = [j for j, r in zip(need, readable) if not r]
                if unread:
                    warnings.append(
                        f"{', '.join(fd.ids[j] for j in unread[:3])} not paired with a fact: the inference model reads English only"
                    )
                need = [j for j, r in zip(need, readable) if r]
                said_as = {j: _without_calls(fd.texts[j]) for j in need}
                pool = [q for q, r in zip(pool, readable[len(readable) - len(pool):]) if r]
            if need and pool:
                lexical = embed_name == "hash-ngram"
                gate = float(cfg.get("relevance_min_lexical", 0.3) if lexical else (cfg.get("relevance_min") or {}).get(language, 0.62))
                pool_at = device.tensor(np.array(pool, dtype=np.int64), dtype=None)
                need_at = device.tensor(np.searchsorted(fd.rows, np.array(need, dtype=np.int64)), dtype=None)
                cleaned = [n for n, j in enumerate(need) if said_as[j] != fd.texts[j]]
                E_need = fd.E[need_at]
                if cleaned:
                    E_need = E_need.clone()
                    E_need[device.tensor(np.array(cleaned, dtype=np.int64), dtype=None)] = models.embed([said_as[need[n]] for n in cleaned])[0].to(E_need.dtype)
                scores, index = sim.topk(E_need, prem["E"][pool_at], 16)
                topic_of = lambda q: fact_rows[q].get("topic") if q < len(fact_rows) else None  # noqa: E731
                pairs = [
                    (need[n], q, s) for n in range(len(need))
                    for q, s in _ranked([(pool[int(q)], float(s)) for s, q in zip(scores[n], index[n]) if s >= gate])[:12]
                    if _covers(said_as[need[n]], prem_texts[q], names_only=True) and not _elsewhere(said_as[need[n]], prem_texts[q])
                    and _off_subject(said_as[need[n]], prem_texts[q], topic_of(q)) is None
                ]
                said = [prem_texts[q][:500] for _, q, _ in pairs]
                claimed = [said_as[j][:500] for j, _, _ in pairs]
                probs, _ = models.nli(said + claimed, claimed + said)
                if probs is not None:
                    both = np.minimum(probs[: len(pairs), 1], probs[len(pairs) :, 1])
                    opposed = [(j, q, score) for (j, q, score), con in zip(pairs, both) if con >= float(cfg.get("contradict_min", 0.8))]
                    subject, _ = models.rerank_pairs([said_as[j][:500] for j, _, _ in opposed], [prem_texts[q][:500] for _, q, _ in opposed])
                    subject_min = float(cfg.get("pair_subject_min", 0.5))
                    if subject is not None and opposed:
                        subject = [float(x) for x in subject]
                        n_fact = len(fact_rows)
                        sib = [(k, j, q2) for k, (j, q, _s) in enumerate(opposed)
                               if q < n_fact and subject[k] < subject_min and _DENIES.search(prem_texts[q])
                               for q2 in range(n_fact) if q2 != q and prem["tags"][q2] == prem["tags"][q]]
                        if sib:
                            more, _ = models.rerank_pairs([said_as[j][:500] for _k, j, _q in sib], [prem_texts[q2][:500] for _k, _j, q2 in sib])
                            if more is not None:
                                for (k, _j, _q), s in zip(sib, more):
                                    subject[k] = max(subject[k], float(s))
                    if subject is None and opposed:
                        assumptions.append("no reranker installed: a fact was paired with its rumour by inference alone")
                    on_topic: dict[int, list[tuple[int, float]]] = {}
                    for k, (j, q, score) in enumerate(opposed):
                        if subject is None or float(subject[k]) >= subject_min:
                            on_topic.setdefault(j, []).append((q, score))
                    alts = {j: sorted([q for q, _s in _ranked(c)], key=lambda q: bool(q < len(fact_rows) and fact_rows[q].get("whole")))
                            for j, c in on_topic.items()}
                    n_fact = len(fact_rows)
                    conflict = _fact_conflicts(sorted({q for qs in alts.values() for q in qs if q < n_fact}), prem, n_fact, cfg, lexical, language)
                    if conflict:
                        blocked.update({j: (prem["tags"][qs[0]], prem["tags"][conflict[qs[0]]]) for j, qs in alts.items() if all(q in conflict for q in qs)})
                        alts = {j: kept for j, qs in alts.items() if (kept := [q for q in qs if q not in conflict])}
                        for tag, other, said in dict.fromkeys((prem["tags"][q], prem["tags"][q2], snippet(prem_texts[q2], 50)) for q, q2 in conflict.items()):
                            warnings.append(f"{tag} not used to lead a correction: it conflicts with in-force {other} ('{said}'); settle which statement holds")
                    best = {j: qs[0] for j, qs in alts.items()}
            fallback = phrases.get("fact_fallback") or {}
            for j in chosen:
                if j in own:
                    fact_of[j] = (own[j], None, True, None)
                elif j in best:
                    q = best[j]
                    fact_of[j] = (_lead_text(prem_texts[q]), prem["sources"][q], True, q)
                else:
                    fact_of[j] = (str(fallback.get(RUNGS[fd.rung[j]]) or ""), None, False, None)
            unpaired = [j for j in chosen if fd.rung[j] <= 1 and not fact_of[j][2]]
            if unpaired and any(fd.rung[j] <= 1 and fact_of[j][2] for j in chosen):
                gone = set(unpaired)
                chosen = [j for j in chosen if j not in gone]
                them, they = ("them", "they") if len(unpaired) > 1 else ("it", "it")
                warnings.append(
                    f"{', '.join(fd.ids[j] for j in unpaired[:3])}{f' (+{len(unpaired) - 3} more)' if len(unpaired) > 3 else ''} left out: "
                    f"no fact that holds contradicts {them}, so {they} cannot be corrected here; check the verdict, or pass the statement that refutes {them} in facts="
                )
            chosen = sorted(chosen, key=lambda j: (fd.tier[j], 0 if fact_of[j][2] else 1))
        chosen = chosen[:top_k]
        corrected = [j for j in chosen if uses_fact and fd.rung[j] <= 1]
        if public and corrective and corrected and not any(fact_of[j][2] for j in corrected):
            if fact_rows and any(j in unread for j in corrected):
                raise ToolFail(
                    f"no fact to lead the correction of {fd.ids[corrected[0]]}: the inference model reads English only",
                    hint="Give each finding its own correcting statement in a 'fact' column, or use kind='holding'.",
                )
            if fact_rows and all(j in blocked for j in corrected):
                tag, other = blocked[corrected[0]]
                raise ToolFail(
                    f"the only fact that answers {', '.join(fd.ids[j] for j in corrected[:3])} ({tag}) conflicts with in-force {other}, "
                    "so nothing can lead the correction",
                    hint=f"Settle which statement holds (supersede or expire one of {tag} and {other} in the registry), then correct; "
                         "until then use kind='holding'.",
                )
            if fact_rows:
                raise ToolFail(
                    f"no given fact contradicts {', '.join(fd.ids[j] for j in corrected[:3])}, so nothing can lead {'their' if len(corrected) > 1 else 'its'} correction",
                    hint="Check the verdict first (an official statement in facts may confirm the claim: audit it with "
                         "audience='operator'), pass the statement that refutes it in facts=, or use kind='holding'.",
                )
            raise ToolFail(
                f"no fact to lead the correction of {fd.ids[corrected[0]]}",
                hint="Pass facts= with the official statement (e.g. facts='r.official'), or use kind='holding'.",
            )

        unnamed: list[int] = []
        if structured:
            quotes = {j: _clip(_redact(_social(fd.texts[j]), official, names, True)[0], 100) for j in chosen if not col_key.get(j)}
            sayable = {j for j, q in quotes.items() if j not in foreign_rows and re.search(r"[^\W\d_]{3}", q)}
            backed = _backed_quotes([j for j in sayable if fd.rung[j] >= 3], quotes, prem, len(fact_rows) + len(own_facts), cfg,
                                    embed_name == "hash-ngram", language)
            danger, hazard_word = usable("danger"), usable("hazard")
            for j in chosen:
                if col_key.get(j):
                    gkey[j] = col_key[j]
                elif j in sayable and (fd.rung[j] <= 2 or j in backed):
                    gkey[j] = None
                elif lex_key.get(j):
                    gkey[j] = lex_key[j]
                elif fd.life[j] and danger:
                    gkey[j] = danger
                elif j in generic and hazard_word:
                    gkey[j] = hazard_word
                else:
                    gkey[j] = None
                    unnamed.append(j)
            unnamed_ids = [fd.ids[j] for j in unnamed]
            if unnamed:
                gone = set(unnamed)
                chosen = [j for j in chosen if j not in gone]
                why = [w for w, rows_ in (("in another language than the message", [j for j in unnamed if j in foreign_rows]),
                                          ("named by no public phrase and stated by no given fact", [j for j in unnamed if j not in foreign_rows])) if rows_]
                warnings.append(
                    f"{', '.join(fd.ids[j] for j in unnamed[:3])}{f' (+{len(unnamed) - 3} more)' if len(unnamed) > 3 else ''} counted, not quoted: "
                    f"{' or '.join(why)}; pass facts= with the statement behind them, or add a public_phrases entry for their hazard or claim_type"
                )
        base: dict[int, dict[str, Any]] = {}
        by_rule: dict[int, bool] = {}
        removed: dict[int, int] = {}
        for j in chosen:
            hazard = " ".join(str(fd.cols[c][j]) for c in ("hazard", "claim_type") if c in fd.cols and _present(fd.cols[c][j]))
            hazard += "".join(f" {k}" for k in dict.fromkeys((gkey.get(j), lex_key.get(j))) if k)
            action, by_rule[j] = _action_for(f"{fd.texts[j]} {hazard}", tp, language, kind, bool(fd.life[j]))
            fact, fact_source, real = fact_of.get(j, ("", None, False, None))[:3]
            status = None
            if not real and "{status}" in item_pat:
                status, fact = fact or None, ""
            body, removed[j] = (_without_calls(fd.texts[j]) if corrective else fd.texts[j]), 0
            if public:
                (body, cut_text, gone), (fact, cut_fact, _) = _redact(_social(body), official, names, True), _redact(fact, official, names, True)
                removed[j], fact = (cut_fact if gkey.get(j) else cut_text + cut_fact), _stop(fact)
                if gone and not gkey.get(j):
                    warnings.append(
                        f"finding {fd.ids[j]} held personal data: the sentence that contained it was left out; restate it without names or addresses"
                    )
                if structured and not gkey.get(j):
                    body = _clip(body, 100)
            if spec.get("limit_non_gsm"):
                body = body.translate(_GSM_FOLD)
            vals: dict[str, Any] = {
                "id": fd.ids[j], "word": ctx.words[fd.rung[j]], "verdict": RUNGS[fd.raw[j]], "text": body, "rumor": body,
                "p": sig(fd.p[j], 2), "fact": fact or None, "status": status, "source": (fact_source or sender) if real else None, "action": action,
                "caution": caution if fd.life[j] and fd.rung[j] < 3 else None,
                "held": (_fill(str(phrases.get("held") or ""), {"raw_word": ctx.words[fd.raw[j]]}) or None) if fd.raw[j] != fd.rung[j] else None,
            }
            for name, values in fd.cols.items():
                if name not in ("fact", "claim_type"):
                    vals[name] = _show(name, values[j])
            base[j] = vals
        empty = [j for j in chosen if not re.search(r"[^\W\d_]{2}", str(base[j]["text"])) and not gkey.get(j)]
        if empty and len(empty) < len(chosen):
            chosen = [j for j in chosen if j not in set(empty)]
        window_known = [j for j in list(chosen) + unnamed if fd.rung[j] >= 3]
        default_action = _action_for("", tp, language, kind)[0]
        details_pack = (tp.get("public_details") or {}).get(language) or {}

        def details(members: list[int]) -> str:
            """' on FDR07, about 3,400 customers': identifiers and the customer count the findings' public text keeps."""
            idents: list[str] = []
            total, counted = 0, False
            skip = {textlib.norm(x) for x in (area, sender) if x}
            for m in members:
                public_text = _redact(_social(fd.texts[m]), official, names, True)[0]
                for tok in _identifiers(public_text):
                    if tok not in idents and not any(textlib.norm(tok) in g for g in skip):
                        idents.append(tok)
                given_n = (fd.cols.get("customers") or [None] * fd.n)[m]
                number = pd.to_numeric(pd.Series([given_n]), errors="coerce").iloc[0] if _present(given_n) else np.nan
                if not np.isfinite(number):
                    found = _CUSTOMERS.search(public_text)
                    number = float(re.sub(r"[^\d]", "", found.group(1))) if found else np.nan
                if np.isfinite(number) and number > 0:
                    total, counted = total + int(number), True
            out = _fill(str(details_pack.get("assets") or ""), {"assets": ", ".join(idents[:3])}) if idents and details_pack.get("assets") else ""
            if counted and details_pack.get("customers"):
                shown = f"{total:,}" if language == "en" else f"{total:,}".replace(",", ".")
                out = (out or "") + (_fill(str(details_pack["customers"]), {"customers": shown}) or "")
            return out or ""

        message = {**ctx.given, "n": int(counts_raw.sum()), "n_life_safety": len(life_rows)}
        message.update({key: int(counts_raw[i]) for i, key in enumerate(COUNTS)})
        n_known = len(known_rows)

        def units(rows: list[int], width: int = item_chars) -> list[tuple[list[int], dict[str, Any]]]:
            """One item per finding, or for public updates one per (hazard or claim type, rung) in the pack's words, with
            the identifiers and customer count the findings carry while nothing has to be clipped to fit."""
            if not structured:
                if not (corrective and uses_fact):
                    return [([j], base[j]) for j in rows]
                grouped: list[tuple[list[int], dict[str, Any]]] = []
                by_fact: dict[str, int] = {}
                for j in rows:
                    key = base[j].get("fact") if fact_of.get(j, ("", None, False, None))[2] else None
                    if key and key in by_fact:
                        grouped[by_fact[key]][0].append(j)
                    else:
                        by_fact.update({key: len(grouped)} if key else {})
                        grouped.append(([j], base[j]))
                return grouped
            out: list[tuple[list[int], dict[str, Any] | None]] = []
            at: dict[tuple[str, int], int] = {}
            for j in rows:
                key = gkey.get(j)
                if key is None:
                    out.append(([j], base[j]))
                elif (key, int(fd.rung[j])) in at:
                    out[at[(key, int(fd.rung[j]))]][0].append(j)
                else:
                    at[(key, int(fd.rung[j]))] = len(out)
                    out.append(([j], None))
            done = []
            for members, vals in out:
                if vals is None:
                    phrase = _public_phrase(pub_phrases[gkey[members[0]]], language, len(members)) or ""
                    phrase += details(members) if width >= item_chars else ""
                    danger = any(fd.life[m] and fd.rung[m] < 3 for m in members)
                    vals = {**base[members[0]], "text": phrase, "rumor": phrase, "caution": caution if danger else None, "_fixed": True}
                done.append((members, vals))
            return done

        lab = re.search(r"([^{}\[\]\n]*\{word\}[^{}\[\]\n]*)\{rumor\}", item_pat)
        rumour_label = lab.group(1).lstrip() if lab else "{word}: "
        rumour_stop = (re.match(r"[.!?]?", item_pat[lab.end():]).group(0) if lab else "") or "."
        rumour_break = "\n" if "\n" in item_pat else " "

        def action_of(rows: list[int]) -> str | None:
            """One instruction per message: a safety rule's if any included finding triggers one, else the kind's default."""
            return next((base[j]["action"] for j in rows if by_rule[j]), base[rows[0]]["action"] if rows else default_action)

        last: dict[str, Any] = {}

        def render(rows: list[int], dropped: tuple[str, ...] = (), width: int = item_chars, pattern: dict[str, str] | None = None) -> str:
            items, known, unknown = [], [], []
            made, kept = units(rows, width), []
            for members, vals in made:
                if len(members) > 1 and not vals.get("_fixed"):
                    said = [_clip(base[m]["rumor"], width) for m in members]
                    joined = said[0] + "".join(f"{rumour_stop}{rumour_break}{rumour_label.replace('{word}', str(base[m]['word']))}{r}"
                                               for m, r in zip(members[1:], said[1:]))
                    vals = {**vals, "text": joined, "rumor": joined, "_members": list(zip(members, said))}
                elif not vals.get("_fixed"):
                    cut = _clip(vals["text"], width)
                    if public and not corrective and fd.rung[members[0]] >= 3 and not any(fd.life[m] for m in members) and _lost_predicate(vals["text"], cut):
                        continue
                    vals = {**vals, "text": cut, "rumor": cut}
                item = _tidy(_fill(item_pat, vals, strict=False) or "")
                if vals["caution"] and vals["caution"] not in item:
                    item = f"{item} {vals['caution']}"
                items.append(item)
                kept.append((members, vals))
                (known if fd.rung[members[0]] >= 3 else unknown).append(item)
            shown_rows = [m for members, _ in kept for m in members]
            hidden = int(counts[2]) - sum(1 for j in shown_rows if fd.rung[j] == 2)
            left_out = _fill(_counted(phrases.get("known_left_out"), n_known), {"n_known": n_known}) if n_known else None
            n_more = sum(1 for j in window_known if j not in shown_rows)
            more_known = None
            if n_more and (items if "{items}" in " ".join(parts_pat.values()) else known):
                more_known = _fill(_counted(phrases.get("known_more"), n_more), {"n_more": n_more})
            elif n_more and "{items}" in " ".join(parts_pat.values()):
                more_known = _fill(_counted(phrases.get("known_left_out"), n_more), {"n_known": n_more})
            vals = {
                **message, "action": action_of(shown_rows or rows), "items": join.join(items),
                "known": join.join(known) or left_out or phrases.get("known_none"),
                "unknown": join.join(unknown) or (_fill(_counted(phrases.get("unknown_more"), hidden), {"n_unverified": hidden}) if hidden > 0 else phrases.get("unknown_none")),
                "known_more": more_known if structured else None,
            }
            filled = [_fill(p, vals) for name, p in (pattern or parts_pat).items() if name not in dropped]
            if pattern is None:
                last.update(rows=shown_rows, units=kept, width=width, n_more=n_more if structured else 0)
            return _tidy(sep.join(f for f in filled if f))

        def pick(k: int) -> list[int]:
            """The first k findings; a holding statement keeps its top Confirmed or Likely finding in place of the
            last finding that is not life safety, so it never says nothing is known while something is."""
            rows = list(chosen[:k])
            if kind == "holding" and not any(fd.rung[j] >= 3 for j in rows):
                top = next((j for j in chosen if fd.rung[j] >= 3), None)
                slot = next((i for i in range(len(rows) - 1, -1, -1) if not fd.life[rows[i]]), None)
                if top is not None and slot is not None:
                    rows[slot] = top
            return rows

        def fit_more(rows: list[int]) -> tuple[str, list[str]]:
            """The text for these rows; the count of chosen findings it leaves out ('more') goes first when it alone
            stops the text from fitting, so it never costs a finding its place."""
            full = render(rows)
            if _within(full, spec) or "more" not in parts_pat:
                return full, []
            bare = render(rows, ("more",))
            return (bare, ["more"]) if _within(bare, spec) else (render(rows), [])

        k = len(chosen)
        rows = pick(k)
        clipped, width = False, item_chars
        text, dropped = fit_more(rows)
        while k > 1 and not _within(text, spec):
            k -= 1
            rows = pick(k)
            text, dropped = fit_more(rows)
        over = False
        if not _within(text, spec):
            drop_order = [str(d) for d in tp.get("drop_order") or ["code", "time", "where", "source", "action"]]
            if any(by_rule[j] for j in rows) and "action" in drop_order:
                drop_order = [d for d in drop_order if d != "action"] + ["action"]
            required = {str(r) for r in (channels.get("required_public") or ["source", "what", "where", "action", "time"])} if public else set()
            lead_known = bool(fd.rung[rows[0]] >= 3) if rows else bool(window_known)

            def droppable(name: str) -> bool:
                pattern = parts_pat.get(name, "")
                if "{items}" in pattern or ("{known}" in pattern and lead_known) or ("{unknown}" in pattern and not lead_known):
                    return False
                return bool(pattern and _fill(pattern, {**message, "action": action_of(rows), "known": "x", "unknown": "x", "known_more": "x"}))

            def drop(names: list[str]) -> bool:
                nonlocal text
                for name in names:
                    if name not in dropped and droppable(name):
                        dropped.append(name)
                        text = render(rows, tuple(dropped), width)
                        if _within(text, spec):
                            return True
                return _within(text, spec)

            def clip_to(floor: int) -> bool:
                nonlocal text, width, clipped
                while not _within(text, spec) and width > floor and rows:
                    width, clipped = max(floor, int(width * 0.85)), True
                    text = render(rows, tuple(dropped), width)
                return _within(text, spec)

            def shorter_facts() -> bool:
                """Before a required part is dropped: lead with the shortest fact that passed the same gates (it
                contradicts the claim on the same subject), so a long official sentence does not push out area or time."""
                nonlocal text
                changed = False
                for j in rows:
                    current = fact_of.get(j)
                    if current is None or current[3] is None or len(alts.get(j, [])) < 2:
                        continue
                    q = min(alts[j], key=lambda q: (len(_lead_text(prem_texts[q])), alts[j].index(q)))
                    sentence = _lead_text(prem_texts[q])
                    if q == current[3] or len(sentence) >= len(current[0]):
                        continue
                    shown = _stop(_redact(sentence, official, names, True)[0]) if public else sentence
                    fact_of[j] = (sentence, prem["sources"][q], True, q)
                    base[j] = {**base[j], "fact": shown or None, "source": prem["sources"][q] or sender}
                    changed = True
                if changed:
                    text = render(rows, tuple(dropped), width)
                return _within(text, spec)

            width = min(item_chars, max((len(str(base[j]["text"])) for j in rows), default=item_chars))
            text = render(rows, (), width)
            phrase_only = [
                name for name, pattern in parts_pat.items()
                if name not in drop_order and (("{known}" in pattern and not lead_known) or ("{unknown}" in pattern and lead_known))
            ]
            if (
                not drop([d for d in drop_order if d not in required]) and not clip_to(60) and not shorter_facts()
                and not drop([d for d in drop_order if d in required]) and not drop(phrase_only)
            ):
                clip_to(32)
            if _within(text, spec) and dropped:
                for name in reversed(list(dropped)):
                    trial = [d for d in dropped if d != name]
                    again = render(rows, tuple(trial), width)
                    if _within(again, spec):
                        dropped, text = trial, again
            if not _within(text, spec):
                over, clipped, width = True, False, item_chars
                dropped = ["code"] if "code" in dropped else []
                text = render(rows, tuple(dropped))
        included = list(last["rows"])
        final_units, width = last["units"], last["width"]
        more = len(order) - len(included)
        fits = _within(text, spec)
        dropped_out = [PART_NAMES.get(d, d) for d in dropped if d != "more"] + (["finding clipped"] if clipped else [])
        complete = not (over or dropped_out)
        if known_rows and any("{known}" in parts_pat.get(d, "") for d in dropped):
            warnings.append(
                f"{len(known_rows)} Confirmed or Likely findings ({', '.join(fd.ids[i] for i in known_rows[:3])}) did not fit this "
                f"{channel} message: send the full update on a longer channel"
            )
        elif not corrective:
            counted = "more" in parts_pat and "more" not in dropped and bool(last.get("n_more"))
            unfit = [j for j in window_known if j not in included and not (j in unnamed and counted)]
            if unfit:
                warnings.append(
                    f"{len(unfit)} Confirmed or Likely findings ({', '.join(fd.ids[i] for i in unfit[:3])}) did not fit this "
                    f"{channel} message{' (counted in it)' if counted else ''}: send the full update on a longer channel"
                )
        code_used = code if code and "code" not in dropped and code in text else None
        if code and not code_used:
            warnings.append("verify_code did not fit and was left out")
        size, limit, gsm_note = _measure(text, spec)
        segments = _segments(text, spec)
        whole = _segments(render(rows), spec) if (dropped or clipped) else segments
        unit_name = spec.get("unit", "chars")
        notes["LENGTH"] = (f"{size}/{limit} {unit_name}" if limit else f"{size} chars, no limit") + (f" ({gsm_note})" if gsm_note else "")
        if over:
            notes["LENGTH"] += ": over the limit even with one finding" + (f"; needs {segments} SMS parts" if segments else "") + "; use a longer channel"
        elif dropped or clipped:
            lost = [d for d in dropped_out if d != "finding clipped"]
            notes["LENGTH"] += "; to fit, " + " and ".join(([f"dropped {', '.join(lost)}"] if lost else []) + (["clipped the finding"] if clipped else []))
            notes["LENGTH"] += f"; whole message needs {whole} SMS parts" if whole and whole > 1 else ""
        if more:
            notes["LENGTH"] += f"; {more} more findings left out by the limit or top_k"
        if spec.get("short"):
            short_spec = {"limit": int(spec["short"]), "unit": "chars"}
            for pattern in (str(tpl.get("short") or "{items}"), "{items}"):
                short = render(included[:1], pattern={"short": pattern})
                if _within(short, short_spec):
                    break
            short_width = min(item_chars, len(str(base[included[0]]["text"]))) if included else 16
            while not _within(short, short_spec) and short_width > 16:
                short_width = int(short_width * 0.85)
                short = render(included[:1], width=short_width, pattern={"short": "{items}"})
            if not _within(short, short_spec):
                warnings.append(f"the short form is over {short_spec['limit']} characters: it keeps the caution a life-safety item must carry")
        if sum(removed[j] for j in included):
            warnings.append(f"removed {sum(removed[j] for j in included)} street addresses, names or contact details from public text: locations go out as area")
        lacking = [fd.ids[j] for j in included if uses_fact and fd.rung[j] <= 1 and not fact_of[j][2]]
        if lacking:
            warnings.append(f"no fact found to lead the correction of {', '.join(lacking[:3])}: pass facts= with the official statement")
        paired = [(fd.ids[j], prem["tags"][fact_of[j][3]]) for j in included if uses_fact and fact_of[j][3] is not None]
        if paired:
            assumptions.append(
                "the fact leading each correction was paired with the claim by the inference model and the reranker (it contradicts it): "
                + ", ".join(f"{claim} <- {tag}" for claim, tag in paired[:3]) + "; check that it answers the claim"
            )
        if uses_fact:
            real = [j for j in included if fact_of[j][2]]
            pairing = True
            pair_notes.append(
                f"{len(real)} fact/rumour pairs: each fact is the claim's own official text or contradicts it on the same subject"
                if real else "no fact paired with a rumour"
            )
        if corrective and any(fd.health[j] and fd.rung[j] <= 1 for j in included):
            warnings.append("public-health claim: needs the health authority's sign-off")
        here = _area_mismatch(area, [fd.places[j] for j in dict.fromkeys(included + unnamed)]) if area and fd.places else []
        if here:
            warnings.append(f"area '{snippet(area, 40)}' differs from the findings' places ({', '.join(snippet(v, 20) for v in here[:3])})")
        fact_cites = [positive[q - n_given] for q in dict.fromkeys(fact_of[j][3] for j in included if uses_fact and fact_of[j][3] is not None) if q >= n_given]
        shown_action = action_of(included) if ("action" in parts_pat and "action" not in dropped) or "{action}" in item_pat else None
        if shown_action and textlib.norm(shown_action) in textlib.norm(text):
            assumptions.append("the action sentence is pack policy chosen by keyword, not a finding")

        segs = []
        stand_ins += [(str(vals["text"]), [fd.texts[m] for m in members]) for members, vals in final_units if vals.get("_fixed")]
        for members, vals in final_units:
            j = members[0]
            if vals.get("_members"):
                for m, said in vals["_members"]:
                    segs.append(_Seg(said, said, True, int(fd.rung[m]), finding=m, sure=bool(fd.rung[m] >= 3)))
            elif "{text}" in item_pat or "{rumor}" in item_pat:
                fixed = bool(vals.get("_fixed"))
                quote = public and not fixed and fd.rung[j] >= 3
                core = vals["text"] if fixed else _clip(vals["text"], width)
                segs.append(_Seg(vals["text"], core, True, int(fd.rung[j]), finding=j, sure=bool(fd.rung[j] >= 3) and not quote, quote=quote))
            if uses_fact and fact_of[j][2]:
                q = fact_of[j][3]
                tag = prem["tags"][q] if q is not None else f"{fd.ids[j]}.fact"
                segs.append(_Seg(vals["fact"], vals["fact"], True, sure=True, given=q is None or bool(prem["explicit"][q]), tag=tag))
        solid_src += [fact_of[j][0] for j in included if uses_fact and fact_of[j][2]] + [fd.texts[j] for j in included if fd.rung[j] >= 3]
        allowed_src += [fd.texts[j] for j in included]
        allowed_src += [str(v) for j in included for name, v in base[j].items() if name in fd.cols and isinstance(v, str)]
        allowed_src += [f"{base[j]['work_min']} min" for j in included if base[j].get("work_min")]
    else:
        text = _clean(draft).strip()
        limit0 = spec.get("limit")
        cap_chars = int(limit0) * 4 * (8 if spec.get("unit") == "words" else 1) if limit0 else int(cfg.get("max_draft_chars", 20000))
        if len(text) > cap_chars:
            cut = text[:cap_chars]
            space = cut.rfind(" ")
            cut = cut[:space] if space > cap_chars // 2 else cut
            warnings.append(f"draft was {len(text):,} characters; only the first {len(cut):,} were audited")
            text, complete = cut.rstrip(), False
            dropped_out.append("draft cut before the audit")
        if code and code not in text:
            code_pat = (tpl.get("parts") or {}).get("code") or "{verify_code}"
            with_code = f"{text}{tpl.get('sep', ' ')}{_fill(str(code_pat), {'verify_code': code})}"
            if _within(with_code, spec):
                text = with_code
            else:
                warnings.append("verify_code did not fit and was left out")
        code_used = code if code and code in text else None
        original = text
        whole_fits = _within(text, spec)
        size0, limit, gsm_note = _measure(text, spec)
        whole_parts = _segments(text, spec)
        if not whole_fits:
            text = _trim(text, spec)
            complete = False
            dropped_out.append("draft cut to fit")
        fits = _within(text, spec)
        segments = _segments(text, spec)
        size, limit, _ = _measure(text, spec)
        notes["LENGTH"] = (
            (f"{size}/{limit} {spec.get('unit', 'chars')}" if limit else f"{size} chars, no limit")
            if whole_fits else f"draft was {size0} {spec.get('unit', 'chars')}, limit {limit}: cut to {size}, review what was lost"
            + (f"; whole draft needs {whole_parts} SMS parts" if whole_parts and whole_parts > 1 else "")
        ) + (f" ({gsm_note})" if gsm_note else "")
        if spec.get("short"):
            short = _trim(original, {"limit": int(spec["short"]), "unit": "chars"})
        max_sent = int(cfg.get("max_sentences", 60))
        if len(_sentences(text)) > max_sent:
            sentence_cap = max_sent
            warnings.append(f"WORDING and SUPPORTED read only the first {max_sent} sentences; LENGTH, NO_INVENTED_TIME and PII read the whole text")
        named_sources = [textlib.norm(s) for s in dict.fromkeys(prem["sources"]) if s]

        def known(core: str) -> bool:
            """Is the content of a short 'Source:' or 'Area:' line given, or named in the facts or findings? CPU substring scan."""
            plain = textlib.norm(core).strip(" .,;:!?()")
            if not plain:
                return True
            return any(plain in s for s in named_sources) or any(plain in n for n in prem["norms"]) or any(plain in n for n in fd.norms)

        segs = _draft_segments(text, ctx, max_sent, known)
        _read_phrases(segs, fd, phrase_keys(list(fd.have)), pub_phrases, language)
        stand_ins += [(seg.core, [fd.texts[seg.finding]]) for seg in segs if seg.claim and seg.finding is not None]
        pairs = _draft_pairs(text)
        if pairs:
            topics = {textlib.norm(r["text"]).strip(" ."): r["topic"] for r in fact_rows if r.get("topic")}
            verdicts = _gate_pairs(pairs, cfg, topics)
            unchecked = [(f, r, why) for (f, r), why in zip(pairs, verdicts) if why and why.startswith(_UNCHECKED)]
            failed_pairs = [(f, r, why) for (f, r), why in zip(pairs, verdicts) if why and not why.startswith(_UNCHECKED)]
            pairing = False if failed_pairs else (None if unchecked else True)
            pair_notes += (
                [f"'{snippet(f, 30)}' does not answer '{snippet(r, 30)}': {why}" for f, r, why in failed_pairs[:2]]
                or ([f"{len(unchecked)} of {len(pairs)} fact/rumour pairs not checked: {unchecked[0][2]}"] if unchecked else [])
                or [f"{len(pairs)} fact/rumour pairs: each fact contradicts its rumour on the same subject"]
            )

    audit = _audit(segs, fd, prem, ctx, cfg)
    cited = included + [i for i in fact_cites if i not in included] if build else audit["cited"]
    low = textlib.norm(text)
    claim_cores = [textlib.norm(s.core) for s in segs] if not build else []

    wanted = [str(r) for r in (channels.get("required_public") or ["source", "what", "where", "action", "time"])] if public else ["what"]
    starts = ctx.cues.get("action", [])
    found_times = _times(text)
    time_keys = [key for key, _ in found_times]
    has = {
        "source": bool(sender and textlib.norm(sender) in low) or any(c in low for c in ctx.cues.get("source", [])),
        "what": bool(cited) and not lacking,
        "where": bool(area and textlib.norm(area) in low) or any(c in low for c in ctx.cues.get("where", [])),
        "action": any(a and a in low for a in ctx.actions) or any(
            re.match(r"(?:" + "|".join(re.escape(s) for s in starts) + r")(?!\w)", core) for core in claim_cores if starts
        ),
        "time": bool(next_update and textlib.norm(next_update) in low) or any(not _DURATION_KEY.fullmatch(k) and k not in _NOT_A_MOMENT for k in time_keys),
    }
    fix = {
        "source": "set sender", "where": "set area", "action": "add an approved action", "time": "set next_update",
        "what": f"no correcting fact for {', '.join(lacking[:3])}: pass facts= with the official statement" if lacking else (
            "no finding is named: pass facts= with the statements behind them, or add public_phrases entries for their claim types"
            if build and structured and unnamed_ids else "no finding is stated"),
    }
    absent = [w for w in wanted if not has.get(w, True)]
    notes["REQUIRED"] = (
        ("has " + ", ".join(wanted) if public else "internal audience: only the finding itself is required")
        if not absent else "missing: " + ", ".join(f"{w} ({fix.get(w, 'add it')})" for w in absent)
    )

    nothing = [textlib.norm(str(block.get("known_none") or "")).strip(" .") for block in (tp.get("phrases") or {}).values() if isinstance(block, dict)]
    if known_rows and any(p and p in low for p in nothing):
        audit["wording"].append(f"says nothing is confirmed but {', '.join(fd.ids[i] for i in known_rows[:3])} are {ctx.words[4]}")
    no_nli = audit["nli"] == "unavailable"
    notes["WORDING"] = (
        "; ".join(audit["wording"][:3]) + (f" (+{len(audit['wording']) - 3} more)" if len(audit["wording"]) > 3 else "")
        if audit["wording"] else
        (f"wording matches the verdict in {audit['linked']} of {audit['linked']} sentences about a finding" if audit["linked"] else "no sentence restates a finding")
    ) + (" (no inference model: matched by similarity only)" if no_nli and not build else "")

    invented: list[str] = []
    restoring: list[str] = []
    if found_times:
        quoted_src: list[str] = []
        if not build:
            confirmed = [fd.texts[i] for i in fd.have if fd.rung[i] == 4]
            solid_src += [r["text"] for r in fact_rows] + [t for _, t in own_facts] + confirmed
            allowed_src += confirmed
            allowed_src += [str(v) for values in (fd.cols.get(c, []) for c in ("drivers", "next_check", "fact")) for v in values if _present(v)]
            quoted_src = [fd.texts[i] for i in fd.have]
        solid = {key for source in solid_src for key, _ in _times(source)}
        allowed = solid | {key for source in allowed_src for key, _ in _times(source)}
        loose = allowed | {key for source in quoted_src for key, _ in _times(source)}
        hedged_text = " ".join(
            s.text for s in segs if s.claim and (s.quoted or (s.rung is not None and s.rung <= 2) or any(r <= 2 for r, _ in s.cues))
        )
        invented = [raw for key, raw in found_times if not _time_known(key, loose if raw in hedged_text else allowed)]
        for seg in segs:
            doubted = seg.quoted or (seg.rung is not None and seg.rung <= 2) or any(r <= 2 for r, _ in seg.cues)
            if seg.claim and not doubted and any(cue in textlib.norm(seg.text) for cue in ctx.restoration):
                restoring += [raw for key, raw in _times(seg.text) if not _time_known(key, solid)]
        invented += [raw for raw in restoring if raw not in invented]
        listed = {t for t, _ in audit["contradicted"] + audit["unsupported"]}
        for seg in segs:
            doubted = seg.quoted or (seg.rung is not None and seg.rung <= 2) or any(r <= 2 for r, _ in seg.cues)
            if seg.claim and not doubted and seg.text not in listed and any(raw in invented for _, raw in _times(seg.text)):
                audit["unsupported"].append((seg.text, "time not in the facts"))
    notes["NO_INVENTED_TIME"] = (
        ("no time, date or duration in the text" if not time_keys else f"all {len(time_keys)} time expressions come from the facts, Confirmed findings or next_update")
        if not invented else
        "not in the facts: " + ", ".join(f"'{raw}'" for raw in invented[:4])
        + ("; a restoration time may only be quoted from a fact" if restoring else "; quote a fact, or pass next_update for the update time")
    )

    bad = audit["contradicted"] + audit["unsupported"]
    skipped = no_nli and audit["claims"] > 0 and not bad
    if bad:
        notes["SUPPORTED"] = f"{len(bad)} of {audit['claims']} sentences fail: " + "; ".join(f"'{snippet(t, 44)}' {why}" for t, why in bad[:3])
        if any(why.startswith("unsupported: quotes a report") for _, why in bad):
            notes["SUPPORTED"] = "a report quoted to the public needs a fact (facts=) or a hazard or claim_type to be named by; " + notes["SUPPORTED"]
    elif skipped:
        notes["SUPPORTED"] = "skipped: inference model unavailable, so no sentence was checked against the facts"
    else:
        notes["SUPPORTED"] = f"{audit['claims']} of {audit['claims']} factual sentences are entailed by, or quoted from, the facts and findings" if audit["claims"] else "no factual sentence to check"

    pii = _pii(text, official, names, streets=True) if public else []
    shown_given = [str(v) for k, v in given.items() if v and k != "verify_code"]
    unmask = lambda s: re.sub("|".join(re.escape(g) for g in sorted(shown_given, key=len, reverse=True)), "X", s) if shown_given else s  # noqa: E731
    broken = [
        s for s in _sentences(text) if not s.rstrip().endswith(("...", "…")) and _broken(unmask(s).rstrip(" .!?;:"), _DANGLING_DRAFT)
    ] if public else []
    kept_places = sorted({m for k, m in _pii(text, official, (), streets=True) if k in ("street name", "street address")} - {m for _, m in pii}) if public else []
    notes["PII"] = (
        ("no address, street, name, phone, email or account number found (pattern scan)"
         + (f"; kept as named in the facts or given: {', '.join(repr(snippet(m, 24)) for m in kept_places[:3])}" if kept_places else "")
         if public else "internal audience: not applied")
        if not pii and not broken else
        "; ".join(
            (["public text holds " + _pii_kinds(pii) + ": remove it; give locations as area"] if pii else [])
            + ([f"removal left a broken sentence: '{snippet(broken[0], 40)}'"] if broken else [])
        )
    )

    passed: dict[str, bool | None] = {
        "LENGTH": fits, "REQUIRED": not absent, "WORDING": not audit["wording"], "NO_INVENTED_TIME": not invented,
        "SUPPORTED": None if skipped else not bad, "PII": not pii and not broken,
    }
    if pair_notes:
        passed["PAIRING"] = pairing
        notes["PAIRING"] = "; ".join(pair_notes)
    if code:
        frags = [f for p in [*(str(v) for v in (tpl.get("parts") or {}).values()), str(tpl.get("item") or ""), str(tpl.get("short") or "")]
                 for f in re.split(r"\{\w+\}|[\[\]\n]", p)]
        fixed = [s for k, v in phrases.items() if k != "fact_fallback" for s in _strings(v)] if isinstance(phrases, dict) else []
        neutral = list(_strings(_block(tp, "neutral", language)))
        boiler_text = (*frags, *fixed, *neutral, *ctx.actions, caution)
        false_lines = [s.text for s in segs if s.claim and s.rung is not None and s.rung <= 1]
        public_form = (lambda t: _redact(_social(t), official, names, True)[0]) if public else None
        passed["VERIFY_CODE"], notes["VERIFY_CODE"] = _code_check(
            code, text, boiler_text, ctx.words, false_lines, public_form, [str(v) for k, v in given.items() if v and k != "verify_code"], stand_ins)
    checks = [{"check": name, "pass": passed[name], "note": snippet(notes[name], 220)} for name in passed]
    failed = [c["check"] for c in checks if c["pass"] is False]

    if build and not corrective and any(i in cited for i in held_back):
        warnings.append(held_note)
    left_out = [fd.ids[i] for i in life_rows if i not in cited and i not in not_rumours]
    if left_out and build:
        warnings.append(f"{len(left_out)} life-safety findings are not in this message ({', '.join(left_out[:4])}): raise top_k or send them separately")
    unsure = [fd.ids[i] for i in fd.have if fd.flag_unknown is not None and fd.flag_unknown[i] and not fd.life[i] and i not in cited] \
        if build and not corrective else []
    if unsure:
        warnings.append(
            f"{len(unsure)} findings with no life-safety status are not in this message ({', '.join(unsure[:4])}): "
            "confirm none is a danger to life, or send them separately"
        )
    if audit["dismissed"] and not build:
        warnings.append(
            f"this text denies life-safety {', '.join(fd.ids[i] for i in audit['dismissed'][:4])} or words it below {ctx.words[2]}: "
            "never dismiss a report of danger without a field check"
        )
    grade = textlib.reading_grade(text) if public else None
    if public and language == "en" and grade > float(channels.get("grade_max_public", 8)):
        warnings.append(f"reading grade {grade} is above {channels.get('grade_max_public', 8)} for a public message: use shorter words and sentences")
    if language != "en":
        assumptions.append("the support check and reading grade use English-trained models and an English formula: indicative only for Spanish")
    if audit["claims"] and not no_nli:
        assumptions.append(f"support thresholds from the channels pack: relevance >= {audit['gate']:g}, entailment >= {audit['entail_min']:g}")

    shown, extra = cap([fd.ids[i] for i in cited], max(top_k, len(included) + len(fact_cites)))
    unit = spec.get("unit", "chars")
    size, limit, _ = _measure(text, spec)
    done = sum(1 for c in checks if c["pass"])
    cut = " (cut to fit)" if limit and fits and not complete else ""
    summary = (
        f"{audience} {channel} {kind}{' draft' if not build else ''}: {size}{'/' + str(limit) if limit else ''} {unit}{cut}, "
        f"{len(cited)} of {len(fd.have)} findings, {done}/{len(checks)} checks pass"
        + (f"; fail {', '.join(failed[:3])}{' +' + str(len(failed) - 3) if len(failed) > 3 else ''}" if failed else "")
        + ("; needs approval" if public else "")
    )
    shown_text = text
    if len(text) > TEXT_SHOWN:
        at = text.rfind(" ", 0, TEXT_SHOWN)
        shown_text = text[: at if at > TEXT_SHOWN // 2 else TEXT_SHOWN].rstrip() + " ..."
        read = "the checks read all of it" if sentence_cap is None else "the checks read it as the warnings below say"
        warnings.insert(0, f"text shown cut to its first {len(shown_text) - 4:,} of {len(text):,} characters ({read})"
                        + (": lower top_k or use a shorter channel" if build else ""))
    return ok(
        snippet(summary, 160),
        text=shown_text,
        short=short,
        chars=size if unit == "chars" else len(text),
        words=size if unit == "words" else None,
        limit=limit,
        unit=unit if limit else None,
        fits=fits,
        complete=complete,
        dropped=dropped_out or None,
        segments=segments,
        grade=grade,
        checks=checks,
        citations=shown,
        more=(more if build else extra) or None,
        requires_approval=public,
        code=code_used,
        used=used,
        backend={"embed": audit["embed"], "nli": audit["nli"]},
        warnings=warnings or None,
        assumptions=assumptions or None,
    )
