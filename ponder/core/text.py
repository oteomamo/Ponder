"""Text helpers (CPU string work; the similarity maths lives in sim.py and models.py)."""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Iterable

STOPWORDS = frozenset(
    """a an and are as at be been but by for from had has have he her his i if in into is it its me my no not of on
    or our she so than that the their them then there these they this to up us was we were what when where which who
    will with you your just very can do does did am im rt via amp""".split()
)

_WORD = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_SPACE = re.compile(r"\s+")
_NUMBER = re.compile(r"(?<![\w.])[-+]?\$?\d[\d,]*(?:\.\d+)?%?(?![\w])")
_NEGATION = re.compile(
    r"\b(no|not|never|none|without|isn't|aren't|wasn't|weren't|won't|don't|doesn't|didn't|can't|cannot|"
    r"hasn't|haven't|fake|false|hoax|untrue|debunked|denied|denies)\b|n't\b",
    re.I,
)


def norm(text: object) -> str:
    """Lower-case, Unicode-normalised, single-spaced text ('' for missing)."""
    if text is None:
        return ""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    return _SPACE.sub(" ", s).strip()


def strip_urls(text: str) -> str:
    return _URL.sub(" ", text)


def tokens(text: object, *, drop_stop: bool = True) -> list[str]:
    """Word tokens of normalised text, URLs removed, stopwords dropped by default."""
    words = _WORD.findall(strip_urls(norm(text)))
    return [w for w in words if not (drop_stop and w in STOPWORDS)]


def shingles(text: object, k: int = 4) -> set[str]:
    """Character k-grams of the normalised text (near-duplicate detection that survives typos)."""
    s = re.sub(r"[^a-z0-9 ]", "", strip_urls(norm(text)))
    s = _SPACE.sub(" ", s).strip()
    if len(s) <= k:
        return {s} if s else set()
    return {s[i : i + k] for i in range(len(s) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = len(a | b)
    return len(a & b) / union if union else 0.0


def numbers(text: object) -> list[str]:
    """Numeric tokens as written (amounts, percentages, counts), for spotting altered figures."""
    return [m.group(0) for m in _NUMBER.finditer("" if text is None else str(text))]


def has_negation(text: object) -> bool:
    return bool(_NEGATION.search("" if text is None else str(text)))


def approx_tokens(text: object) -> int:
    """Rough LLM token count: one token per four characters."""
    return math.ceil(len("" if text is None else str(text)) / 4)


def best_snippet(text: object, terms: Iterable[str], width: int = 200) -> str:
    """A window of `width` characters centred on the first matching query term."""
    s = _SPACE.sub(" ", "" if text is None else str(text)).strip()
    if len(s) <= width:
        return s
    low = s.lower()
    pos = min((p for p in (low.find(t.lower()) for t in terms if t) if p >= 0), default=0)
    start = max(0, min(pos - width // 3, len(s) - width))
    if start > 0:
        space = s.find(" ", start)
        start = space + 1 if 0 <= space < start + 20 else start
    cut = s[start : start + width]
    return ("…" if start > 0 else "") + cut.rstrip() + ("…" if start + width < len(s) else "")


def reading_grade(text: object) -> float:
    """Flesch-Kincaid grade level (public alerts should sit at grade 6-8)."""
    s = "" if text is None else str(text)
    sentences = max(1, len(re.findall(r"[.!?]+(?:\s|$)", s)) or 1)
    words = re.findall(r"[A-Za-z']+", s)
    if not words:
        return 0.0
    syllables = sum(max(1, len(re.findall(r"[aeiouy]+", w.lower())) - (1 if w.lower().endswith("e") and len(w) > 3 else 0)) for w in words)
    return round(0.39 * len(words) / sentences + 11.8 * syllables / len(words) - 15.59, 1)


_SPLIT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”'»)]))\s+(?=[\"“'«(\[¿¡]*[A-ZÁÉÍÓÚÑÜ0-9])")
_TAIL = re.compile(r"(?:^|\s)(?:(\S+)\s+)?([^\s.]+(?:\.[^\s.]+)*)\.$")
_TITLE_ABBR = frozenset("mr mrs ms dr st ft mt sr sra gen gov lt sgt capt prof".split())
_PLAIN_ABBR = frozenset("approx est vs inc e.g i.e u.s ee.uu av avda tel ext".split())
_NUMBER_ABBR = frozenset("no núm num".split())
_UNIT_ABBR = frozenset("apt apto ste bldg rm depto dpto unit suite".split())
_UNIT_NO = re.compile(r"^#?\s*(?:\d|[A-Z]\d?(?![\w]))")


def sentences(text: object) -> list[str]:
    """Split prose into sentences. Lines break sentences; common abbreviations and initials do not."""
    out: list[str] = []
    for line in re.split(r"\s*\n+\s*", str(text or "").strip()):
        buf = ""
        parts = [p.strip() for p in _SPLIT.split(line) if p.strip()]
        for k, part in enumerate(parts):
            buf = f"{buf} {part}" if buf else part
            tail = _TAIL.search(buf)
            if tail:
                before, word = tail.group(1) or "", tail.group(2).lower()
                street = word in ("st", "dr") and before[:1].isupper()
                plain = word in _PLAIN_ABBR
                if word in _NUMBER_ABBR:
                    plain = k + 1 < len(parts) and parts[k + 1][:1].isdigit()
                elif word in _UNIT_ABBR:
                    plain = k + 1 < len(parts) and bool(_UNIT_NO.match(parts[k + 1]))
                if plain or (word in _TITLE_ABBR and not street) or (len(word) == 1 and word.isalpha()):
                    continue
            out.append(buf)
            buf = ""
        if buf:
            out.append(buf)
    return out


_DAY_WORDS = frozenset("monday tuesday wednesday thursday friday saturday sunday today tonight tomorrow noon midnight".split())
_CLOCK = re.compile(r"(?<![\w:])(\d{1,2})(?::(\d{2}))?\s*([ap])\.?\s?m\b\.?", re.I)
_CLOCK24 = re.compile(r"(?<![\w:.])([01]?\d|2[0-3]):([0-5]\d)(?![\d:])")


def _when_words(text: object) -> tuple[list[str], str]:
    """Clock times ('6pm', '6:30am') and day words in text, plus the text with the clock times blanked."""
    s = "" if text is None else str(text)
    found = [f"{int(m.group(1))}{(':' + m.group(2)) if m.group(2) else ''}{m.group(3).lower()}m" for m in _CLOCK.finditer(s)]
    rest = _CLOCK.sub(" ", s)
    found += [f"{int(m.group(1))}:{m.group(2)}" for m in _CLOCK24.finditer(rest)]
    rest = _CLOCK24.sub(" ", rest)
    found += [w for w in _WORD.findall(norm(rest)) if w in _DAY_WORDS]
    return found, rest


def _content(text: object) -> set[str]:
    return {t for t in tokens(text, drop_stop=True) if not _NEGATION.fullmatch(t)}


def fact_diff(a: object, b: object) -> dict:
    """How two statements of a fact differ.

    shared: share of content words in common (|A & B| / the smaller set; negation words left out; 0 when
    either is empty). negation_flip: one is negated and the other is not ('is safe' vs 'is not safe').
    numbers_changed: figures, clock times and day words found in only one of them, sorted.
    same: the two are the same text once normalised.
    """
    ta, tb = _content(a), _content(b)
    shared = len(ta & tb) / min(len(ta), len(tb)) if ta and tb else 0.0
    wa, ra = _when_words(a)
    wb, rb = _when_words(b)
    fa = set(numbers(ra)) | set(wa)
    fb = set(numbers(rb)) | set(wb)
    return {
        "shared": float(shared),
        "negation_flip": has_negation(a) != has_negation(b),
        "numbers_changed": sorted(fa ^ fb),
        "same": norm(a) == norm(b),
    }


_COUNT_NOUN = (
    r"customers?|people|persons?|homes?|households?|houses?|residents?"
    r"|clientes?|personas?|casas?|hogar(?:es)?"
)
_COUNT = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d{1,3}(?:\.\d{3})+(?![\d,])|\d+(?:\.\d+)?)"
    r"(?:\s*(k|hundred|thousand|mil|million|millones|mill[oó]n)\b|\b)"
    r"\s+(?:(?!\d|percent\b|per\b|pct\b|por\b|porciento\b)\S+\s+){0,2}?(?:" + _COUNT_NOUN + r")\b",
    re.I,
)
_MULT = {"k": 1e3, "hundred": 1e2, "thousand": 1e3, "mil": 1e3, "million": 1e6, "millones": 1e6, "millon": 1e6, "millón": 1e6}

COUNT_NOUNS = (
    "customers", "customer", "people", "persons", "person", "homes", "home", "households", "household", "houses", "house",
    "residents", "resident", "clientes", "cliente", "personas", "persona", "casas", "casa", "hogares", "hogar",
)
_AFTER_NUMBER = re.compile(r"(?<=\d)(?:\s*(?:k|hundred|thousand|mil|million|millones|mill[oó]n)\b)?((?:\s+[^\s\d]+){1,3})", re.I)
_LETTERS = re.compile(r"[^\W\d_]+")


def _edits(a: str, b: str, limit: int, sub: int = 2) -> int:
    """Insertions, deletions and swaps of two neighbouring letters needed to turn a into b, a changed letter
    costing `sub`; limit + 1 as soon as it is clearly over the limit."""
    if abs(len(a) - len(b)) > limit:
        return limit + 1
    prev2: list[int] | None = None
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if a[i - 1] == b[j - 1] else sub))
            if prev2 is not None and i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                cur[j] = min(cur[j], prev2[j - 2] + 1)
        if min(cur) > limit:
            return limit + 1
        prev2, prev = prev, cur
    return prev[-1]


def count_noun(word: str) -> str | None:
    """The count noun a word stands for, or None: the noun itself, a misspelling of it (one edit for nouns of up to
    six letters, two for longer ones; a changed letter costs 1 only in nouns of six letters or more, so 'cases' is
    not 'casas' and 'holes' is not 'homes') or a shortening that keeps its first letter (a prefix of four letters or
    more, 'cust'; or all its consonants in order, 'ppl', 'hms', but not 'hrs')."""
    w = str(word).lower()
    if len(w) < 3:
        return None
    if w in COUNT_NOUNS:
        return w
    for noun in COUNT_NOUNS:
        if w[0] != noun[0]:
            continue
        limit = 1 if len(noun) <= 6 else 2
        if _edits(w, noun, limit, 1 if len(noun) >= 6 else 2) <= limit:
            return noun
        if not set(w) & set("aeiou"):
            skeleton = re.sub("[aeiou]", "", noun)
            if w in (skeleton, skeleton + "s"):
                return noun
        elif len(w) <= len(noun) - 2:
            stem = w[:-1] if w.endswith("s") else w
            if len(stem) >= 4 and noun.startswith(stem):
                return noun
    return None


_NUM_WORDS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11,
    "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80,
    "ninety": 90, "dos": 2, "tres": 3, "cuatro": 4, "cinco": 5, "seis": 6, "siete": 7, "ocho": 8, "nueve": 9, "diez": 10,
    "doce": 12, "trece": 13, "catorce": 14, "quince": 15, "veinte": 20, "treinta": 30, "cuarenta": 40, "cincuenta": 50,
    "sesenta": 60, "setenta": 70, "ochenta": 80, "noventa": 90, "cien": 100, "ciento": 100, "doscientos": 200,
    "trescientos": 300, "cuatrocientos": 400, "quinientos": 500, "seiscientos": 600, "setecientos": 700,
    "ochocientos": 800, "novecientos": 900, "doscientas": 200, "trescientas": 300, "cuatrocientas": 400, "quinientas": 500,
    "seiscientas": 600, "setecientas": 700, "ochocientas": 800, "novecientas": 900, "dieciseis": 16, "dieciséis": 16,
    "diecisiete": 17, "dieciocho": 18, "diecinueve": 19, "veintidos": 22, "veintidós": 22, "veintitres": 23, "veintitrés": 23,
    "veinticuatro": 24, "veinticinco": 25, "veintiseis": 26, "veintiséis": 26, "veintisiete": 27, "veintiocho": 28, "veintinueve": 29,
}
_NUM_SCALES = {"hundred": 100, "thousand": 1_000, "million": 1_000_000, "mil": 1_000, "millón": 1_000_000, "millon": 1_000_000, "millones": 1_000_000}
_NUM_WORD = "(?:" + "|".join(sorted(map(re.escape, [*_NUM_WORDS, *_NUM_SCALES]), key=len, reverse=True)) + ")"
_NUM_RUN = re.compile(
    rf"\b(?:an?\s+(?=(?:hundred|thousand|million)\b))?{_NUM_WORD}(?:(?:\s+|-)(?:(?:and|y)\s+)?{_NUM_WORD})*\b", re.I
)
_VAGUE = (
    (re.compile(r"\b(?:tens|decenas)\s+(?:of|de)\s+(?:thousands|miles)\b", re.I), "20000"),
    (re.compile(r"\b(?:hundreds|cientos|centenares)\s+(?:of|de)\s+(?:thousands|miles)\b", re.I), "200000"),
    (re.compile(r"\b(?:millions|millones)(?=\s+(?:of|de)\b)", re.I), "2000000"),
    (re.compile(r"\b(?:thousands|miles)(?=\s+(?:of|de)\b)", re.I), "2000"),
    (re.compile(r"\b(?:hundreds|cientos|centenares)(?=\s+(?:of|de)\b)", re.I), "200"),
    (re.compile(r"\b(?:dozens|docenas)(?=\s+(?:of|de)\b)", re.I), "24"),
)
_GLUED = re.compile(r"(?<![^\W_])(\d(?:[\d,.]*\d)?)(?=[^\W\d_])(?!(?:st|nd|rd|th|k|m|am|pm)\b)")
_PLUS = re.compile(r"(?:(?<=\d)|(?<=\d[kK]))\s*(?:\+|-\s*plus\b|\s+plus\b)", re.I)


def _spelt(match: re.Match[str]) -> str:
    words = re.split(r"[\s-]+", match.group(0).lower())
    if words[0] in _NUM_SCALES and re.search(r"[\d.,]\s?$", match.string[: match.start()]):
        return match.group(0)
    total = current = 0
    for word in words:
        if word in _NUM_WORDS:
            current += _NUM_WORDS[word]
        elif word == "hundred":
            current = max(current, 1) * 100
        elif word in _NUM_SCALES:
            total, current = total + max(current, 1) * _NUM_SCALES[word], 0
    value = total + current
    return str(value) if value else match.group(0)


def count_text(text: object) -> str:
    """text with spelt-out, vague, glued and 'plus' numbers rewritten as plain digits ('five thousand people' ->
    '5000 people', 'thousands of homes' -> '2000 of homes', '5,000ppl' -> '5,000 ppl', '16,100+ customers' -> '16,100 customers')."""
    s = "" if text is None else str(text)
    for rx, value in _VAGUE:
        s = rx.sub(value, s)
    s = _NUM_RUN.sub(_spelt, s)
    return _PLUS.sub("", _GLUED.sub(r"\1 ", s))


def _plain_count(s: str) -> int | None:
    best: float | None = None
    for m in _COUNT.finditer(s):
        raw = m.group(1)
        if "," in raw:
            value = float(raw.replace(",", ""))
        elif re.fullmatch(r"\d{1,3}(?:\.\d{3})+", raw) and not m.group(2):
            value = float(raw.replace(".", ""))
        else:
            value = float(raw)
        value *= _MULT.get((m.group(2) or "").lower(), 1.0)
        if best is None or value > best:
            best = value
    return None if best is None else int(round(best))


def claim_count(text: object) -> int | None:
    """The largest number attached to a count noun (customers, people, homes, households, residents, clientes,
    personas, casas, hogares; up to two words between), or None.

    '16,100 customers' -> 16100, '7.7k customers' -> 7700, '2 thousand homes' -> 2000, '5 hundred homes' -> 500,
    'five thousand people' -> 5000, 'thousands of customers' -> 2000 (the least value), '5,000ppl' -> 5000,
    '16,100+ customers' -> 16100, '6,900 peoplle' -> 6900; 'wire down on 5th St' -> None.
    """
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return None
    s = count_text(text)
    if not any(ch.isdigit() for ch in s):
        return None
    spans: list[tuple[int, int, str]] = []
    for m in _AFTER_NUMBER.finditer(s):
        start = m.start(1)
        for w in _LETTERS.finditer(m.group(1)):
            noun = count_noun(w.group(0))
            if noun is not None:
                if noun != w.group(0).lower():
                    spans.append((start + w.start(), start + w.end(), noun))
                break
    if not spans:
        return _plain_count(s)
    fixed, end = [], 0
    for a, b, noun in sorted(set(spans)):
        if a < end:
            continue
        fixed += [s[end:a], noun]
        end = b
    return _plain_count("".join(fixed) + s[end:])


def states_count(text: object) -> bool:
    """Whether a text states a number of customers, people or homes: claim_count reads one, or a count noun
    (spelt right or not) comes within three words after a number ('100 percent of customers' counts here,
    so a claim about a share is still flagged as carrying an unchecked number)."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return False
    s = count_text(text)
    if not any(ch.isdigit() for ch in s):
        return False
    if claim_count(s) is not None:
        return True
    return any(count_noun(w.group(0)) for m in _AFTER_NUMBER.finditer(s) for w in _LETTERS.finditer(m.group(1)))


_SCOPE = re.compile(
    r"\b(?i:whole|entire|all\s+of|todo|toda)\s+(?:(?i:the|el|la)\s+)?"
    r"(?:[A-Z][\w'-]*(?!(?:\s+[A-Z][\w'-]*)?\s+(?i:st|street|ave|avenue|rd|road|blvd|dr|drive|ln|lane|ct|way|calle)\b)"
    r"|(?i:grid|city|county|town|island|system"
    r"|network|state|region|coast|area|district|red|ciudad|condado|pueblo|isla|sistema|region|zona))\b"
    r"|(?i:\bevery\s+(?:single\s+)?(?:pole|line|wire|transformer|substation|feeder|home|house|customer|tree)s?\b"
    r"|\ball\s+(?:the\s+)?(?:poles|lines|wires|transformers|substations|feeders)\b"
    r"|\btod[oa]s\s+(?:l[oa]s\s+)?(?:postes|lineas|cables|transformadores|subestaciones)\b"
    r"|\b(?:grid|system|network|red|sistema)\s+(?:is\s+|has\s+been\s+|was\s+|esta\s+|fue\s+)?(?:totally\s+|completely\s+)?"
    r"(?:destroyed|gone|wiped\s+out|collapsed|down|destruid[oa]|colapsad[oa])\b"
    r"|\b(?:will\s+be|for|take|takes|taking|last|lasting|be\s+out|out\s+for|por|durante|tardar[aá]n?)\s+(?:\w+\s+){0,2}?"
    r"(?:weeks|months|semanas|meses)\b|\bit\s+will\s+be\s+weeks\b)"
)
_LOCAL = re.compile(r"(?i:whole|entire|todo|toda)\s+(?:the\s+|el\s+|la\s+)?(?i:block|street|road|building|house|cuadra|calle|edificio|casa)\b")


def states_scope(text: object) -> bool:
    """Whether a text claims an extent no single local report can confirm: the whole (or ENTIRE, all of, todo) of
    a named area or a system, every pole / line / transformer, the grid destroyed, or an outage of weeks."""
    if text is None or (isinstance(text, float) and math.isnan(text)):
        return False
    s = str(text)
    return bool(_SCOPE.search(_LOCAL.sub(" ", s)))


ID_TOKEN = re.compile(r"\b[A-Z]{1,6}(?:-[A-Z]{0,3})?\d+[A-Za-z0-9-]*\b")
CODE_TOKEN = re.compile(r"\b[A-Z]{2,}-[A-Z0-9]+(?:-[A-Z0-9]+)*\b")


def id_tokens(text: object) -> list[str]:
    """Ids and codes named in text (ID_TOKEN or CODE_TOKEN, case-sensitive), unique, in reading order.
    A match lying inside a longer one ('CD-12' inside 'AB-CD-12') is not listed separately."""
    s = "" if text is None else str(text)
    spans = sorted(
        ((m.start(), m.end(), m.group(0)) for rx in (ID_TOKEN, CODE_TOKEN) for m in rx.finditer(s)),
        key=lambda t: (t[0], -t[1]),
    )
    out: list[str] = []
    end = -1
    for start, stop, tok in spans:
        if start < end:
            continue
        end = stop
        if tok not in out:
            out.append(tok)
    return out
