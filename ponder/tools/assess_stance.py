"""assess_stance: does each piece of text evidence support or refute each claim (local NLI model on the GPU)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import (
    ToolFail,
    arrival_seconds,
    cut_as_of,
    device,
    ensure_id,
    fit_summary,
    get_store,
    models,
    ok,
    packs,
    parse_time,
    resolve,
    roles,
    save,
    schema,
    sig,
    sim,
    snippet,
    texts,
    tool,
)
from ..core import registry, safety
from ..core import text as coretext
from ..core.evidence import claim_fingerprint, merge_evidence
from ..core.lexicon import _norm as _plain
from ..core.lexicon import languages, lexicon_for, lexicon_name, read_sides
from ..core.store import handle_name

COLUMNS = (
    "claim_id", "source", "source_type", "stance", "lr", "confidence", "time", "origin", "note", "evidence_id", "relevance",
    "claim_fp", "known_at", "valid_from", "valid_until", "gate", "model_stance", "span",
)
STANCES = np.array(schema.STANCES, dtype=object)
OVERSAMPLE = 10
MAX_UNITS = 8
REVERSE_CONTRA = 0.9
CLAIM_TEXT = 60
_MULTILINGUAL = ("multilingual", "xnli", "mdeberta", "xlm", "mt5", "labse", "-m3", "minilmv2-l12-mnli-xnli")

_CODE = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2,6})[-_]?(\d[\d-]*\d|\d)(?![A-Za-z0-9])")
_DASHED = re.compile(r"\b([A-Za-z]{1,6})-([A-Za-z]{0,3}\d+\w*)\b")
_ZONE = re.compile(r"\b(?i:zone|district|sector|ward)\s+((?:[A-Za-z]{1,6}-)?[A-Za-z]{0,3}\d[\w-]*|[A-Z]{1,3}\b)")
_ROAD = re.compile(r"\b(?:(?i:highway|hwy|route|county\s+road|state\s+road)|Road|ROAD|US|SR)[\s-]*(\d{1,4}[A-Za-z]?)\b")
_FACILITY_WORDS = (
    "School", "Elementary", "Academy", "College", "University", "Church", "Center", "Centre", "Shelter", "Hospital", "Clinic",
    "Library", "Arena", "Park", "Station", "Plant", "Hall",
)
_FACILITY = re.compile(
    r"\b((?:[A-Z][\w'.-]*\s+){1,4})(" + "|".join(w for s in _FACILITY_WORDS for w in (s, s.upper())) + r")\b"
)
_SUFFIX = "st|street|ave|avenue|rd|road|dr|drive|blvd|boulevard|ln|lane|hwy|highway|pkwy|parkway|ter|terrace|cir|ct"
_SUFFIX_CAP = "court|way|pl|place|trl|trail|loop|row|sq|square|cres|crescent"
_STREET = re.compile(rf"\b([a-z]{{3,}})\s+(?:{_SUFFIX})\b|\b(?:calle|avenida|carretera|paseo|camino)\s+([a-z]{{3,}})\b")
_STREET_CAP = re.compile(rf"\b([A-Z][a-z]{{2,}}|[A-Z]{{3,}})\s+(?i:{_SUFFIX_CAP})\b")
_ADDRESS = re.compile(rf"\b\d{{1,5}}\s+([a-z]{{3,}})\s+(?:{_SUFFIX}|{_SUFFIX_CAP})\b")
_NOT_A_STREET = frozenset(
    "the this that our your their his her its whole entire every each same next side dirt back one across down off and dead "
    "cross access service county state toll private which what any some another other only long best half right first "
    "near from with into onto over under along behind beside past toward towards around about between corner "
    "esta nuestra una las los del por para con que sin entre hacia".split()
)
_SCOPE_WIDE = re.compile(r"\b(?:all of|all the|whole|entire|every|everyone|everywhere|citywide|city-wide|countywide|county-wide|todo|toda|todos|todas)\b", re.I)
_SCOPE_NARROW = re.compile(r"\b(?:only|solo|solamente|únicamente|unicamente|limited to|not the whole|not the entire|not all|no toda|no todo)\b", re.I)
_CLEARED = re.compile(r"\b(?:lifted|all clear|cleared|intact|restored|reopened|rescinded|cancel+ed|levantad[oa]|cancelad[oa]|falso|falsa|nunca)\b", re.I)
_ASKING = frozenset(
    "is are am does do did can could will would should has have was were what where when why how who which anyone anybody "
    "es esta está hay hubo donde dónde cuando cuándo que qué como cómo alguien quien quién".split()
)
_NEGATED = re.compile(r"\b(?:no|not|never|none|nothing|nobody|isn't|aren't|wasn't|weren't|hasn't|haven't|doesn't|don't|didn't|won't|cannot|can't|ningún|ninguna|ningun)\b|n't\b", re.I)
_HEARSAY = re.compile(
    r"\b(?:rumou?rs?|rumou?red|hoax(?:es)?|misinformation|disinformation|unconfirmed|unverified|alleg(?:ed|edly|es|ing|ations?)|"
    r"circulating|going around|claims? that|(?:is|are|was|were)\s+(?:false|fake|untrue|not\s+true)|"
    r"(?:posts?|messages?|videos?|social media|online|people|residents|some(?:one|body)?|they|users|accounts?)\s+"
    r"(?:are\s+|have\s+been\s+|has\s+been\s+)?(?:say(?:s|ing)?|said|claim(?:s|ed|ing)?|shar(?:e|es|ed|ing)|post(?:s|ed|ing)?))\b",
    re.I,
)
_REQUEST = re.compile(r"(?:can|could|will|would)\s+(?:some1|someone|somebody|anyone|anybody|you|u|y'?all)\s+(?:please\s+)?(?:tell|let|inform|call|send|get|fix|check|help|come)\b")
_LOCALITY = re.compile(r"\b(?:in|at|near|across|throughout|around|of|including)\s+([A-Z][\w'-]*(?:\s+[A-Z][\w'-]*){0,3})")
_ORG_WORDS = frozenset("power utilities utility electric energy company co inc department dept office oem authority services service sheriff ceo".split())
_OFFICE_WORDS = frozenset("department dept office ministry bureau board division agency secretary director chief head minister commissioner".split())
_SPOT_WORDS = frozenset(_SUFFIX.split("|")) | frozenset(_SUFFIX_CAP.split("|")) | frozenset(w.lower() for w in _FACILITY_WORDS)
_NOT_PLACE = frozenset(
    "the this that these those our your their a an i my we us it all any some "
    "january february march april may june july august september october november december "
    "monday tuesday wednesday thursday friday saturday sunday today tonight tomorrow am pm "
    "zone district sector ward north south east west".split()
) | frozenset(_SUFFIX.split("|")) | frozenset(_SUFFIX_CAP.split("|")) | frozenset(w.lower() for w in _FACILITY_WORDS)
_POINT_KINDS = ("street", "facility", "road")

_ALERT = r"(?:evacuation|evac|flood|storm|hurricane|tornado|fire|boil(?:\s+water)?|curfew|tsunami|wind|heat|weather)\s+(?:\w+\s+)?"
_STATE_FAMILIES: tuple[tuple[tuple[str, re.Pattern[str]], ...], ...] = tuple(
    tuple((state, re.compile(rf"\b(?:{pattern})\b", re.I)) for state, pattern in family)
    for family in (
        (("", r"no\s+(?:evacuation\s+)?orders?|not\s+(?:an?\s+)?(?:evacuation\s+)?order"), ("order", _ALERT + r"orders?|mandatory\s+evacuation"),
         ("warning", _ALERT + r"warnings?"), ("watch", _ALERT + r"watch(?:es)?"), ("advisory", _ALERT + r"advisor(?:y|ies)|voluntary\s+evacuation")),
        (("space", r"not\s+(?:yet\s+)?full"), ("full", r"full|at\s+capacity|no\s+(?:more\s+)?(?:space|room|beds?|vacanc\w*)|not\s+accepting"),
         ("space", r"space|vacanc\w*|available|accepting")),
        (("open", r"not\s+(?:been\s+)?closed"), ("closed", r"not\s+(?:been\s+)?(?:re)?open(?:ed)?|closed|closures?|blocked|impassable"),
         ("open", r"(?:re)?open(?:ed)?|passable")),
    )
)
_ENDED = re.compile(r"\b(?:lifted|reduced|downgraded|rescinded|cancel+ed|ended|expired|withdrawn|revoked|no\s+longer)\b", re.I)
_NOT_ENDED = re.compile(
    r"(?:\b(?:not|never|nor|yet|will|would|may|might|could|should|can|cannot|must|to|until|unless|before|when|once|if)\b|n't\b)"
    r"(?:\s+\w+){0,2}\s*$",
    re.I,
)
_ALERT_RANK = {"order": 0, "warning": 1, "watch": 2, "advisory": 3}
_NARROWED = re.compile(r"(?:\b(?:not|no|never|without)\b|n't\b)[^.;,!?]{0,40}?\b(?:with|by|from)\s+((?:[\w'-]+\s*){1,3})", re.I)
_ADVICE = re.compile(
    r"[,.;!]+\s*(?:so\s+|and\s+)?(?:please\s+|pls\s+)?(?:do\s+not|don'?t|never|stay|avoid|keep|boil|check|share|call|be\s+careful|"
    r"watch\s+out|beware|make\s+sure|stop|go|get\s+out|evacuate)\b.*$",
    re.I | re.S,
)
_WORDS = re.compile(r"[A-Za-z][A-Za-z']*")


def _key(value: Any) -> str:
    """An id as a comparable string ('' for missing): 12 and 12.0 are the same id."""
    if value is None or value is pd.NA:
        return ""
    if isinstance(value, float):
        if np.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
    return str(value).strip()


def _named(text: str) -> dict[str, set[str]]:
    """Specific things a text names, by kind: asset codes, dashed ids, zones, numbered roads, facilities, streets.

    'Power out on FDR01-03 near Elm St' -> {'FDR': {'01-03'}, 'street': {'elm'}};
    'Evacuation ORDER for zone PIN-E102' -> {'pin': {'e102'}, 'zone': {'pin-e102'}}.
    """
    out: dict[str, set[str]] = {}
    for kind, number in _CODE.findall(text):
        out.setdefault(kind.upper(), set()).add(number.strip("-"))
    for prefix, rest in _DASHED.findall(text):
        out.setdefault(prefix.lower(), set()).add(rest.lower())
    for code in _ZONE.findall(text):
        out.setdefault("zone", set()).add(code.lower())
    for number in _ROAD.findall(text):
        out.setdefault("road", set()).add(number.lower())
    for words, kind in _FACILITY.findall(text):
        name = [w.lower() for w in words.split()]
        while name and name[0] in coretext.STOPWORDS:
            name.pop(0)
        if name:
            out.setdefault("facility", set()).add(" ".join(name + [kind.lower()]))
    low = text.lower()
    streets = [before or after for before, after in _STREET.findall(low)]
    streets += [name.lower() for name in _STREET_CAP.findall(text)]
    streets = [s for s in streets if s not in _NOT_A_STREET] + _ADDRESS.findall(low)
    if streets:
        out.setdefault("street", set()).update(streets)
    for match in _LOCALITY.finditer(text):
        words = _place_words(text, match.start(), match.group(1))
        if words:
            out.setdefault("locality", set()).update(words)
    return out


def _place_words(text: str, start: int, name: str) -> set[str]:
    """The words of a capitalised name read as a town or neighbourhood, or none when it names an organisation ('of
    Sunshine Power'), a street or facility (read by _named itself) or an office ('Department of Health')."""
    words = [w.lower() for w in name.split()]
    if not words or words[-1].strip("'") in _ORG_WORDS or words[-1] in _SPOT_WORDS:
        return set()
    before = text[:start].split()
    if before and before[-1].lower().strip(".,:;") in _OFFICE_WORDS:
        return set()
    return {w for w in words if w not in _NOT_PLACE and len(w) >= 2}


_TITLE_RUN = re.compile(r"\b([A-Z][a-z][\w'-]*(?:\s+[A-Z][a-z][\w'-]*){0,2})\s+([a-z][\w'-]*)")
_PROPER = re.compile(r"[A-Z][a-z][\w'-]*(?:\s+(?:de\s+|del\s+|la\s+|las\s+|los\s+)?[A-Z][a-z][\w'-]*)*")


@lru_cache(maxsize=16384)
def _title_runs(text: str) -> tuple[tuple[int, str, str], ...]:
    """(start, capitalised name, the lowercase word after it) for each capitalised name a lowercase word follows."""
    return tuple((m.start(), m.group(1), m.group(2).lower()) for m in _TITLE_RUN.finditer(text))


@lru_cache(maxsize=16384)
def _word_set(text: str) -> frozenset[str]:
    return frozenset(w.lower() for w in _WORDS.findall(text))


def _modifier_places(text: str, other: str, other_places: set[str], common: frozenset[str]) -> set[str]:
    """Town or neighbourhood words a text names in front of what the other text speaks of, with no preposition:
    'Northgate tap water is safe' against 'the tap water in Southgate is poisoned' -> {'northgate'}.

    The name must stand right before a word of the other text ('tap'), and each of its words must be no word the
    lexicon packs know, no word of the other text (unless it is a place there too) and no -ed / -ing form: so 'Tap
    water', 'Boil water' or 'Contaminated water' name no place. A word read here only adds a place; the gate it
    feeds holds a pair back, it never lets one through.
    """
    out: set[str] = set()
    other_words = _word_set(other)
    for start, name, after in _title_runs(text):
        if after in coretext.STOPWORDS or after not in other_words:
            continue
        for w in _place_words(text, start, name):
            if len(w) >= 3 and w not in coretext.STOPWORDS and w not in common and not w.endswith(("ed", "ing")) and (w not in other_words or w in other_places):
                out.add(w)
    return out


def _proper_words(text: str) -> set[str]:
    """Words of the capitalised names a text uses (lower case), leaving out a lone capitalised word that opens a
    sentence ('Crews are responding'): 'pressure zone N2 only (Riverside Heights, Old Mill, Las Palmas)' ->
    {'riverside', 'heights', 'old', 'mill', 'las', 'palmas'}. Read from an issuer's statements: places it speaks of."""
    out: set[str] = set()
    for sentence in coretext.sentences(text):
        for m in _PROPER.finditer(sentence):
            words = m.group(0).split()
            if m.start() == len(sentence) - len(sentence.lstrip(" \"'(“«¿¡")) and len(words) == 1:
                continue
            if words[-1].lower().strip("'") in _ORG_WORDS or words[-1].lower() in _SPOT_WORDS:
                continue
            out.update(w.lower() for w in words if w.lower() not in _NOT_PLACE and w.lower() not in coretext.STOPWORDS and len(w) >= 2)
    return out


@lru_cache(maxsize=4096)
def _letters(value: str) -> str:
    return re.sub(r"[^a-z]", "", _plain(value))


_PARTS = re.compile(
    r"\b(?:zones?|zonas?|districts?|distritos?|sectors?|sector(?:es)?|wards?|neighbou?rhoods?|barrios?|colonias?|areas?|subdivisions?|dmas?)\b",
    re.I,
)


def _authoritative() -> frozenset[str]:
    """Source types the priors pack calls authoritative (official, crew, lab, ...): only their statements speak for
    the issuer's whole area."""
    try:
        types = packs.merged("priors")[0].get("source_types") or {}
    except ToolFail:
        return frozenset({"official"})
    return frozenset(str(k).lower() for k, v in types.items() if isinstance(v, dict) and v.get("authoritative")) or frozenset({"official"})


def _issuer_places(edf: pd.DataFrame, e_text: list[str], source: list[str]) -> Any:
    """A lookup: issuer -> the place words its own statements name as parts of its area: the area column, the
    places _named reads ('in Old Mill', 'all of Alder Grove') and the capitalised names of sentences that list
    zones or neighbourhoods; never an organisation ('Brightwater Utilities'). Built on first use per issuer, so a
    table of social posts costs nothing."""
    by_issuer: dict[str, list[int]] = {}
    for i, s in enumerate(source):
        if s:
            by_issuer.setdefault(_letters(s), []).append(i)
    areas: list[str] | None = None
    cache: dict[str, set[str]] = {}

    def places(src: str) -> set[str]:
        nonlocal areas
        key = _letters(src)
        if key not in cache:
            if areas is None:
                areas = [a for _, a, _ in registry.scopes(edf)]
            out: set[str] = set()
            for i in by_issuer.get(key, []):
                out |= _named(e_text[i]).get("locality", set())
                for sentence in coretext.sentences(e_text[i]):
                    if _PARTS.search(sentence):
                        out |= _proper_words(sentence)
                out.update(w for w in areas[i].split() if w not in _NOT_PLACE and w not in coretext.STOPWORDS and len(w) >= 2)
            cache[key] = out
        return cache[key]

    return places


def _covers(claim: dict[str, set[str]], evidence: dict[str, set[str]], src: str, issuer_places: Any) -> bool:
    """A statement about its issuer's whole area reaches a claim about a place in it: the evidence names
    only the issuer's own place ('Rio Claro tap water' from RIOCLARO-AGUA), the claim names a town or neighbourhood
    that the same issuer's statements name ('Old Mill', listed in its boil-water notice), and no street, asset, zone
    or facility of the two differs. Without that link the two stay different places: nothing tells a neighbourhood
    of the city from another town (Brightwater against Rio Claro)."""
    mine, theirs = claim.get("locality"), evidence.get("locality")
    if not mine or not theirs or not src:
        return False
    key = _letters(src)
    if not key or not all(len(w) >= 3 and w in key for w in theirs):
        return False
    rest_c = {k: v for k, v in claim.items() if k != "locality"}
    rest_e = {k: v for k, v in evidence.items() if k != "locality"}
    if rest_c and rest_e and _elsewhere(rest_c, rest_e):
        return False
    return mine <= issuer_places(src)


def _tokens(named: dict[str, set[str]], kinds: Any = None) -> set[str]:
    """Every name a text names (of the given kinds), and each word of it."""
    out: set[str] = set()
    for kind, names in named.items():
        if kinds is None or kind in kinds:
            for name in names:
                out.add(name)
                out.update(w for w in re.split(r"[\s/-]+", name) if len(w) >= 2)
    return out


def _elsewhere(claim: dict[str, set[str]], evidence: dict[str, set[str]]) -> bool:
    """True when the two texts name different places.

    Both name things of one kind and share none (FDR02-07 against FDR01-03, Oak St against Elm St, Rio Claro against
    Brightwater), or each names a different street, road or facility of another kind and no word of the two is shared
    (Lincoln Elementary against 88 Birch Road, Shore Road against Route 4). An area and a spot in it (a zone and a
    street) are never compared.
    """
    if any(kind in evidence and names.isdisjoint(evidence[kind]) for kind, names in claim.items()):
        return True
    c_kinds, e_kinds = {k for k in _POINT_KINDS if k in claim}, {k for k in _POINT_KINDS if k in evidence}
    return bool(c_kinds and e_kinds and not (c_kinds & e_kinds)) and _tokens(claim, _POINT_KINDS).isdisjoint(_tokens(evidence, _POINT_KINDS))


def _shares_nothing(claim: dict[str, set[str]], evidence: dict[str, set[str]]) -> bool:
    """Both texts name specific things (of any kind) and not one name or name word is common to them."""
    return bool(claim and evidence) and _tokens(claim).isdisjoint(_tokens(evidence))


def _names_all(claim: dict[str, set[str]], evidence: dict[str, set[str]]) -> bool:
    """The evidence names every specific thing the claim names, kind by kind ('Highway 9' and 'Highway 9').

    Towns count only when the claim names nothing more specific. False when the claim names nothing: then the
    two texts cannot be shown to speak of one thing ('Mill Creek Road is open' against 'Highway 9 is closed near
    Mill Creek' shares a word, not a road).
    """
    kinds = [k for k in claim if k != "locality"] or [k for k in claim]
    return bool(kinds) and all(k in evidence and not claim[k].isdisjoint(evidence[k]) for k in kinds)


def _states(text: str) -> dict[int, set[str]]:
    """The exclusive states a text names, per family index: {0: {'warning'}} for 'under an evacuation WARNING only'."""
    out: dict[int, set[str]] = {}
    for f, family in enumerate(_STATE_FAMILIES):
        rest = text
        for state, rx in family:
            if rx.search(rest):
                if state:
                    out.setdefault(f, set()).add(state)
                rest = rx.sub(" ", rest)
    return out


def _ends(text: str) -> bool:
    """The text says something ended ('the order is lifted', 'reduced to a warning'), not that it has not or will."""
    return any(not _NOT_ENDED.search(text[: m.start()]) for m in _ENDED.finditer(text))


def _other_state(claim: str, unit: str) -> str | None:
    """Whether a supporting text names a state the claim's state excludes, and how sure that is.

    'shelter is FULL' against 'shelter has space', or 'evacuation WARNING only' against 'evacuation order': the text
    names another state of one family and not the claim's ('sure'). 'The ORDER ... is reduced to a WARNING' names
    the claim's state in a sentence that says it ended ('sure'; 'has not been lifted' and 'will be lifted' do not
    end it). A text naming both states otherwise needs a second reading ('both'). None when no family applies.
    """
    c_state, u_state = _states(claim), _states(unit)
    ending = not _ends(claim)
    verdict = None
    for f, mine in c_state.items():
        theirs = u_state.get(f, set())
        if len(mine) != 1 or not theirs:
            continue
        if not (theirs & mine):
            return "sure"
        if ending and any(_ends(s) and mine & _states(s).get(f, set()) for s in re.split(r"[.;!?]+", unit)):
            return "sure"
        if theirs - mine:
            verdict = "both"
    return verdict


def _about(claim: str, unit: str, names: Any = _named) -> str:
    """The unit without its sentences about another place than the claim's (the unit itself when none is left)."""
    parts = coretext.sentences(unit)
    mine = names(claim)
    if len(parts) < 2 or not mine:
        return unit
    keep = [s for s in parts if not (names(s) and _elsewhere(mine, names(s)))]
    return " ".join(keep) if keep and len(keep) < len(parts) else unit


_UNSAYS = re.compile(r"\b(?:false|fake|untrue|incorrect|wrong|myth|debunk\w*|rumou?r\w*|hoax\w*|scam\w*)\b", re.I)


def _plainly(text: str, family: int) -> set[str] | None:
    """The states of one family a text asserts plainly (no negation, ending, all-clear or debunk word outside the
    state phrases themselves), or None when it does not: 'shelter has no space left' asserts {'full'}."""
    rest, out = text, set()
    for state, rx in _STATE_FAMILIES[family]:
        if rx.search(rest):
            if not state:
                return None
            out.add(state)
            rest = rx.sub(" ", rest)
    if not out or _NEGATED.search(rest) or _ends(rest) or _CLEARED.search(rest) or _UNSAYS.search(rest) or _HEARSAY.search(rest):
        return None
    return out


def _same_state(claim: str, unit: str) -> bool:
    """Claim and text plainly assert the one same state: 'the shelter is full' and 'the shelter has no space left'.

    The model reading such a pair as a contradiction (a detail one text lacks) is no refutation. The unit is read
    without its sentences about other places ('..., go to the Civic Center shelter, which still has space').
    """
    unit = _about(claim, unit)
    for f in range(len(_STATE_FAMILIES)):
        mine = _plainly(claim, f)
        if mine is not None and len(mine) == 1 and _plainly(unit, f) == mine:
            return True
    return False


def _ended_and_after(claim: str, unit: str) -> bool:
    """The claim says a state ended and the text names only what may follow it, so they agree.

    'The evacuation order has been lifted' against 'zone X is under an evacuation WARNING only': a lower alert, the
    other state of a two-state family ('the closure has ended' against 'the road is open'). Never when the text
    names the ended state itself or a more severe alert ('the WARNING is lifted' against 'evacuation ORDER: leave
    now' is a false all-clear and stays refuted).
    """
    if not _ends(claim):
        return False
    c_state, u_state = _states(claim), _states(unit)
    for f, mine in c_state.items():
        theirs = u_state.get(f, set())
        if len(mine) != 1 or not theirs or theirs & mine:
            continue
        if f == 0:
            (gone,) = mine
            if all(_ALERT_RANK.get(s, -1) > _ALERT_RANK.get(gone, 9) for s in theirs):
                return True
        else:
            return True
    return False


def _narrowed(unit: str, claim: str) -> bool:
    """A denial limited to something the claim does not name: 'not contaminated with lead' against a sewage claim."""
    claim_words = {w.lower() for w in _WORDS.findall(claim)}
    for match in _NARROWED.finditer(unit):
        words = [w.lower() for w in _WORDS.findall(match.group(1)) if w.lower() not in coretext.STOPWORDS and len(w) >= 3]
        if words and not any(w in claim_words or w.rstrip("s") in claim_words for w in words[:2]):
            return True
    return False


@lru_cache(maxsize=8192)
def _units(text: str) -> tuple[tuple[int, int, str], ...]:
    """The sentences of a text of two or more, judged on their own: (number, of how many, sentence), 3+ words each."""
    parts = coretext.sentences(text)
    if len(parts) < 2:
        return ()
    return tuple((k + 1, len(parts), s) for k, s in enumerate(parts) if len(s.split()) >= 3)[:MAX_UNITS]


def _core(claim: str) -> str | None:
    """The claim without trailing advice ('Sewage got into the water, do not drink it' -> 'Sewage got into the water')."""
    core = _ADVICE.sub("", claim).strip()
    return core if core != claim.strip() and len(core.split()) >= 3 else None


_REPORTED = re.compile(r"\b(?:(say|says|said|saying|claim|claims|claimed|claiming|heard|hearing)|(told|tells|telling))\b[\s:,-]*", re.I)
_THAT = re.compile(r"^(?:[\w']+\s+){0,4}?that\s+", re.I)
_PERSON = re.compile(r"^(?:me|us|him|her|them|you|u|my|our|his|their|your|everyone|everybody|people|to)\b", re.I)
_TURN = re.compile(r"\s*[,–—-]+\s*(?=(?:that|thats|that's|this|which|but|it|its|it's|not|lol|jk|smh)\b)", re.I)
_DEBUNK = re.compile(r"\b(?:lies?|lying|liars?|lied|nonsense|bs|bull\w*|baloney|made up|mentira\w*)\b", re.I)


def _reported(claim: str) -> str | None:
    """What a hearsay claim reports, after its last reporting verb ('My cousin works for the city and says chemicals
    got into the water. DO NOT DRINK' -> 'chemicals got into the water'), or None."""
    text = _core(claim) or claim
    m = None
    for m in _REPORTED.finditer(text):
        pass
    if m is None:
        return None
    rest = text[m.end():]
    that = _THAT.match(rest)
    if that:
        rest = rest[that.end():]
    elif m.group(2) or _PERSON.match(rest):
        return None
    clause = re.split(r"[.!?;]", rest, maxsplit=1)[0]
    said = _TURN.split(clause, maxsplit=1)[0]
    around = text[: m.start()] + " " + rest[len(said):]
    if _NEGATED.search(around) or _UNSAYS.search(around) or _DEBUNK.search(around) or _CLEARED.search(around):
        return None
    said = said.strip(" \"'“”:,-")
    return said if len(said.split()) >= 3 and said != claim.strip() else None


def _cores(claims: dict[int, str], lex_ref: Any, alternates: list[Any]) -> dict[int, list[str]]:
    """Readings of each claim judged for refutes only: without trailing advice, and what a hearsay claim reports.

    A denial of what is reported is a denial of the rumour, and the model reads it as neutral to 'X says ...'.
    The reported part is left out when the pack that reads the claim reads it the other way (it denies
    or clears what the claim asserts): it must say what the claim says, not less.
    """
    out = {ci: [c] if (c := _core(t)) else [] for ci, t in claims.items()}
    said = {ci: r for ci, t in claims.items() if (r := _reported(t))}
    books = [lex_ref] + alternates
    for b, book in enumerate(books):
        if not said:
            break
        keys = list(said)
        read = read_sides([claims[ci] for ci in keys] + [said[ci] for ci in keys], book)
        for n, ci in enumerate(keys):
            whole, part = read[n], read[len(keys) + n]
            if not whole["cues"] and b < len(books) - 1:
                continue
            turned = part["side"] == -1 or part["normal"] or any(part["cues"].get(cue) is True for cue, neg in whole["cues"].items() if not neg)
            if not turned and whole["side"] != -1:
                out[ci].append(said[ci])
            del said[ci]
    return {ci: list(dict.fromkeys(v)) for ci, v in out.items()}


def _decisive(word: str) -> bool:
    """A word that turns what a sentence asserts: a negation, an ending, an all-clear or a state ('not', 'lifted')."""
    return any(rx.fullmatch(word) for rx in (_NEGATED, _ENDED, _CLEARED)) or any(rx.fullmatch(word) for family in _STATE_FAMILIES for _, rx in family)


def _repair(text: str, lex: Any, cache: dict[str, str], every: bool = False) -> str:
    """The text as the NLI model gets it: typos the pack lists, and typos that hide a negation, an ending or a state,
    corrected word by word ('NTO' -> 'NOT', 'lfited' -> 'lifted'), case kept.

    Other corrections stay out of the model's input: a real word one letter from a pack word would change meaning
    ('unarmed' -> 'unharmed', 'persons' -> 'personas'). every=True corrects every pack word ('poisned' -> 'poisoned'):
    only for a second same-subject reading, which can let a pair through but never keeps one out.
    """
    def one(match: re.Match[str]) -> str:
        word = match.group(0)
        key = (word.lower(), every)
        if key not in cache:
            plain = _plain(word)
            fixed = lex.fix(plain)
            wanted = every or plain in lex.typo_map or _decisive(fixed)
            cache[key] = fixed if wanted and fixed != plain and " " not in fixed and fixed.isascii() else ""
        new = cache[key]
        if not new:
            return word
        return new.upper() if word.isupper() and len(word) > 1 else (new.capitalize() if word[0].isupper() else new)

    return _WORDS.sub(one, text)


def _question(text: str) -> bool:
    """A text that only asks ('is the water safe to drink in Bayside?') asserts nothing, so it never decides a stance.

    Every sentence ends with '?' and the first opens like a question (is, are, can, hay, ...). A report that states
    something and then asks ('power has been off on Tradewind St, any eta?') or a request ('can someone tell them
    there is a line down??') still asserts, and is judged.
    """
    t = str(text or "").strip()
    if "?" not in t:
        return False
    parts = [p for p in re.split(r"(?<=[.!?])\s+", t) if len(p.split()) >= 2] or [t]
    if not all(p.rstrip("\"')»”").endswith("?") for p in parts):
        return False
    lead = parts[0].lstrip("¿¡\"'(“«").lower()
    first = re.match(r"[a-záéíóúñ']+", lead)
    return bool(first) and first.group(0) in _ASKING and not _REQUEST.match(lead)


def _denial_unit(read: dict[str, Any]) -> bool:
    """A text that denies a problem, negates a cue or reports the normal state (read_sides output)."""
    return read["side"] == -1 or bool(read["normal"]) or any(read["cues"].values())


def _english_only(model_name: str) -> bool:
    """True unless the NLI model's name says it was trained on several languages."""
    return not any(tag in model_name.lower() for tag in _MULTILINGUAL)


def _members(value: Any) -> set[str]:
    """The report ids a claim was built from, whether stored as a list or as 'r1,r2'."""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return {_key(v) for v in value} - {""}
    if isinstance(value, str):
        return {part.strip() for part in value.strip("[]").replace('"', "").replace("'", "").split(",")} - {""}
    return set()


def _origins(frame: pd.DataFrame, ids: list[str], source: list[str]) -> list[str]:
    """Dependence group per evidence row: the source of the item at the root of its repost chain, else its own source.

    Chains are followed as connected components on the compute device, so a repost of a repost of X lands on X.
    An item reposting something that is not in the table is grouped under that missing id.
    """
    n = len(ids)
    own = [s or i for s, i in zip(source, ids)]
    if "repost_of" not in frame.columns:
        return own
    parents = [_key(v) for v in frame["repost_of"].tolist()]
    first: dict[str, int] = {}
    for i, key in enumerate(ids):
        first.setdefault(key, i)
    absent: dict[str, int] = {}
    child, parent = [], []
    for i, key in enumerate(parents):
        if not key:
            continue
        j = first.get(key)
        if j is None:
            j = absent.setdefault(key, n + len(absent))
        if j != i:
            child.append(i)
            parent.append(j)
    if not child:
        return own
    total = n + len(absent)
    label = device.tensor(sim.components(total, child, parent), dtype=None)
    node = torch.arange(total, device=label.device)
    is_child = torch.zeros(total, dtype=torch.bool, device=label.device)
    is_child[device.tensor(np.asarray(child, dtype=np.int64), dtype=None)] = True
    groups = int(label.max()) + 1
    none = torch.full((groups,), total, dtype=torch.long, device=label.device)
    root = none.scatter_reduce(0, label, torch.where(is_child, torch.full_like(node, total), node), reduce="amin")
    lowest = none.scatter_reduce(0, label, node, reduce="amin")
    root = torch.where(root == total, lowest, root)
    names = own + list(absent)
    return [names[int(r)] for r in device.numpy(root[label])[:n]]


def _utc(secs: np.ndarray) -> pd.Series:
    """Epoch seconds (NaN = unknown) as a UTC datetime column (NaT for unknown or open-ended)."""
    secs = np.asarray(secs, dtype=np.float64)
    micros = np.where(np.isfinite(secs), np.round(secs * 1e6), np.nan)
    return pd.Series(pd.to_datetime(micros, unit="us", utc=True))


def _empty() -> pd.DataFrame:
    frame = pd.DataFrame({c: pd.Series(dtype=object) for c in COLUMNS})
    for name in ("lr", "confidence", "relevance"):
        frame[name] = frame[name].astype(float)
    for name in ("time", "known_at", "valid_from", "valid_until"):
        frame[name] = pd.to_datetime(frame[name], utc=True)
    return frame


def _is_evidence(columns: Any) -> bool:
    """An evidence table (claim_id with stance or lr), or an empty one that can become one."""
    present = set(map(str, columns))
    return not present or ("claim_id" in present and bool(present & {"stance", "lr"}))


def _stored_columns(name: str) -> list[str] | None:
    """The columns of a stored handle from its metadata (None when there is no such handle): no rows are loaded."""
    store = get_store()
    return list(store.meta(name).get("columns") or []) if store.has(name) else None


def _lexicon(arg: Any, cdf: pd.DataFrame, edf: pd.DataFrame, warnings: list[str]) -> tuple[Any, str, str]:
    """(pack reference, recorded name, where it came from): the argument, else the claims' or the evidence's handle."""
    if arg is not None and not (isinstance(arg, str) and not arg.strip()):
        return arg, lexicon_name(arg), "argument"
    for frame, where in ((cdf, "claims"), (edf, "evidence")):
        name = frame.attrs.get("lexicon") if isinstance(getattr(frame, "attrs", None), dict) else None
        if isinstance(name, str) and name.strip() and name != "default":
            if name == "inline":
                warnings.append(f"the {where} were read with an inline lexicon that cannot be reloaded: using the default pack (pass lexicon=)")
                continue
            return name, name, where
    return None, "default", "default"


def _alternates(lex_name: str) -> list[Any]:
    """Packs that read a claim the chosen pack finds nothing in: the default under a domain pack; under the default,
    every installed domain pack (a water claim on inline data, read without lexicon=, still meets a water denial)."""
    if lex_name != "default":
        return [None]
    out: list[Any] = []
    for name in packs.available("lexicon"):
        if name == "default":
            continue
        try:
            lexicon_for(name)
        except ToolFail:
            continue
        out.append(name)
    return out


def _denies_cue(
    text_pairs: list[tuple[str, str]], same: np.ndarray, lex_ref: Any, lex_name: str, cdf: pd.DataFrame, c_text: list[str],
    claim_rows: np.ndarray, lex: Any, fix_cache: dict[Any, str],
) -> np.ndarray:
    """Pairs the same-subject gate let fall that are about one thing after all: the evidence negates a cue the claim
    asserts ('There is no chemical contamination of Rio Claro tap water' against 'my cousin says chemicals got into
    the water'), as the lexicon pack that reads the claim sees it. The cross-encoder ranks passages for a question
    and scores such a denial near 0.

    Never for a life-safety claim (a flag, a hazard or any pack's reading): it keeps the stricter gate. A claim of
    unknown life safety may pass; the judge then refutes it only by a denial, and verify_claims holds it for
    review. CPU string work on the few pairs whose evidence has a negation word.
    """
    out = np.zeros(len(text_pairs), dtype=bool)
    short = [k for k in range(len(text_pairs)) if not same[k]]
    negating: dict[str, bool] = {}
    for t in dict.fromkeys(text_pairs[k][1] for k in short):
        plain = _repair(t, lex, fix_cache)
        negating[t] = bool(_NEGATED.search(plain) or _UNSAYS.search(plain))
    short = [k for k in short if negating[text_pairs[k][1]]]
    if not short:
        return out
    table = safety.life_safety(cdf).state
    books = [lex_ref] + _alternates(lex_name)
    reading: dict[int, tuple[int, dict[str, Any]]] = {}
    danger: set[int] = set()
    todo = sorted({int(claim_rows[k]) for k in short})
    for b, book in enumerate(books):
        if not todo:
            break
        left = []
        for ci, r in zip(todo, read_sides([c_text[ci] for ci in todo], book)):
            if r["life_state"] == 1:
                danger.add(ci)
            if r["cues"]:
                reading[ci] = (b, r)
            else:
                left.append(ci)
        todo = left
    wanted: dict[int, list[int]] = {}
    for k in short:
        ci = int(claim_rows[k])
        if ci not in reading or ci in danger:
            continue
        b, r = reading[ci]
        if r["side"] == 1 and 1 not in (r["life_state"], int(table[ci])):
            wanted.setdefault(b, []).append(k)
    for b, ks in wanted.items():
        texts_b = list(dict.fromkeys(text_pairs[k][1] for k in ks))
        ev = dict(zip(texts_b, read_sides(texts_b, books[b])))
        for k in ks:
            asserted = [cue for cue, negated in reading[int(claim_rows[k])][1]["cues"].items() if not negated]
            out[k] = any(ev[text_pairs[k][1]]["cues"].get(cue) is True for cue in asserted)
    return out


def _cosines64(c_vec: Any, e_vec: Any, index: np.ndarray, block: int = 256) -> np.ndarray:
    """Cosine of each claim with its top-k evidence rows, recomputed in float64 (fixed blocks of claims), so the
    3-decimal value does not depend on float32 accumulation order on the GPU or the CPU."""
    out = np.empty(index.shape, dtype=np.float64)
    if not index.size:
        return out
    ev = e_vec.to(torch.float64)
    for lo in range(0, index.shape[0], block):
        hi = min(lo + block, index.shape[0])
        cv = c_vec[lo:hi].to(torch.float64)
        idx = device.tensor(index[lo:hi].astype(np.int64), dtype=None)
        out[lo:hi] = device.numpy((ev[idx] * cv[:, None, :]).sum(dim=-1)).astype(np.float64)
    return out


@tool
def assess_stance(
    claims: Annotated[
        str | list[dict[str, Any]],
        Field(description='Claims table (claim_id, text).'),
    ],
    evidence: Annotated[
        str | list[dict[str, Any]],
        Field(description='Texts to judge against the claims: reports, crew notes or official statements.'),
    ],
    claim_text_field: Annotated[str | None, Field(description='Claims text column.')] = None,
    evidence_text_field: Annotated[str | None, Field(description='Evidence text column.')] = None,
    min_relevance: Annotated[
        float,
        Field(description='Gate 1: embedding cosine between claim and evidence; pairs below it are never judged.', ge=0.0, le=1.0),
    ] = 0.55,
    per_claim: Annotated[int, Field(description='Most evidence items judged per claim, most similar first.', ge=1, le=200)] = 20,
    min_confidence: Annotated[
        float,
        Field(description='NLI probability needed for a stance: entailment = supports, contradiction = refutes, else neutral.', ge=0.0, le=1.0),
    ] = 0.6,
    append_to: Annotated[
        str | None,
        Field(description="Evidence handle to add rows to (created if missing; a re-run replaces its own rows). Default: '<claims handle>.evidence'."),
    ] = None,
    top_k: Annotated[int, Field(description='Rows to return, spread across claims, strongest first.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='New evidence handle instead of appending.')] = None,
    min_subject: Annotated[
        float,
        Field(description='Gate 2: cross-encoder score (0-1) that the evidence is about the same thing, not just the topic; 0 = off.', ge=0.0, le=1.0),
    ] = 0.5,
    source_type: Annotated[
        str | None,
        Field(description="Source type written on every row when evidence has no source_type column, e.g. 'crew'."),
    ] = None,
    strict_refutes: Annotated[
        bool,
        Field(description='Refutes needs opposite sides (two texts both asserting a problem are neutral); a life-safety claim is refuted only by a denial; supports needs a direct statement, not a reported rumour. False = raw model verdict.'),
    ] = True,
    as_of: Annotated[
        str | None,
        Field(description='Replay: judge only claims and evidence received by this time.'),
    ] = None,
    lexicon: Annotated[
        str | dict[str, Any] | None,
        Field(description='Lexicon pack the claims were extracted with. Default: the one recorded on the claims handle, else default.'),
    ] = None,
) -> dict[str, Any]:
    """Decide whether each text (report, crew note, official statement) supports, refutes or says nothing about each
    claim, with a local natural-language-inference model, and write Evidence rows.

    Returns counts by stance, claims with no relevant evidence, the strongest rows (claim_id, evidence_id, stance,
    confidence) and the evidence handle. Not for checking claims against meter or SCADA data
    (use crosscheck_reports).
    """
    if append_to and save_as:
        raise ToolFail("append_to and save_as were both given", hint="Pass append_to to add to an evidence handle, or save_as to write a new one.")
    if append_to and any(isinstance(arg, str) and handle_name(arg) == handle_name(append_to) for arg in (claims, evidence)):
        raise ToolFail(f"append_to='{append_to}' is one of the input tables", hint="append_to names the evidence table to grow, e.g. 'evidence', not the claims or the texts.")
    store = get_store()
    if append_to and _stored_columns(handle_name(append_to)) is not None and not _is_evidence(_stored_columns(handle_name(append_to))):
        raise ToolFail(
            f"append_to='{append_to}' exists and is not an evidence table (no claim_id with stance or lr)",
            hint="Name an evidence handle written by assess_stance or crosscheck_reports, or a new name to create one, e.g. 'evidence'.",
        )
    cutoff = parse_time(as_of, "as_of") if as_of else None
    cdf, edf = resolve(claims, what="claims"), resolve(evidence, what="evidence")
    c_roles, e_roles = roles(cdf, text=claim_text_field), roles(edf, text=evidence_text_field)
    if not c_roles.text:
        raise ToolFail("claims has no text column", hint=f"Set claim_text_field. Columns: {list(map(str, cdf.columns))[:40]}")
    if not e_roles.text:
        raise ToolFail("evidence has no text column", hint=f"Set evidence_text_field. Columns: {list(map(str, edf.columns))[:40]}")
    _, nli_backend = models.nli([], [])
    if nli_backend == "unavailable":
        raise ToolFail("the NLI model is not available, so no stance can be judged", hint=models.unavailable_hint("nli"))

    if "claim_id" in cdf.columns:
        c_id = "claim_id"
    else:
        cdf, c_id = ensure_id(cdf)
    keys = [_key(v) for v in cdf[c_id].tolist()]
    seen_ids: set[str] = set()
    bad = [k for k in keys if not k or k in seen_ids or seen_ids.add(k)]
    if bad:
        examples = ", ".join(sorted({repr(k) if k else "empty" for k in bad})[:5])
        raise ToolFail(
            f"claims has {len(bad)} empty or repeated claim_id values ({examples})",
            hint="Give each claim a unique claim_id (evidence is keyed by it), or remove the duplicates with query_data.",
        )
    fingerprint = claim_fingerprint(cdf, c_id).tolist()
    current_fp = dict(zip(keys, fingerprint))
    edf, e_id = ensure_id(edf)
    all_claims, all_evidence = set(keys), {_key(v) for v in edf[e_id].tolist()}

    warnings: list[str] = []
    fix_cache: dict[Any, str] = {}
    lex_ref, lex_name, lex_from = _lexicon(lexicon, cdf, edf, warnings)
    lex = lexicon_for(lex_ref)
    gated = {k: 0 for k in ("after_as_of", "not_in_force", "other_place", "other_subject", "over_per_claim", "not_opposed", "life_safety_guard", "own_report", "question", "reported_only", "opposite_sides", "other_state", "reverse_contradicts")}
    used: dict[str, Any] = {"claims": {"id": c_id, "text": c_roles.text}, "evidence": {"id": e_id, "text": e_roles.text}, "lexicon": lex_name}
    if lex_from != "argument" and lex_name != "default":
        used["lexicon"] = f"{lex_name} (recorded on the {lex_from} handle)"
    assumptions = [
        "stance is read from the two texts alone: the evidence itself is not verified",
        "a small NLI model: it reads explicit denials well, but detail in a claim that the evidence lacks comes out neutral or contradicted; claims work best as one plain sentence",
    ]

    statements = registry.is_statement_table(edf) or "statement_id" in edf.columns
    if cutoff is not None:
        n_claims, n_texts = len(cdf), len(edf)
        cdf, edf = cut_as_of(cdf, as_of, c_roles.time), cut_as_of(edf, as_of, e_roles.time)
        late_claims, gated["after_as_of"] = n_claims - len(cdf), n_texts - len(edf)
        if gated["after_as_of"] or late_claims:
            warnings.append(f"{gated['after_as_of']} evidence texts and {late_claims} claims arrived after as_of: not judged")
        if not (c_roles.time or "known_at" in cdf.columns or "received_time" in cdf.columns):
            warnings.append("claims have no time column: as_of cannot hold back claims made later")
        if not (e_roles.time or "known_at" in edf.columns or "received_time" in edf.columns):
            warnings.append("evidence has no time column: as_of cannot hold back texts received later")
    valid_from = valid_until = None
    if statements and len(edf):
        valid_from, valid_until = registry.validity(edf)
        if cutoff is not None:
            live = registry.in_force_mask(edf, cutoff)
            gated["not_in_force"] = int((~live).sum())
            if gated["not_in_force"]:
                edf = edf.loc[live].reset_index(drop=True)
                valid_from, valid_until = valid_from[live], valid_until[live]
                assumptions.append("statements superseded or expired at as_of are not evidence (supersedes / expires_at)")
        used["evidence"]["in_force"] = "supersedes / expires_at"

    claim_ids, evidence_ids = cdf[c_id].tolist(), edf[e_id].tolist()
    c_text, e_text = texts(cdf, c_roles.text), texts(edf, e_roles.text)
    c_show = list(c_text)
    c_rows = np.array([i for i, t in enumerate(c_text) if t.strip()], dtype=np.int64)
    e_rows = np.array([i for i, t in enumerate(e_text) if t.strip()], dtype=np.int64)
    if len(c_rows) < len(c_text):
        warnings.append(f"{len(c_text) - len(c_rows)} claims have no text and were not judged")
    if len(e_rows) < len(e_text):
        warnings.append(f"{len(e_text) - len(e_rows)} evidence rows have no text and were skipped")

    not_english = 0
    if _english_only(nli_backend) and (len(c_rows) or len(e_rows)):
        c_lang = languages([_plain(c_text[i]) for i in c_rows], lex)[1]
        e_lang = languages([_plain(e_text[i]) for i in e_rows], lex)[1]
        c_other = np.array([lang not in ("", "en") for lang in c_lang], dtype=bool)
        e_other = np.array([lang not in ("", "en") for lang in e_lang], dtype=bool)
        if c_other.any() and "member_ids" in cdf.columns:
            english_row = {_key(evidence_ids[e]): int(e) for e, other in zip(e_rows.tolist(), e_other.tolist()) if not other}
            wanted = {ci: sorted(m for m in _members(cdf["member_ids"].iloc[ci]) if m in english_row) for k, ci in enumerate(c_rows.tolist()) if c_other[k]}
            to_read = list(dict.fromkeys([c_text[ci] for ci in wanted] + [e_text[english_row[m]] for ms in wanted.values() for m in ms]))
            reading = dict(zip(to_read, read_sides(to_read, lex_ref))) if to_read else {}

            def agrees(claim: dict[str, Any], member: dict[str, Any]) -> bool:
                if claim["side"] == 0:
                    return member["side"] != -1
                return member["side"] == claim["side"] and (claim["topic"] is None or claim["topic"] in member["cues"])

            swapped = 0
            for k, ci in enumerate(c_rows.tolist()):
                if not c_other[k]:
                    continue
                member = next((english_row[m] for m in wanted[ci] if agrees(reading[c_text[ci]], reading[e_text[english_row[m]]])), None)
                if member is not None:
                    c_text[ci] = e_text[member]
                    c_other[k] = False
                    swapped += 1
            if swapped:
                warnings.append(f"{swapped} claims have a representative text that is not English: each was judged by the text of one of its English member reports")
        if c_other.any() or e_other.any():
            seen = pd.Series([lang for lang, other in zip(c_lang + e_lang, np.concatenate([c_other, e_other])) if other]).value_counts()
            note = (
                f"{int(c_other.sum())} claims and {int(e_other.sum())} evidence rows are not in English ({', '.join(f'{k} {v}' for k, v in seen.items())}) "
                f"and were not judged: {nli_backend} is English-only (set PONDER_NLI_MODEL to a multilingual NLI model)"
            )
            if c_other.any() and "member_ids" in cdf.columns:
                note += "; for a claim with English members, pass the member reports as evidence (they stand in for its text) or an English claim_text_field"
            warnings.append(note)
            not_english = int(c_other.sum())
            c_rows, e_rows = c_rows[~c_other], e_rows[~e_other]

    if strict_refutes:
        assumptions.append(
            "refutes needs opposite sides (strict_refutes): texts that both assert a problem never refute each other, a denial of "
            "something else does not count, and a life-safety claim is refuted only by a denial or all-clear the lexicon pack knows; "
            "an all-clear never supports a claim of the problem, and a text that only reports a rumour never supports it; "
            "a text naming a state the claim's excludes (FULL against space, a WARNING against an order) never supports it"
        )
    source = [s.strip() for s in texts(edf, e_roles.source)] if e_roles.source else [""] * len(edf)
    if e_roles.source:
        used["evidence"]["source"] = e_roles.source
    else:
        warnings.append("evidence has no source column: source is 'unknown' and each item is its own origin")
    saved_role = (edf.attrs.get("roles") or {}).get("source_type")
    if source_type:
        kind = [str(source_type)] * len(edf)
    elif "statement_id" in edf.columns and "source_type" not in edf.columns and not saved_role:
        kind = ["official"] * len(edf)
        used["evidence"]["source_type"] = "'official' (table has statement_id)"
        assumptions.append("rows are typed 'official' because the table has statement_id; authenticity is not checked here")
    elif e_roles.source_type:
        kind = [s.strip() or "unknown" for s in texts(edf, e_roles.source_type)]
        used["evidence"]["source_type"] = e_roles.source_type
    else:
        kind = ["unknown"] * len(edf)
        warnings.append("evidence has no source_type column: rows are typed 'unknown' (pass source_type=)")
    if e_roles.time:
        used["evidence"]["time"] = e_roles.time
    if "repost_of" in edf.columns:
        used["evidence"]["repost_of"] = "repost_of"

    pair_claim = pair_evidence = np.empty(0, dtype=np.int64)
    relevance = np.empty(0, dtype=np.float32)
    embed_backend = rerank_backend = None
    best_seen = None
    c_vec = None
    c_slot: dict[int, int] = {}
    if len(c_rows) and len(e_rows):
        c_vec, embed_backend = models.embed([c_text[i] for i in c_rows])
        e_vec, _ = models.embed([e_text[i] for i in e_rows])
        c_slot = {int(c): k for k, c in enumerate(c_rows.tolist())}
        if embed_backend == "hash-ngram":
            warnings.append(f"embedding model unavailable: relevance is character n-gram overlap, for which min_relevance=0.55 is too strict (try 0.2, or {models.unavailable_hint('embed')})")
        width = min(len(e_rows), per_claim * OVERSAMPLE)
        scores, index = sim.topk(c_vec, e_vec, width)
        scores = np.round(_cosines64(c_vec, e_vec, np.asarray(index)), 3)
        key = torch.round(device.tensor(scores, dtype=torch.float64) * 1e3) * -1e7 + device.tensor(index).to(torch.float64)
        order = device.numpy(torch.argsort(key, dim=1, stable=True))
        scores, index = np.take_along_axis(scores, order, axis=1), np.take_along_axis(index, order, axis=1)
        cosine = device.tensor(scores, dtype=torch.float64)
        best_seen = float(cosine.max())
        keep = cosine >= float(min_relevance) - 1e-9
        row, col = (device.numpy(t) for t in torch.nonzero(keep, as_tuple=True))
        cand_claim, cand_evidence = c_rows[row], e_rows[index[row, col]]

        ok_pair = np.ones(len(row), dtype=bool)
        c_named = {int(i): _named(c_text[i]) for i in np.unique(cand_claim)}
        e_named = {int(i): _named(e_text[i]) for i in np.unique(cand_evidence)}
        common = frozenset().union(lex.known, *(lexicon_for(alt).known for alt in _alternates(lex_name)))
        issuer = _issuer_places(edf, e_text, source)
        authority = _authoritative()
        reached = 0
        for p, (ci, ei) in enumerate(zip(cand_claim.tolist(), cand_evidence.tolist())):
            cn, en = c_named[ci], e_named[ei]
            if "locality" in cn:
                extra = _modifier_places(e_text[ei], c_text[ci], cn["locality"], common)
                if extra:
                    en = {**en, "locality": en.get("locality", set()) | extra}
            if "locality" in en:
                extra = _modifier_places(c_text[ci], e_text[ei], en["locality"], common)
                if extra:
                    cn = {**cn, "locality": cn.get("locality", set()) | extra}
            if cn and en and _elsewhere(cn, en):
                if kind[ei].lower() in authority and _covers(cn, en, source[ei], issuer):
                    reached += 1
                    continue
                ok_pair[p] = False
        gated["other_place"] = int((~ok_pair).sum())
        if reached:
            assumptions.append(
                "a statement for its issuer's whole area (the issuer's own place name, e.g. the city) is read against claims "
                "naming a place the same issuer's statements name; a place none of them names stays another place"
            )

        if min_subject > 0 and ok_pair.any():
            kept = np.flatnonzero(ok_pair)
            text_pairs = [(c_text[ci], e_text[ei]) for ci, ei in zip(cand_claim[kept].tolist(), cand_evidence[kept].tolist())]
            unique = list(dict.fromkeys(text_pairs))
            marks, rerank_backend = models.rerank_pairs([q for q, _ in unique], [t for _, t in unique])
            if marks is None:
                warnings.append(f"rerank model unavailable: same-subject gate skipped, so some 'refutes' may be about another place ({models.unavailable_hint('rerank')})")
            else:
                lookup = dict(zip(unique, np.round(np.asarray(marks, dtype=np.float64), 3).tolist()))
                short = [pair for pair in unique if lookup[pair] < float(min_subject) and len(_units(pair[1])) >= 2]
                if short:
                    extra = list(dict.fromkeys((q, s) for q, t in short for _, _, s in _units(t)))
                    more_marks, _ = models.rerank_pairs([q for q, _ in extra], [s for _, s in extra])
                    if more_marks is not None:
                        by_unit = dict(zip(extra, np.round(np.asarray(more_marks, dtype=np.float64), 3).tolist()))
                        for q, t in short:
                            lookup[(q, t)] = max([lookup[(q, t)]] + [by_unit[(q, s)] for _, _, s in _units(t)])
                fixers = [(lex, fix_cache)] + [(lexicon_for(alt), {}) for alt in _alternates(lex_name)]
                fixed_text: dict[tuple[int, str], str] = {}

                def fixed(f: int, t: str) -> str:
                    if (f, t) not in fixed_text:
                        fixed_text[(f, t)] = _repair(t, fixers[f][0], fixers[f][1], every=True)
                    return fixed_text[(f, t)]

                retry: dict[tuple[str, str], list[tuple[str, str]]] = {}
                for q, t in (pair for pair in unique if lookup[pair] < float(min_subject)):
                    for f in range(len(fixers)):
                        fq, ft = fixed(f, q), fixed(f, t)
                        if (fq, ft) != (q, t):
                            retry.setdefault((q, t), []).extend([(fq, ft)] + [(fq, s) for _, _, s in _units(ft)])
                if retry:
                    again = list(dict.fromkeys(pair for pairs in retry.values() for pair in pairs))
                    again_marks, _ = models.rerank_pairs([q for q, _ in again], [t for _, t in again])
                    if again_marks is not None:
                        by_fix = dict(zip(again, np.round(np.asarray(again_marks, dtype=np.float64), 3).tolist()))
                        for pair, pairs in retry.items():
                            lookup[pair] = max([lookup[pair]] + [by_fix[x] for x in pairs])
                subject = np.array([lookup[pair] for pair in text_pairs], dtype=np.float64)
                same = subject >= float(min_subject) - 1e-9
                if not same.all():
                    same |= _denies_cue(text_pairs, same, lex_ref, lex_name, cdf, c_text, cand_claim[kept], lex, fix_cache)
                gated["other_subject"] = int((~same).sum())
                ok_pair[kept[~same]] = False

        keep = torch.zeros_like(keep)
        keep[device.tensor(row[ok_pair], dtype=None), device.tensor(col[ok_pair], dtype=None)] = True
        capped = keep & (torch.cumsum(keep.to(torch.int64), dim=1) <= int(per_claim))
        gated["over_per_claim"] = int(keep.sum() - capped.sum())
        row, col = (device.numpy(t) for t in torch.nonzero(capped, as_tuple=True))
        pair_claim, pair_evidence, relevance = c_rows[row], e_rows[index[row, col]], scores[row, col]

    n_pairs = len(pair_claim)
    stance = np.empty(0, dtype=object)
    model_stance = np.empty(0, dtype=object)
    confidence = np.empty(0, dtype=np.float64)
    gate = np.full(n_pairs, None, dtype=object)
    span = np.full(n_pairs, "full", dtype=object)
    unit_text: list[str] = [e_text[e] for e in pair_evidence.tolist()]
    if n_pairs:
        unit_pair = list(range(n_pairs))
        unit_premise = list(unit_text)
        unit_span = ["full"] * n_pairs
        cand = [(p, k, n, s) for p, e in enumerate(pair_evidence.tolist()) for k, n, s in _units(e_text[e])]
        if cand and c_vec is not None:
            sentence_list = list(dict.fromkeys(s for _, _, _, s in cand))
            s_vec, _ = models.embed(sentence_list)
            s_slot = {s: i for i, s in enumerate(sentence_list)}
            ci_idx = device.tensor(np.array([c_slot[int(pair_claim[p])] for p, _, _, _ in cand], dtype=np.int64), dtype=None)
            si_idx = device.tensor(np.array([s_slot[s] for _, _, _, s in cand], dtype=np.int64), dtype=None)
            cos = (c_vec[ci_idx].to(torch.float64) * s_vec[si_idx].to(torch.float64)).sum(dim=1)
            relevant = np.round(device.numpy(cos).astype(np.float64), 3) >= float(min_relevance) - 1e-9
            for (p, k, n, s), good in zip(cand, relevant.tolist()):
                if good:
                    unit_pair.append(p)
                    unit_premise.append(s)
                    unit_span.append(f"sentence {k} of {n}")
        n_text = len(unit_pair)
        unit_hyp = [c_text[int(pair_claim[p])] for p in unit_pair]
        unit_core = [False] * n_text
        cores = _cores({ci: c_text[ci] for ci in sorted(set(pair_claim.tolist()))}, lex_ref, _alternates(lex_name))
        for u in range(n_text):
            for core in cores[int(pair_claim[unit_pair[u]])]:
                unit_pair.append(unit_pair[u])
                unit_premise.append(unit_premise[u])
                unit_span.append(unit_span[u])
                unit_hyp.append(core)
                unit_core.append(True)
        repaired = {t: _repair(t, lex, fix_cache) for t in dict.fromkeys(unit_premise + unit_hyp)}
        unit_key = [(repaired[p], repaired[h]) for p, h in zip(unit_premise, unit_hyp)]
        unique = list(dict.fromkeys(unit_key))
        probs, nli_backend = models.nli([p for p, _ in unique], [h for _, h in unique])
        if probs is None:
            raise ToolFail("the NLI model is not available, so no stance can be judged", hint=models.unavailable_hint("nli"))
        lookup = {pair: i for i, pair in enumerate(unique)}
        u_prob = device.tensor(probs[[lookup[pair] for pair in unit_key]]).clone()
        alternates = _alternates(lex_name)
        lone_units = [u for u in range(len(unit_pair)) if unit_span[u] != "full"]
        if lone_units:
            lone = list(dict.fromkeys(unit_premise[u] for u in lone_units))
            denial = {t: _denial_unit(r) for t, r in zip(lone, read_sides(lone, lex_ref))}
            for alt in alternates:
                denial = {t: d or _denial_unit(r) for (t, d), r in zip(denial.items(), read_sides(lone, alt))}
            mute = np.zeros(len(unit_pair), dtype=bool)
            for u in lone_units:
                t = unit_premise[u]
                mute[u] = not (denial[t] or _CLEARED.search(t) or (_SCOPE_WIDE.search(c_text[int(pair_claim[unit_pair[u]])]) and _SCOPE_NARROW.search(t)))
            u_prob[device.tensor(mute, dtype=None), 1] = 0.0
        if any(unit_core):
            u_prob[device.tensor(np.array(unit_core, dtype=bool), dtype=None), 0] = 0.0
        owner = device.tensor(np.asarray(unit_pair, dtype=np.int64), dtype=None)
        n_units = len(unit_pair)
        unit_no = torch.arange(n_units, device=owner.device)

        def best(column: int) -> tuple[torch.Tensor, torch.Tensor]:
            """Per pair: the highest probability over its units, and the first unit reaching it (the full text wins ties)."""
            value = torch.full((n_pairs,), -1.0, dtype=u_prob.dtype, device=owner.device).scatter_reduce(0, owner, u_prob[:, column], reduce="amax")
            at_max = u_prob[:, column] == value[owner]
            first = torch.full((n_pairs,), n_units, dtype=torch.long, device=owner.device)
            first = first.scatter_reduce(0, owner, torch.where(at_max, unit_no, torch.full_like(unit_no, n_units)), reduce="amin")
            return value, first

        entail, e_unit = best(0)
        contra, c_unit = best(1)
        threshold = float(min_confidence)
        full_e, full_c = u_prob[:n_pairs, 0], u_prob[:n_pairs, 1]
        full_sup = (full_e >= threshold) & (full_e >= full_c)
        full_ref = (full_c >= threshold) & ~full_sup
        open_pair = ~full_sup & ~full_ref
        supports = full_sup | (open_pair & (entail >= threshold) & (entail >= contra))
        refutes = full_ref | (open_pair & (contra >= threshold) & ~supports)
        code = torch.full((n_pairs,), 2, dtype=torch.long, device=owner.device)
        code[refutes] = 1
        code[supports] = 0
        decider = torch.where(supports, e_unit, torch.where(refutes, c_unit, torch.arange(n_pairs, device=owner.device)))
        decider_np = device.numpy(decider).tolist()
        entail_np, e_unit_np = device.numpy(entail).astype(np.float64), device.numpy(e_unit).tolist()
        unit_text = [unit_premise[u] for u in decider_np]
        span = np.array([unit_span[u] for u in decider_np], dtype=object)
        confidence = np.array(device.numpy(u_prob[decider, code]), dtype=np.float64)
        model_code = device.numpy(code).copy()
        final = model_code.copy()
        named: dict[str, dict[str, set[str]]] = {}

        def names(t: str) -> dict[str, set[str]]:
            if t not in named:
                named[t] = _named(t)
            return named[t]

        refuting = np.flatnonzero(final == 1)
        if strict_refutes and len(refuting):
            c_need = sorted(set(pair_claim[refuting].tolist()))
            e_need = sorted({unit_text[k] for k in refuting.tolist()})
            read = read_sides([c_text[i] for i in c_need] + e_need, lex_ref)
            c_side, e_side = dict(zip(c_need, read[: len(c_need)])), dict(zip(e_need, read[len(c_need) :]))
            e_alt: dict[Any, dict[str, dict[str, Any]]] = {}
            for alt in alternates:
                blind = [i for i in c_need if not c_side[i]["cues"] and "_alt" not in c_side[i]]
                if not blind:
                    break
                c_blind = sorted({unit_text[k] for k in refuting.tolist() if int(pair_claim[k]) in set(blind)})
                again = read_sides([c_text[i] for i in blind] + c_blind, alt)
                c_alt, e_alt[alt] = dict(zip(blind, again[: len(blind)])), dict(zip(c_blind, again[len(blind) :]))
                for i in blind:
                    if c_alt[i]["cues"]:
                        mine, theirs = c_side[i]["life_state"], c_alt[i]["life_state"]
                        state = 1 if 1 in (mine, theirs) else (theirs if mine == -1 else min(mine, theirs))
                        c_side[i] = dict(c_alt[i], life_state=state, _alt=alt)
            table_state = safety.life_safety(cdf).state

            def side_of(ci: int, text: str) -> dict[str, Any]:
                """The text's sides read with the pack that reads the claim (cached; most were read in one batch above)."""
                c = c_side[ci]
                book = e_alt.setdefault(c["_alt"], {}) if "_alt" in c else e_side
                if text not in book:
                    book[text] = read_sides([text], c["_alt"] if "_alt" in c else lex_ref)[0]
                return book[text]

            def judge(ci: int, text: str, lone: bool, core: bool, whole: str) -> tuple[int, str | None, str | None]:
                """(stance code, gate, gated counter) for a refutation of claim ci by one unit of an evidence text
                (whole: the full evidence text the unit is a sentence of)."""
                c, e = c_side[ci], side_of(ci, text)
                topic = c["topic"]
                text_state, flag = c["life_state"], int(table_state[ci])
                life = 1 if 1 in (text_state, flag) else (0 if flag == 0 else text_state)
                aside = False
                if topic is not None and topic in e["cues"]:
                    same = e["cues"][topic] == c["cues"].get(topic, False)
                    denies = e["cues"][topic] and not c["cues"].get(topic, False)
                else:
                    denied = [cue for cue, negated in e["cues"].items() if negated]
                    aside = e["side"] == -1 and not e["normal"] and bool(denied) and not any(cue in c["cues"] for cue in denied)
                    aside = aside or (c["side"] == -1 and not c["normal"] and e["side"] == 1)
                    same = aside or (c["side"] != 0 and c["side"] == e["side"])
                    denies = e["side"] == -1 and not aside
                if not same and e["side"] == -1 and _narrowed(text, c_text[ci]):
                    same, denies, aside = True, False, True
                if not same and (_ended_and_after(c_text[ci], text) or _same_state(c_text[ci], text)):
                    same, denies, aside = True, False, True
                excluded = not same and not c["cues"] and _other_state(c_text[ci], text) == "sure" and _names_all(names(c_text[ci]), names(text))
                if excluded:
                    denies = True
                narrows = bool(_SCOPE_WIDE.search(c_text[ci]) and _SCOPE_NARROW.search(text))
                if same and not aside and narrows:
                    same = False
                if not same and life == 0 and c["side"] == 1 and e["side"] == 0 and not e["normal"] and not any(e["cues"].values()) and not _question(text):
                    plain = _repair(text, lex, fix_cache)
                    if not (excluded or narrows or any(rx.search(plain) for rx in (_NEGATED, _CLEARED, _UNSAYS, _SCOPE_NARROW)) or _ends(plain)):
                        same = True
                if not same and lone:
                    touches = (topic is not None and bool(e["cues"].get(topic))) or any(neg and cue in c["cues"] for cue, neg in e["cues"].items())
                    if not touches and life == 0 and topic is not None and (e["normal"] or e["side"] == -1):
                        touches = bool(side_of(ci, whole)["cues"].get(topic))
                    blind_claim = not c["cues"]
                    if not (touches or narrows or excluded or _CLEARED.search(text) or (blind_claim and _NEGATED.search(text))):
                        same = True
                if same:
                    return 2, "not_opposed", "not_opposed"
                if life != 0 and (core or (c["side"] != -1 and not denies)):
                    if _shares_nothing(names(c_text[ci]), names(text)):
                        return 2, "other_subject", "other_subject"
                    return 2, "held_life_safety", "life_safety_guard"
                return 1, None, None

            for k in refuting.tolist():
                code_k, gate_k, count = judge(int(pair_claim[k]), unit_text[k], span[k] != "full", unit_core[decider_np[k]], e_text[int(pair_evidence[k])])
                final[k], gate[k] = code_k, gate_k
                if count:
                    gated[count] += 1
            set_aside = [k for k in refuting.tolist() if gate[k] == "not_opposed" and span[k] != "full"]
            if set_aside:
                u_contra = device.numpy(u_prob[:, 1]).astype(np.float64)
                by_pair: dict[int, list[int]] = {}
                for u in range(n_units):
                    if unit_span[u] != "full" and u_contra[u] >= threshold:
                        by_pair.setdefault(unit_pair[u], []).append(u)
                for k in set_aside:
                    for u in sorted(by_pair.get(k, []), key=lambda u: (-u_contra[u], u)):
                        if u == decider_np[k]:
                            continue
                        code_k, gate_k, count = judge(int(pair_claim[k]), unit_premise[u], True, unit_core[u], e_text[int(pair_evidence[k])])
                        if gate_k == "not_opposed":
                            continue
                        gated["not_opposed"] -= 1
                        if count:
                            gated[count] += 1
                        final[k], gate[k] = code_k, gate_k
                        decider_np[k] = u
                        unit_text[k], span[k], confidence[k] = unit_premise[u], unit_span[u], u_contra[u]
                        break
            for k in np.flatnonzero(gate == "not_opposed").tolist():
                u = e_unit_np[k]
                if entail_np[k] >= threshold and not unit_core[u]:
                    final[k] = model_code[k] = 0
                    gate[k] = None
                    gated["not_opposed"] -= 1
                    decider_np[k] = u
                    unit_text[k], span[k], confidence[k] = unit_premise[u], unit_span[u], entail_np[k]
        supporting = np.flatnonzero(final == 0)
        if strict_refutes and len(supporting):
            s_units = sorted({unit_text[k] for k in supporting.tolist()})
            s_claims = sorted(set(pair_claim[supporting].tolist()))
            read = read_sides(s_units + [c_text[i] for i in s_claims], lex_ref)
            u_side, cl_side = dict(zip(s_units, read[: len(s_units)])), dict(zip(s_claims, read[len(s_units) :]))
            still: list[int] = []
            for k in supporting.tolist():
                ci, u = int(pair_claim[k]), unit_text[k]
                claim, ev = c_text[ci], u_side[u]
                if _HEARSAY.search(u) and not _HEARSAY.search(claim):
                    final[k], gate[k] = 2, "reported_only"
                    gated["reported_only"] += 1
                    continue
                clears = ev["side"] == -1 or (bool(ev["normal"]) and ev["side"] != 1)
                claim_clear = cl_side[ci]["side"] == -1 or bool(cl_side[ci]["normal"]) or _CLEARED.search(claim) or _NEGATED.search(claim)
                if clears and not claim_clear:
                    final[k], gate[k] = 2, "opposite_sides"
                    gated["opposite_sides"] += 1
                    continue
                still.append(k)
            if still:
                own_text = {k: _about(c_text[int(pair_claim[k])], unit_text[k], names) for k in still}
                back_sets = [
                    [(repaired[c_text[int(pair_claim[k])]], _repair(t, lex, fix_cache)) for t in [own_text[k]] + [s for _, _, s in _units(own_text[k])]]
                    for k in still
                ]
                back_unique = list(dict.fromkeys(pair for pairs in back_sets for pair in pairs))
                back, _ = models.nli([p for p, _ in back_unique], [h for _, h in back_unique])
                back_c = dict(zip(back_unique, np.asarray(back, dtype=np.float64)[:, 1].tolist())) if back is not None else {}
                for k, pairs in zip(still, back_sets):
                    whole = back_c.get(pairs[0], 0.0)
                    against = max(back_c.get(pair, 0.0) for pair in pairs)
                    state = _other_state(c_text[int(pair_claim[k])], own_text[k])
                    if state == "sure" or (state == "both" and against >= threshold):
                        final[k], gate[k] = 2, "other_state"
                        gated["other_state"] += 1
                    elif whole >= max(threshold, REVERSE_CONTRA):
                        final[k], gate[k] = 2, "reverse_contradicts"
                        gated["reverse_contradicts"] += 1
        asked = {ci for ci in set(pair_claim.tolist()) if _question(c_text[ci])}
        for k in np.flatnonzero(final != 2).tolist():
            if int(pair_claim[k]) in asked or _question(unit_text[k]):
                final[k], gate[k] = 2, "question"
                gated["question"] += 1
        if "member_ids" in cdf.columns:
            used["claims"]["members"] = "member_ids"
            own_ids = [_members(v) for v in cdf["member_ids"].tolist()]
            for k in np.flatnonzero(final == 1).tolist():
                if _key(evidence_ids[int(pair_evidence[k])]) in own_ids[int(pair_claim[k])]:
                    final[k], gate[k] = 2, "own_report"
                    gated["own_report"] += 1
            assumptions.append("a report grouped into a claim (member_ids) is never counted as refuting that claim")
        stance = STANCES[final]
        model_stance = STANCES[model_code]
        confidence = np.round(np.asarray(confidence, dtype=np.float64), 3)

    if n_pairs:
        ids = [_key(v) for v in evidence_ids]
        origin = _origins(edf, ids, source)
        take = pair_evidence.tolist()
        when = edf[e_roles.time].iloc[take].reset_index(drop=True) if e_roles.time else pd.Series(pd.NaT, index=range(len(take)), dtype="datetime64[ns, UTC]")
        e_arrive = arrival_seconds(edf, e_roles.time)[pair_evidence]
        c_arrive = arrival_seconds(cdf, c_roles.time)[pair_claim]
        out = pd.DataFrame(
            {
                "claim_id": [claim_ids[i] for i in pair_claim.tolist()],
                "source": [source[i] or "unknown" for i in take],
                "source_type": [kind[i] for i in take],
                "stance": stance,
                "lr": np.nan,
                "confidence": confidence,
                "time": when,
                "origin": [origin[i] for i in take],
                "note": [snippet(t, 160) for t in unit_text],
                "evidence_id": [evidence_ids[i] for i in take],
                "relevance": np.round(relevance.astype(np.float64), 3),
                "claim_fp": [current_fp[_key(claim_ids[i])] for i in pair_claim.tolist()],
                "known_at": _utc(np.fmax(e_arrive, c_arrive)),
                "valid_from": _utc(valid_from[pair_evidence]) if valid_from is not None else pd.Series(pd.NaT, index=range(n_pairs), dtype="datetime64[ns, UTC]"),
                "valid_until": _utc(valid_until[pair_evidence]) if valid_until is not None else pd.Series(pd.NaT, index=range(n_pairs), dtype="datetime64[ns, UTC]"),
                "gate": gate,
                "model_stance": model_stance,
                "span": span,
            }
        )
    else:
        out = _empty()
    if lex_name not in ("default", "inline"):
        out.attrs["lexicon"] = lex_name

    target = handle_name(append_to) if append_to else None
    default_target = False
    if not target and not save_as and isinstance(claims, str) and store.has(handle_name(claims)):
        target, default_target = f"{handle_name(claims)}.evidence"[:64], True
        if _stored_columns(target) is not None and not _is_evidence(_stored_columns(target)):
            raise ToolFail(
                f"'{target}' exists and is not an evidence table, so these rows cannot be added to it",
                hint="Pass save_as='<new name>' for a new evidence table, or append_to='<evidence handle>'.",
            )
    merged: dict[str, Any] = {"replaced": 0, "stale": 0, "stale_ids": [], "existed": False}
    if target:
        def grow(base: pd.DataFrame) -> pd.DataFrame:
            if not _is_evidence(base.columns):
                raise ToolFail(f"'{target}' is not an evidence table", hint="Pass save_as='<new name>' for a new evidence table, or append_to='<evidence handle>'.")
            merged["existed"] = bool(len(base.columns))
            mine = None
            if len(base) and {"claim_id", "evidence_id", "relevance"} <= set(map(str, base.columns)):
                mine = base["relevance"].notna().to_numpy() & np.array(
                    [_key(c) in all_claims and _key(e) in all_evidence for c, e in zip(base["claim_id"].tolist(), base["evidence_id"].tolist())], dtype=bool
                )
            frame, merged["replaced"], merged["stale"], merged["stale_ids"] = merge_evidence(base, out, replace_mask=mine, current_fp=current_fp)
            frame.attrs = dict(out.attrs)
            merged["rows"] = len(frame)
            return frame

        handle = store.update(target, grow, kind="evidence", note="evidence rows (assess_stance appended)")
        stored = merged["rows"]
    else:
        handle = save(out, save_as=save_as, source=evidence, suffix="evidence", kind="evidence", note="assess_stance", inherit=(cdf, edf))
        stored = len(out)
    if merged["stale"]:
        ids_shown = ", ".join(merged["stale_ids"])
        warnings.append(f"{merged['stale']} evidence rows dropped: written for an earlier version of claim(s) [{ids_shown}] (the claims table was rebuilt)")

    counts = {s: int((stance == s).sum()) for s in schema.STANCES}
    with_evidence = set(pair_claim.tolist())
    lacking = [claim_ids[i] for i in range(len(claim_ids)) if i not in with_evidence]
    if n_pairs:
        strength = np.lexsort((-relevance.astype(np.float64), -confidence, stance == "neutral"))
        rank_in_claim = np.zeros(n_pairs, dtype=np.int64)
        counter: dict[int, int] = {}
        for i in strength.tolist():
            c = int(pair_claim[i])
            rank_in_claim[i] = counter.get(c, 0)
            counter[c] = rank_in_claim[i] + 1
        position = np.empty(n_pairs, dtype=np.int64)
        position[strength] = np.arange(n_pairs)
        order = np.lexsort((position, rank_in_claim))
    else:
        order = np.empty(0, dtype=np.int64)
    shown = order[:top_k].tolist()
    more = max(0, n_pairs - len(shown))
    rows = []
    for i in shown:
        item = {
            "claim_id": out["claim_id"].iloc[i],
            "claim_text": snippet(c_show[int(pair_claim[i])], CLAIM_TEXT),
            "evidence_id": out["evidence_id"].iloc[i],
            "stance": stance[i],
            "confidence": sig(confidence[i], 3),
            "relevance": sig(relevance[i], 3),
        }
        if gate[i]:
            item["gate"] = gate[i]
            item["model"] = f"{model_stance[i]} {confidence[i]:.3f}"
        if span[i] != "full":
            item["span"] = span[i]
        rows.append(item)
    hint = None
    if not n_pairs:
        if (not len(c_rows) or not len(e_rows)) and any("not in English" in w for w in warnings):
            hint = "Nothing left to judge: the texts are not in English and the NLI model is English-only (see warnings)."
        elif cutoff is not None and (not len(cdf) or not len(edf)):
            hint = f"Nothing received by as_of={as_of}: pass a later as_of, or leave it out to judge everything."
        elif not len(c_rows) or not len(e_rows):
            hint = "No text to compare: check claim_text_field and evidence_text_field."
        elif not sum(gated[k] for k in ("other_place", "other_subject", "over_per_claim")):
            hint = f"No evidence reached min_relevance={min_relevance} (best cosine {best_seen:.2f}): lower min_relevance, or check the text fields."
        else:
            hint = (
                "Similar texts were found, but each names another place or is about something else, so none was judged. "
                f"That is a valid answer; lower min_subject (now {min_subject}) only if these texts do discuss the claims."
            )
    head = (
        f"{n_pairs} pair{'' if n_pairs == 1 else 's'} judged for {len(claim_ids)} claim{'' if len(claim_ids) == 1 else 's'}: "
        f"{counts['supports']} supports, {counts['refutes']} refutes, {counts['neutral']} neutral"
    )
    clauses = [f"{len(lacking)} {'claim has' if len(lacking) == 1 else 'claims have'} no relevant evidence"]
    if not_english:
        clauses[0] += f" ({not_english} not in English)"
    held = int(((gate == "held_life_safety") & (model_stance == "refutes")).sum()) if n_pairs else 0
    if held:
        clauses.append(f"{held} refutes held (life-safety)")
    if default_target:
        clauses.append(f"added to {handle}" if merged["existed"] else f"new {handle}")
    return ok(
        fit_summary(head, clauses),
        handle=handle,
        total=n_pairs,
        stored=stored if target else None,
        stances=counts,
        claims=len(claim_ids),
        no_evidence=len(lacking),
        no_evidence_ids=lacking[:top_k] or None,
        rows=rows,
        more=more or None,
        used=used,
        backend=nli_backend,
        embed_backend=embed_backend,
        rerank_backend=rerank_backend,
        gated={k: v for k, v in gated.items() if v} or None,
        replaced=merged["replaced"] or None,
        stale=merged["stale"] or None,
        hint=hint,
        assumptions=assumptions,
        warnings=warnings or None,
    )
