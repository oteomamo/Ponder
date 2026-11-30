"""Step 2: keyword relevance. Text only, regular expressions only, no model.

    importance 0-10 = hazard keyword weight (0-6) + urgency words (0-2) + place named (0-2)
                      - question (2, or 3 for "is it true ...") - negation (1)
    importance < 4 -> the pipeline stops and returns no tag.

A post that names a hazard (a term that is not negated) or a person in danger is always checked:
its importance is at least CLAIM_MIN (4), so "a hurricane is happening" is checked against official
data instead of being dropped as "No claim". Only a post that names no hazard at all ("great
weather today", "no flooding here") stays untagged.

Also here: the topic (the hazard with the highest weight), the claimed zone (small gazetteer;
no place named means the poster's own zone), the scam pattern, and life-safety cues (a person in
danger), which keep a post from ever being dropped as unimportant.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

ZONES = {
    "A": "Zone A",
    "B": "Zone B",
    "TLH": "the rest of Tallahassee",
    "FL": "the rest of Florida",
    "OUT": "outside Florida",
}


def zone_of_ip(ip_code) -> str:
    """3-digit location code -> zone. 100-199 A, 200-299 B, 300-499 TLH, 500-899 FL, else OUT."""
    try:
        n = int(str(ip_code).strip())
    except (TypeError, ValueError):
        return "OUT"
    if 100 <= n <= 199:
        return "A"
    if 200 <= n <= 299:
        return "B"
    if 300 <= n <= 499:
        return "TLH"
    if 500 <= n <= 899:
        return "FL"
    return "OUT"


_ST = r"(?:st\.?|street)"
_RD = r"(?:rd\.?|road)"
_AVE = r"(?:ave\.?|avenue)"
_DR = r"(?:dr\.?|drive)"
GAZETTEER: list[tuple[str, str, int]] = [
    (r"zone a", "A", 2),
    (rf"lake bradford {_RD}", "A", 2), (r"central drainage ditch", "A", 2),
    (r"fsu", "A", 2), (r"florida state(?: university)?", "A", 2), (r"doak(?: campbell)?(?: stadium)?", "A", 2),
    (r"the stadium", "A", 2), (rf"stadium {_DR}", "A", 2), (r"strozier(?: library)?", "A", 2),
    (r"college ?town", "A", 2), (rf"gaines(?: {_ST})?", "A", 2), (r"all saints", "A", 2),
    (r"railroad square", "A", 2), (rf"woodward(?: {_AVE})?", "A", 2), (rf"ocala {_RD}", "A", 2),
    (rf"call {_ST}", "A", 2), (rf"pensacola {_ST}", "A", 2), (rf"tennessee {_ST}", "A", 2),
    (rf"jefferson {_ST}", "A", 2), (rf"park {_AVE}", "A", 2), (rf"college {_AVE}", "A", 2),
    (rf"madison {_ST}", "A", 2), (r"frenchtown", "A", 2), (rf"macomb(?: {_ST})?", "A", 2),
    (rf"monroe {_ST}", "A", 2), (rf"adams {_ST}", "A", 2), (rf"duval {_ST}", "A", 2),
    (r"downtown", "A", 2), (r"(?:the |state )?capitol", "A", 2), (r"cascades park", "A", 2),
    (r"kleman plaza", "A", 2), (rf"levy(?: {_AVE})?", "A", 2),
    (r"zone b", "B", 2),
    (r"lake bradford", "B", 2), (r"lake ella", "B", 2), (r"myers park", "B", 2), (r"famu", "B", 2),
    (r"florida a ?& ?m", "B", 2), (r"leon high", "B", 2), (r"midtown", "B", 2), (rf"orange {_AVE}", "B", 2),
    (rf"(?:south|s\.?) monroe(?: {_ST})?", "B", 2), (r"lafayette park", "B", 2), (r"levy park", "B", 2),
    (r"bond (?:neighborhood|community)", "B", 2), (rf"magnolia {_DR}", "B", 2),
    (r"killearn", "TLH", 2), (r"southwood", "TLH", 2), (r"capital circle", "TLH", 2),
    (r"apalachee (?:pkwy|parkway)", "TLH", 2), (rf"mahan {_DR}", "TLH", 2), (rf"thomasville {_RD}", "TLH", 2),
    (r"lake jackson", "TLH", 2), (r"betton hills", "TLH", 2), (r"bannerman", "TLH", 2),
    (r"tom brown park", "TLH", 2), (r"governor'?s square", "TLH", 2), (r"bradfordville", "TLH", 2),
    (r"woodville", "TLH", 2),
    (r"tallahassee", "TLH", 1), (r"leon county", "TLH", 1),
    (r"panama city", "FL", 2), (r"crawfordville", "FL", 2), (r"wakulla", "FL", 2), (r"st\.? marks", "FL", 2),
    (r"apalachicola", "FL", 2), (r"perry", "FL", 2), (r"quincy", "FL", 2), (r"jacksonville", "FL", 2),
    (r"tampa", "FL", 2), (r"miami", "FL", 2), (r"orlando", "FL", 2), (r"gainesville", "FL", 2),
    (r"pensacola", "FL", 2), (r"ocala", "FL", 2), (r"destin", "FL", 2), (r"mexico beach", "FL", 2),
    (r"carrabelle", "FL", 2), (r"cedar key", "FL", 2),
    (r"florida", "FL", 1),
]

TOPICS = ["flood", "wind", "outage", "downed_line", "road_closure", "evacuation", "fire"]
TOPIC_PRIORITY = ["downed_line", "fire", "flood", "evacuation", "wind", "road_closure", "outage"]
TOPIC_NOUN = {
    "flood": "flooding", "wind": "wind damage", "outage": "a power outage", "downed_line": "a downed line",
    "road_closure": "a blocked road", "evacuation": "an evacuation order", "fire": "a fire",
    "life_safety": "someone in danger",
}

_ROADWORD = r"(?:road|street|lane|lanes|traffic|intersection|way|bridge|ave|avenue|st|rd|dr|drive|blvd)"
LEXICON: dict[str, list[tuple[str, int]]] = {
    "flood": [
        (r"flash flood(?:ing|s)?", 6),
        (r"dam(?: \w+)? (?:just |has |had )?(?:broke|break|burst|failed|failure|collapsed?|breach(?:ed)?|gave way)"
         r"|(?:broke|burst|failed) dam|dam failure|levee (?:broke|failed|breach(?:ed)?)", 6),
        (r"storm surge", 6),
        (r"flood(?:ing|ed)|flood ?waters?", 5),
        (r"under ?water|under (?:\d+|a few|several|two|three|four|five|six|ten) (?:feet|foot|ft|inches) of water"
         r"|(?:\d+|several|two|three|four|five|six) (?:feet|ft) of water", 5),
        (r"(?:water|it)(?:'s| is)? (?:rising|coming in(?:side)?|up to)|rising water"
         r"|water (?:over|across|covering) the (?:road|street|curb)|over the curb", 5),
        (r"overflow(?:ed|ing|s)?", 4),
        (r"flood", 4),
        (r"standing water|(?:knee|waist|ankle)[- ]deep", 4),
    ],
    "wind": [
        (r"tornado(?:es)?|funnel cloud|twister", 6),
        (r"roofs? (?:just )?(?:blew|blown|ripped|torn|came|peeled) off", 6),
        (r"hurricanes?|tropical (?:storms?|depressions?|cyclones?)|typhoons?|cyclones?", 5),
        (r"(?:strong|high|damaging|hurricane[- ]force|destructive) winds?|winds? (?:damage|ripping|tearing)", 4),
        (r"trees? (?:is |are )?(?:down|fell|fallen|snapped|uprooted)|(?:fell|fallen|downed|uprooted|snapped) trees?", 4),
        (r"thunder ?storms?|(?:severe|big|huge|bad|major|massive|strong|violent) storms?"
         r"|(?:the |a )?storm (?:is|was|has|hit|hits|hitting|coming|came|damage|knocked|took)", 3),
        (r"gusts?|windy", 2),
    ],
    "outage": [
        (r"transformer (?:just )?(?:blew|exploded|blown|popped)", 5),
        (r"power outages?|outages?", 4),
        (r"no (?:power|electricity)|without (?:power|electricity)|lost (?:power|electricity)"
         r"|power(?:'s| is| has| was)?(?: been| still| all)* (?:out|off|gone)"
         r"|(?:power|electricity)(?: just| has| had| all| suddenly)* (?:went|goes|going|cut) (?:out|off)"
         r"|electricity(?:'s| is| has| was)?(?: been| still| all)* (?:out|off|gone)"
         r"|lights(?: are| went| still| have been| been| all)* (?:out|off)|blackout"
         r"|(?:whole )?(?:block|street|neighborhood|area)(?: is| was)?(?: still| all)* dark"
         r"|(?:day|night) (?:two|three|four|\d+) without (?:power|electricity)", 4),
    ],
    "downed_line": [
        (r"(?:power|electric(?:al)?|utility|live) (?:lines?|wires?|cables?)|downed (?:power )?lines?"
         r"|lines? (?:is |are )?(?:sparking|arcing)|sparking (?:lines?|wires?)"
         r"|sparks? (?:at|from|on|coming from|near) (?:the |a )?(?:pole|line|lines|wire|wires|transformer)"
         r"|(?:utility |power )?poles? (?:is |are )?(?:down|snapped|fell)|(?:fallen|downed|snapped) (?:utility |power )?poles?", 6),
    ],
    "road_closure": [
        (r"road(?:'s| is)? (?:closed|blocked|impassable|shut)|roads? (?:are )?(?:closed|blocked)"
         r"|street(?:'s| is)? (?:closed|blocked)|road ?block(?:ed)?|road closures?|closed (?:road|street)s?"
         rf"|(?:blocking|blocks|blocked|closing|closed|across) (?:off )?(?:the |our |my |both )?{_ROADWORD}\b"
         r"|can'?t get (?:through|down|past|out)|impassable|detour|washed out|sinkhole", 5),
        (rf"(?:blocking|blocked|closed|across) [\w' ]{{0,30}}?\b{_ROADWORD}\b", 5),
        (r"(?:is|are|was) (?:closed|blocked)(?: off)?", 5),
        (r"blocking|blocked", 4),
        (r"crash|wreck|accident", 3),
    ],
    "evacuation": [
        (r"mandatory evacuations?|evacuation orders?|ordered to evacuate|evacuate (?:now|immediately)"
         r"|evacuation (?:notice|warning|zone)s?", 6),
        (r"evacuat(?:e|ed|es|ing|ion|ions)", 5),
        (r"(?:leave|get out) (?:now|immediately)", 4),
    ],
    "fire": [
        (r"wildfire|brush fire|house fire|structure fire|on fire|fire (?:trucks?|department|crews?)|flames|burning", 5),
        (r"fire|explosion", 5),
        (r"smoke", 3),
    ],
}

URGENCY = [r"(?:right )?now", r"immediately", r"evacuate", r"urgent(?:ly)?", r"asap", r"hurry", r"emergency",
           r"help", r"911", r"sos", r"get out", r"leave now"]
QUESTION_RUMOR = r"\bis it true\b|\bis (?:this|that) (?:true|real)\b|\bheard (?:that|a rumou?r)\b|\brumou?r\b" \
                 r"|\bcan (?:anyone|someone) confirm\b"
NEGATORS = {"no", "not", "isn't", "isnt", "aren't", "arent", "wasn't", "wasnt", "weren't", "never", "zero",
            "don't", "dont", "doesn't", "doesnt", "didn't", "didnt", "nothing", "without"}
NEGATION_SPAN = 3

LIFE_SAFETY = {
    "trapped": r"\btrapped\b|\bstranded\b|\bneeds? (?:a )?rescue\b|\brescue (?:us|me|them|him|her)\b"
               r"|\bcan'?t get out\b|\bcannot get out\b|\bdrowning\b"
               r"|\bstuck (?:inside|in (?:the|her|his|their|my|our) (?:car|house|home|attic|truck))\b",
    "medical": r"\boxygen (?:machine|concentrator|tank)s?\b|\bon oxygen\b|\bdialysis\b|\bventilator\b|\bcpap\b"
               r"|\bmedical (?:equipment|device)s?\b|\blife support\b|\binsulin\b|\bnebuli[sz]er\b",
    "injured": r"\binjured\b|\bbleeding\b|\bunconscious\b|\bnot breathing\b|\bheart attack\b|\bbadly hurt\b"
               r"|(?<!\bnobody )(?<!\bno one )(?<!\bno-one )\b(?:people|someone|somebody|person|kids?|child(?:ren)?"
               r"|baby|man|woman|neighbou?rs?|family|mom|mother|dad|father|wife|husband|son|daughter|grandma|grandpa"
               r"|he|she|they|we|inside|seriously|really|got|gets|getting|is|are|was|were|been|being) hurt\b"
               r"|\bunresponsive\b|\bcan'?t breathe\b",
    "help": r"\bhelp us\b|\bsend help\b|\bsos\b|\bplease help\b",
}

SCAM_CUES = {
    "payment": r"\bpay\b(?! attention)|\bpaying\b(?! attention)|\b(?:send|make) (?:a |the )?payment\b|\$\s?\d|\b\d+ ?dollars\b|\bvenmo\b"
               r"|\bcash ?app\b|\bzelle\b|\bpaypal\b|\bbitcoin\b|\bcrypto\b|\bwire (?:money|transfer)\b",
    "fee": r"\bfees?\b|\bdeposit\b|\bprocessing charge\b|\breconnect(?:ion)? (?:fee|charge)\b",
    "gift_card": r"\bgift ?cards?\b|\b(?:itunes|google play|steam|apple) cards?\b",
    "link": r"https?://|\bwww\.|\bbit\.ly\b|\btinyurl\b|\bclick (?:here|the link|this link|below)\b"
            r"|\btap (?:here|the link)\b|\blink (?:in|below|above)\b|\bdm (?:me|us)\b"
            r"|\b[a-z0-9-]+\.(?:com|net|org|info|xyz|ly|co|biz|top)\b",
    "restore_faster": r"\brestor\w*(?: \w+)?(?: \w+)? (?:faster|first|sooner|quicker|quickly|today)\b"
                      r"|\bpriority (?:restor\w*|service|list)\b|\b(?:skip|jump) the (?:line|queue)\b"
                      r"|\bfront of the (?:line|queue)\b|\b(?:faster|quicker|priority|expedited) (?:restoration|reconnection)\b"
                      r"|\b(?:get|have) (?:your )?power back (?:faster|first|sooner|today)\b",
    "account": r"\baccount (?:number|#|info|details)\b|\bverify your (?:account|identity)\b|\blogin details\b",
    "ssn": r"\bssn\b|\bsocial security(?: number)?\b|\brouting number\b|\bcard number\b"
           r"|\b(?:bank|card) (?:details|info)\b|\bpassword\b|\bpin number\b",
}
SCAM_WARNING = (r"\bnever (?:ask|charge|call|require|text|request)s?\b|\bwill not (?:ask|charge)\b"
                r"|\bwon'?t (?:ask|charge)\b|\bdon'?t (?:pay|click|share your)\b|\bdo not (?:pay|click|share your)\b"
                r"|\bscam (?:alert|warning)\b|\bbeware\b|\bwatch out for\b|\breport (?:the |this |any )?scams?\b"
                r"|\bis a scam\b|\bit'?s a scam\b")
SCAM_ASK = {"payment": "money", "fee": "a fee", "gift_card": "gift cards", "account": "account details",
            "ssn": "an SSN or bank details"}
SCAM_LURE = {"link": "a link", "restore_faster": "faster power restoration"}

MAX_TEXT = 5000
CLAIM_MIN = 4


def _rx(p: str) -> re.Pattern:
    return re.compile(rf"(?<![\w$])(?:{p})(?![\w])", re.I)


_GAZ_RX = [(re.compile(rf"(?<![\w])(?:{p})(?![\w])", re.I), zone, spec) for p, zone, spec in GAZETTEER]
_LEX_RX = {t: [(_rx(p), w, p) for p, w in terms] for t, terms in LEXICON.items()}
_URG_RX = [_rx(p) for p in URGENCY]
_RUMOR_RX = re.compile(QUESTION_RUMOR, re.I)
_LIFE_RX = {k: re.compile(p, re.I) for k, p in LIFE_SAFETY.items()}
_SCAM_RX = {k: re.compile(p, re.I) for k, p in SCAM_CUES.items()}
_SCAM_WARN_RX = re.compile(SCAM_WARNING, re.I)
_WORD_RX = re.compile(r"[\w']+")


@dataclass
class Place:
    text: str
    zone: str
    specificity: int
    start: int


@dataclass
class TextResult:
    importance: int
    topic: str | None
    zone: str | None
    zone_assumed: bool
    place: str | None
    hazard: int = 0
    urgency: int = 0
    location: int = 0
    question: int = 0
    negation: int = 0
    topics: list[str] = field(default_factory=list)
    life_kinds: list[str] = field(default_factory=list)
    terms: list[str] = field(default_factory=list)
    negated: list[str] = field(default_factory=list)
    topic_weights: dict[str, int] = field(default_factory=dict)
    scam: bool = False
    scam_cues: list[str] = field(default_factory=list)
    life_safety: bool = False
    is_question: bool = False

    def as_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("importance", "topic", "topics", "life_kinds", "zone", "zone_assumed",
                                              "place", "hazard",
                                              "urgency", "location", "question", "negation", "terms", "negated",
                                              "scam", "scam_cues", "life_safety", "is_question")}


def find_places(text: str) -> list[Place]:
    """Gazetteer hits; where two overlap ("Levy Park" vs "Levy") the longer one wins."""
    hits = [(m.start(), m.end(), zone, spec) for rx, zone, spec in _GAZ_RX for m in rx.finditer(text)]
    hits.sort(key=lambda h: (h[0], -(h[1] - h[0])))
    out, end = [], -1
    for a, b, zone, spec in hits:
        if a >= end:
            out.append(Place(text[a:b], zone, spec, a))
            end = b
    return out


def claimed_zone(places: list[Place]) -> Place | None:
    """Most specific place wins; then the zone named most often; then the first mention."""
    if not places:
        return None
    top = max(p.specificity for p in places)
    best = [p for p in places if p.specificity == top]
    counts: dict[str, int] = {}
    for p in best:
        counts[p.zone] = counts.get(p.zone, 0) + 1
    zone = max(counts, key=lambda z: (counts[z], -min(p.start for p in best if p.zone == z)))
    return next(p for p in best if p.zone == zone)


def _negated(text: str, start: int) -> bool:
    before = _WORD_RX.findall(text[max(0, start - 60):start].lower())
    return any(w in NEGATORS for w in before[-NEGATION_SPAN:])


def scam_check(text: str) -> tuple[bool, list[str]]:
    """-> (is scam, cue categories found). No warning wording, and one of: gift cards, an SSN / bank
    details, a request for money or details together with a link or "restore faster", or account
    details together with a payment."""
    cues = [k for k, rx in _SCAM_RX.items() if rx.search(text)]
    if not cues or _SCAM_WARN_RX.search(text):
        return False, cues
    asks = [c for c in cues if c in SCAM_ASK]
    lures = [c for c in cues if c in SCAM_LURE]
    scam = ("gift_card" in cues or "ssn" in cues or (bool(asks) and bool(lures))
            or ("account" in cues and "payment" in cues))
    return scam, cues


def analyze(text: str, poster_zone: str | None = None) -> TextResult:
    text = (text or "")[:MAX_TEXT]
    scam, cues = scam_check(text)

    weights: dict[str, int] = {}
    terms, negated = [], []
    for topic, rxs in _LEX_RX.items():
        best, hits = 0, 0
        for rx, w, _ in rxs:
            for m in rx.finditer(text):
                if _negated(text, m.start()):
                    negated.append(m.group(0))
                    continue
                terms.append(m.group(0))
                hits += 1
                best = max(best, w)
                break
        if best:
            weights[topic] = min(6, best + (1 if hits >= 2 else 0))
    topic = None
    if weights:
        topic = max(weights, key=lambda t: (weights[t], -TOPIC_PRIORITY.index(t)))
    hazard = weights.get(topic, 0) if topic else 0

    urg = sum(1 for rx in _URG_RX if rx.search(text))
    urgency = min(2, urg)

    places = find_places(text)
    place = claimed_zone(places)
    location = place.specificity if place else 0

    is_question = "?" in text or bool(_RUMOR_RX.search(text))
    question = (3 if _RUMOR_RX.search(text) else 2) if is_question else 0
    negation = 1 if negated else 0

    life_kinds = [k for k, rx in _LIFE_RX.items() if rx.search(text)]
    life = bool(life_kinds)
    importance = max(0, min(10, hazard + urgency + location - question - negation))
    if hazard:
        importance = max(importance, CLAIM_MIN)
    if life:
        importance = max(importance, CLAIM_MIN)
        if topic is None:
            topic = "life_safety"

    zone = place.zone if place else poster_zone
    order = sorted(weights, key=lambda t: (-weights[t], TOPIC_PRIORITY.index(t)))
    topics = order + [k for k in life_kinds if k in ("trapped", "medical")]
    return TextResult(importance=importance, topic=topic, zone=zone, zone_assumed=place is None,
                      topics=topics, life_kinds=life_kinds,
                      place=place.text if place else None, hazard=hazard, urgency=urgency, location=location,
                      question=question, negation=negation, terms=terms, negated=negated, topic_weights=weights,
                      scam=scam, scam_cues=cues, life_safety=life, is_question=is_question)
