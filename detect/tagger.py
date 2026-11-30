"""Step 5: one tag, first matching rule wins, plus a one-line note and one next step.

    1. scam pattern                                   MISLEADING [SCAM]
    2. supported and (sub-score >= 7 or floor alert)  DANGER    (outage alone never: its score is its age)
    3. supported                                      VERIFIED  (note says so if the image is AI-generated)
    4. AI marker, not supported                       MISLEADING [AI_MEDIA]
    5. copy-paste, or non-local cluster               MISLEADING [COPY_PASTE, NON_LOCAL]
    6. contradicted and < 5 independent local         MISLEADING [CONTRADICTS_OFFICIAL]
    7. >= 5 independent local reports                 LIKELY
    8. everything else                                UNVERIFIED [SINGLE_SOURCE, NON_LOCAL_SOURCE,
                                                                  NO_OFFICIAL_DATA, CONFLICTS_WITH_OFFICIAL]

reasons lists every check code that fired, the deciding rule's codes first: MISLEADING can carry
AI_MEDIA, COPY_PASTE, NON_LOCAL (the cluster), NON_LOCAL_SOURCE (this post, when there is no
non-local cluster) and CONTRADICTS_OFFICIAL together.

Two readings of the rules, both conservative:
  * rule 5's non-local cluster tags the non-local posts in it; a local, independently worded
    post is not called misleading because outsiders are sharing the same story;
  * rule 6 is skipped for a post about a person in danger (trapped, injured, needs rescue):
    sensor feeds cannot see people, so it falls through to UNVERIFIED [CONFLICTS_WITH_OFFICIAL]
    and the next step is to call 911.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from .ai_marker import MarkerResult
from .keywords import SCAM_ASK, TOPIC_NOUN, ZONES, TextResult
from .official_check import OfficialResult, fmt_score, local_clock
from .source_check import SourceResult

DANGER, VERIFIED, LIKELY, UNVERIFIED, MISLEADING = "DANGER", "VERIFIED", "LIKELY", "UNVERIFIED", "MISLEADING"
LIKELY_MIN_LOCAL = 5

COUNTY_PAGE = "Check the county emergency page before moving."
CALL_911 = "If someone is in danger, call 911 now."
STEP_LIFE = {
    "trapped": "Call 911 now and say someone is trapped; give the street and house number.",
    "medical": "If a medical device is about to lose power, call 911 now.",
    "injured": CALL_911,
    "help": CALL_911,
}
STEP_TOPIC_SAFETY = {
    "downed_line": "Stay at least 35 feet away and call 911; treat the line as live.",
    "fire": "Get away from the smoke and call 911.",
}
STEP_DANGER = {
    "flood": "Get to higher ground now; never walk or drive into flood water.",
    "wind": "Shelter in an interior room on the lowest floor, away from windows.",
    "outage": "If you rely on powered medical equipment, go to a shelter now.",
    "road_closure": "Do not drive; stay off the roads.",
    "evacuation": "Leave now by the route officials give.",
}
STEP_VERIFIED = {
    "flood": "Avoid flooded streets and never drive through standing water.",
    "wind": "Stay indoors, away from windows, until the wind drops.",
    "outage": "Report the outage to your utility and keep the fridge closed.",
    "road_closure": "Use another route and follow posted detours.",
    "evacuation": "Follow the evacuation order and leave by the official route.",
}
STEP_LIKELY = {
    "flood": "Avoid the area and don't drive through standing water.",
    "wind": "Stay clear of downed trees and loose debris.",
    "outage": "Report the outage to your utility.",
    "road_closure": "Avoid {place} and use another route.",
    "evacuation": COUNTY_PAGE,
}
STEP_SCAM = "Don't pay or click the link; report the post."
STEP_AI = "Don't share the image; check the danger map for {zone} before acting."
STEP_COPY = "Don't share it; check the county emergency page before moving."

MISSING = {
    "flood": "flood alert or flooding reading",
    "wind": "wind alert or damaging-wind reading",
    "outage": "outage on the utility map",
    "road_closure": "closure on FL511",
    "evacuation": "evacuation order or alert",
}


@dataclass
class TagResult:
    tag: str | None
    reasons: list[str] = field(default_factory=list)
    note: str = ""
    next_step: str | None = None
    rule: int = 0


def _join(items: list[str]) -> str:
    items = [i for i in items if i]
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _zone(z: str | None) -> str:
    return ZONES.get(z or "", "the area")


def _lead(src: SourceResult | None, text: TextResult) -> str:
    if src is None:
        return ""
    q = ", asked as a question" if text.is_question else ""
    if src.single_point:
        who = "One local report" if src.local else "One report from outside the area"
        if src.local and text.zone == "OUT":
            who = "One report"
        if src.posts > 1:
            who = f"{src.posts} posts but one source" + ("" if src.local else ", from outside the area")
        return who + q
    return f"{src.independent} independent reports ({src.independent_local} local) in {src.window_min} min" + q


def _evidence(off: OfficialResult) -> str:
    parts = []
    if off.floor:
        parts.append(f"{off.floor} in effect")
    elif off.alert:
        parts.append(f"{off.alert} in effect")
    if off.score is not None and off.key != "alerts":
        s = f"{off.label} {fmt_score(off.score)}/10"
        if off.key in ("outage", "roads") and off.detail and len(off.detail) <= 60:
            s += f" ({off.detail[0].lower() + off.detail[1:]})"
        parts.append(s)
    return ", ".join(parts) or "official data matches"


def _official_gap(off: OfficialResult, ref: datetime) -> str:
    """Why official data does not confirm the claim, as a clause."""
    t = local_clock(off.as_of, ref)
    if off.status == "contradicted":
        return f"no {MISSING.get(off.topic, 'official report')} for {_zone(off.zone)} as of {t}"
    if off.status == "inconclusive":
        return f"{off.why} for {_zone(off.zone)} as of {t}"
    return off.why or "no official data"


def _step(text: TextResult, tag: str, default: str) -> str:
    for kind, step in STEP_LIFE.items():
        if kind in text.life_kinds:
            return step
    for t in text.topics or [text.topic]:
        if t in STEP_TOPIC_SAFETY:
            return STEP_TOPIC_SAFETY[t]
    return default


def _misleading(primary: list[str], marker: MarkerResult, src: SourceResult | None, off: OfficialResult,
                local: bool) -> list[str]:
    extra = []
    if marker.found:
        extra.append("AI_MEDIA")
    if src is not None and src.copy_paste:
        extra.append("COPY_PASTE")
    if src is not None and src.non_local_cluster:
        extra.append("NON_LOCAL")
    elif not local:
        extra.append("NON_LOCAL_SOURCE")
    if off.status == "contradicted":
        extra.append("CONTRADICTS_OFFICIAL")
    return primary + [r for r in extra if r not in primary]


def decide(text: TextResult, marker: MarkerResult, src: SourceResult | None, off: OfficialResult | None,
           ts: datetime, local: bool = True) -> TagResult:
    """local: the poster's ip_code zone equals the claimed zone."""
    z = _zone(text.zone)
    noun = TOPIC_NOUN.get(text.topic or "", "this")

    if text.scam:
        asks = [SCAM_ASK[c] for c in text.scam_cues if c in SCAM_ASK]
        note = f"Asks for {_join(asks) or 'payment'}"
        if "link" in text.scam_cues:
            note += " via a link"
        if "restore_faster" in text.scam_cues:
            note += " in return for faster power restoration, a common storm scam; utilities never charge for that."
        else:
            note += ", a common storm scam."
        return TagResult(MISLEADING, ["SCAM"], note, STEP_SCAM, 1)

    if off is None:
        raise ValueError("official result needed past step 2")
    t = local_clock(off.as_of, ts)
    ai_note = f" The image is AI-generated ({marker.detail})." if marker.found else ""

    if off.status == "supported":
        if off.danger:
            step = off.next_step or STEP_DANGER.get(off.topic, CALL_911)
            note = f"Confirmed by official data for {z} as of {t}: {_evidence(off)}." + ai_note
            return TagResult(DANGER, [], note, _step(text, DANGER, step), 2)
        note = f"Matches official data for {z} as of {t}: {_evidence(off)}." + ai_note
        return TagResult(VERIFIED, [], note, _step(text, VERIFIED, STEP_VERIFIED.get(off.topic, COUNTY_PAGE)), 3)

    if marker.found:
        why = (f"official data for {z} doesn't confirm {noun} as of {t}" if off.status != "no_data"
               else f"nothing official confirms {noun} ({off.why})")
        note = f"The image is AI-generated ({marker.detail}) and {why}."
        return TagResult(MISLEADING, _misleading(["AI_MEDIA"], marker, src, off, local), note,
                         _step(text, MISLEADING, STEP_AI.format(zone=z)), 4)

    if src is None:
        raise ValueError("source check needed past rule 4")

    if src.copy_paste or (src.non_local_cluster and not src.local):
        reasons = (["COPY_PASTE"] if src.copy_paste else []) + (["NON_LOCAL"] if src.non_local_cluster else [])
        parts = []
        if src.copy_paste:
            parts.append(f"{src.copies} near-identical posts in {src.window_min} min")
        if src.non_local_cluster:
            share = "all" if src.non_local_share >= 0.995 else f"{round(src.non_local_share * 100)}%"
            parts.append(f"{share} of {src.posts} posts from outside {z}" if not src.copy_paste
                         else f"{share} from outside {z}")
        lead = ", ".join(parts)
        note = f"{lead[0].upper() + lead[1:]}; {_official_gap(off, ts)}."
        return TagResult(MISLEADING, _misleading(reasons, marker, src, off, local), note,
                         _step(text, MISLEADING, STEP_COPY), 5)

    if off.status == "contradicted" and src.independent_local < LIKELY_MIN_LOCAL and not text.life_safety:
        miss = MISSING.get(off.topic, "official report")
        score = f" ({off.label} {fmt_score(off.score)}/10)" if off.score is not None and off.key != "alerts" else ""
        note = f"{_lead(src, text)}. No {miss} for {z} as of {t}{score}."
        return TagResult(MISLEADING, _misleading(["CONTRADICTS_OFFICIAL"], marker, src, off, local), note,
                         _step(text, MISLEADING, COUNTY_PAGE), 6)

    if src.independent_local >= LIKELY_MIN_LOCAL:
        reasons = (["CONFLICTS_WITH_OFFICIAL"] if off.status == "contradicted" else []) + \
                  (["NO_OFFICIAL_DATA"] if off.status == "no_data" else [])
        n = f"{src.independent_local}+" if src.independent_local >= 50 else str(src.independent_local)
        note = f"{n} independent local reports in {src.window_min} min; {_official_gap(off, ts)}."
        place = text.place or "the area"
        step = STEP_LIKELY.get(text.topic, COUNTY_PAGE).format(place=place)
        return TagResult(LIKELY, reasons, note, _step(text, LIKELY, step), 7)

    reasons = []
    if src.single_point:
        reasons.append("SINGLE_SOURCE")
    if not src.local and src.independent_local == 0:
        reasons.append("NON_LOCAL_SOURCE")
    if off.status == "no_data":
        reasons.append("NO_OFFICIAL_DATA")
    if off.status == "contradicted":
        reasons.append("CONFLICTS_WITH_OFFICIAL")
    gap = _official_gap(off, ts)
    if off.status == "contradicted" and text.life_safety:
        gap = f"official data shows no {TOPIC_NOUN.get(off.topic or '', 'hazard')} for {z} as of {t}, " \
              f"but sensors can't see people"
    note = f"{_lead(src, text)}; {gap}."
    return TagResult(UNVERIFIED, reasons, note, _step(text, UNVERIFIED, COUNTY_PAGE), 8)
