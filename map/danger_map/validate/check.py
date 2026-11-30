"""The validation step after detect, live app only: the pipeline for one post.

    detect (rule tag)  ->  resources.select  ->  evidence (rules, official-only values)  ->  summarize
                       ->  judge (small local model, skipped by the rules below)  ->  final tag

``Validator`` is called by Feed.submit between detect and the feed (Feed.validator), so the final tag
is what the feed, the help pins and the score impact use. ``final_tag`` is the pure rule table.

Judge skips, in this order (a closed list): scam, AI marker, importance < 4, no resource
for the topic, no evidence other than "unavailable", a clear confirmation (strong support, no
contradiction: evidence.summarize's ``clear_confirmation``). A question is judged with a claim line
that says so (make_claim(question=True)). The model DOES run on strong
contradictions: its job there is to say whether the evidence addresses this claim. A timeout, a
load failure or PONDER_LLM=off leaves the verdict null and the note says the check used rules only.

Final tag (start from detect's tag, change it at most one step). Rule: a post
that official data clearly contradicts is misinformation (MISLEADING), and posts are not eased just
because feeds can lag.
  a MISLEADING that rests only on CONTRADICTS_OFFICIAL (no SCAM, AI_MEDIA, COPY_PASTE, NON_LOCAL or
  NON_LOCAL_SOURCE) stays MISLEADING (model contradicts, or unavailable), except:
    question                                         -> UNVERIFIED [CONFLICTS_WITH_OFFICIAL] "a question, not a report"
    the model says unrelated or insufficient         -> UNVERIFIED [CONFLICTS_WITH_OFFICIAL] (it does not address it;
      "insufficient" does not count when the City outage map shows no outage in the whole map area:
      summary.map_wide_absence; a lagging map is not accepted as a reason)
    some official fact supports it (mixed evidence)  -> UNVERIFIED [CONFLICTS_WITH_OFFICIAL] (not clearly false)
    2+ independent local reports in the 30-min window, on a topic whose feed lags (outage, downed line,
      road closure; never a declared event such as a hurricane) -> UNVERIFIED [CONFLICTS_WITH_OFFICIAL]
    road closure, local, no strong contradiction     -> UNVERIFIED [CONFLICTS_WITH_OFFICIAL] (FL511 misses city streets)
  then the one-step table:
    UNVERIFIED, strong support (or weak support and the model says supports), no strong contradiction -> LIKELY
    LIKELY, strong support and the model says supports                                               -> VERIFIED
    VERIFIED / LIKELY, strong contradiction and the model says contradicts                           -> one step down
    UNVERIFIED, strong contradiction, no supporting fact, not corroborated (above), not a question,
      not life safety, and the model does not say unrelated / insufficient (no model: no veto)       -> MISLEADING
      [CONTRADICTS_OFFICIAL, EVIDENCE_CONTRADICTS] (e.g. "a hurricane is happening" with no cyclone and no
      tropical watch; "power line down" with no outage in the map area and no storm)
    VERIFIED about one hexagon, point-located topic (outage, downed line, road closure), no official
      support at that hexagon (detect matched it zone-wide, e.g. an outage elsewhere in the box)    -> LIKELY
      [SUPPORT_ELSEWHERE] (for "power outage at location xxx" the outage map must show it there)
  The rules make MISLEADING; the model can only stop it (unrelated / insufficient). Nothing here makes
  DANGER, and a life-safety post is never made MISLEADING.
  Every adjustment adds a reason code: EVIDENCE_SUPPORTS for a step up the table, EVIDENCE_CONTRADICTS
  for a step down and for the relaxes (their evidence stance is contradicts); a relax also swaps
  CONTRADICTS_OFFICIAL for CONFLICTS_WITH_OFFICIAL. A question never affects the score (live_posts.py).
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field

from ..sources.base import parse_time
from . import resources
from .evidence import gather_from_engine, locate, summarize

DANGER, VERIFIED, LIKELY, UNVERIFIED, MISLEADING = "DANGER", "VERIFIED", "LIKELY", "UNVERIFIED", "MISLEADING"
CONTRA = "CONTRADICTS_OFFICIAL"
CONFLICTS = "CONFLICTS_WITH_OFFICIAL"
EV_SUPPORTS = "EVIDENCE_SUPPORTS"
EV_CONTRADICTS = "EVIDENCE_CONTRADICTS"
ELSEWHERE = "SUPPORT_ELSEWHERE"
POINT_TOPICS = {"outage", "downed_line", "road_closure"}
BLOCKING ={"SCAM", "AI_MEDIA", "COPY_PASTE", "NON_LOCAL", "NON_LOCAL_SOURCE"}
IMPORTANCE_MIN = 4
JUDGE_TIMEOUT_S = 6.0
VETO = ("unrelated", "insufficient")
CORROBORATED_MIN = 2
LAG_PRONE = {"outage", "downed_line", "road_closure"}
LAG_TOPICS = {"road_closure"}
CLEAR_CONFIRMATION_COUNTS_AS_SUPPORTS = False

NOTE_QUESTION = "A question, not a report."
NOTE_LAG = "Official data does not show this yet (outage maps and FL511 can lag)."
NOTE_LAG_ROADS = "FL511 lists few city-street closures, so its silence is not enough to call this false."
NOTE_CORROBORATED = "Other local reports say the same, so it is not called misinformation yet."
NOTE_MIXED = "Some official data supports it, so it is not called misinformation."
NOTE_MAP_WIDE = "The City outage map shows no outage anywhere in the map area and there is no storm, so the tag stays."
NOTE_UNADDRESSED = "The official data found does not address this claim."
NOTE_SUPPORTS = "Official data near the post supports it."
NOTE_CONFIRMS = "Official data near the post confirms it."
NOTE_CONTRADICTS = "Official data near the post contradicts it."
NOTE_ELSEWHERE = "Official data shows this elsewhere in the map area, not at this location yet."
NOTE_RULES_ONLY = "Checked with rules only (the model was unavailable)."


@dataclass
class Final:
    tag: str | None
    reasons: list[str] = field(default_factory=list)
    note: str = ""
    rule: str | None = None
    adjusted_from: str | None = None


def _sentence(note: str, extra: str) -> str:
    note = (note or "").strip()
    if not note:
        return extra
    return f"{note if note.endswith(('.', '!', '?')) else note + '.'} {extra}"


def _relaxed(reasons: list[str], single: bool) -> list[str]:
    out = [CONFLICTS if r == CONTRA else r for r in reasons]
    if single and "SINGLE_SOURCE" not in out:
        out.insert(0, "SINGLE_SOURCE")
    return list(dict.fromkeys(out + [EV_CONTRADICTS]))


def _contradiction(summary: dict) -> str:
    """'<source title>: <fact>' for the first strong contradicting fact, or ''."""
    for r in summary.get("resources") or []:
        for f in r.get("facts") or []:
            if f.get("stance") == "contradicts" and f.get("strength") == "strong":
                return f"{r.get('title') or r.get('name')}: {str(f.get('text') or '').rstrip('. ')}"
    return ""


def _misleading_note(note: str, summary: dict) -> str:
    """Detect's lead ("One local report") plus what official data says against the post."""
    lead = (note or "").strip()
    for sep in (";", ". "):
        if sep in lead:
            lead = lead.split(sep, 1)[0]
    fact = _contradiction(summary)
    extra = f"Official data contradicts it: {fact}." if fact else NOTE_CONTRADICTS
    return _sentence(lead.rstrip(". "), extra) if lead else extra


def final_tag(tag: str | None, reasons: list[str], note: str, summary: dict | None, verdict: str | None,
              skipped: str | None = None, *, local: bool, question: bool, life_safety: bool = False,
              single_source: bool = False, cell_post: bool = False, topic: str | None = None,
              corroborated: int = 0) -> Final:
    """The final tag from detect's tag and the evidence. Pure.
    corroborated: detect's independent local reports in the 30-min window, this post included."""
    reasons = list(reasons or [])
    keep = Final(tag, reasons, note)
    if tag is None or summary is None:
        return keep
    s = summary
    strong_sup = bool(s.get("strong_support"))
    strong_con = bool(s.get("strong_contradiction"))
    any_sup = (s.get("counts") or {}).get("supports", 0) > 0 or strong_sup
    says_supports = verdict == "supports" or (CLEAR_CONFIRMATION_COUNTS_AS_SUPPORTS and skipped == "clear_confirmation")
    overridden = verdict == "insufficient" and bool(s.get("map_wide_absence"))
    vetoed = verdict in VETO and not overridden
    crowd = corroborated >= CORROBORATED_MIN and topic in LAG_PRONE

    if tag == MISLEADING:
        if CONTRA not in reasons or set(reasons) & BLOCKING:
            return keep
        relaxed = _relaxed(reasons, single_source)
        if question:
            return Final(UNVERIFIED, relaxed, _sentence(note, NOTE_QUESTION), "question", MISLEADING)
        if vetoed:
            return Final(UNVERIFIED, relaxed, _sentence(note, NOTE_UNADDRESSED), "contradiction_unaddressed",
                         MISLEADING)
        if any_sup:
            return Final(UNVERIFIED, relaxed, _sentence(note, NOTE_MIXED), "mixed_evidence", MISLEADING)
        if crowd:
            return Final(UNVERIFIED, relaxed, _sentence(note, NOTE_CORROBORATED), "corroborated", MISLEADING)
        if local and not strong_con and topic in LAG_TOPICS:
            return Final(UNVERIFIED, relaxed, _sentence(note, NOTE_LAG_ROADS), "weak_contradiction", MISLEADING)
        if overridden:
            return Final(MISLEADING, reasons, _sentence(note, NOTE_MAP_WIDE))
        return keep

    if tag == UNVERIFIED and not strong_con and (strong_sup or (any_sup and verdict == "supports")):
        return Final(LIKELY, reasons + [EV_SUPPORTS], _sentence(note, NOTE_SUPPORTS), "evidence_supports", UNVERIFIED)
    if tag == LIKELY and strong_sup and says_supports:
        return Final(VERIFIED, reasons + [EV_SUPPORTS], _sentence(note, NOTE_CONFIRMS), "evidence_supports", LIKELY)
    if tag in (VERIFIED, LIKELY) and strong_con and verdict == "contradicts":
        down = LIKELY if tag == VERIFIED else UNVERIFIED
        return Final(down, reasons + [EV_CONTRADICTS], _sentence(note, NOTE_CONTRADICTS), "evidence_contradicts", tag)
    if (tag == UNVERIFIED and strong_con and not any_sup and not life_safety and not question
            and not crowd and not vetoed):
        rs = [CONTRA] + [r for r in reasons if r not in (CONTRA, CONFLICTS, "NO_OFFICIAL_DATA")] + [EV_CONTRADICTS]
        why = _misleading_note(note, s)
        return Final(MISLEADING, list(dict.fromkeys(rs)), _sentence(why, NOTE_MAP_WIDE) if overridden else why,
                     "evidence_contradicts", UNVERIFIED)
    if tag == VERIFIED and cell_post and topic in POINT_TOPICS and not s.get("cell_support"):
        return Final(LIKELY, reasons + [ELSEWHERE], _sentence(note, NOTE_ELSEWHERE), "support_elsewhere", VERIFIED)
    return keep


def retag_corroborated(post: dict) -> dict | None:
    """A checked post that is MISLEADING only because official data does not show its claim (reasons
    CONTRADICTS_OFFICIAL, SINGLE_SOURCE, EVIDENCE_CONTRADICTS; not a question), once a later post makes
    2+ independent local reports of it -> the fields that make it UNVERIFIED (rule "corroborated"), as
    final_tag would have tagged it then. Anything else -> None. Pure."""
    reasons = [str(r) for r in post.get("reasons") or []]
    v = post.get("validation") or {}
    if post.get("tag") != MISLEADING or CONTRA not in reasons or set(reasons) & BLOCKING or v.get("question"):
        return None
    if (post.get("topics") or [None])[0] not in LAG_PRONE:
        return None
    rs = list(dict.fromkeys([CONFLICTS if r == CONTRA else r for r in reasons] + [EV_CONTRADICTS]))
    return {"tag": UNVERIFIED, "reasons": rs, "limited": False,
            "note": _sentence(post.get("note") or "", NOTE_CORROBORATED),
            "validation": {**v, "rule": "corroborated", "adjusted_from": MISLEADING}}


def skip_reason(*, scam: bool, ai_marker: bool, importance, covered: bool, summary: dict | None) -> str | None:
    """Why the judge is not asked, or None to ask it."""
    if scam:
        return "scam"
    if ai_marker:
        return "ai_marker"
    try:
        if importance is not None and float(importance) < IMPORTANCE_MIN:
            return "importance"
    except (TypeError, ValueError):
        pass
    if not covered:
        return "no_resource"
    if summary is None or not summary.get("has_evidence"):
        return "no_evidence"
    if summary.get("clear_confirmation"):
        return "clear_confirmation"
    return None


def main_topic(text: dict, topics: list[str]) -> str | None:
    """The claim's topic for the judge's claim line: detect's topic, else the first life kind."""
    t = text.get("topic")
    if t and t != "life_safety":
        return t
    for k in topics or []:
        if k:
            return k
    kinds = text.get("life_kinds") or []
    return {"injured": "medical", "help": None}.get(kinds[0], kinds[0]) if kinds else None


class Validator:
    """Feed.validator for the live app: (post, detect result, location) -> the result with the final
    tag, reasons, note and a ``validation`` record. Never raises: on an internal error the detect
    result is kept and the record says so."""

    def __init__(self, engine, judge=None, timeout_s: float = JUDGE_TIMEOUT_S):
        self.engine, self.judge, self.timeout_s = engine, judge, timeout_s

    async def __call__(self, post: dict, res: dict, loc) -> dict:
        if res.get("error") is not None or not res.get("tag"):
            return {**res, "validation": None}
        try:
            return await self._validate(post, res, loc)
        except Exception as e:  # noqa: BLE001
            return {**res, "validation": {"resources": [], "model": None, "adjusted_from": None, "rule": None,
                                          "skipped": "error", "error": f"{type(e).__name__}: {str(e)[:160]}"}}

    async def _validate(self, post: dict, res: dict, loc) -> dict:
        detail = res.get("detail") or {}
        text = detail.get("text") or {}
        marker = detail.get("marker") or {}
        sources = detail.get("sources") or {}
        topics = [str(t) for t in res.get("topics") or [] if t]
        body = str(post.get("text") or "")
        zone = text.get("zone") or loc.zone
        question = bool(text.get("is_question") or text.get("question"))
        code = loc.code
        local = bool(loc.local and code is not None and 100 <= int(code) <= 199)
        covered = bool(resources.select(topics, body))
        ev = await asyncio.to_thread(gather_from_engine, self.engine, topics, loc.cell, zone, text=body,
                                     specificity=text.get("location"))
        summary = summarize(ev, self.engine.data_now())
        where = locate(loc.cell, zone, self.engine.grid, text.get("location"))
        skip = skip_reason(scam=bool(text.get("scam")), ai_marker=marker.get("result") == "AI_MARKER_FOUND",
                           importance=text.get("importance", res.get("importance")), covered=covered, summary=summary)
        topic = main_topic(text, topics)
        claim = None
        model = None
        if skip is None:
            from .llm import make_claim
            posted = parse_time(post.get("posted_at"))
            when = None
            if posted is not None:
                from ..reports import LOCAL_TZ
                lt = posted.astimezone(LOCAL_TZ)
                when = f"{lt.strftime('%H:%M')} {lt.strftime('%Z')}"
            claim = make_claim(topic, text.get("place") or loc.street, when, zone=zone, question=question)
            if self.judge is not None:
                j = await self.judge.ajudge(body, claim, summary["lines"], timeout_s=self.timeout_s)
                model = {"id": j.get("model"), "verdict": j.get("verdict"), "reason": j.get("reason") or "",
                         "ms": j.get("ms"), "error": j.get("error"), "cached": bool(j.get("cached"))}
            else:
                model = {"id": "off", "verdict": None, "reason": "", "ms": 0, "error": "disabled", "cached": False}
        verdict = model["verdict"] if model else None
        try:
            corroborated = int(sources.get("independent_local") or 0)
        except (TypeError, ValueError):
            corroborated = 0
        out = final_tag(res.get("tag"), res.get("reasons") or [], res.get("note") or "", summary, verdict, skip,
                        local=local, question=question, life_safety=bool(text.get("life_safety")),
                        single_source=bool(sources.get("single_point")),
                        cell_post=where.area == "cell" and where.cell is not None, topic=topic,
                        corroborated=corroborated)
        note = out.note
        if model is not None and verdict is None:
            note = _sentence(note, NOTE_RULES_ONLY)
        validation = {
            "resources": summary["resources"],
            "model": model,
            "adjusted_from": out.adjusted_from,
            "rule": out.rule,
            "skipped": skip,
            "claim": claim,
            "question": question,
            "corroboration": corroborated,
            "where": {"area": where.area, "cell": where.cell, "zone": where.zone,
                      "specificity": text.get("location")},
            "uncovered": resources.uncovered(topics, body),
            "lines": summary["lines"],
            "summary": {k: summary.get(k) for k in ("stance", "strength", "cell_support", "strong_support",
                                                    "strong_contradiction", "weak_only_contradiction",
                                                    "clear_confirmation", "has_evidence", "counts", "unavailable",
                                                    "map_wide_absence")},
            "detect": {"tag": res.get("tag"), "reasons": list(res.get("reasons") or []), "note": res.get("note") or ""},
            "at": summary.get("at"),
        }
        return {**res, "tag": out.tag, "reasons": out.reasons, "note": note, "validation": validation}
