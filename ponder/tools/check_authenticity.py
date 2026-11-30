"""check_authenticity: compare messages with the signed official registry and report what can be proven.

The honest answer to fake crisis communications is to authenticate the real, not to detect the fake.
This tool never calls a message fake, forged or synthetic: a message without provenance is
"unverified", and every verdict names the official statement it was compared with.

What counts as proof: a signature that verifies with this workspace's key, for the message itself or for
the registry statement a verify code points to (core/signing.row_state). Registry rows whose own signature
does not verify are ignored; rows that are unsigned, or whose key is missing here, can match wording but
never verify and never make their sender 'official' (it is 'listed'); an unsigned row is never called an official
update, and a match to one that carries scam signs is no official match at all. Which statements are in force comes from core/registry.currency; senders and red flags from
core/senders; the life-safety reading from core/lexicon (the same reading as extract_signals).
"""

from __future__ import annotations

import difflib
import functools
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, call_inputs, cap, cut_as_of, device, dumps, ensure_id, geo, get_store, iso, models, ok, pack, parse_time, resolve, roles, save, seconds, sig, signing, sim, snippet, tool
from ..core import lexicon as lexicon_lib
from ..core import registry as registry_lib
from ..core import safety as safety_lib
from ..core import senders as senders_lib
from ..core import text as text_lib
from ..core.data import DATA_EXT, PROTECTED_KINDS, arrival_seconds, looks_like_path
from ..core.evidence import claim_fingerprint, merge_evidence
from ..core.store import handle_name

VERIFIED, MATCHES, ALTERED, NO_MATCH = "verified_official", "matches_official_unverified_channel", "altered_from_official", "no_official_match"
VERDICTS = (VERIFIED, MATCHES, ALTERED, NO_MATCH)
CURRENCY = registry_lib.STATUS_NAMES
REPLY_MAX = 160
BUDGET = 3800
TOP_K = 20
EXPLAINED = 0.8
CONTAIN_MAX_ROWS = 20_000
CONTAIN_MAX_WORK = 20_000_000
SIGNATURE_INVALID, SIGNATURE_UNCHECKED, LOOKALIKE_SENDER, PREDATES_STATEMENT = "SIGNATURE_INVALID", "SIGNATURE_UNCHECKED", "LOOKALIKE_SENDER", "PREDATES_STATEMENT"
UNSIGNED_STATEMENT = "UNSIGNED_STATEMENT"
LISTED = "listed"
_SCAM_SIGNS = ("PAYMENT_REQUEST", "GIFT_CARD", "UNOFFICIAL_LINK")
_PAY_SIGNS = ("PAYMENT_REQUEST", "GIFT_CARD")
_MEDIA_FLAGS = ("RECYCLED_MEDIA", "MEDIA_PLACE_MISMATCH")

_MEDIA_EXT = {
    ".mp3", ".wav", ".m4a", ".aac", ".ogg", ".oga", ".opus", ".flac", ".wma", ".amr",
    ".mp4", ".mov", ".avi", ".mkv", ".webm", ".wmv", ".m4v", ".3gp",
    ".jpg", ".jpeg", ".png", ".gif", ".bmp", ".webp", ".heic", ".heif", ".tif", ".tiff",
}
_PATH_START = re.compile(r"^(?:[A-Za-z]:[\\/]|~|\.{0,2}[\\/]|file://|https?://)")
_PLAIN_NEG = frozenset({"no", "not", "never", "none", "nunca", "nada", "ninguno", "ninguna"})
_NEGATION_EN = ("no", "not", "never", "none", "without", "cannot", "fake", "false", "hoax", "untrue", "debunked", "denied", "denies")
_DENIAL = ("false", "fake", "hoax", "untrue", "not true", "debunked", "incorrect", "misinformation", "no truth", "falso", "falsa", "bulo", "no es cierto", "no es verdad", "desmentido")
_PLEASANTRY = re.compile(r"\b(?:stay|be|keep|remain)\s+safe\b|\bstay\s+tuned\b|\bcu[ií]d(?:ense|ate)\b|\bmant[eé]n(?:gan)?se\s+a\s+salvo\b", re.I)
_COURTESY = frozenset(
    """thanks thank thx ty please pls plz share shared sharing widely everyone folks friends neighbors neighbours forward
    forwarded forwarding fwd fw fyi repost reposting pass along around read important update alert official info
    information heads attention hi hello hey dear ok okay gracias favor por compartan comparte compartir reenviar
    reenviado difundir atencion atención importante""".split()
)
_PERCENT = re.compile(r"(\d)\s*(?:percent|per cent|por ciento)\b", re.I)
_MONTH = "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
_MES = "enero|febrero|marzo|abril|mayo|junio|julio|agosto|sept?iembre|octubre|noviembre|diciembre"
_DATE = re.compile(
    rf"\b(?:{_MONTH})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?(?:,?\s+\d{{4}})?\b"
    rf"|\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTH})\b(?:,?\s+\d{{4}})?"
    rf"|\b\d{{1,2}}\s+de\s+(?:{_MES})(?:\s+de\s+\d{{4}})?\b"
    r"|\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}(?:/\d{2,4})?\b",
    re.I,
)
_CLOCK = re.compile(
    r"\b\d{1,2}(?::\d{2})?\s*(?:[ap]\.\s?m\.?|[ap]\s?m)(?![a-z])|\b\d{1,2}:\d{2}\b|\b(?:noon|midnight|mediod[ií]a|medianoche)\b", re.I
)
_DAY = re.compile(
    r"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday|lunes|martes|mi[eé]rcoles|jueves|viernes|s[aá]bado|domingo"
    r"|today|tonight|tomorrow|yesterday|hoy|mañana|ayer|esta noche)\b",
    re.I,
)
_SPAN = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*(?:-|–|to|a)\s*\d+(?:[.,]\d+)?)?\s*-?\s*"
    r"(seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?|years?|segundos?|minutos?|horas?|d[ií]as?|semanas?|mes(?:es)?|años?)\b",
    re.I,
)
_UNIT = {"sec": "second", "seg": "second", "min": "minute", "hou": "hour", "hr": "hour", "hrs": "hour", "hor": "hour", "day": "day",
         "día": "day", "dia": "day", "wee": "week", "sem": "week", "mon": "month", "mes": "month", "yea": "year", "año": "year"}
_TOKEN = re.compile(r"[A-Za-z0-9]+(?:['’][A-Za-z]+)?")
_URL_RX = re.compile(r"https?://\S+|www\.\S+", re.I)
_STATUS_NEG = r"(?:(?P<neg>\b(?:not|no|never|cannot|nunca|ya no)|\b[a-z]+n['’]t)\s+(?:[\w'’-]+\s+){0,2}?)?"
_WIRE = r"(?:power ?lines?|lines?|wires?|cables?|conductors?|poles?)"
_LIFE_SAFETY = re.compile(
    r"\b(?:(?<![$.,\d-])(?:911|9-1-1)(?![%\d]|[.,]\d)"
    rf"|(?:downed|fallen|live|hanging|dangling|sagging|sparking|arcing|snapped|energized|exposed) (?:power |electric(?:al)? |utility |high[- ]voltage )?{_WIRE}"
    rf"|{_WIRE}\b[^.!?;]{{0,30}}?\b(?:down|downed|fell|fallen|snapped|hanging|dangling|sparking|arcing|on fire"
    r"|(?:on|touching|across|over|blocking|all over) (?:the |a |an |my |our )?(?:ground|road|street|sidewalk|car|truck|fence|house|roof|driveway|yard))"
    r"|arcing|sparks?|sparking|electrocut\w+|electric shock|(?:got|was|were|been|being) shocked|shocked by"
    r"|fires?|(?:wild|brush|bush|grass|scrub|forest|house|structure|range)fires?|firestorms?|fireballs?|flames?|burning|ablaze|blaze|smok(?:e|ing)|smolder\w*|explo(?:sions?|ded?|ding)|blew up"
    r"|gas leaks?|leaking gas|smells? (?:of |like )?gas|gas smell|gas main|carbon monoxide|monoxid[eo]"
    r"|trapped|entrap\w+|pinned|stuck (?:in (?:an? |the )?elevator|inside)|can'?t get out|collaps\w+|drowning"
    r"|flood\w*|storm surge|evacu\w+"
    r"|oxygen|ventilators?|respirators?|breathing machines?|dialysis|life[- ]support|cpap|bipap|nebuli[sz]ers?|feeding pumps?|insulin"
    r"|(?:electric|power) wheelchairs?|medical (?:devices?|equipment)|unconscious|not breathing|can'?t breathe|chest pains?|injur\w+"
    r"|(?:cables?|lineas?|alambres?|postes?|tendido)\b[^.!?;]{0,30}?\b(?:caid[oa]s?|tirad[oa]s?|suelt[oa]s?|rot[oa]s?|en el (?:suelo|piso)|en la (?:calle|carretera))"
    r"|chispas?|incendios?|fuego|en llamas|humo|quemando\w*|exploto|explotaron|fugas? de gas|olor a gas|huele a gas"
    r"|atrapad\w+|encerrad\w+|no (?:puede|pueden|puedo|podemos) salir|inundaci\w+|oxigeno|respirador\w*|dialisis|equipo medico|soporte vital"
    r"|insulina|descarga electrica|inconsciente|no respira|herid[oa]s?)\b"
)
_NOT_DANGER = safety_lib.NOT_DANGER
_NEED = re.compile(
    r"\b(?:oxygen|ventilators?|respirators?|breathing machines?|dialysis|life[- ]support|cpap|bipap|nebuli[sz]ers?|feeding pumps?|insulin"
    r"|(?:electric|power) wheelchairs?|medical (?:devices?|equipment)|medicines?|medications?|prescriptions?"
    r"|oxigeno|respirador\w*|dialisis|equipo medico|soporte vital|insulina|medicinas?|medicamentos?)\b"
)
_SAFETY_REPLY = "Not verified by any official statement, but treat a reported danger as real: stay clear and call 911 if anyone is at risk."
_NEED_REPLY = "Not verified by any official statement. If someone depends on medicine or medical equipment and is at risk, call 911."
_CLOCK_NOTE = "Seen before it was issued: check the clocks."
_LOOKALIKE_PREFIX = "This copy came from a look-alike sender, not {sender}."
_SPANISH = re.compile(r"\b(?:el|la|los|las|del|que|para|por|con|una|est[aá]|su|sus|hay|se|al|en|es|de|y)\b", re.I)


def _plain(body: str) -> str:
    """Lower case, accents removed, wording that only looks like a danger blanked out."""
    plain = "".join(ch for ch in unicodedata.normalize("NFKD", body) if not unicodedata.combining(ch)).lower()
    return _NOT_DANGER.sub(" ", plain)


def _danger(body: str) -> bool:
    """True when the wording reports a danger to life (the broad regex above). String work: CPU."""
    return bool(_LIFE_SAFETY.search(_plain(body)))


def _need_only(body: str) -> bool:
    """True when the wording names a need for medicine or medical equipment and no hazard (fire, wire down, flood, ...)."""
    plain = _plain(body)
    return bool(_NEED.search(plain)) and not _LIFE_SAFETY.search(_NEED.sub(" ", plain))


def _s(value: Any) -> str:
    """A cell as a stripped string; '' for None, NaN, NaT."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _strs(df: pd.DataFrame, col: str | None) -> list[str]:
    return [""] * len(df) if not col else [_s(v) for v in df[col].tolist()]


def _secs(df: pd.DataFrame, col: str | None) -> np.ndarray:
    return seconds(df[col]) if col else np.full(len(df), np.nan)


def _stamp(sec: float) -> str | None:
    return iso(pd.Timestamp(sec, unit="s", tz="UTC")) if np.isfinite(sec) else None


def _text_key(body: str) -> str:
    """What 'the same text' means: canonical signing form, case-insensitive."""
    return signing.normalize_text(body).casefold()


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _refuse_file(value: str, what: str, tables_ok: bool = False) -> None:
    """Refuse a media or file path where message text is expected (this tool reads text only)."""
    token = value.strip().strip("'\"")
    if not token or "\n" in token or len(token) > 400:
        return
    pathish = not re.search(r"\s", token) or bool(_PATH_START.match(token))
    ext = Path(token.split("?")[0]).suffix.lower()
    if pathish and ext in _MEDIA_EXT:
        raise ToolFail(
            f"{what} is a media file ({ext}), not text",
            hint="This tool reads text and provenance only; it cannot inspect audio, video or images. Pass the transcript or caption "
            "as message='...'. To check an attached picture for reuse, pass its hash rows as media= with messages rows carrying media_id.",
        )
    try:
        exists = "/" in token and Path(token).expanduser().is_file()
    except (OSError, ValueError):
        exists = False
    if not tables_ok and pathish and (ext in DATA_EXT or exists):
        raise ToolFail(
            f"{what} is a file path, not the message text",
            hint="Pass the text of the message as message='...'. For a table of messages use messages='<handle or path>'.",
        )


def _members(value: Any) -> list[str]:
    """The report ids of a claim, whether stored as a list or as 'r1,r2'."""
    if isinstance(value, (list, tuple, set, np.ndarray)):
        return [s for s in (_s(v) for v in value) if s]
    if isinstance(value, str):
        return [p.strip() for p in value.strip("[]").replace('"', "").replace("'", "").split(",") if p.strip()]
    return []


@dataclass(frozen=True)
class _Policy:
    flags: senders_lib.FlagRules
    senders: senders_lib.SenderRules
    match_sim: float
    altered_sim: float
    shared_words: float
    related_sim: float
    related_words: int
    near_margin: float
    phash_bits: float
    recycled_days: float
    place_km: float
    issue_skew_s: float
    negation: re.Pattern[str]
    denial: re.Pattern[str]
    status: re.Pattern[str] | None
    status_stems: tuple[str, ...]
    areas: tuple[re.Pattern[str], ...]
    replies: dict[str, str]
    media_lr: dict[str, float]
    known_official: tuple[str, ...] = ()


def _status_pattern(words: list[str]) -> tuple[re.Pattern[str] | None, tuple[str, ...]]:
    """Status words ('lifted', 'all clear', 'levantad*') as one pattern, longest first; '*' ends a stem."""
    alts, stems = [], []
    for w in sorted({str(w).strip().lower() for w in words if str(w).strip()}, key=lambda w: (-len(w), w)):
        stem = w.endswith("*")
        body = w.rstrip("*")
        if not body:
            continue
        rx = r"\s+".join(re.escape(part) for part in body.split())
        alts.append(rx + (r"\w*" if stem else ""))
        if stem:
            stems.append(body)
    if not alts:
        return None, ()
    return re.compile(_STATUS_NEG + r"\b(?P<word>" + "|".join(alts) + r")\b", re.I), tuple(sorted(stems, key=lambda s: (-len(s), s)))


def _policy(ref: Any) -> _Policy:
    """Load the red-flag policy: the default pack, overlaid section by section with a named, file or inline pack."""
    merged = senders_lib.redflags_pack(ref)
    hint = senders_lib.PACK_HINT
    flag_rules = senders_lib.flag_rules(merged)
    sender_rules = senders_lib.sender_rules(merged)
    try:
        limits, changes = (merged.get(k) or {} for k in ("limits", "changes"))
        words = sorted({*_NEGATION_EN, *(str(w).lower() for w in changes.get("negation_words", []))}, key=lambda w: (-len(w), w))
        status, stems = _status_pattern(list(changes.get("status_words", [])))
        denials = sorted({*_DENIAL, *(str(w).strip().lower() for w in changes.get("denial_words", []) if str(w).strip())}, key=lambda w: (-len(w), w))
        media_lr = {str(k): float(v) for k, v in (merged.get("media_lr") or {}).items() if not str(k).startswith("_")}
        return _Policy(
            flags=flag_rules,
            senders=sender_rules,
            match_sim=float(limits.get("match_similarity", 0.95)),
            altered_sim=float(limits.get("altered_similarity", 0.6)),
            shared_words=float(limits.get("shared_words", 0.5)),
            related_sim=float(limits.get("related_similarity", 0.75)),
            related_words=max(1, int(limits.get("related_words", 3))),
            near_margin=max(0.0, float(limits.get("near_margin", 0.05))),
            phash_bits=float(limits.get("phash_hamming", 10)),
            recycled_days=float(limits.get("recycled_days", 30)),
            place_km=float(limits.get("place_km", 50)),
            issue_skew_s=max(0.0, float(limits.get("issue_skew_s", 300))),
            negation=re.compile(r"\b(?:" + "|".join(map(re.escape, words)) + r")\b|\b\w+n['’]t\b", re.I),
            denial=re.compile(r"\b(?:" + "|".join(r"\s+".join(map(re.escape, w.split())) for w in denials) + r")\b", re.I),
            status=status,
            status_stems=stems,
            areas=tuple(re.compile(str(p)) for p in changes.get("area_patterns", [])),
            replies={k: str(v) for k, v in (merged.get("replies") or {}).items() if k != "_about"},
            media_lr={"RECYCLED_MEDIA": 0.2, "MEDIA_PLACE_MISMATCH": 0.3, **media_lr},
            known_official=tuple(str(v).strip() for v in ((merged.get("sender") or {}).get("known_official") or []) if str(v).strip()),
        )
    except re.error as exc:
        raise ToolFail(f"redflags pack has an invalid pattern: {exc}", hint=hint) from exc
    except (TypeError, ValueError, AttributeError) as exc:
        raise ToolFail(f"redflags pack is malformed: {exc}", hint=hint) from exc


@functools.lru_cache(maxsize=1)
def _code_line() -> re.Pattern[str]:
    """A trailing verify-code line as the templates pack writes it ('Verify: K7Q2MA', 'VERIFICAR: K7Q2MA'), any language."""
    forms: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            parts = node.get("parts")
            if isinstance(parts, dict) and isinstance(parts.get("code"), str) and "{verify_code}" in parts["code"]:
                forms.add(parts["code"].strip().lower())
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    try:
        walk(pack("templates"))
    except ToolFail:
        pass
    forms = forms or {"verify: {verify_code}"}

    def loose(text: str) -> str:
        return r"\s*".join(re.escape(part) for part in text.split())

    alts = []
    for form in sorted(forms, key=lambda f: (-len(f), f)):
        before, _, after = form.partition("{verify_code}")
        alts.append(loose(before) + r"\s*([A-Za-z0-9]{6})" + (r"\s*" + loose(after) if after.strip() else ""))
    return re.compile(r"(?:^|(?<=[\s.!?;:,|)\]-]))[\s|;,-]*(?:" + "|".join(alts) + r")\s*\.?\s*$", re.I)


@dataclass
class _Registry:
    ids: list[str]
    bodies: list[str]
    keys: list[str]
    senders: list[str]
    channels: list[str]
    times: np.ndarray
    expires: np.ndarray
    supersedes: list[str]
    signatures: list[str]
    key_ids: list[str]
    codes: list[str]
    areas: list[str]
    trust: list[str] = field(default_factory=list)
    topics: list[str] = field(default_factory=list)
    kinds: list[str] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.ids)

    def trusted(self, i: int) -> str:
        return self.trust[i] if i < len(self.trust) else signing.UNSIGNED

    def signed_form(self, i: int) -> str:
        """The wording exactly as it was signed (case kept): what a verify code vouches for."""
        return signing.normalize_text(self.bodies[i])

    def by_signature(self) -> dict[str, int]:
        return {s: i for i, s in reversed(list(enumerate(self.signatures))) if s}

    def by_code(self) -> dict[str, list[int]]:
        out: dict[str, list[int]] = {}
        for i, c in enumerate(self.codes):
            if c:
                out.setdefault(c, []).append(i)
        return out


def _missing_registry(name: str) -> ToolFail:
    found = signing.registries()
    if found and len(found) <= 8:
        hint = f"Official registries in the workspace: {found}; pass registry='{found[0]}', or issue statements under '{name}' with sign_message."
    elif found:
        hint = f"{len(found)} official registries in the workspace. {get_store().suggest(name)} Pass registry='<one of them>', or issue statements under '{name}' with sign_message."
    else:
        hint = f"Issue official statements with sign_message, or load them with load_data(source, name='{name}'). {get_store().suggest(name)}"
    return ToolFail(f"no official registry named '{name}'", hint=hint)


def _load_registry(registry: Any, as_of: str | None) -> tuple[_Registry, list[str]]:
    """The registry rows issued by as_of, with the trust of each row. Rows whose signature does not verify are dropped."""
    if isinstance(registry, str):
        name = handle_name(registry)
        if name and not get_store().has(name) and not looks_like_path(name) and name[:1] not in "[{":
            raise _missing_registry(name)
    table = resolve(registry, what="registry")
    found = roles(table)
    text_col = "text" if "text" in table.columns else found.text
    if not text_col:
        raise ToolFail(
            "registry has no text column",
            hint=f"Columns: {list(map(str, table.columns))[:20]}. Expected official statements: statement_id, time, channel, sender, text, "
            "supersedes, expires_at, signature, key_id, verify_code.",
        )
    time_col = "time" if "time" in table.columns else (found.time if found.time != "expires_at" else None)
    table = cut_as_of(table, as_of, time_col)
    if "statement_id" in table.columns:
        id_col = "statement_id"
    else:
        table, id_col = ensure_id(table)
    notes: list[str] = []
    bodies = _strs(table, text_col)
    keep = [i for i, b in enumerate(bodies) if b]
    if len(keep) < len(bodies):
        notes.append(f"{len(bodies) - len(keep)} registry rows skipped: no text")
        table = table.iloc[keep].reset_index(drop=True)
        bodies = [bodies[i] for i in keep]

    def col(name: str, fallback: str | None = None) -> str | None:
        return name if name in table.columns else fallback

    reg = _Registry(
        ids=_strs(table, id_col),
        bodies=bodies,
        keys=[_text_key(b) for b in bodies],
        senders=_strs(table, col("sender", found.source)),
        channels=_strs(table, col("channel", found.source_type)),
        times=_secs(table, time_col),
        expires=_secs(table, col("expires_at")),
        supersedes=_strs(table, col("supersedes")),
        signatures=_strs(table, col("signature")),
        key_ids=_strs(table, col("key_id")),
        codes=_strs(table, col("verify_code")),
        areas=_strs(table, col("area")),
        topics=_strs(table, col("topic", "subject" if "subject" in table.columns else None)),
        kinds=_strs(table, col("kind", "level" if "level" in table.columns else None)),
    )
    trust = [
        signing.row_state(reg.bodies[i], reg.channels[i], reg.senders[i], float(reg.times[i]), reg.signatures[i], reg.key_ids[i] or "default", reg.codes[i])
        for i in range(len(reg))
    ]
    bad = [i for i, t in enumerate(trust) if t == signing.INVALID]
    if bad:
        shown = ", ".join(reg.ids[i] for i in bad[:5]) + (" ..." if len(bad) > 5 else "")
        notes.append(
            f"{_plural(len(bad), 'registry row')} ignored: {'its signature does' if len(bad) == 1 else 'their signatures do'} not verify "
            f"with this workspace's key (ids: {shown})"
        )
        good = [i for i in range(len(reg)) if trust[i] != signing.INVALID]
        for name in ("ids", "bodies", "keys", "senders", "channels", "supersedes", "signatures", "key_ids", "codes", "areas", "topics", "kinds"):
            values = getattr(reg, name)
            setattr(reg, name, [values[i] for i in good])
        reg.times, reg.expires = reg.times[good], reg.expires[good]
        trust = [trust[i] for i in good]
    reg.trust = trust
    lost = sorted({reg.key_ids[i] or "default" for i, t in enumerate(trust) if t == signing.UNCHECKED})
    if lost:
        n_lost = trust.count(signing.UNCHECKED)
        notes.append(
            f"{_plural(n_lost, 'registry row')} cannot be checked: no public key {lost} in this workspace (copy keys/<key_id>.pub.pem "
            "into it); they can match wording but never verify"
        )
    reg.codes = [signing.normalize_code(c) for c in reg.codes]
    return reg, notes


def _currency(reg: _Registry, at: float, notes: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Per statement: status (0 current, 1 superseded, 2 expired, 3 not yet issued) and the row of the statement in
    force at the end of its replacement chain (-1: none). One rule for every tool: core.registry.currency."""
    if not len(reg):
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    level = {signing.VALID: 2, signing.UNCHECKED: 1}
    rows_of: dict[str, list[int]] = {}
    for i, sid in enumerate(reg.ids):
        rows_of.setdefault(sid, []).append(i)
    links, weak = list(reg.supersedes), []
    for i, target in enumerate(links):
        mine = level.get(reg.trusted(i), 0)
        if target and any(level.get(reg.trusted(j), 0) > mine for j in rows_of.get(target, []) if j != i):
            links[i] = ""
            weak.append(f"{reg.ids[i]} -> {target}")
    if notes is not None and weak:
        notes.append(
            f"{_plural(len(weak), 'supersedes link')} ignored: the replacing row is not signed here but the row it replaces is "
            f"({'; '.join(weak[:3])}{' ...' if len(weak) > 3 else ''}); issue replacements with sign_message"
        )
    cur = registry_lib.currency(reg.ids, reg.times, links, reg.expires, at)
    if notes is not None and cur.ignored:
        shown = "; ".join(f"{reg.ids[i]} -> {target} ({reason})" for i, target, reason in cur.ignored[:3])
        notes.append(f"{_plural(len(cur.ignored), 'supersedes link')} ignored: {shown}{' ...' if len(cur.ignored) > 3 else ''}")
    return cur.status.astype(np.int64), cur.final.astype(np.int64)


_TRUST_LEVEL = {signing.VALID: 2, signing.UNCHECKED: 1, signing.UNSIGNED: 0}


@dataclass
class _Rivals:
    """In-force statements that disagree (core.registry.conflict_pairs: the same topic and area, different kinds,
    both current, no supersedes link between them): who disagrees with whom, and which one a reply puts forward."""

    of: dict[int, list[int]]

    def protect(self, reg: _Registry, now: int) -> tuple[int, list[int]]:
        """(the statement to quote in place of `now`, every statement of the disagreement, oldest first).

        A reply never settles a disagreement toward the less protective statement: of `now` and the statements in
        force that disagree with it (and are at least as trusted), the most protective kind wins (core.registry.
        restrictive: ORDER before WARNING before ALL_CLEAR), then the latest. Without a disagreement: (now, [])."""
        if now < 0 or now not in self.of:
            return now, []
        group = sorted({now, *self.of[now]}, key=lambda i: (np.nan_to_num(reg.times[i], nan=-np.inf), i))
        best = min(group, key=lambda i: (registry_lib.restrictive(reg.kinds[i]), -np.nan_to_num(reg.times[i], nan=-np.inf), -i))
        return best, group


def _rivals(reg: _Registry, status: np.ndarray) -> _Rivals:
    """The disagreements among the statements current at the moment of judgement (string work on a few rows: CPU)."""
    if not len(reg) or not any(reg.kinds):
        return _Rivals({})
    scope = [registry_lib.scope_key(t, a, k) for t, a, k in zip(reg.topics or [""] * len(reg), reg.areas, reg.kinds)]
    out: dict[int, list[int]] = {}
    for i, j in registry_lib.conflict_pairs(status == registry_lib.CURRENT, scope):
        ti, tj = _TRUST_LEVEL.get(reg.trusted(i), 0), _TRUST_LEVEL.get(reg.trusted(j), 0)
        if tj >= ti:
            out.setdefault(i, []).append(j)
        if ti >= tj:
            out.setdefault(j, []).append(i)
    return _Rivals(out)


def _number_key(token: str) -> str:
    body = token.replace(",", "").lstrip("+")
    mark = ("$" if "$" in body else "") + ("%" if body.endswith("%") else "")
    digits = body.replace("$", "").rstrip("%")
    try:
        return mark + (str(int(digits)) if digits.lstrip("-").isdigit() else repr(float(digits)))
    except ValueError:
        return mark + digits


def _span_key(m: re.Match[str]) -> str:
    unit = m.group(1).lower()
    amount = "-".join(n.replace(",", ".") for n in re.findall(r"\d+(?:[.,]\d+)?", m.group(0)))
    return f"{amount} {_UNIT.get(unit[:3], _UNIT.get(unit.rstrip('s'), unit))}"


def _status_key(m: re.Match[str], stems: tuple[str, ...]) -> str:
    word = " ".join(m.group("word").lower().split())
    word = next((s for s in stems if word.startswith(s)), word)
    return ("not " if m.group("neg") else "") + word


def _facts(body: str, cfg: _Policy, vocab: re.Pattern[str] | None) -> dict[str, list[tuple[Any, ...]]]:
    """The checkable facts in a text as (comparison key, as written), by kind. Each span is consumed once.

    Ids (PIN-E102, O05) and status words (lifted, drill, all clear, with a negation in front of them) come
    first, whatever the registry's vocabulary. 'words' is what is left: (lower case, as written, is a
    capitalised word in mid-sentence) per word, so place names that are added stand out.
    """
    s = _PERCENT.sub(r"\1%", signing.normalize_text(body))
    s = _PLEASANTRY.sub(lambda m: " " * len(m.group(0)), s)
    written = s

    def take(rx: re.Pattern[str], key: Any) -> list[tuple[str, str]]:
        nonlocal s
        got: list[tuple[str, str]] = []

        def blank(m: re.Match[str]) -> str:
            got.append((key(m), " ".join(m.group(0).split())))
            return " " * len(m.group(0))

        s = rx.sub(blank, s)
        return got

    def lower(m: re.Match[str]) -> str:
        return " ".join(m.group(0).lower().split())

    out: dict[str, list[tuple[Any, ...]]] = {"id": take(text_lib.ID_TOKEN, lambda m: m.group(0))}
    out["status"] = take(cfg.status, lambda m: _status_key(m, cfg.status_stems)) if cfg.status is not None else []
    out["link"] = take(cfg.flags.link, senders_lib.link_host)
    out["negation"] = take(cfg.negation, lambda m: "not" if m.group(0).lower().endswith(("n't", "n’t", "cannot")) or m.group(0).lower() in _PLAIN_NEG else m.group(0).lower())
    out["area"] = (take(vocab, lower) if vocab else []) + [hit for rx in cfg.areas for hit in take(rx, lower)]
    out["date"] = take(_DATE, lower) + take(_CLOCK, lambda m: re.sub(r"[\s.]", "", m.group(0).lower())) + take(_DAY, lower)
    out["duration"] = take(_SPAN, _span_key)
    out["number"] = [(_number_key(t), t) for t in text_lib.numbers(s)]
    rest = _URL_RX.sub(lambda m: " " * len(m.group(0)), s)
    words: list[tuple[Any, ...]] = []
    for m in _TOKEN.finditer(rest):
        w = m.group(0)
        if any(ch.isdigit() for ch in w):
            continue
        before = rest[: m.start()].rstrip(" \t\"'“”‘’([{")
        mid = bool(before) and before[-1] not in ".!?:;\n"
        titled = w[0].isupper() and any(ch.islower() for ch in w[1:])
        words.append((w.lower(), w, mid and titled, m.start(), m.end()))
    out["words"] = words
    out["text"] = [(written, rest)]
    return out


def _shared_words(a: set[str], b: set[str]) -> float:
    """Share of content words two texts have in common (0-1): high for a copy with edits, low for another message on the topic."""
    return len(a & b) / max(len(a), len(b)) if a and b else 0.0


def _minus(items: list[tuple[Any, ...]], other: list[tuple[Any, ...]]) -> list[str]:
    """Items (as written) whose key is not matched in `other`, counting repeats, in order of appearance."""
    left = Counter(k for k, *_ in other)
    out = []
    for key, shown, *_ in items:
        if left[key] > 0:
            left[key] -= 1
        else:
            out.append(shown)
    return out


def _diff(
    official: dict[str, list[tuple[Any, ...]]], message: dict[str, list[tuple[Any, ...]]], flipped: bool, cfg: _Policy, covered: tuple[str, ...] = ()
) -> list[str]:
    """Differences that matter, as 'old -> new': swapped facts first, then facts added, facts dropped, then swapped
    words, then runs of words the message adds that carry a fact or a place name ('(added) and Oak Hollow').

    A run is quoted as the message wrote it, from its first word to its last (facts inside it included), and is left
    out when it lies inside a sentence already reported as added (`covered`, case-folded): one change, said once.
    """
    swapped, added, dropped, reworded, inserted = [], [], [], [], []
    status_changed = False
    def written(side: dict[str, list[tuple[Any, ...]]]) -> str:
        return " ".join(((side.get("text") or [("", "")])[0][0]).casefold().split())

    for kind in ("id", "status", "negation", "number", "duration", "date", "area", "link"):
        gone, new = _minus(official[kind], message[kind]), _minus(message[kind], official[kind])
        if kind == "area":
            gone = [g for g in gone if not _within(g, written(message))]
            new = [w for w in new if not _within(w, written(official))]
        if kind == "status" and (gone or new):
            status_changed = True
        if kind == "negation" and flipped and not gone and not new and not status_changed:
            gone, new = ([], ["negated"]) if len(message[kind]) >= len(official[kind]) else (["negated"], [])
        pairs = min(len(gone), len(new))
        swapped += [f"{o} -> {w}" for o, w in zip(gone[:pairs], new[:pairs])]
        added += [(kind, f"(absent) -> {w}") for w in new[pairs:]]
        dropped += [f"{o} -> (absent)" for o in gone[pairs:]]
    old, new_words = official["words"], message["words"]
    old_keys, new_keys = [w[0] for w in old], [w[0] for w in new_words]
    old_set = {m.group(0).lower() for m in _TOKEN.finditer((official.get("text") or [("", "")])[0][0])} | set(old_keys)
    new_set = {m.group(0).lower() for m in _TOKEN.finditer((message.get("text") or [("", "")])[0][0])} | set(new_keys)

    def moved(gone: list[str], came: list[str]) -> bool:
        """The words only changed places ('Mill Creek zone ... evacuation order' for 'Evacuation ORDER for zone ...
        (Mill Creek)'): each one, stopwords aside, is in the other text too."""
        return all(w in new_set or w in text_lib.STOPWORDS for w in gone) and all(w in old_set or w in text_lib.STOPWORDS for w in came)

    if old_keys != new_keys:
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old_keys, new_keys, autojunk=False).get_opcodes():
            if tag == "replace" and i2 - i1 <= 3 and j2 - j1 <= 3:
                if not all(w in text_lib.STOPWORDS for w in old_keys[i1:i2] + new_keys[j1:j2]) and not moved(old_keys[i1:i2], new_keys[j1:j2]):
                    reworded.append(f"{' '.join(w[1] for w in old[i1:i2])} -> {' '.join(w[1] for w in new_words[j1:j2])}")
            elif tag in ("insert", "replace"):
                run = new_words[j1:j2]
                telling = any(
                    w[0] not in old_set
                    and (w[2] or text_lib.ID_TOKEN.fullmatch(w[1]) or (cfg.status is not None and cfg.status.fullmatch(w[0])))
                    for w in run
                )
                if telling:
                    source = message.get("text") or [("", "")]
                    written, blanked = source[0][0], source[0][1]
                    quoted = ""
                    if len(run[0]) > 4 and written and len(blanked) == len(written):
                        start, end = _widen(written, blanked, run[0][3], run[-1][4])
                        quoted = " ".join(written[start:end].split())
                    quoted = quoted or " ".join(w[1] for w in run)
                    if not any(quoted.casefold() in c for c in covered):
                        inserted.append(f"(added) {quoted}")
    around = [" ".join(c.split()) for c in covered] + [" ".join(c[len("(added) "):].casefold().split()) for c in inserted]
    added = [a for kind, a in added if kind in ("id", "link") or not any(_within(a[len("(absent) -> "):], c) for c in around)]
    return list(dict.fromkeys(snippet(c, 48) for c in swapped + added + dropped + reworded + inserted))


def _widen(written: str, blanked: str, start: int, end: int) -> tuple[int, int]:
    """Stretch a run of added words over the facts right next to it ('is also' + 'closed' -> 'is also closed'): the
    stretches where the blanked text is empty but the written text is not. Stops at punctuation, which is never blanked."""
    def gap_end(k: int) -> int:
        j, last = k, k
        while j < len(blanked) and blanked[j].isspace():
            if not written[j].isspace():
                last = j + 1
            j += 1
        return last

    def gap_start(k: int) -> int:
        j, first = k, k
        while j > 0 and blanked[j - 1].isspace():
            if not written[j - 1].isspace():
                first = j - 1
            j -= 1
        return first

    return gap_start(start), gap_end(end)


def _within(fact: str, sentence: str) -> bool:
    """The fact (as written) occurs in the case-folded sentence as whole words."""
    probe = " ".join(fact.casefold().split())
    return bool(probe) and re.search(r"(?<!\w)" + re.escape(probe) + r"(?!\w)", sentence) is not None


def _says_something(sentence: str, statement_words: set[str], cfg: _Policy, vocab: re.Pattern[str] | None) -> bool:
    """True when a sentence a message adds to an official statement could change what it tells the reader: it
    carries a fact (id, status word, negation, figure, time, place, link) or any word that is neither the statement's
    own nor a courtesy ('Thanks', 'Please share', 'FYI', 'Stay safe'). 'Stay home.', 'Come back.' and 'Relax.' all
    say something: a short contrary instruction added to an evacuation order is the alteration that matters most."""
    facts = _facts(sentence, cfg, vocab)
    if any(facts[k] for k in ("id", "status", "negation", "number", "duration", "date", "area", "link")):
        return True
    return bool(set(text_lib.tokens(_PLEASANTRY.sub(" ", sentence))) - statement_words - _COURTESY)


def _added_sentences(body: str, statement: str, statement_words: set[str], cfg: _Policy, vocab: re.Pattern[str] | None) -> list[tuple[str, str]]:
    """Sentences a message adds around a verbatim copy of a statement that say something (_says_something), as
    (the sentence case-folded with single spaces, the change as reported)."""
    text = signing.normalize_text(body)
    folded, inner = text.casefold(), signing.normalize_text(statement).casefold()
    pos = folded.find(inner)
    if pos < 0:
        return []
    if len(folded) != len(text):
        text = folded
    pieces = [text[:pos], text[pos + len(inner):]]
    out: list[str] = []
    for piece in pieces:
        for sentence in text_lib.sentences(piece):
            sentence = sentence.strip(" -|")
            if sentence and _says_something(sentence, statement_words, cfg, vocab):
                out.append((" ".join(sentence.casefold().split()), "(added) " + snippet(sentence, 60)))
    return out


def _sentences(body: str) -> list[str]:
    return [x for x in (sent.strip(" -|") for sent in text_lib.sentences(body)) if x]


def _covered(sentence: str, words: set[str]) -> bool:
    """At least half of the sentence's content words occur in `words` (an empty sentence counts as covered)."""
    own = set(text_lib.tokens(sentence))
    return not own or len(own & words) >= 0.5 * len(own)


def _align(body: str, statement: str, message_words: set[str], statement_words: set[str]) -> tuple[list[str], list[str], list[str], list[str]]:
    """Sentence by sentence: (message sentences kept, message sentences the statement does not explain, statement
    sentences kept, statement sentences the message leaves out).

    Sentences the two texts share word for word are kept; a message sentence put in the place of a statement sentence
    is kept with it when they share at least half of the shorter one's words (a reworded or altered sentence,
    compared word by word); where a run of sentences was rewritten into a different number of sentences, a sentence
    is kept when at least half of its words occur in the other side of that run. Everything else is an addition
    ('Stay home.') or an omission ('Highway 9 is not an evacuation route.')."""
    mine, theirs = _sentences(body), _sentences(statement)

    def key(x: str) -> str:
        return _text_key(x).rstrip(" .!?;:")

    kept_m: list[str] = []
    kept_s: list[str] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, [key(x) for x in theirs], [key(x) for x in mine], autojunk=False).get_opcodes():
        old, new = theirs[i1:i2], mine[j1:j2]
        if tag == "equal":
            kept_s += old
            kept_m += new
        elif tag == "replace" and len(old) == len(new):
            for a, b in zip(old, new):
                wa, wb = set(text_lib.tokens(a)), set(text_lib.tokens(b))
                if not wa or not wb or len(wa & wb) >= 0.5 * min(len(wa), len(wb)):
                    kept_s.append(a)
                    kept_m.append(b)
        elif tag == "replace":
            pool_s = {w for x in old for w in text_lib.tokens(x)}
            pool_m = {w for x in new for w in text_lib.tokens(x)}
            kept_s += [x for x in old if _covered(x, pool_m)]
            kept_m += [x for x in new if _covered(x, pool_s)]
    return kept_m, [x for x in mine if x not in kept_m], kept_s, [x for x in theirs if x not in kept_s]


def _bits(hashes: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """64-bit perceptual hashes (hex) as a [n, 64] 0/1 matrix and a mask of the usable ones."""
    values = np.zeros(len(hashes), dtype=np.uint64)
    usable = np.zeros(len(hashes), dtype=bool)
    for i, h in enumerate(hashes):
        h = h.lower().removeprefix("0x")
        if h and len(h) <= 16:
            try:
                values[i], usable[i] = int(h, 16), True
            except ValueError:
                pass
    bits = np.unpackbits(values.astype(">u8").view(np.uint8).reshape(len(hashes), 8), axis=1)
    return bits.astype(np.float32), usable


def _min_hamming(q_bits: np.ndarray, k_bits: np.ndarray, q_code: np.ndarray, k_code: np.ndarray) -> np.ndarray:
    """Smallest Hamming distance from each query hash to a known hash of a different media id, batched on the device."""
    out = np.full(len(q_bits), 65.0)
    if not len(q_bits) or not len(k_bits):
        return out
    known = device.tensor(k_bits, dtype=device.F32)
    rest = 1.0 - known
    kc = device.tensor(k_code, dtype=None)
    step = device.row_chunk(len(k_bits) * 3, itemsize=4)
    for start in range(0, len(q_bits), step):
        q = device.tensor(q_bits[start : start + step], dtype=device.F32)
        d = q @ rest.T + (1.0 - q) @ known.T
        same = device.tensor(q_code[start : start + step], dtype=None)[:, None] == kc[None, :]
        out[start : start + step] = device.numpy(torch.where(same, torch.full_like(d, 65.0), d).min(dim=1).values)
    return out


def _media_checks(
    media: Any, known_media: Any, media_ids: list[str], msg_time: np.ndarray, lat: np.ndarray, lon: np.ndarray, at: float, cfg: _Policy
) -> tuple[list[list[str]], list[str | None], list[str]]:
    """Per message: media flags and the content-credential status of its attachment. Hashes only; pixels are never inspected."""
    n = len(media_ids)
    flags: list[list[str]] = [[] for _ in range(n)]
    creds: list[str | None] = [None] * n
    notes: list[str] = []
    table = resolve(media, what="media")
    if "media_id" not in table.columns:
        raise ToolFail("media has no media_id column", hint=f"Columns: {list(map(str, table.columns))[:20]}. Expected: media_id, sha256, phash, first_seen, capture_lat, capture_lon, credentials.")
    row_of: dict[str, int] = {}
    for i, mid in enumerate(_strs(table, "media_id")):
        if mid:
            row_of.setdefault(mid, i)
    rows = np.array([row_of.get(mid, -1) if mid else -1 for mid in media_ids], dtype=np.int64)
    missing = sum(1 for mid, r in zip(media_ids, rows) if mid and r < 0)
    if missing:
        notes.append(f"{missing} media_id values not found in media: not checked")
    has = np.flatnonzero(rows >= 0)
    if not len(has):
        return flags, creds, notes
    pick = rows[has]

    def col(name: str) -> list[str]:
        return _strs(table, name if name in table.columns else None)

    ids, sha, phash, status = col("media_id"), [s.lower() for s in col("sha256")], col("phash"), [s.lower() for s in col("credentials")]
    recycled = np.zeros(len(has), dtype=bool)
    if known_media is not None:
        known = resolve(known_media, what="known_media")
        k_ids = _strs(known, "media_id" if "media_id" in known.columns else None)
        k_sha = [s.lower() for s in _strs(known, "sha256" if "sha256" in known.columns else None)]
        k_phash = _strs(known, "phash" if "phash" in known.columns else None)
        if not any(k_sha) and not any(k_phash):
            raise ToolFail("known_media has no sha256 or phash values", hint="known_media needs a sha256 and/or phash column (64-bit hex), optionally media_id.")
        owners: dict[str, set[str]] = {}
        for h, mid in zip(k_sha, k_ids):
            if h:
                owners.setdefault(h, set()).add(mid)
        recycled |= np.array([bool(sha[r]) and bool(owners.get(sha[r], set()) - ({ids[r]} if ids[r] else set())) for r in pick])
        q_bits, q_ok = _bits([phash[r] for r in pick])
        k_bits, k_ok = _bits(k_phash)
        code = {mid: i for i, mid in enumerate(dict.fromkeys([*ids, *k_ids]))}
        k_code = np.array([code[m] if m else -1 for m in k_ids], dtype=np.int64)[k_ok]
        q_code = np.array([code[ids[r]] if ids[r] else -2 for r in pick], dtype=np.int64)
        near = _min_hamming(q_bits, k_bits[k_ok], q_code, k_code)
        recycled |= q_ok & (near <= cfg.phash_bits)
    if "first_seen" in table.columns:
        seen = device.tensor(_secs(table, "first_seen")[pick])
        when = np.where(np.isfinite(msg_time[has]), msg_time[has], at)
        age_days = (device.tensor(when) - seen) / 86400.0
        recycled |= device.numpy(age_days > cfg.recycled_days)
    far = np.zeros(len(has), dtype=bool)
    if "capture_lat" in table.columns and "capture_lon" in table.columns:
        clat = pd.to_numeric(table["capture_lat"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)[pick]
        clon = pd.to_numeric(table["capture_lon"], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)[pick]
        both = geo.valid(clat, clon) & geo.valid(lat[has], lon[has])
        if both.any():
            km = device.numpy(geo.haversine_km(lat[has][both], lon[has][both], clat[both], clon[both]))
            far[np.flatnonzero(both)] = km > cfg.place_km
        elif geo.valid(clat, clon).any():
            notes.append("media place not checked: messages carry no lat/lon (area names are not geocoded here)")
    for j, r in enumerate(has.tolist()):
        if recycled[j]:
            flags[r].append("RECYCLED_MEDIA")
        if far[j]:
            flags[r].append("MEDIA_PLACE_MISMATCH")
        value = status[pick[j]]
        creds[r] = value if value in ("valid", "invalid") else "not_assessed"
    return flags, creds, notes


def _reply(cfg: _Policy, name: str, quote: str = "", limit: int = REPLY_MAX, **values: str) -> str:
    """Fill a reply template to at most `limit` characters; only official text is ever quoted."""
    out = cfg.replies.get(name, "")
    for key, value in values.items():
        out = out.replace("{" + key + "}", value)
    if "{quote}" in out:
        room = limit - (len(out) - len("{quote}"))
        out = out.replace("{quote}", snippet(quote, max(room, 24)))
    return snippet(out, limit) if out else ""


@dataclass
class _Messages:
    frame: pd.DataFrame
    id_col: str
    used: dict[str, str]
    ids: list[str]
    bodies: list[str]
    keys: list[str]
    senders: list[str]
    channels: list[str]
    sigs: list[str]
    codes: list[str]
    media_ids: list[str]
    times: np.ndarray
    arrivals: np.ndarray

    def __len__(self) -> int:
        return len(self.ids)

    def coordinates(self) -> tuple[np.ndarray, np.ndarray]:
        def column(role: str) -> np.ndarray:
            name = self.used.get(role)
            if not name:
                return np.full(len(self), np.nan)
            return pd.to_numeric(self.frame[name], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)

        return column("lat"), column("lon")


def _strip_code_line(bodies: list[str], codes: list[str], reg_keys: set[str]) -> tuple[list[str], list[str], int]:
    """Remove a trailing 'Verify: CODE' line (the published form of a signed message) before keys and signatures are
    checked; the code found there is used when the message carries none. A text whose whole wording is a statement
    (one that itself ends with such a line) is kept whole."""
    rx = _code_line()
    out_bodies, out_codes, stripped = list(bodies), list(codes), 0
    for i, body in enumerate(bodies):
        cut = max(0, len(body) - 80)
        m = rx.search(body[cut:]) if body else None
        if not m or cut + m.start() == 0 or (cut and m.start() == 0 and body[cut - 1].isalnum()):
            continue
        head = body[: cut + m.start()].rstrip()
        if not head:
            continue
        if _text_key(head) not in reg_keys and _text_key(body) in reg_keys:
            continue
        found = next((g for g in m.groups() if g), "")
        out_bodies[i] = head
        if not out_codes[i]:
            out_codes[i] = signing.normalize_code(found)
        stripped += 1
    return out_bodies, out_codes, stripped


def _load_messages(frame: pd.DataFrame, single: bool, as_of: str | None, warnings: list[str], assumptions: list[str], reg: _Registry) -> _Messages:
    found = roles(frame)
    cols: dict[str, str | None] = {
        "text": "text" if "text" in frame.columns else found.text,
        "sender": next((c for c in ("sender", "from", "sender_id", "from_number", "from_address", "caller_id") if c in frame.columns), found.source),
        "channel": "channel" if "channel" in frame.columns else found.source_type,
        "time": "time" if "time" in frame.columns else found.time,
        "signature": "signature" if "signature" in frame.columns else None,
        "verify_code": "verify_code" if "verify_code" in frame.columns else None,
        "media_id": "media_id" if "media_id" in frame.columns else None,
        "lat": found.lat,
        "lon": found.lon,
    }
    if not cols["text"]:
        raise ToolFail(
            "messages has no text column",
            hint=f"Columns: {list(map(str, frame.columns))[:20]}. Name the message body 'text', or load the table with "
            "load_data(roles_map={'text': '<column>'}). For audio or video pass transcripts.",
        )
    if not single:
        before = len(frame)
        frame = cut_as_of(frame, as_of, cols["time"])
        if len(frame) < before:
            warnings.append(f"{before - len(frame)} messages after as_of left out")
    if "message_id" in frame.columns:
        id_col = "message_id"
    else:
        frame, id_col = ensure_id(frame, found.id)
    bodies = _strs(frame, cols["text"])
    keep = [i for i, b in enumerate(bodies) if b]
    if not single and len(keep) < len(bodies):
        warnings.append(f"{len(bodies) - len(keep)} rows skipped: no text")
        frame = frame.iloc[keep].reset_index(drop=True)
        bodies = [bodies[i] for i in keep]
    if not single and not cols["sender"]:
        warnings.append("no sender column found: senders not checked (name the column 'sender')")
    filenames = sum(1 for b in bodies if not re.search(r"\s", b) and Path(b).suffix.lower() in _MEDIA_EXT)
    if filenames and not single:
        warnings.append(f"{filenames} rows hold a media file name instead of text: audio, video and images are not inspected; pass transcripts")
    codes = [signing.normalize_code(c) for c in _strs(frame, cols["verify_code"])]
    bodies, codes, stripped = _strip_code_line(bodies, codes, set(reg.keys))
    used = {"id": id_col, **{k: v for k, v in cols.items() if v}}
    if stripped:
        used["code_line"] = "stripped"
        assumptions.append("a trailing verify-code line was removed before checking the signature" + (f" ({stripped:,} messages)" if not single else ""))
    return _Messages(
        frame=frame,
        id_col=id_col,
        used=used,
        ids=_strs(frame, id_col),
        bodies=bodies,
        keys=[_text_key(b) for b in bodies],
        senders=_strs(frame, cols["sender"]),
        channels=_strs(frame, cols["channel"]),
        sigs=_strs(frame, cols["signature"]),
        codes=codes,
        media_ids=_strs(frame, cols["media_id"]),
        times=_secs(frame, cols["time"]),
        arrivals=arrival_seconds(frame, cols["time"]),
    )


@dataclass
class _Hits:
    nearest: np.ndarray
    similarity: np.ndarray
    code_state: list[str]
    backend: str | None
    scores: np.ndarray
    index: np.ndarray
    claim: np.ndarray
    claim_sim: np.ndarray
    early: np.ndarray
    early_sim: np.ndarray
    raw_scores: np.ndarray | None = None
    raw_index: np.ndarray | None = None
    vectors: torch.Tensor | None = None
    back: np.ndarray | None = None
    corpus: torch.Tensor | None = None

    def cosine(self, rows: list[int], cols: list[int]) -> np.ndarray:
        """Cosine of message row r and registry row j for each (r, j) pair: one gather on the device."""
        if not rows or self.vectors is None or self.corpus is None or self.back is None:
            return np.zeros(len(rows))
        q = self.vectors[device.tensor(self.back[np.array(rows, dtype=np.int64)], dtype=None)]
        c = self.corpus[device.tensor(np.array(cols, dtype=np.int64), dtype=None)]
        return _r3(np.clip(device.numpy((q * c).sum(dim=1)).astype(np.float64), -1.0, 1.0))


def _r3(values: Any) -> np.ndarray:
    """Cosines as float64 rounded to 3 decimals: the same on GPU and CPU (they differ in the fourth)."""
    return np.round(np.asarray(values, dtype=np.float64), 3)


def _issued_by(reg_time: float, msg_time: float, skew: float) -> bool:
    """False only when both times are known and the statement was issued after the message was seen (plus skew)."""
    return not (np.isfinite(reg_time) and np.isfinite(msg_time) and reg_time > msg_time + skew)


def _match(msgs: _Messages, reg: _Registry, status: np.ndarray, cfg: _Policy) -> _Hits:
    """Nearest official statement per message, the verify-code state, and the candidates _changes compares.

    Embeddings, the top-k search and the time mask run on the compute device. A statement issued after the message
    was seen (message time + issue_skew_s) is not a candidate: a text cannot be a copy of something that did not
    exist yet. Among statements equally close the one with this exact wording, signature, sender and channel
    wins, then one still in force, then the earliest row, so ties never depend on the device. A message that is,
    word for word, an official statement is matched among every registry row with that wording (not only the
    candidates the search returned), so a notice re-issued many times is matched to the copy that carries its
    signature or code, else its sender and channel, else the one in force.
    """
    n, m = len(msgs), len(reg)
    nearest = np.full(n, -1, dtype=np.int64)
    similarity = np.zeros(n)
    code_state = ["absent" if not c else "unknown" for c in msgs.codes]
    early, early_sim = np.full(n, -1, dtype=np.int64), np.zeros(n)
    if not m:
        empty = np.zeros((n, 0))
        return _Hits(nearest, similarity, code_state, None, empty, empty.astype(np.int64), nearest.copy(), similarity.copy(), early, early_sim)
    skew = cfg.issue_skew_s
    unique = list(dict.fromkeys(msgs.bodies))
    slot = {b: i for i, b in enumerate(unique)}
    back = np.array([slot[b] for b in msgs.bodies], dtype=np.int64)
    vectors, backend = models.embed(unique)
    corpus, _ = models.embed(reg.bodies)
    top_scores, top_index = sim.topk(vectors, corpus, min(m, TOP_K))
    top_scores = _r3(top_scores)

    s_t = device.tensor(top_scores[back], dtype=device.F32)
    i_t = device.tensor(top_index[back], dtype=None)
    mt = device.tensor(msgs.times, dtype=torch.float64)
    ct = device.tensor(reg.times, dtype=torch.float64)[i_t]
    late = torch.isfinite(mt)[:, None] & torch.isfinite(ct) & (ct > mt[:, None] + skew)
    left_out = torch.where(late, s_t, torch.full_like(s_t, -3.0)).max(dim=1)
    early_sim = device.numpy(left_out.values).astype(np.float64)
    early = np.where(early_sim > -2.5, device.numpy(i_t.gather(1, left_out.indices[:, None]).squeeze(1)), -1).astype(np.int64)
    early_sim = _r3(np.where(early >= 0, np.clip(early_sim, -1.0, 1.0), 0.0))
    s_t = torch.where(late, torch.full_like(s_t, -2.0), s_t)
    order = torch.sort(s_t, dim=1, descending=True, stable=True)
    s_t, i_t = order.values, i_t.gather(1, order.indices)
    scores, index = _r3(device.numpy(s_t)), device.numpy(i_t)

    msg_senders = [senders_lib.sender_key(s) for s in msgs.senders]
    reg_senders = [senders_lib.sender_key(s) for s in reg.senders]
    msg_channels = [c.lower() for c in msgs.channels]
    reg_channels = [c.lower() for c in reg.channels]

    def column(values: list[str]) -> np.ndarray:
        return np.array(values, dtype=object)[:, None]

    def same(mine: np.ndarray, theirs: list[str]) -> np.ndarray:
        return (mine == np.array(theirs, dtype=object)[index]) & (mine != "")

    weight = (
        32 * same(column(msgs.keys), reg.keys)
        + 16 * same(column(msgs.sigs), reg.signatures)
        + 8 * same(column(msg_senders), reg_senders)
        + 4 * same(column(msg_channels), reg_channels)
        + 2 * (status[index] == 0)
    ).astype(np.int64)
    tied = s_t >= s_t[:, :1] - 1e-4
    rank = torch.where(tied, device.tensor(weight, dtype=None) * (m + 1) + (m - i_t), torch.full_like(i_t, -1))
    choice = rank.argmax(dim=1, keepdim=True)
    nearest = device.numpy(i_t.gather(1, choice).squeeze(1)).astype(np.int64)
    similarity = _r3(np.clip(device.numpy(s_t.gather(1, choice).squeeze(1)).astype(np.float64), -1.0, 1.0))
    none_left = scores[:, 0] <= -1.5
    nearest[none_left], similarity[none_left] = -1, 0.0

    by_code = reg.by_code()
    by_key: dict[str, list[int]] = {}
    for i, key in enumerate(reg.keys):
        by_key.setdefault(key, []).append(i)
    picked: dict[tuple[Any, ...], int] = {}
    copy_rows: list[int] = []
    for r in range(n):
        if msgs.codes[r]:
            hits = by_code.get(msgs.codes[r], [])
            vouching = [i for i in hits if reg.trusted(i) in (signing.VALID, signing.UNCHECKED)]
            exact = signing.normalize_text(msgs.bodies[r]) if vouching else ""
            same_words = [i for i in vouching if reg.signed_form(i) == exact]
            if any(reg.trusted(i) == signing.VALID for i in same_words):
                code_state[r] = "valid"
            elif same_words:
                code_state[r] = "unchecked"
            else:
                code_state[r] = "mismatch" if vouching else "unknown"
        signed, code, who, via = msgs.sigs[r], msgs.codes[r], msg_senders[r], msg_channels[r]
        copies = [
            i for i in by_key.get(msgs.keys[r], [])
            if _issued_by(reg.times[i], msgs.times[r], skew) or (signed and reg.signatures[i] == signed) or (code and reg.codes[i] == code)
        ]
        if not copies:
            continue
        probe = (msgs.keys[r], signed, code, who, via, tuple(copies))
        if probe not in picked:
            picked[probe] = max(
                copies,
                key=lambda i: (
                    bool(signed) and reg.signatures[i] == signed,
                    bool(code) and reg.codes[i] == code,
                    bool(who) and reg_senders[i] == who,
                    bool(via) and reg_channels[i] == via,
                    status[i] == 0,
                    -i,
                ),
            )
        nearest[r] = picked[probe]
        copy_rows.append(r)
    hits_obj = _Hits(
        nearest, similarity, code_state, backend, scores, index, np.full(n, -1, dtype=np.int64), np.zeros(n), early, early_sim,
        top_scores[back], top_index[back], vectors, back, corpus,
    )
    if copy_rows:
        cos = hits_obj.cosine(copy_rows, [int(nearest[r]) for r in copy_rows])
        similarity[copy_rows] = np.maximum(cos, np.where(scores[copy_rows, 0] > -1.5, scores[copy_rows, 0], -1.0))

    by_sig = reg.by_signature()
    rows: list[int] = []
    named: list[int] = []
    for r in range(n):
        if msgs.keys[r] in by_key:
            continue
        j = by_sig.get(msgs.sigs[r]) if msgs.sigs[r] else None
        if j is None and msgs.codes[r]:
            hits = by_code.get(msgs.codes[r], [])
            j = hits[0] if len(hits) == 1 else None
        if j is not None and j != nearest[r]:
            rows.append(r)
            named.append(j)
    if rows:
        hits_obj.claim[rows] = named
        hits_obj.claim_sim[rows] = hits_obj.cosine(rows, named)
    return hits_obj


def _signature_states(msgs: _Messages, reg: _Registry, nearest: np.ndarray, warnings: list[str]) -> tuple[list[str], np.ndarray]:
    """valid | invalid | absent | unchecked per message, and the registry row a valid signature belongs to (-1).
    Ed25519 verification is CPU work (core.signing).

    A signature is valid when it verifies for exactly this text under the envelope (channel, sender, issue time)
    of the registry statement it belongs to, or under the envelope the message itself claims. The key is the
    key_id of that statement. 'unchecked' means the public key is not in this workspace: that is not 'invalid',
    and it never verifies.
    """
    states = ["absent"] * len(msgs)
    owner = np.full(len(msgs), -1, dtype=np.int64)
    by_sig = reg.by_signature()
    key_ready: dict[str, bool] = {}
    checked: dict[tuple[bytes, str, str], bool] = {}

    def proven(body: str, via: str, who: str, when: str | None, signed: str, key_id: str) -> bool:
        probe = (signing.canonical(body, via, who, when), signed, key_id)
        if probe not in checked:
            checked[probe] = signing.verify(body, via, who, when, signed, key_id)
        return checked[probe]

    for r, signed in enumerate(msgs.sigs):
        if not signed:
            continue
        j = by_sig.get(signed, int(nearest[r]))
        key_id = (reg.key_ids[j] if j >= 0 else "") or "default"
        if key_id not in key_ready:
            try:
                signing.public_key(key_id)
                key_ready[key_id] = True
            except (ToolFail, ValueError, TypeError, OSError):
                key_ready[key_id] = False
        if not key_ready[key_id]:
            states[r] = "unchecked"
            continue
        under_registry = j >= 0 and proven(msgs.bodies[r], reg.channels[j], reg.senders[j], _stamp(reg.times[j]), signed, key_id)
        good = under_registry or proven(msgs.bodies[r], msgs.channels[r], msgs.senders[r], _stamp(msgs.times[r]), signed, key_id)
        states[r] = "valid" if good else "invalid"
        if under_registry:
            owner[r] = j
    if "unchecked" in states:
        lost = sorted(k for k, ready in key_ready.items() if not ready)
        warnings.append(f"{states.count('unchecked')} signatures not checked: no public key {lost} in this workspace (copy keys/<key_id>.pub.pem into it)")
    return states, owner


@dataclass
class _Changes:
    changes: list[list[str]]
    contained: np.ndarray
    partial: np.ndarray
    omitted: list[list[str]]


def _changes(msgs: _Messages, reg: _Registry, hits: _Hits, cfg: _Policy, status: np.ndarray) -> _Changes:
    """Per message: the material differences from its nearest statement, whether one text contains the other
    verbatim, and whether the message is a whole-sentence excerpt of the statement (partial, with what it omits).

    Only a copy of the statement can be "altered": a message must be close (altered_similarity) and share its
    wording (shared_words, or verbatim containment) before facts are compared. Another message on the same topic
    is simply not a match.

    The closest statement by cosine is not always the one a message was copied from: updates in one chain differ
    only in their figures, a short excerpt of a long statement scores low, and templated orders for different
    zones score high. So these are compared too: statements within near_margin of the closest, the one the message
    names by signature or code, statements that contain the message verbatim or are contained in it (issued by the
    message time), and candidates that carry every id the message names (zone codes, statement ids). The one that
    explains the message with the fewest changes wins; a candidate with the message's own ids is preferred to one
    that would make an id swap; then one in force. `hits.nearest` and `hits.similarity` are updated in place.
    Regex and set work on the few candidates per message: CPU.
    """
    n, m = len(msgs), len(reg)
    nearest, similarity = hits.nearest, hits.similarity
    area_words = sorted({w.strip().lower() for a in reg.areas for w in re.split(r"[;,/]", a) if len(w.strip()) >= 3}, key=lambda w: (-len(w), w))[:2000]
    vocab = re.compile(r"\b(?:" + "|".join(map(re.escape, area_words)) + r")\b", re.I) if area_words else None
    floor = min(cfg.altered_sim, cfg.match_sim)
    official_facts: dict[int, dict[str, list[tuple[Any, ...]]]] = {}
    official_words: dict[int, set[str]] = {}
    message_facts: dict[str, dict[str, list[tuple[Any, ...]]]] = {}
    message_words: dict[str, set[str]] = {}
    compared: dict[tuple[str, int], tuple[list[str], bool, bool, bool, list[str]]] = {}
    chosen: dict[tuple[Any, ...], int] = {}
    stmt_ids: dict[int, set[str]] = {}
    msg_ids: dict[str, set[str]] = {}
    sentences_of: dict[int, list[tuple[str, str]]] = {}

    def ids_of(j: int) -> set[str]:
        if j not in stmt_ids:
            stmt_ids[j] = set(text_lib.id_tokens(reg.bodies[j]))
        return stmt_ids[j]

    def compare(body: str, key: str, j: int) -> tuple[list[str], bool, bool, bool, list[str]]:
        """(changes, one text contains the other, the message is a copy of statement j, partial excerpt, omitted)."""
        if (body, j) not in compared:
            shorter, longer = sorted((reg.keys[j], key), key=len)
            inside = len(shorter) >= 20 and shorter in longer
            if j not in official_words:
                official_words[j] = set(text_lib.tokens(reg.bodies[j]))
            if body not in message_words:
                message_words[body] = set(text_lib.tokens(body))
            mw = message_words[body]
            copy = (
                inside
                or _shared_words(official_words[j], mw) >= cfg.shared_words
                or (len(mw) >= 4 and len(mw & official_words[j]) >= EXPLAINED * len(mw))
            )
            found: list[str] = []
            partial, omitted = False, []
            denied: list[str] = []
            if copy and inside and len(key) < len(reg.keys[j]):
                if j not in sentences_of:
                    sentences_of[j] = [(sent, _text_key(sent)) for sent in text_lib.sentences(reg.bodies[j])]
                denied = ["(omitted) " + snippet(sent, 56) for sent, k in sentences_of[j] if k not in key and cfg.denial.search(sent)]
                own = {k for _, k in sentences_of[j]}
                mine = [_text_key(sent) for sent in text_lib.sentences(body)]
                if not denied and mine and all(k in own for k in mine):
                    partial = True
                    omitted = [snippet(sent, 48) for sent, k in sentences_of[j] if k not in set(mine)][:2]
            aligned = None
            if copy and not partial and not inside:
                kept_m, added_m, kept_s, left_s = _align(body, reg.bodies[j], message_words[body], official_words[j])
                if (added_m or left_s) and kept_m and kept_s:
                    aligned = (kept_m, added_m, kept_s, left_s)
            if copy and not partial and aligned is not None:
                kept_m, added_m, kept_s, left_s = aligned
                mine_text, their_text = " ".join(kept_m), " ".join(kept_s)
                flipped = text_lib.has_negation(their_text) != text_lib.has_negation(mine_text)
                found = _diff(_facts(their_text, cfg, vocab), _facts(mine_text, cfg, vocab), flipped, cfg)
                denied = ["(omitted) " + snippet(x, 56) for x in left_s if cfg.denial.search(x)]
                news = ["(added) " + snippet(x, 60) for x in added_m if _says_something(x, official_words[j], cfg, vocab)]
                found = list(dict.fromkeys(denied[:2] + found + news))
                if not found and left_s:
                    partial = True
                    omitted = [snippet(x, 48) for x in left_s][:2]
            elif copy and not partial:
                if j not in official_facts:
                    official_facts[j] = _facts(reg.bodies[j], cfg, vocab)
                if body not in message_facts:
                    message_facts[body] = _facts(body, cfg, vocab)
                flipped = text_lib.has_negation(reg.bodies[j]) != text_lib.has_negation(body)
                extra = _added_sentences(body, reg.bodies[j], official_words[j], cfg, vocab) if inside and len(key) > len(reg.keys[j]) else []
                found = _diff(official_facts[j], message_facts[body], flipped, cfg, covered=tuple(full for full, _ in extra))
                if denied:
                    found = list(dict.fromkeys(denied[:2] + found))
                if extra:
                    found = list(dict.fromkeys([shown for _, shown in extra] + found))
            compared[(body, j)] = (found, inside, copy, partial, omitted)
        return compared[(body, j)]

    unique_keys = len(set(msgs.keys))
    full_scan = m <= CONTAIN_MAX_ROWS and unique_keys * m <= CONTAIN_MAX_WORK
    contain_cache: dict[str, list[int]] = {}
    plan: list[tuple[int, dict[int, float | None], int]] = []
    need_rows: list[int] = []
    need_cols: list[int] = []
    for r, body in enumerate(msgs.bodies):
        j = int(nearest[r])
        key = msgs.keys[r]
        if j >= 0 and reg.keys[j] == key:
            continue
        if j < 0 and not np.isfinite(hits.scores[r, 0] if hits.scores.shape[1] else np.nan):
            continue
        cand: dict[int, float | None] = {}
        if j >= 0:
            cand[j] = float(similarity[r])
        named = int(hits.claim[r]) if hits.claim[r] >= 0 and hits.claim[r] != j else -1
        if named >= 0:
            cand[named] = float(hits.claim_sim[r])
        row_scores, row_index = hits.scores[r].tolist(), hits.index[r].tolist()
        for s, k in zip(row_scores, row_index):
            if s > -1.5 and s >= floor and s >= similarity[r] - cfg.near_margin:
                cand.setdefault(int(k), float(s))
        if body not in msg_ids:
            msg_ids[body] = set(text_lib.id_tokens(body))
        mine = msg_ids[body]
        if mine:
            for s, k in zip(row_scores, row_index):
                if s > -1.5 and s >= floor and mine <= ids_of(int(k)):
                    cand.setdefault(int(k), float(s))
        if len(key) >= 20:
            if key not in contain_cache:
                pool = range(m) if full_scan else sorted({int(k) for k, s in zip(row_index, row_scores) if s > -1.5})
                contain_cache[key] = [
                    k for k in pool
                    if (len(key) >= 20 and key in reg.keys[k] and len(reg.keys[k]) > len(key))
                    or (len(reg.keys[k]) >= 20 and reg.keys[k] in key and len(key) > len(reg.keys[k]))
                ]
            for k in contain_cache[key]:
                if k not in cand and _issued_by(reg.times[k], msgs.times[r], cfg.issue_skew_s):
                    cand[k] = None
                    need_rows.append(r)
                    need_cols.append(k)
        if cand:
            plan.append((r, cand, named))
    if need_rows:
        cos = hits.cosine(need_rows, need_cols)
        lookup = {(r, k): float(c) for r, k, c in zip(need_rows, need_cols, cos)}
        for r, cand, _ in plan:
            for k in list(cand):
                if cand[k] is None:
                    cand[k] = lookup.get((r, k), 0.0)

    changes: list[list[str]] = [[] for _ in range(n)]
    contained = np.zeros(n, dtype=bool)
    partial = np.zeros(n, dtype=bool)
    omitted: list[list[str]] = [[] for _ in range(n)]
    for r, cand, named in plan:
        body, key = msgs.bodies[r], msgs.keys[r]
        options = [(k, float(s)) for k, s in cand.items() if s is not None and s >= floor]
        if not options:
            continue
        if len(options) > 1:
            probe = (body, tuple(options), named)
            if probe not in chosen:
                mine = msg_ids.get(body, set())

                def cost(option: tuple[int, float]) -> tuple[int, float, int]:
                    found, inside, copy, part, _ = compare(body, key, option[0])
                    mw = message_words.get(body) or set()
                    explained = round(len(mw & official_words.get(option[0], set())) / len(mw), 2) if mw else 0.0
                    if copy and not found and (inside or part or option[1] >= cfg.match_sim):
                        return (0, -explained, 0)
                    return (1, -explained, len(found)) if copy and found else (2, 0.0, 0)

                costs = [cost(option) for option in options]
                mism = [len(mine - ids_of(k)) for k, _ in options]
                pool = list(range(len(options)))
                if mine:
                    same_ids = [i for i in pool if mism[i] == 0 and costs[i][0] < 2]
                    pool = same_ids or pool
                chosen[probe] = min(
                    pool,
                    key=lambda i: (costs[i], mism[i], 0 if options[i][0] == named and costs[i][0] < 2 else 1, int(status[options[i][0]] != 0), -options[i][1], options[i][0]),
                )
            j, score = options[chosen[probe]]
        else:
            j, score = options[0]
        nearest[r], similarity[r] = j, min(1.0, score)
        found, inside, _, part, left = compare(body, key, j)
        changes[r], contained[r], partial[r], omitted[r] = found, inside, part, left
    return _Changes(changes, contained, partial, omitted)


def _subject_words(body: str) -> set[str]:
    """Content words of a text in a crude singular form (rates -> rate), for judging whether two texts share a subject."""
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in text_lib.tokens(body)}


def _related(msgs: _Messages, reg: _Registry, scores: np.ndarray, index: np.ndarray, rows: list[int], cfg: _Policy) -> dict[int, int]:
    """For unmatched messages: message row -> registry row of an official statement on the same subject, when there is one.

    Cosine alone does not say "same subject": statements from one utility score 0.7-0.85 with each other whatever
    they are about. So a statement must be close (related_similarity) and also share at least related_words
    distinctive words with the message; words that most statements use (the utility's name, "power") do not
    count. Among the candidates the one sharing the most words wins. Set and regex work on a few rows: CPU.
    """
    out: dict[int, int] = {}
    if not rows or not len(reg):
        return out
    common: set[str] = set()
    if len(reg) >= 4:
        seen = Counter(w for body in reg.bodies for w in _subject_words(body))
        common = {w for w, count in seen.items() if count > len(reg) / 2}
    words: dict[int, set[str]] = {}
    found: dict[str, int] = {}
    for r in rows:
        body = msgs.bodies[r]
        if body not in found:
            mine = _subject_words(body) - common
            best, most = -1, 0
            for score, j in zip(scores[r].tolist(), index[r].tolist()):
                if score < cfg.related_sim:
                    continue
                if j not in words:
                    words[j] = _subject_words(reg.bodies[j]) - common
                shared = len(mine & words[j])
                if shared >= cfg.related_words and shared > most:
                    best, most = int(j), shared
            found[body] = best
        if found[body] >= 0:
            out[r] = found[body]
    return out


def _ls_shown(danger: bool, state: int) -> bool | str | None:
    """Life safety as a result row shows it: true, 'unknown' for danger words the shared reading cannot confirm, else left out."""
    return (True if state == 1 else "unknown") if danger else None


def _entry(reg: _Registry, i: int) -> str:
    """What registry row i is called in text: an official update, unless nothing signs it."""
    return "unsigned registry entry" if reg.trusted(i) == signing.UNSIGNED else "official update"


def _sender_labels(senders: list[str], reg: _Registry, cfg: _Policy) -> dict[str, tuple[str, str | None]]:
    """sender as written -> (official | lookalike | listed | unknown, the official sender it resembles).

    'official' needs a registry row that verifies here: a sender named only on unsigned rows (or rows whose key is
    missing) is 'listed', because anyone who can write a table can write such a row. A sender that resembles a
    sender of a verified row is a look-alike even when an unverified row names it (the cautious reading).
    """
    signed = [s for i, s in enumerate(reg.senders) if reg.trusted(i) == signing.VALID]
    proven = senders_lib.label_senders(senders, signed, cfg.senders) if signed else {}
    listed = senders_lib.label_senders(senders, reg.senders, cfg.senders)
    out: dict[str, tuple[str, str | None]] = {}
    for s in dict.fromkeys(senders):
        first = proven.get(s, ("unknown", None))
        if first[0] in ("official", "lookalike"):
            out[s] = first
        elif listed[s][0] == "official":
            out[s] = (LISTED, None)
        else:
            out[s] = listed[s]
    return out


_CONFLICT_REPLY = {
    "unverified": "Not verified. Official updates in force disagree ({ids}); the most protective, {current}, says: {quote}",
    "verified": "Verified ({id}), but official updates in force disagree ({ids}); the most protective, {current}, says: {quote}",
    "code": "Code {code} is official update {id}, but official updates in force disagree ({ids}); the most protective, {current}, says: {quote}",
}


def _conflict_reply(cfg: _Policy, stem: str, reg: _Registry, now: int, group: list[int], limit: int = REPLY_MAX, **values: str) -> str:
    """The reply when the statement a message leads to is one of several in force that disagree: it says so, names
    them with their kinds, and quotes the most protective one (never the less protective one as 'current')."""
    ids = ", ".join(f"{reg.ids[i]} {reg.kinds[i]}".strip() for i in group[:3]) + (" ..." if len(group) > 3 else "")
    name = {"unverified": "conflict", "verified": "verified_conflict", "code": "code_conflict"}[stem]
    if not cfg.replies.get(name):
        cfg = _Policy(**{**cfg.__dict__, "replies": {**cfg.replies, name: _CONFLICT_REPLY[stem]}})
    return _reply(cfg, name, reg.bodies[now], limit=limit, ids=ids, current=reg.ids[now], **values)


def _conflict_note(reg: _Registry, groups: list[list[int]]) -> str:
    seen = list(dict.fromkeys(tuple(g) for g in groups))
    first = seen[0]
    listed = ", ".join(f"{reg.ids[i]} ({reg.kinds[i]})" for i in first[:4])
    more = f" (+{len(seen) - 1} more disagreements)" if len(seen) > 1 else ""
    return (
        f"official statements in force disagree: {listed}{more}, with no supersedes link between them; replies quote the most "
        "protective one. Issue the replacement with sign_message(supersedes=...) to settle it (build_timeline shows CONFLICT)"
    )


def _lookup_code(
    code: str, reg: _Registry, status: np.ndarray, in_force: np.ndarray, cfg: _Policy, warnings: list[str], assumptions: list[str], rivals: _Rivals | None = None
) -> dict[str, Any]:
    """A verify code with no message text: say which statement it belongs to and quote the one now in force.

    Only a signed row that verifies here can vouch for its code; a row whose key is missing is named but not verified.
    """
    rows = reg.by_code().get(code, [])
    order = lambda i: (status[i], -np.nan_to_num(reg.times[i], nan=-np.inf), i)  # noqa: E731
    hits = sorted((i for i in rows if reg.trusted(i) == signing.VALID), key=order)
    unchecked = sorted((i for i in rows if reg.trusted(i) == signing.UNCHECKED), key=order)
    shown = code if len(code) <= 12 else code[:12] + "…"
    if not hits and unchecked:
        j = unchecked[0]
        return ok(
            f"Code {shown} names official statement {reg.ids[j]}, but its signature cannot be checked here (no verification key): not verified",
            code="unchecked",
            nearest=reg.ids[j],
            flags=[SIGNATURE_UNCHECKED],
            reply=_reply(cfg, "code_unchecked", code=shown, id=reg.ids[j]) or _reply(cfg, "code_unknown", code=shown),
            hint="Copy the issuer's public key (keys/<key_id>.pub.pem) into this workspace to check the signature.",
            warnings=warnings or None,
        )
    if not hits:
        where = "only on unsigned registry rows" if rows else f"not in the official registry ({_plural(len(reg), 'statement')})"
        return ok(
            f"Code {shown} is {where}: not verified",
            code="unknown",
            reply=_reply(cfg, "code_unknown", code=shown),
            hint="Pass message='<text>' as well to compare the wording with the nearest official statement."
            if len(reg)
            else "The registry holds no statements at as_of: issue them with sign_message, or pass a later as_of.",
            warnings=warnings or None,
        )
    j, now = hits[0], int(in_force[hits[0]])
    now, group = (rivals or _Rivals({})).protect(reg, now)
    if len({reg.keys[i] for i in hits}) > 1:
        warnings.append(f"code {shown} is shared by {len(hits)} statements with different wording ({', '.join(reg.ids[i] for i in hits[:4])}): pass message= to tell them apart")
    kind = "code_current" if status[j] == 0 else ("code_replaced" if now >= 0 else "code_lapsed")
    reply = _reply(cfg, kind, reg.bodies[now] if now >= 0 else "", code=shown, id=reg.ids[j], sender=reg.senders[j] or "the official sender", current=reg.ids[now] if now >= 0 else "")
    if group:
        reply = _conflict_reply(cfg, "code", reg, now, group, id=reg.ids[j], code=shown)
        warnings.append(_conflict_note(reg, [group]))
    return ok(
        f"Code {shown} belongs to official statement {reg.ids[j]} ({CURRENCY[status[j]]}); no message text was given, so no wording was compared",
        code="valid",
        nearest=reg.ids[j],
        currency=CURRENCY[status[j]],
        current=reg.ids[now] if now >= 0 and now != j else None,
        conflict=[reg.ids[i] for i in group] or None,
        reply=reply,
        hint="Pass message='<text>' with the code to have the wording itself verified.",
        warnings=warnings or None,
        assumptions=assumptions or None,
    )


def _media_evidence(claims: Any, append_to: str, msgs: _Messages, flags: list[list[str]], at: float, cfg: _Policy, warnings: list[str]) -> dict[str, Any]:
    """One evidence row per claim with a member report whose attachment is recycled or from another place.

    The row refutes the claim (lr from the pack's media_lr, the strongest flag wins), unless the claim is, or might
    be, life safety: then it is held (lr 1, stance neutral, gate held_life_safety) and only says what it would have
    said. Written with Store.update; earlier media_check rows of the claims checked are replaced.
    """
    store = get_store()
    table = resolve(claims, what="claims")
    if "claim_id" not in table.columns:
        raise ToolFail(
            "claims has no claim_id column",
            hint="Pass the claims table from cluster_reports (claim_id, member_ids) or its '<name>.members' table (report id, claim_id).",
        )
    claim_table: pd.DataFrame | None = None
    pairs: list[tuple[str, str]] = []
    if "member_ids" in table.columns:
        claim_table = table
        for cid, value in zip(table["claim_id"].tolist(), table["member_ids"].tolist()):
            pairs += [(_s(cid), mid) for mid in _members(value)]
    else:
        found = roles(table)
        member_col = found.id if found.id and found.id != "claim_id" else next((c for c in table.columns if c != "claim_id"), None)
        if member_col is None:
            raise ToolFail("claims has no member column", hint="Pass the claims table with member_ids, or a members table with a report id column and claim_id.")
        pairs = [(_s(c), _s(mid)) for mid, c in zip(table[member_col].tolist(), table["claim_id"].tolist()) if _s(mid) and _s(c)]
        name = handle_name(claims) if isinstance(claims, str) else ""
        sibling = name[: -len(".members")] if name.endswith(".members") else ""
        if sibling and store.has(sibling) and "claim_id" in store.get(sibling).columns:
            claim_table = store.get(sibling)
        else:
            warnings.append("claims= is a report-to-claim map without the claims themselves: every media row is held as life safety unknown (pass the claims table)")
    states: dict[str, int] = {}
    fps: dict[str, str] = {}
    if claim_table is not None and len(claim_table):
        ls = safety_lib.life_safety(claim_table, text_col="text" if "text" in claim_table.columns else None)
        ids = [_s(c) for c in claim_table["claim_id"].tolist()]
        states = {cid: int(s) for cid, s in zip(ids, ls.state.tolist())}
        fps = {cid: fp for cid, fp in zip(ids, claim_fingerprint(claim_table, id_col="claim_id").tolist())}
    row_of = {mid: r for r, mid in enumerate(msgs.ids)}
    members: dict[str, list[int]] = {}
    for cid, mid in pairs:
        r = row_of.get(mid)
        if cid and r is not None:
            members.setdefault(cid, []).append(r)
    checked = list(members)
    if pairs and not checked:
        warnings.append(
            f"no claim member is among the {_plural(len(msgs), 'message id')} checked (e.g. '{snippet(pairs[0][1], 24)}'): no media evidence written; "
            "pass messages= whose ids are the claims' member report ids (the reports table)"
        )
    records = []
    held = 0
    for cid in checked:
        flagged = [(r, f) for r in members[cid] for f in flags[r] if f in _MEDIA_FLAGS]
        if not flagged:
            continue
        lrs = {f: cfg.media_lr.get(f, 1.0) for _, f in flagged}
        flag = min(lrs, key=lambda f: (lrs[f], f))
        report_ids = list(dict.fromkeys(msgs.ids[r] for r, _ in flagged))
        times = [msgs.times[r] for r, _ in flagged if np.isfinite(msgs.times[r])]
        when = max(times) if times else at
        came = [msgs.arrivals[r] for r, _ in flagged if np.isfinite(msgs.arrivals[r])]
        known = max(max(came) if came else when, when)
        state = states.get(cid, -1)
        guarded = state != 0
        held += guarded
        note = f"{flag.lower().replace('_', ' ')} in report {', '.join(report_ids[:5])}{' ...' if len(report_ids) > 5 else ''}"
        if guarded:
            note += f"; held: life safety{' unknown' if state == -1 else ''} (the media flag alone would carry lr {lrs[flag]:g})"
        records.append(
            {
                "claim_id": cid, "source": "media_check", "source_type": "media_check", "stance": "neutral" if guarded else "refutes",
                "lr": 1.0 if guarded else float(lrs[flag]), "confidence": np.nan, "time": when, "origin": "media_check", "note": note,
                "claim_fp": fps.get(cid), "known_at": known, "valid_from": np.nan, "valid_until": np.nan,
                "gate": "held_life_safety" if guarded else None, "model_stance": "refutes", "span": None,
            }
        )
    new = pd.DataFrame(records, columns=["claim_id", "source", "source_type", "stance", "lr", "confidence", "time", "origin", "note",
                                         "claim_fp", "known_at", "valid_from", "valid_until", "gate", "model_stance", "span"])
    for col in ("time", "known_at", "valid_from", "valid_until"):
        new[col] = pd.to_datetime(pd.to_numeric(new[col], errors="coerce"), unit="s", utc=True)
    target = handle_name(append_to)
    if store.has(target):
        meta = store.meta(target)
        kind = str(meta.get("kind") or "records")
        if kind in PROTECTED_KINDS or target in call_inputs():
            what = f"{'an' if kind[:1] in 'aeiou' else 'a'} {kind} table" if kind in PROTECTED_KINDS else "one of this call's inputs"
            raise ToolFail(
                f"append_to='{target}' is {what}",
                hint="Pass the evidence handle verify_claims reads (for example '<claims>.evidence'), or a new name.",
            )
    merged: dict[str, int] = {"replaced": 0, "stale": 0}
    checked_set = set(checked)

    def grow(base: pd.DataFrame) -> pd.DataFrame:
        if len(base.columns) and "claim_id" not in base.columns:
            raise ToolFail(f"'{target}' is not an evidence table", hint="Name an evidence handle (it has claim_id), or a new name to create one.")
        mask = None
        if len(base) and "source" in base.columns:
            mask = np.array([_s(s) == "media_check" and _s(c) in checked_set for s, c in zip(base["source"].tolist(), base["claim_id"].tolist())], dtype=bool)
        frame, merged["replaced"], merged["stale"], _ = merge_evidence(base, new, replace_mask=mask, current_fp=fps or None)
        frame.attrs = dict(base.attrs)
        return frame

    if not len(new) and not store.has(target):
        return {"handle": None, "rows": 0, "held": 0, "replaced": 0, "claims_checked": len(checked)}
    handle = store.update(target, grow, kind="evidence", note="evidence rows (check_authenticity media_check)")
    if merged["stale"]:
        warnings.append(f"{merged['stale']} evidence rows dropped: written for an earlier version of their claims (the claims table was rebuilt)")
    return {"handle": handle, "rows": len(new), "held": held, "replaced": merged["replaced"], "claims_checked": len(checked)}


@tool
def check_authenticity(
    message: Annotated[
        str | None,
        Field(description="One message's text, or the transcript of a call, voicemail or video."),
    ] = None,
    messages: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Batch instead of message: text and optional message_id, time, channel, sender, signature, verify_code, media_id.'),
    ] = None,
    registry: Annotated[
        str | list[dict[str, Any]],
        Field(description="Official statements (sign_message's registry; generate_scenario writes '<prefix>.official'). Default: the workspace's only registry."),
    ] = "official",
    sender: Annotated[str | None, Field(description="Single message: the sender it claims, e.g. 'SUNPWR'.")] = None,
    channel: Annotated[str | None, Field(description='Single message: channel it arrived on (official channels: web, app, sms, email, social, ivr, press).')] = None,
    time: Annotated[str | None, Field(description='Single message: when it was seen (with a date).')] = None,
    signature: Annotated[str | None, Field(description='Single message: base64 signature carried with it.')] = None,
    verify_code: Annotated[
        str | None,
        Field(description='Single message: six-character verify code carried with it. Without message, the code is looked up and its statement quoted.'),
    ] = None,
    media: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Attachment hashes: media_id, sha256, phash, first_seen, capture_lat, capture_lon, credentials.'),
    ] = None,
    known_media: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Earlier media to compare hashes with (sha256 and/or 64-bit hex phash, optional media_id).'),
    ] = None,
    redflags: Annotated[
        str | dict[str, Any] | None,
        Field(description='Red-flag pack (default: payment request, gift card, urgency, disconnection threat, unofficial link; English and Spanish).'),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Judge at this time (with a date): later statements and messages are ignored and expiry is tested then. Default: the latest time in the data.'),
    ] = None,
    claims: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description="Batch: claims from cluster_reports (claim_id, member_ids) or its '.members' table, member ids being message ids; with append_to, recycled or misplaced media becomes evidence rows."),
    ] = None,
    append_to: Annotated[str | None, Field(description='Evidence handle (the one verify_claims reads) that gets those media_check rows.')] = None,
    top_k: Annotated[int, Field(description='Batch: rows to show, most in need of attention first.', ge=1, le=50)] = 10,
    save_as: Annotated[str | None, Field(description='Handle for the full result table.')] = None,
) -> dict[str, Any]:
    """Check whether a message, or a table of messages, is an authentic official communication by comparing it with
    the signed official registry (signature, verify code, wording, sender, scam red flags).

    Returns a verdict (verified_official, matches_official_unverified_channel, altered_from_official,
    no_official_match), what changed, and a short reply.
    Text and provenance only: cannot inspect audio or video; pass a transcript.
    Not for judging whether a claim is true (use verify_claims).
    """
    cfg = _policy(redflags)
    if message is not None and messages is not None:
        raise ToolFail("both message and messages were given", hint="Pass message= (one text) or messages= (a table), not both.")
    single = messages is None
    alone = [k for k, v in (("sender", sender), ("channel", channel), ("time", time), ("signature", signature), ("verify_code", verify_code)) if _s(v)]
    if not single and alone:
        raise ToolFail(
            f"{', '.join(alone)} cannot be combined with messages=: each describes one message",
            hint="With messages=, put these in columns of the table: sender, channel, time, signature, verify_code.",
        )
    if (claims is not None or append_to) and single:
        raise ToolFail(
            "claims= and append_to= need messages=",
            hint="Pass messages=<table whose ids are the claims' member report ids>, media=<hash table>, claims=<claims handle> and append_to=<evidence handle>.",
        )
    if (claims is not None) != bool(append_to):
        raise ToolFail(
            "claims= and append_to= go together",
            hint="Pass both: claims='<claims handle>' and append_to='<evidence handle verify_claims reads>', e.g. 'claims.evidence'.",
        )
    at_given = parse_time(as_of, "as_of").timestamp() if as_of else None
    warnings: list[str] = []
    if single:
        body = _s(message)
        if not body and not _s(verify_code):
            raise ToolFail(
                "no message to check",
                hint="Pass message='<text or transcript>' (optionally sender, channel, time, signature, verify_code), or messages=<handle, file or records>.",
            )
        line = _code_line().match(body) if body and len(body) <= 80 else None
        if line:
            verify_code = _s(verify_code) or next((g for g in line.groups() if g), "")
            body = ""
        if body:
            _refuse_file(body, "message")
        frame = pd.DataFrame(
            [{"message_id": "message", "text": body, "sender": _s(sender), "channel": _s(channel), "signature": _s(signature), "verify_code": _s(verify_code)}]
        )
        frame["time"] = pd.to_datetime([parse_time(time, "time") if _s(time) else pd.NaT], utc=True)
    else:
        if isinstance(messages, str):
            _refuse_file(messages, "messages", tables_ok=True)
        frame = resolve(messages, what="messages")

    assumptions: list[str] = []
    family = handle_name(messages).rsplit(".", 1)[0] if isinstance(messages, str) and "." in handle_name(messages) else None
    if isinstance(registry, str) and not get_store().has(registry):
        asked = handle_name(registry)
        found = signing.registries()
        if family and get_store().has(f"{family}.{asked}"):
            registry = f"{family}.{asked}"
        elif asked == "official" and len(found) == 1:
            registry = found[0]
            assumptions.append(f"registry 'official' does not exist: used '{registry}', the only official registry in the workspace")
    reg, notes = _load_registry(registry, as_of)
    warnings += notes
    msgs = _load_messages(frame, single, as_of, warnings, assumptions, reg)
    if isinstance(registry, str) and get_store().has(registry):
        msgs.used["registry"] = handle_name(registry)
        if family and get_store().has(f"{family}.official") and handle_name(registry) != f"{family}.official":
            warnings.append(f"registry '{handle_name(registry)}' was used, but '{handle_name(messages)}' has a sibling registry: pass registry='{family}.official' if that was meant")
    if family and media is None and any(msgs.media_ids) and get_store().has(f"{family}.media"):
        warnings.append(f"attachments not checked: pass media='{family}.media'")
    n, m = len(msgs), len(reg)

    if at_given is not None:
        at = float(at_given)
    else:
        seen = [float(np.nanmax(v)) for v in (reg.times, msgs.times) if len(v) and np.isfinite(v).any()]
        at = max(seen) if seen else float("nan")
        if np.isfinite(reg.expires).any():
            assumptions.append(f"as_of not given: expiry judged at the latest time in the data ({_stamp(at) or 'unknown'}); pass as_of=<current UTC time> for a live check")
    status, in_force = _currency(reg, at, warnings)
    rivals = _rivals(reg, status)

    if single and not msgs.bodies[0]:
        return _lookup_code(msgs.codes[0], reg, status, in_force, cfg, warnings, assumptions, rivals)
    if n == 0:
        return ok("0 messages to check", total=0, hint="No message had text at as_of. Pass rows with a text column, or a later as_of.", warnings=warnings or None)

    hits = _match(msgs, reg, status, cfg)
    found_changes = _changes(msgs, reg, hits, cfg, status)
    nearest, similarity, code_state = hits.nearest, hits.similarity, hits.code_state
    changes, contained, partial, omitted = found_changes.changes, found_changes.contained, found_changes.partial, found_changes.omitted
    sig_state, sig_owner = _signature_states(msgs, reg, nearest, warnings)
    same_text = np.array([nearest[r] >= 0 and reg.keys[nearest[r]] == msgs.keys[r] for r in range(n)], dtype=bool)
    changed = np.array([bool(c) for c in changes], dtype=bool)

    labels = _sender_labels(msgs.senders, reg, cfg)
    sender_state = [labels[s][0] for s in msgs.senders]
    if cfg.known_official:
        known_keys = {senders_lib.sender_key(k) for k in cfg.known_official}
        named = [x for x in dict.fromkeys(msgs.senders) if labels[x][0] == "official" and senders_lib.sender_key(x) not in known_keys]
        odd = senders_lib.label_senders(named, list(cfg.known_official), cfg.senders) if named else {}
        alike = [(x, like) for x, (label, like) in odd.items() if label == "lookalike"
                 and re.sub(r"[\W_]+", "", senders_lib.sender_key(x)) != re.sub(r"[\W_]+", "", senders_lib.sender_key(like or ""))]
        if alike:
            x, like = alike[0]
            warnings.append(
                f"sender '{x}' is official only because this registry lists it: it resembles the utility's known sender '{like}' (redflags pack "
                f"sender.known_official) but is not it; check that '{x}' is an official channel before relaying its messages"
            )
    lookalike = np.array([s == "lookalike" for s in sender_state], dtype=bool)
    suspect_reg: set[str] = set()
    if cfg.known_official:
        known_keys = {senders_lib.sender_key(k) for k in cfg.known_official}
        reg_named = [x for x in dict.fromkeys(reg.senders) if x and senders_lib.sender_key(x) not in known_keys]
        reg_odd = senders_lib.label_senders(reg_named, list(cfg.known_official), cfg.senders) if reg_named else {}
        suspect_reg = {x for x, (label, like) in reg_odd.items() if label == "lookalike"
                       and re.sub(r"[\W_]+", "", senders_lib.sender_key(x)) != re.sub(r"[\W_]+", "", senders_lib.sender_key(like or ""))}

    sig_ok = np.array([s == "valid" for s in sig_state], dtype=bool)
    sig_bad = np.array([s in ("invalid", "unchecked") for s in sig_state], dtype=bool)
    code_ok = np.array([c == "valid" for c in code_state], dtype=bool)
    proven = sig_ok | (code_ok & ~sig_bad)
    verified = proven & ~lookalike
    close = similarity >= min(cfg.altered_sim, cfg.match_sim)
    altered = ~verified & close & changed
    matches = ~verified & ~altered & (proven | (similarity >= cfg.match_sim) | (close & (same_text | contained | partial)))
    verdict = np.select([verified, altered, matches], [VERIFIED, ALTERED, MATCHES], default=NO_MATCH).tolist()
    listed = (nearest >= 0) & (same_text | ~proven)
    unchecked = np.array([s == "unchecked" or c == "unchecked" for s, c in zip(sig_state, code_state)], dtype=bool)

    unique = list(dict.fromkeys(msgs.bodies))
    read = dict(zip(unique, lexicon_lib.life_safety_texts(unique).tolist()))
    ls_state = [int(read[b]) for b in msgs.bodies]
    danger_of = {b: read[b] == 1 or _danger(b) for b in unique}
    danger = [danger_of[b] for b in msgs.bodies]
    ls_out = [1 if s == 1 else (-1 if s == -1 or d else 0) for s, d in zip(ls_state, danger)]

    signed_rows = [i for i in range(m) if reg.trusted(i) == signing.VALID]
    domains = senders_lib.official_domains([reg.senders[i] for i in signed_rows], cfg.flags, [reg.bodies[i] for i in signed_rows])
    link_family = any(name == "UNOFFICIAL_LINK" for name, _ in cfg.flags.families)
    def wording_flags(body: str) -> list[str]:
        got = senders_lib.text_flags(body, cfg.flags, domains, danger=danger_of[body])
        if danger_of[body] and any(f in _PAY_SIGNS for f in got):
            got = senders_lib.text_flags(body, cfg.flags, domains, danger=False)
        return got

    flag_cache = {b: wording_flags(b) for b in unique}
    hosts_of: dict[str, set[str]] = {}

    def hosts(body: str) -> set[str]:
        if body not in hosts_of:
            hosts_of[body] = {senders_lib.link_host(mt) for mt in cfg.flags.link.finditer(body)}
        return hosts_of[body]

    own_flags: dict[int, list[str]] = {}
    text_flags: list[list[str]] = []
    for r in range(n):
        j = int(nearest[r])
        if verdict[r] == VERIFIED:
            text_flags.append([])
            continue
        mine = list(flag_cache[msgs.bodies[r]])
        if not domains and link_family and "UNOFFICIAL_LINK" not in mine:
            theirs = hosts(reg.bodies[j]) if j >= 0 and (close[r] or listed[r] and proven[r]) else set()
            if hosts(msgs.bodies[r]) - theirs:
                mine.append("UNOFFICIAL_LINK")
        if verdict[r] != NO_MATCH and j >= 0 and reg.trusted(j) == signing.VALID and reg.senders[j] not in suspect_reg:
            if j not in own_flags:
                own_flags[j] = senders_lib.text_flags(reg.bodies[j], cfg.flags, domains, danger=danger_of.get(reg.bodies[j], _danger(reg.bodies[j])))
            mine = [f for f in mine if f not in own_flags[j] or f == "GIFT_CARD"]
        text_flags.append(mine)

    unsigned_near = np.array([nearest[r] >= 0 and reg.trusted(int(nearest[r])) == signing.UNSIGNED and not proven[r] for r in range(n)], dtype=bool)
    suspect_near = np.array([nearest[r] >= 0 and reg.senders[int(nearest[r])] in suspect_reg and not proven[r] for r in range(n)], dtype=bool)
    weak_near = unsigned_near | suspect_near
    capped = np.zeros(n, dtype=bool)
    for r in np.flatnonzero(weak_near).tolist():
        if verdict[r] in (MATCHES, ALTERED) and any(f in _SCAM_SIGNS for f in text_flags[r]):
            verdict[r], capped[r] = NO_MATCH, True
    scam_rows: dict[int, bool] = {}

    def quotable(i: int) -> bool:
        """Official text may be quoted from row i: it verifies, or its key is missing, or it raises no scam sign."""
        if reg.trusted(i) != signing.UNSIGNED and reg.senders[i] not in suspect_reg:
            return True
        if i not in scam_rows:
            own = senders_lib.text_flags(reg.bodies[i], cfg.flags, domains, danger=False)
            scam_rows[i] = any(f in _SCAM_SIGNS for f in own)
        return not scam_rows[i]

    media_flags: list[list[str]] = [[] for _ in range(n)]
    creds: list[str | None] = [None] * n
    if media is not None:
        media_ids = msgs.media_ids
        if single and not media_ids[0]:
            attached = resolve(media, what="media")
            if len(attached) == 1 and "media_id" in attached.columns:
                media_ids = _strs(attached, "media_id")
            else:
                warnings.append("media not checked: a single message has no media_id; pass messages=[{'text': ..., 'media_id': ...}] or a one-row media table")
        if any(media_ids):
            lat, lon = msgs.coordinates()
            media_flags, creds, notes = _media_checks(media, known_media, media_ids, msgs.times, lat, lon, at, cfg)
            warnings += notes
        elif not single:
            warnings.append("media not checked: messages has no media_id values")
    elif known_media is not None:
        warnings.append("known_media ignored: pass media= (the hash rows of the attachments) as well")

    skew = cfg.issue_skew_s
    notes_out: list[str | None] = [None] * n
    proof_flags: list[list[str]] = [[] for _ in range(n)]
    for r in range(n):
        if sig_state[r] == "invalid":
            proof_flags[r].append(SIGNATURE_INVALID)
        if unchecked[r]:
            proof_flags[r].append(SIGNATURE_UNCHECKED)
        if lookalike[r] and verdict[r] != NO_MATCH:
            proof_flags[r].append(LOOKALIKE_SENDER)
        if unsigned_near[r] and (verdict[r] != NO_MATCH or capped[r]):
            proof_flags[r].append(UNSIGNED_STATEMENT)
        if suspect_near[r] and LOOKALIKE_SENDER not in proof_flags[r] and (verdict[r] != NO_MATCH or capped[r]):
            proof_flags[r].append(LOOKALIKE_SENDER)
        t = msgs.times[r]
        j = int(sig_owner[r]) if sig_owner[r] >= 0 else int(nearest[r])
        if np.isfinite(t) and j >= 0 and np.isfinite(reg.times[j]) and reg.times[j] > t + skew:
            proof_flags[r].append(PREDATES_STATEMENT)
            tail = "check the clocks" if proven[r] else "it is not a copy of it"
            notes_out[r] = f"seen at {_stamp(t)}, before {_entry(reg, j)} {reg.ids[j]} was issued at {_stamp(reg.times[j])}: {tail}"
        elif (
            hits.early[r] >= 0 and not same_text[r] and hits.early_sim[r] >= cfg.match_sim
            and (hits.early_sim[r] > similarity[r] + 1e-6 or reg.keys[int(hits.early[r])] == msgs.keys[r])
        ):
            e = int(hits.early[r])
            proof_flags[r].append(PREDATES_STATEMENT)
            notes_out[r] = f"seen at {_stamp(t)}, before {_entry(reg, e)} {reg.ids[e]} was issued at {_stamp(reg.times[e])}: it is not a copy of it"
    flags = [text_flags[r] + media_flags[r] + proof_flags[r] for r in range(n)]

    currency: list[str | None] = [None] * n
    current: list[str | None] = [None] * n
    replies: list[str] = [""] * n
    disagree: list[list[int]] = [[] for _ in range(n)]
    plain = [r for r in range(n) if verdict[r] == NO_MATCH and not danger[r] and not text_flags[r]]
    unmatched = [r for r in range(n) if verdict[r] == NO_MATCH]
    related = _related(msgs, reg, hits.raw_scores if hits.raw_scores is not None else hits.scores,
                       hits.raw_index if hits.raw_index is not None else hits.index, unmatched, cfg)
    plain_set = set(plain)
    for r in range(n):
        j = int(nearest[r])
        if verdict[r] == NO_MATCH:
            signs = ", ".join(f.lower().replace("_", " ") for f in text_flags[r][:2])
            now = int(in_force[related[r]]) if r in related and r in plain_set else -1
            now = now if now >= 0 and reg.trusted(now) != signing.UNSIGNED else -1
            now, group = rivals.protect(reg, now)
            if danger[r]:
                scam = any(f in _SCAM_SIGNS for f in text_flags[r])
                first = _reply(cfg, "no_match_signs_safety", signs=signs) if scam else ""
                if "911" not in first:
                    first = ""
                if not first and not signs and _need_only(msgs.bodies[r]):
                    first = _reply(cfg, "no_match_need")
                    first = first if "911" in first else _NEED_REPLY
                replies[r] = first or (_reply(cfg, "no_match_safety_signs", signs=signs) if signs else "") or _reply(cfg, "no_match_safety") or _SAFETY_REPLY
            elif signs:
                replies[r] = _reply(cfg, "no_match_signs", signs=signs)
            elif now >= 0 and group:
                replies[r] = _conflict_reply(cfg, "unverified", reg, now, group)
                disagree[r] = group
            elif now >= 0:
                replies[r] = _reply(cfg, "no_match_related", reg.bodies[now], current=reg.ids[now])
            else:
                replies[r] = _reply(cfg, "no_match")
            continue
        prefix = ""
        if lookalike[r]:
            like = labels[msgs.senders[r]][1] or reg.senders[j] or "the official sender"
            prefix = (_reply(cfg, "lookalike_prefix", sender=like) or snippet(_LOOKALIKE_PREFIX.replace("{sender}", like), 80)) + " "
        room = REPLY_MAX - len(prefix)
        clock = (_reply(cfg, "clock_note") or _CLOCK_NOTE) if PREDATES_STATEMENT in proof_flags[r] and proven[r] else ""
        room -= len(clock) + 1 if clock else 0
        if not listed[r]:
            replies[r] = prefix + _reply(cfg, "verified_unlisted", limit=room) + (" " + clock if clock else "")
            continue
        now = int(in_force[j])
        now, disagree[r] = rivals.protect(reg, now)
        currency[r] = CURRENCY[status[j]]
        current[r] = reg.ids[now] if now >= 0 else None
        signed_now = now >= 0 and reg.trusted(now) != signing.UNSIGNED
        kind = ""
        if verdict[r] != VERIFIED and text_flags[r]:
            kind = "signs_official" if signed_now and not weak_near[r] else "signs_unsigned"
        elif weak_near[r] or (verdict[r] != VERIFIED and now >= 0 and not signed_now):
            kind = "altered_unsigned" if verdict[r] == ALTERED else "matches_unsigned"
        if suspect_near[r] and not unsigned_near[r] and kind.endswith("_unsigned") and cfg.replies.get(kind.replace("_unsigned", "_lookalike")):
            kind = kind.replace("_unsigned", "_lookalike")
        if not (kind and cfg.replies.get(kind)):
            if verdict[r] == ALTERED:
                kind = "altered" if now >= 0 else "altered_lapsed"
            else:
                stem = "verified" if verdict[r] == VERIFIED else "matches"
                kind = f"{stem}_current" if status[j] == 0 else (f"{stem}_replaced" if now >= 0 else f"{stem}_lapsed")
                if kind == "matches_current" and unchecked[r] and cfg.replies.get("matches_unchecked"):
                    kind = "matches_unchecked"
        signs = ", ".join(f.lower().replace("_", " ") for f in text_flags[r][:2])
        body = _reply(
            cfg, kind, reg.bodies[now] if now >= 0 and quotable(now) else "", limit=room, id=reg.ids[j], sender=reg.senders[j] or "the official sender",
            current=reg.ids[now] if now >= 0 else "", signs=signs,
        )
        if disagree[r] and quotable(now) and not kind.startswith(("signs_", "matches_unsigned", "altered_unsigned")):
            body = _conflict_reply(cfg, "verified" if verdict[r] == VERIFIED else "unverified", reg, now, disagree[r], limit=room, id=reg.ids[j])
        if clock and body.endswith("…") and verdict[r] != VERIFIED:
            body = snippet(f"Not verified: it matches official update {reg.ids[j]}" + (", now replaced by " + reg.ids[now] if now >= 0 and now != j else "") + ".", room)
        replies[r] = prefix + body
        if clock:
            replies[r] = snippet(replies[r], max(24, REPLY_MAX - len(clock) - 1)) + " " + clock

    if any(disagree):
        warnings.append(_conflict_note(reg, [g for g in disagree if g]))

    shown_near = [reg.ids[nearest[r]] if nearest[r] >= 0 and (close[r] or listed[r] and proven[r]) else None for r in range(n)]
    scores_out = [(sig(min(1.0 if same_text[r] else 0.999, float(v)), 3) if m and nearest[r] >= 0 else (0 if m else None)) for r, v in enumerate(similarity)]
    official_text: list[str | None] = []
    for r in range(n):
        j = int(nearest[r])
        if verdict[r] == NO_MATCH:
            now = int(in_force[related[r]]) if r in related and not capped[r] else -1
            now = rivals.protect(reg, now)[0]
            official_text.append(reg.bodies[now] if now >= 0 and quotable(now) else None)
        elif j < 0 or not shown_near[r]:
            official_text.append(None)
        else:
            now = rivals.protect(reg, int(in_force[j]))[0]
            k = now if now >= 0 else j
            official_text.append(reg.bodies[k] if quotable(k) else None)
    table = pd.DataFrame(
        {
            msgs.id_col: msgs.ids,
            "verdict": verdict,
            "signature": sig_state,
            "code": code_state,
            "sender": sender_state,
            "sender_like": [labels[s][1] for s in msgs.senders],
            "currency": currency,
            "flags": flags,
            "nearest": shown_near,
            "similarity": scores_out,
            "changes": changes,
            "partial": [bool(p) for p in partial],
            "omitted": omitted,
            "current": current,
            "conflict": [[reg.ids[i] for i in g] or None for g in disagree],
            "credentials": creds,
            "life_safety": [True if s == 1 else (False if s == 0 else None) for s in ls_out],
            "life_safety_status": ["true" if s == 1 else ("false" if s == 0 else "unknown") for s in ls_out],
            "danger_words": [bool(d) for d in danger],
            "reply": replies,
            "message": [snippet(b, 300) for b in msgs.bodies],
            "official_text": official_text,
            "note": notes_out,
        }
    )

    sure = sum(1 for r in range(n) if danger[r] and not verified[r] and ls_out[r] == 1)
    maybe = sum(1 for r in range(n) if danger[r] and not verified[r] and ls_out[r] != 1)
    if sure or maybe:
        possible = f"name{'s' if maybe == 1 else ''} a possible danger (life safety unknown)"
        if sure:
            said = f"{_plural(sure, 'unverified message')} report{'s' if sure == 1 else ''} a danger to life"
            said += f" and {maybe:,} more {possible}" if maybe else ""
        else:
            said = f"{_plural(maybe, 'unverified message')} {possible}"
        warnings.append(f"{said}: unverified is not false, treat as real until checked")
    unread = sum(1 for r in range(n) if not danger[r] and not verified[r] and ls_out[r] == -1)
    if unread and not single:
        warnings.append(
            f"{_plural(unread, 'other unverified message')} name{'s' if unread == 1 else ''} no danger but could not be read as safe either: "
            "life_safety is empty (unknown) for them in the table, life_safety_status 'unknown'; only 'false' means read as safe"
        )
    if hits.backend == "hash-ngram":
        warnings.append("embedding model unavailable: similarity is lexical (hash-ngram), so paraphrases score lower")
    spanish = {b: len(_SPANISH.findall(b)) >= 3 for b in dict.fromkeys(msgs.bodies[r] for r in range(n) if verdict[r] == NO_MATCH)}
    foreign = sum(1 for r in range(n) if verdict[r] == NO_MATCH and spanish[msgs.bodies[r]])
    if foreign and m and not any(len(_SPANISH.findall(b)) >= 3 for b in reg.bodies):
        warnings.append(f"{_plural(foreign, 'unmatched message')} look{'s' if foreign == 1 else ''} Spanish: a translation of a statement is not recognised as that statement; sign each language version with sign_message")
    assumptions.append(
        f"redflags pack limits: match at similarity >= {cfg.match_sim:g}; altered at >= {cfg.altered_sim:g} with >= {cfg.shared_words:.0%} shared words and a changed fact"
    )
    empty_hint = None if m else "The registry holds no statements: issue them with sign_message, or pass a later as_of."
    roles_map = {"id": msgs.id_col, "text": "message"}

    if single:
        handle = save(table, save_as=save_as, suffix="authenticity", kind="authenticity", roles_map=roles_map) if save_as else None
        label = verdict[0]
        what = "unsigned registry entry" if unsigned_near[0] else "official statement"
        if nearest[0] >= 0 and label != NO_MATCH and listed[0]:
            head = f"{label}: {'is' if same_text[0] else ('excerpt of' if partial[0] else 'nearest is')} {what} {reg.ids[nearest[0]]} ({currency[0]}, similarity {scores_out[0]:g})"
        elif capped[0]:
            head = f"{label}: matches only {what} {reg.ids[nearest[0]]} (proves nothing) and carries warning signs"
        elif label == VERIFIED:
            head = f"{label}: signed with the official key; the statement is not in this registry"
        elif shown_near[0]:
            head = f"{label}: not a copy of any of {_plural(m, 'official statement')} (nearest {shown_near[0]}, similarity {scores_out[0]:g})"
        else:
            head = f"{label}: nothing close in {_plural(m, 'official statement')} (best similarity {format(scores_out[0], 'g') if m else 'n/a'})"
        tail = [f"signature {sig_state[0]}"]
        if code_state[0] != "absent":
            tail.append(f"code {code_state[0]}")
        if msgs.senders[0]:
            tail.append(f"sender {sender_state[0]}")
        if changes[0]:
            tail.append(f"changed: {changes[0][0]}")
        if flags[0]:
            tail.append(_plural(len(flags[0]), "red flag"))
        return ok(
            snippet(f"{head}; {'; '.join(tail)}", 160),
            verdict=label,
            signature=sig_state[0],
            code=code_state[0] if code_state[0] != "absent" else None,
            sender=sender_state[0] if msgs.senders[0] else None,
            sender_like=labels[msgs.senders[0]][1],
            currency=currency[0],
            nearest=shown_near[0],
            similarity=scores_out[0] if m else None,
            partial=True if partial[0] else None,
            omitted=omitted[0] or None,
            changes=changes[0][:3] or None,
            more=max(0, len(changes[0]) - 3),
            current=current[0] if current[0] != shown_near[0] else None,
            conflict=[reg.ids[i] for i in disagree[0]] or None,
            flags=flags[0] or None,
            note=notes_out[0],
            credentials=creds[0],
            life_safety=_ls_shown(danger[0], ls_out[0]),
            reply=replies[0],
            handle=handle,
            backend=hits.backend,
            used={"code_line": "stripped"} if msgs.used.get("code_line") else None,
            hint=empty_hint,
            warnings=warnings or None,
            assumptions=assumptions or None,
        )

    if claims is not None and append_to and media is None:
        warnings.append("claims= and append_to= without media=: no attachment was checked, so no media evidence can be written (pass media=<hash table>)")
    evidence = _media_evidence(claims, append_to, msgs, media_flags, at, cfg, warnings) if claims is not None and append_to else None
    handle = save(table, save_as=save_as, source=messages, suffix="authenticity", kind="authenticity", roles_map=roles_map)
    suspect = {ALTERED: 0, NO_MATCH: 1, MATCHES: 2, VERIFIED: 3}
    signals = [len(flags[r]) + (lookalike[r] and LOOKALIKE_SENDER not in flags[r]) + (code_state[r] == "mismatch") for r in range(n)]
    urgent = [danger[r] and verdict[r] in (ALTERED, NO_MATCH) for r in range(n)]
    first, more = cap(sorted(range(n), key=lambda r: (not urgent[r], suspect[verdict[r]], not (danger[r] and not verified[r]), -signals[r], r)), top_k)
    rows = []
    for r in first:
        rec = {"id": msgs.ids[r], "verdict": verdict[r], "signature": sig_state[r], "sender": sender_state[r], "currency": currency[r],
               "flags": flags[r] or None, "nearest": shown_near[r], "similarity": scores_out[r], "changes": changes[r][:3] or None,
               "partial": True if partial[r] else None, "omitted": omitted[r] or None,
               "conflict": [reg.ids[i] for i in disagree[r]] or None,
               "life_safety": _ls_shown(danger[r] and not verified[r], ls_out[r])}
        rows.append({k: v for k, v in rec.items() if v is not None})
    counts = Counter(verdict)
    summary = (
        f"{_plural(n, 'message')} vs {_plural(m, 'official statement')}: {counts[VERIFIED]:,} verified, {counts[MATCHES]:,} match unverified, "
        f"{counts[ALTERED]:,} altered, {counts[NO_MATCH]:,} no match"
    )
    extras = [
        (sum(1 for f in flags if f), "red-flagged"),
        (sender_state.count("lookalike"), "lookalike sender" + ("" if sender_state.count("lookalike") == 1 else "s")),
        (sum(1 for c in currency if c in CURRENCY[1:]), "out of date"),
        (sum(urgent), "unverified danger report" + ("" if sum(urgent) == 1 else "s")),
        (evidence["rows"] if evidence else 0, "media evidence row" + ("" if evidence and evidence["rows"] == 1 else "s")),
    ]
    for k, (count, label) in enumerate(part for part in extras if part[0]):
        piece = f"{'; ' if k == 0 else ', '}{count:,} {label}"
        if len(summary) + len(piece) > 160:
            break
        summary += piece
    out = ok(
        snippet(summary, 160),
        total=n,
        verdicts={v: counts[v] for v in VERDICTS},
        rows=rows,
        more=more,
        handle=handle,
        evidence=evidence,
        used=msgs.used,
        backend=hits.backend,
        hint=empty_hint,
        warnings=warnings or None,
        assumptions=assumptions or None,
    )
    while top_k <= 10 and len(out["rows"]) > 1 and len(dumps(out)) > BUDGET:
        out["rows"] = out["rows"][:-1]
        out["more"] = n - len(out["rows"])
    return out
