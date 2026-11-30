"""sign_message: issue an official message - sign it, give it a short verify code, record it in the registry.

Provenance is established by authenticating the real, not by detecting the fake:
a statement issued here can later be proven official by check_authenticity, and
anything without that proof is merely unverified.

Because whatever is signed here is treated as official from then on, the issuer is checked first: a sender
that looks like a registered one is refused (unless allow_new_sender), a first-time sender and wording that
trips the scam red flags are warned about, a supersedes link to a later statement is refused, and a new
statement that negates, changes a status or a figure of, or repeats a statement still in force is reported (the
contradiction model is asked about close wordings no word rule explains, and about any two statements in force on the
same subject: the same topic and area, or the same sender and one of them).
"""

from __future__ import annotations

import bisect
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
from pydantic import Field

from ..core import ToolFail, cap, device, get_store, iso, models, ok, pack, parse_time, resolve, roles, schema, signing, sim, snippet, tool
from ..core import registry as registry_lib
from ..core import safety, senders
from ..core import text as text_lib
from ..core.data import DATA_EXT, PROTECTED_KINDS, looks_like_path, seconds
from ..core.store import Store, handle_name

CHANNELS = ("web", "app", "sms", "email", "social", "ivr", "press")
COLUMNS = list(schema.OFFICIAL)
SIGNED_FIELDS = ("signature", "key_id", "verify_code")
_AUTO_ID = re.compile(r"^S(\d+)$")
_ROLES = {"id": "statement_id", "text": "text", "time": "time", "source": "sender", "source_type": "channel"}
MAX_PAIRS = 5000
MAX_SCAN = 200_000
MAX_NLI = 128
NLI_LIMIT = 0.9
LOOSE_NLI_LIMIT = 0.95
SHOW = 5

_ENDING = re.compile(
    r"\b(?:lifted|rescinded|cancell?ed|ended|expired|withdrawn|revoked|all[ -]clear|called off|levantad[oa]s?|cancelad[oa]s?|terminad[oa]s?)\b",
    re.I,
)
_PREFIXES = ("un", "in", "im", "il", "ir", "non", "dis")
_STATUS_FALLBACK = ["open", "closed", "full", "safe", "unsafe", "reopened", "intact", "failed", "breached", "reduced"]
_KIND_SOURCES = ("event_type", "event", "type", "state", "status", "action")
_TITLED = re.compile(r"(?<=[^.!?;:\s]\s)[A-Z][a-z]+")


def _s(value: Any) -> str:
    """A cell as a stripped string; '' for None, NaN, NaT."""
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


def _count(n: int) -> str:
    return f"{n:,} statement{'' if n == 1 else 's'}"


def _is_file(token: str) -> bool:
    try:
        return Path(token).expanduser().is_file()
    except (OSError, ValueError):
        return False


def _when(value: Any, what: str) -> pd.Timestamp | None:
    """A cell as a UTC timestamp at seconds precision (what the signature covers), or None when empty."""
    return parse_time(value, what).floor("s") if _s(value) else None


def _names(items: list[str], n: int = 5) -> str:
    shown = ", ".join(items[:n])
    return f"{shown} (+{len(items) - n} more)" if len(items) > n else shown


def _registry_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """A stored table as a registry: an empty frame with the registry columns when there is none yet."""
    if df is None or (len(df) == 0 and len(df.columns) == 0):
        return pd.DataFrame(columns=COLUMNS)
    missing = [c for c in ("statement_id", "text") if c not in df.columns]
    if missing:
        raise ToolFail(
            f"handle '{name}' is not an official registry (no {', '.join(missing)} column)",
            hint=f"Pass registry='<new name>' to start a new registry, or load statements with columns {COLUMNS[:5]}.",
        )
    return df


def _open_registry(registry: str) -> tuple[str, pd.DataFrame, str]:
    """(handle name, current rows, the kind to save it under)."""
    name = handle_name(str(registry or ""))
    if looks_like_path(name):
        raise ToolFail(
            f"registry='{name}' looks like a file; the registry is a workspace handle",
            hint="Load the file first with load_data(source, name='official'), then pass registry='official'.",
        )
    name = Store.check_name(name)
    store = get_store()
    if not store.has(name):
        return name, pd.DataFrame(columns=COLUMNS), "official"
    old = _registry_frame(store.get(name), name)
    kind = str(store.meta(name).get("kind") or "records")
    return name, old, (kind if kind in PROTECTED_KINDS else "official")


def _loop(link: dict[str, str], starts: list[str]) -> list[str]:
    """The first supersedes chain from `starts` that comes back on itself, as the ids along it; [] when none does."""
    done: set[str] = set()
    for start in starts:
        path: list[str] = []
        on_path: set[str] = set()
        node = start
        while node and node not in done and node not in on_path:
            on_path.add(node)
            path.append(node)
            node = link.get(node, "")
        if node in on_path:
            return path[path.index(node) :] + [node]
        done.update(path)
    return []


def _times(values: list[Any]) -> list[pd.Timestamp | None]:
    out: list[pd.Timestamp | None] = []
    for v in values:
        try:
            t = pd.Timestamp(v) if _s(v) else None
        except (TypeError, ValueError):
            t = None
        if t is not None and t is not pd.NaT:
            t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
            out.append(t)
        else:
            out.append(None)
    return out


@dataclass
class _Plan:
    fresh: list[dict[str, Any]] = field(default_factory=list)
    repeats: list[str] = field(default_factory=list)
    updates: list[tuple[int, str, Any]] = field(default_factory=list)
    amended: dict[str, list[str]] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    new_senders: list[str] = field(default_factory=list)
    red_flags: dict[str, list[str]] = field(default_factory=dict)
    final: pd.DataFrame | None = None
    total: int = 0


def _edits(a: str, b: str) -> int:
    """Levenshtein distance of two short strings (sender ids)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _stems(known: list[str]) -> dict[str, str]:
    """Registered web domains by their name ('sunshinepower' -> 'sunshinepower.example'): a handle spelt like that
    name belongs with the domain, and one spelt almost like it is a look-alike of the domain. Names under six
    characters are too generic to compare."""
    out: dict[str, str] = {}
    for k in known:
        host = senders.sender_key(k).rsplit("@", 1)[-1]
        labels = host.split(".")[:-1] if senders.is_domain(host) else []
        stem = max(labels, key=len, default="")
        if len(stem) >= 6:
            out.setdefault(stem, k)
    return out


def _odd(key: str, rules: Any) -> int:
    """Characters of a sender key that stand in for a letter (0 for o, 5 for s, '|' for l, Cyrillic а for a). Two
    real letters that look alike (i / l, rn / m) are not counted: neither spelling of those is the plain one."""
    return sum(1 for ch in key if ch > "\x7f" or (ord(ch) in rules.single and not "a" <= ch <= "z"))


def _plainer(new: str, like: str, stems: dict[str, str], domains: set[str], rules: Any, anchors: frozenset[str] = frozenset()) -> bool:
    """True when sender key `new` is the plain spelling and the registered `like` the confusable one ('sunshinepower'
    against 'sunshinepovver'): a sender anchored to a registered domain (the domain's name, the domain itself or a
    mailbox at it) or named in the pack's known official senders wins, then fewer stand-in characters (digits,
    symbols, other scripts). A tie is not plainer, so the newcomer is refused. The answer does not depend on which of
    the two was signed first."""
    anchored = lambda k: k in stems or k in domains or senders.under(k, domains) or k in anchors  # noqa: E731
    if anchored(new) != anchored(like):
        return anchored(new)
    if anchored(new) or senders.skeleton(new, rules) != senders.skeleton(like, rules):
        return False
    return _odd(new, rules) < _odd(like, rules)


def _known_official(rules_pack: dict[str, Any]) -> list[str]:
    """The pack's known official senders (sender.known_official): the utility's own handles, compared with every
    newcomer even in an empty registry, so a look-alike signed first never becomes the anchor."""
    try:
        values = (rules_pack.get("sender") or {}).get("known_official") or []
        return [v for v in dict.fromkeys(_s(v) for v in values) if v] if isinstance(values, (list, tuple)) else []
    except (TypeError, AttributeError):
        return []


def _alnum(key: str) -> str:
    return re.sub(r"[\W_]+", "", key)


def _check_senders(old: pd.DataFrame, fresh: list[dict[str, Any]], allow_new_sender: bool, plan: _Plan) -> None:
    """Refuse a sender that looks like a registered one, like the name of a registered domain, or like one of the
    pack's known official senders (also in an empty registry); warn on a sender signing into this registry for the
    first time (the first sender of a new registry included), and on a registered sender that is a look-alike of the
    plain spelling being signed now. A refusal names both senders and does not favour the one signed first."""
    if not fresh:
        return
    known = [_s(v) for v in old["sender"].tolist()] if len(old) and "sender" in old.columns else []
    known = [k for k in dict.fromkeys(known) if k]
    keys = {senders.sender_key(k) for k in known}
    new = [s for s in dict.fromkeys(d["sender"] for d in fresh) if senders.sender_key(s) not in keys]
    cfg = senders.redflags_pack()
    rules = senders.sender_rules(cfg)
    known_off = _known_official(cfg)
    off_keys = {senders.sender_key(k) for k in known_off}
    again = [s for s in dict.fromkeys(d["sender"] for d in fresh) if senders.sender_key(s) in keys and senders.sender_key(s) not in off_keys]
    if again and known_off:
        seen = senders.label_senders(again, known_off, rules)
        for s in again:
            label, like = seen.get(s, ("unknown", None))
            if label == "lookalike" and like and _alnum(senders.sender_key(s)) != _alnum(senders.sender_key(like)):
                plan.warnings.append(
                    f"registered sender '{s}' resembles the known sender '{like}' (redflags pack sender.known_official) but is not it: "
                    f"check_authenticity treats it as official because this registry lists it; confirm '{s}' is an official channel"
                )
                break
    if not new:
        return
    anchors = [a for a in _known_official(cfg) if senders.sender_key(a) not in keys]
    anchor_keys = frozenset(senders.sender_key(a) for a in anchors)
    stems = {k: v for k, v in _stems(known + anchors).items() if k not in keys}
    domains = {k for k in keys | anchor_keys if senders.is_domain(k)}
    labels = senders.label_senders(new, known + anchors + list(stems), rules)
    suspects: list[tuple[str, str]] = []
    resembles: list[tuple[str, str]] = []
    for s in new:
        label, like = labels.get(s, ("unknown", None))
        mine = senders.sender_key(s)
        if label != "lookalike":
            if label == "official" and mine not in stems and mine not in anchor_keys:
                continue
            shape = senders.skeleton(mine, rules)
            room = min(rules.max_edit, len(shape) // 3)
            suspects += [
                (k, s)
                for k in known
                if _edits(senders.skeleton(senders.sender_key(k), rules), shape) <= room
                and _plainer(mine, senders.sender_key(k), stems, domains, rules, anchor_keys)
            ]
            continue
        like_key = senders.sender_key(like)
        registered = like_key in keys
        if registered and _plainer(mine, like_key, stems, domains, rules, anchor_keys):
            suspects.append((like, s))
            continue
        if like_key in anchor_keys and _alnum(mine) == _alnum(like_key):
            resembles.append((s, like))
            continue
        if allow_new_sender:
            resembles.append((s, like))
            continue
        same_shape = [k for k in dict.fromkeys(known + anchors + list(stems.values())) if senders.skeleton(senders.sender_key(k), rules) == senders.skeleton(like_key, rules)]
        anchored = lambda k: k in stems or k in domains or senders.under(k, domains) or k in anchor_keys  # noqa: E731
        like = min(same_shape or [like], key=lambda k: (not anchored(senders.sender_key(k)), _odd(senders.sender_key(k), rules), k != like))
        like_key = senders.sender_key(like)
        tail = "Nothing was signed."
        if like_key in keys:
            rows = [sid for sid, who in zip(old["statement_id"].map(_s).tolist(), old["sender"].map(_s).tolist()) if who == like]
            raise ToolFail(
                f"sender '{s}' and the registered sender '{like}' look alike but are not the same: one of them may not be an official channel",
                hint=f"If '{s}' is an official sender, pass allow_new_sender=true, and check that '{like}' ({_names(rows, 3) or 'no statements'}) is one too; "
                f"if '{like}' is the sender meant, sign with it exactly. {tail}",
            )
        if like_key in anchor_keys:
            raise ToolFail(
                f"sender '{s}' looks like the known official sender '{like}' (redflags pack sender.known_official) but is not the same",
                hint=f"Sign with '{like}' exactly if that is the sender meant; if '{s}' really is another official sender, pass allow_new_sender=true. {tail}",
            )
        raise ToolFail(
            f"sender '{s}' looks like the name of the registered domain '{stems.get(like_key, like)}' but is not the same",
            hint=f"Sign with the registered sender exactly ({stems.get(like_key, like)}), or if '{s}' really is a new official sender pass "
            f"allow_new_sender=true. {tail}",
        )
    if suspects:
        bad, good = suspects[0]
        rows = [sid for sid, who in zip(old["statement_id"].map(_s).tolist(), old["sender"].map(_s).tolist()) if who == bad]
        plan.warnings.append(
            f"registered sender '{bad}' ({_names(rows, 3) or 'no statements'}) is a look-alike spelling of '{good}': check_authenticity treats it as "
            f"official while it stays in the registry; if it is not an official channel, keep a registry without it: "
            f"query_data(data=<registry>, where='sender != \"{bad}\"', save_as=<new registry>)"
        )
    if resembles:
        mine, like = resembles[0]
        plan.warnings.append(
            f"sender '{mine}' resembles the known sender '{like}' but is not it{' (signed because allow_new_sender=true)' if allow_new_sender else ''}: "
            f"confirm '{mine}' is an official channel, since check_authenticity treats every registry sender as official"
        )
    registered_domains = {k for k in keys if senders.is_domain(k)}
    first = [s for s in new if not senders.under(senders.sender_key(s), registered_domains)]
    if first:
        plan.new_senders = first
        many = len(first) > 1
        if known:
            verb = f"sign{'' if many else 's'} into this registry for the first time"
        else:
            verb = f"start{'' if many else 's'} this new registry"
        plan.warnings.append(
            f"sender{'s' if many else ''} {_names([repr(s) for s in first])} {verb} "
            f"(known: {_names(known) or 'none'}): check_authenticity will treat {'them' if many else 'it'} as official from now on; "
            f"confirm {'they are official channels' if many else 'it is an official channel'}"
        )


def _check_flags(old: pd.DataFrame, fresh: list[dict[str, Any]], plan: _Plan) -> None:
    """Red-flag wording (payment, gift card, disconnection threat, unofficial link) in the text being signed."""
    if not fresh:
        return
    try:
        rules = senders.flag_rules(senders.redflags_pack())
    except ToolFail as exc:
        plan.warnings.append(f"red-flag check skipped: {exc.error}")
        return
    known = [_s(v) for v in old["sender"].tolist()] if "sender" in old.columns and len(old) else []
    signed = old["signature"].map(_s).ne("").tolist() if "signature" in old.columns and len(old) else [False] * len(old)
    bodies = [_s(b) for b, s in zip(old["text"].tolist(), signed) if s] if len(old) else []
    base = senders.official_domains(known, rules, bodies)
    danger = safety.text_cue([d["text"] for d in fresh])
    for d, hurt in zip(fresh, danger.tolist()):
        domains = base | senders.official_domains([d["sender"]], rules)
        flags = senders.text_flags(d["text"], rules, domains, danger=bool(hurt))
        if flags:
            plan.red_flags[d["statement_id"]] = flags
    if plan.red_flags:
        first, flags = next(iter(plan.red_flags.items()))
        n = len(plan.red_flags)
        plan.warnings.append(
            f"text trips red flags {flags} that check_authenticity uses to spot scams"
            f"{f' ({n} statements, e.g. {first})' if n > 1 else ''}: an official statement normally never asks for payment by gift card or threatens disconnection"
        )


def _check_links(old: pd.DataFrame, old_ids: list[str], fresh: list[dict[str, Any]], updates: list[tuple[int, str, Any]], plan: _Plan) -> None:
    """Refuse a link to a statement issued later; warn on a link across topics or areas, and on forks."""
    old_t = _times(old["time"].tolist()) if "time" in old.columns else [None] * len(old)
    old_topic = [_s(v) for v in old["topic"].tolist()] if "topic" in old.columns else [""] * len(old)
    old_area = [_s(v) for v in old["area"].tolist()] if "area" in old.columns else [""] * len(old)
    rows: dict[str, list[tuple[pd.Timestamp | None, str, str]]] = {}
    for sid, t, tp, ar in zip(old_ids, old_t, old_topic, old_area):
        rows.setdefault(sid, []).append((t, tp, ar))
    for d in fresh:
        rows.setdefault(d["statement_id"], []).append((d["time"], _s(d["topic"]), _s(d["area"])))
    links: list[tuple[str, pd.Timestamp | None, str, str, str]] = [
        (d["statement_id"], d["time"], _s(d["topic"]), _s(d["area"]), d["supersedes"]) for d in fresh if d["supersedes"]
    ]
    links += [(old_ids[i], old_t[i], old_topic[i], old_area[i], value) for i, fld, value in updates if fld == "supersedes"]
    cross: list[str] = []
    for sid, t, tp, ar, target in links:
        copies = rows.get(target, [])
        timed = [c for c in copies if c[0] is not None]
        if t is not None and timed and all(c[0] > t for c in timed):
            later = min(c[0] for c in timed)
            raise ToolFail(
                f"{sid} cannot supersede {target}: {target} was issued later ({iso(later)}) than {sid} ({iso(t)})",
                hint=f"An earlier statement cannot replace a later one: {sid} is issued at {iso(t)}, {target} at {iso(later)}. "
                f"Name the statement {sid} really replaces, or give {sid} a time after {iso(later)}. Nothing was signed.",
            )
        if copies:
            _, ttp, tar = copies[-1]
            what = [w for w, a, b in (("topic", tp, ttp), ("area", ar, tar)) if a and b and a.casefold() != b.casefold()]
            if what:
                cross.append(f"{sid} ({tp or ar}) replaces {target} ({ttp or tar}): different {' and '.join(what)}")
    if cross:
        plan.warnings.append(
            f"{len(cross)} supersedes link(s) join different topics or areas, e.g. {cross[0]}: the replaced statement stops being in force; check the link"
        )
    by_target: dict[str, list[str]] = {}
    old_sup = [_s(v) for v in old["supersedes"].tolist()] if "supersedes" in old.columns else [""] * len(old)
    relinked = {i for i, fld, _ in updates if fld == "supersedes"}
    for i, (sid, sup) in enumerate(zip(old_ids, old_sup)):
        if sup and i not in relinked:
            by_target.setdefault(sup, []).append(sid)
    for sid, _, _, _, target in links:
        by_target.setdefault(target, []).append(sid)
    mine = {sid for sid, *_ in links}
    forks = [(target, reps) for target, reps in by_target.items() if len(reps) > 1 and mine & set(reps)]
    if forks:
        target, reps = forks[0]
        plan.warnings.append(
            f"{len(forks)} statement(s) are replaced by more than one statement, e.g. {target} by {', '.join(reps[:4])}: "
            f"each of {', '.join(reps[:4])} stays in force. If {reps[-1]} replaces {reps[-2]}, link it with supersedes='{reps[-2]}' instead"
        )


def _plan(
    old: pd.DataFrame,
    drafts: list[dict[str, Any]],
    *,
    name: str,
    key_id: str,
    allow_new_sender: bool,
    carried: list[str],
) -> _Plan:
    plan = _Plan(total=len(old))
    old_ids = [_s(v) for v in old["statement_id"].tolist()]
    old_row: dict[str, int] = {}
    if "signature" in old.columns:
        for i, value in enumerate(old["signature"].tolist()):
            if _s(value):
                old_row.setdefault(_s(value), i)
    old_sup = [_s(v) for v in old["supersedes"].tolist()] if "supersedes" in old.columns else [""] * len(old)
    fresh: list[dict[str, Any]] = []
    amend: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    for draft in drafts:
        d = dict(draft)
        if d["signature"] in old_row:
            i = old_row[d["signature"]]
            plan.repeats.append(old_ids[i])
            if d["supersedes"] or d["expires_at"] is not None:
                amend.append((i, d))
        elif d["signature"] in seen:
            plan.repeats.append("")
        else:
            seen.add(d["signature"])
            fresh.append(d)

    taken = set(old_ids)
    given = [d["statement_id"] for d in fresh if d["statement_id"]]
    clash = sorted({g for g in given if g in taken} | {g for g, n in Counter(given).items() if n > 1})
    if clash:
        raise ToolFail(
            f"statement_id already used: {clash[:5]}",
            hint="Use new ids, or drop the statement_id column to number automatically (S0001..). Nothing was signed.",
        )
    taken |= set(given)
    number = max((int(m.group(1)) for m in map(_AUTO_ID.match, taken) if m), default=0)
    known = set(taken)
    dangling: set[str] = set()
    for d in fresh:
        explicit = bool(d["statement_id"])
        if not explicit:
            number += 1
            d["statement_id"] = f"S{number:04d}"
        if d["supersedes"] and explicit and d["supersedes"] == d["statement_id"]:
            raise ToolFail(f"statement {d['statement_id']} cannot supersede itself", hint="Name the earlier statement it replaces. Nothing was signed.")
        if d["supersedes"] and (d["supersedes"] not in known or d["supersedes"] == d["statement_id"]):
            dangling.add(d["supersedes"])
        known.add(d["statement_id"])
    for i, d in amend:
        if d["supersedes"] and d["supersedes"] != old_sup[i]:
            if d["supersedes"] == old_ids[i]:
                raise ToolFail(f"statement {old_ids[i]} cannot supersede itself", hint="Name the earlier statement it replaces. Nothing was signed.")
            if d["supersedes"] not in known:
                dangling.add(d["supersedes"])
            else:
                plan.updates.append((i, "supersedes", d["supersedes"]))
        had = old["expires_at"].iloc[i] if "expires_at" in old.columns else None
        if d["expires_at"] is not None and (_s(had) == "" or parse_time(had, "expires_at").floor("s") != d["expires_at"]):
            plan.updates.append((i, "expires_at", d["expires_at"]))
    if dangling:
        raise ToolFail(
            f"supersedes names no existing statement: {sorted(dangling)[:5]}",
            hint=f"Statements in '{name}': {(old_ids[-8:] + given[:8]) or 'none'}{' (latest)' if len(old_ids) > 8 else ''}. "
            "In a batch, give the replaced row a statement_id or put it before the row that replaces it. Nothing was signed.",
        )
    link = {sid: sup for sid, sup in zip(old_ids, old_sup) if sup}
    link.update({old_ids[i]: value for i, fld, value in plan.updates if fld == "supersedes"})
    link.update({d["statement_id"]: d["supersedes"] for d in fresh if d["supersedes"]})
    loop = _loop(link, [d["statement_id"] for d in fresh if d["supersedes"]] + [old_ids[i] for i, fld, _ in plan.updates if fld == "supersedes"])
    if loop:
        raise ToolFail(
            f"supersedes chain loops: {' -> '.join(loop[:6])}",
            hint="A statement cannot replace one that (directly or through others) replaces it. Remove one supersedes link. Nothing was signed.",
        )
    _check_links(old, old_ids, fresh, plan.updates, plan)
    _check_senders(old, fresh, allow_new_sender, plan)
    _check_flags(old, fresh, plan)

    codes: dict[str, str] = {}
    if "verify_code" in old.columns:
        for sid, value in zip(old_ids, old["verify_code"].tolist()):
            if _s(value):
                codes.setdefault(_s(value), sid)
    shared = [(d["statement_id"], codes[d["verify_code"]]) for d in fresh if codes.setdefault(d["verify_code"], d["statement_id"]) != d["statement_id"]]
    if shared:
        plan.warnings.append(f"{len(shared)} verify code(s) are shared with another statement, e.g. {shared[0][0]} and {shared[0][1]}: a code alone is then ambiguous; check_authenticity also compares the text")

    plan.fresh = fresh
    if not fresh and not plan.updates:
        return plan
    base = old
    if plan.updates:
        base = old.copy()
        for col in ("supersedes", "expires_at"):
            if col not in base.columns:
                base[col] = None
        base["supersedes"] = base["supersedes"].astype(object)
        base["expires_at"] = pd.to_datetime(base["expires_at"], utc=True, errors="coerce")
        for i, fld, value in plan.updates:
            base.iloc[i, base.columns.get_loc(fld)] = value
            plan.amended.setdefault(old_ids[i], []).append(f"supersedes {value}" if fld == "supersedes" else f"expires {iso(value)}")
    new = pd.DataFrame(fresh, columns=COLUMNS + carried) if fresh else None
    final = pd.concat([base, new], ignore_index=True) if new is not None and len(base) else (base if new is None else new)
    final = final.copy()
    for col in COLUMNS:
        if col not in final.columns:
            final[col] = None
    final = final[COLUMNS + [c for c in final.columns if c not in COLUMNS]]
    for col in ("time", "expires_at"):
        final[col] = pd.to_datetime(final[col], utc=True, errors="coerce")
    final.attrs["roles"] = {k: v for k, v in _ROLES.items() if v in final.columns}
    plan.final = final
    plan.total = len(final)
    return plan


def _in_force(final: pd.DataFrame, fresh_ids: set[str]) -> np.ndarray:
    """Rows in force once the new statements are issued: not replaced by a valid link (core.registry rules), and
    not expired at the latest new issue time."""
    ids = [_s(v) for v in final["statement_id"].tolist()]
    t = seconds(final["time"]) if "time" in final.columns else np.full(len(final), np.nan)
    exp = seconds(final["expires_at"]) if "expires_at" in final.columns else np.full(len(final), np.nan)
    sup = [_s(v) for v in final["supersedes"].tolist()] if "supersedes" in final.columns else None
    cur = registry_lib.currency(ids, t, sup, exp, float("nan"))
    issued = [t[i] for i in range(len(ids)) if ids[i] in fresh_ids and np.isfinite(t[i])]
    at = max(issued) if issued else np.nan
    lapsed = np.isfinite(exp) & (exp < at) if np.isfinite(at) else np.zeros(len(ids), dtype=bool)
    return (cur.status == registry_lib.CURRENT) & ~lapsed


def _status_rx() -> re.Pattern[str]:
    """The redflags pack's status words (open, closed, full, safe, ...) as one pattern; '*' matches any ending."""
    try:
        words = [str(w).strip() for w in (pack("redflags").get("changes", {}) or {}).get("status_words", []) if str(w).strip()]
    except (ToolFail, TypeError, ValueError, AttributeError):
        words = []
    words = words or _STATUS_FALLBACK
    parts = [re.escape(w.rstrip("*")).replace(r"\ ", r"\s+") + (r"\w*" if w.endswith("*") else "") for w in sorted(set(words), key=lambda w: (-len(w), w))]
    return re.compile(r"\b(?:" + "|".join(parts) + r")\b", re.I)


@dataclass
class _State:
    negative: bool
    status: frozenset[str]
    words: frozenset[str]
    names: frozenset[str]


def _state(body: str, status_rx: re.Pattern[str]) -> _State:
    keys = (" ".join(m.group(0).lower().split()) for m in status_rx.finditer(body) if not _ENDING.fullmatch(m.group(0)))
    status = frozenset("open" if k.startswith("reopen") else k for k in keys)
    return _State(
        negative=text_lib.has_negation(body) != bool(_ENDING.search(body)),
        status=status,
        words=frozenset(text_lib.tokens(body, drop_stop=True)),
        names=frozenset(m.group(0).lower() for m in _TITLED.finditer(body)),
    )


def _swap(a: _State, b: _State) -> str:
    """'open -> closed' when a status word, or a word and its negated form (safe / unsafe), is swapped; else ''."""
    gone, new = sorted(a.status - b.status), sorted(b.status - a.status)
    if gone and new:
        return f"{gone[0]} -> {new[0]}"
    for x, y, flip in ((a.words, b.words, False), (b.words, a.words, True)):
        for w in sorted(x - y):
            if len(w) < 4:
                continue
            hit = next((p + w for p in _PREFIXES if p + w in y and p + w not in x), None)
            if hit:
                return f"{hit} -> {w}" if flip else f"{w} -> {hit}"
    return ""


def _conflicts(final: pd.DataFrame, live: np.ndarray, fresh_ids: list[str]) -> tuple[list[tuple[str, str, str, str, str]], bool, str | None]:
    """(new id, other id, kind, shared basis, what changed) for each new statement in force that negates, changes a
    status of (open -> closed, safe -> unsafe), changes a figure of, repeats word for word, or (by the contradiction
    model, for close wordings no rule settled) may contradict, or swaps one word of (unless the model reads two English
    texts as the same), another statement in force with the same sender,
    topic or area. CPU string work, at most MAX_PAIRS comparisons and MAX_NLI model pairs; returns (found,
    whether a cap was reached, the contradiction model's name or None when it was not needed or not available)."""
    n = len(final)
    ids = [_s(v) for v in final["statement_id"].tolist()]
    bodies = [_s(v) for v in final["text"].tolist()]
    col = lambda c: [_s(v).casefold() for v in final[c].tolist()] if c in final.columns else [""] * n  # noqa: E731
    who = [senders.sender_key(v) if v else "" for v in col("sender")]
    topics, areas, chans = col("topic"), col("area"), col("channel")
    order = {sid: k for k, sid in enumerate(fresh_ids)}
    index: dict[tuple[str, str], list[int]] = {}
    for j in range(n):
        if live[j]:
            for kind, value in (("sender", who[j]), ("topic", topics[j]), ("area", areas[j])):
                if value:
                    index.setdefault((kind, value), []).append(j)
    tokens: dict[int, set[str]] = {}

    def idtok(k: int) -> set[str]:
        if k not in tokens:
            tokens[k] = set(text_lib.id_tokens(bodies[k]))
        return tokens[k]

    status_rx = _status_rx()
    states: dict[int, _State] = {}

    def state(k: int) -> _State:
        if k not in states:
            states[k] = _state(bodies[k], status_rx)
        return states[k]

    figures: dict[int, bool] = {}

    def has_figure(k: int) -> bool:
        """The statement carries a figure, clock time or day word (fact_diff against nothing lists them all)."""
        if k not in figures:
            figures[k] = bool(text_lib.fact_diff(bodies[k], "")["numbers_changed"])
        return figures[k]

    found: list[tuple[str, str, str, str, str]] = []
    ask: list[tuple[int, int]] = []
    scoped: list[tuple[int, int]] = []
    loose: set[tuple[int, int]] = set()
    swapped: dict[tuple[int, int], str] = {}
    pairs, scanned, capped = 0, 0, False
    rows = [i for i in range(n) if ids[i] in order and live[i]]
    for i in rows:
        cand: set[int] = set()
        for key in (("sender", who[i]), ("topic", topics[i]), ("area", areas[i])):
            if not key[1]:
                continue
            lst = index.get(key, [])
            cut = bisect.bisect_left(lst, i)
            room = MAX_SCAN - scanned
            if cut > room:
                capped = True
            take = lst[max(0, cut - max(room, 0)) : cut]
            cand.update(take)
            scanned += len(take)
        for j in sorted(cand):
            if j == i or ids[j] == ids[i]:
                continue
            if ids[j] in order and order[ids[j]] >= order[ids[i]]:
                continue
            if areas[i] and areas[j] and areas[i] != areas[j]:
                continue
            if idtok(i) and idtok(j) and not idtok(i) & idtok(j):
                continue
            if pairs >= MAX_PAIRS:
                capped = True
                break
            pairs += 1
            diff = text_lib.fact_diff(bodies[i], bodies[j])
            a, b = state(j), state(i)
            change = ""
            if diff["same"]:
                if chans[i] != chans[j]:
                    continue
                kind = "repeats word for word"
            elif a.negative != b.negative and diff["shared"] >= 0.5:
                kind = "negates"
            elif diff["shared"] >= 0.5 and (change := _swap(a, b)):
                kind = "changes a status"
            elif diff["numbers_changed"] and diff["shared"] >= 0.6 and has_figure(i) and has_figure(j):
                kind = "changes a figure"
                change = "figures " + ", ".join(diff["numbers_changed"][:3])
            else:
                differ = (a.words ^ b.words) - a.names - b.names
                if (
                    diff["shared"] >= 0.6
                    and a.negative == b.negative
                    and 0 < len(differ) <= 4
                    and not (a.names ^ b.names)
                    and not all(_ENDING.fullmatch(w) or text_lib.has_negation(w) for w in differ)
                ):
                    ask.append((i, j))
                    gone, new = sorted(a.words - b.words), sorted(b.words - a.words)
                    if len(gone) == 1 and len(new) == 1:
                        swapped[(i, j)] = f"{gone[0]} -> {new[0]}"
                elif differ and _same_subject((who[i], topics[i], areas[i]), (who[j], topics[j], areas[j])):
                    scoped.append((i, j))
                elif (
                    differ and who[i] and who[i] == who[j] and not _named_apart((topics[i], areas[i]), (topics[j], areas[j]))
                    and bool(_shared_places(bodies[i], bodies[j], a.names & b.names) or idtok(i) & idtok(j))
                    and bool((a.words & b.words) - a.names - b.names)
                ):
                    loose.add((i, j))
                continue
            basis = "/".join(b for b, a, c in (("sender", who[i], who[j]), ("topic", topics[i], topics[j]), ("area", areas[i], areas[j])) if a and a == c)
            found.append((ids[i], ids[j], kind, basis, change))
        if capped or scanned >= MAX_SCAN:
            capped = capped or i != rows[-1]
            break
    model = None
    scoped = sorted(scoped + sorted(loose), key=lambda p: (p[0] - p[1], p[0]))
    if len(ask) > MAX_NLI:
        ask, capped = ask[:MAX_NLI], True
    room = MAX_NLI - len(ask)
    if len(scoped) > room:
        capped = True
    ask += scoped[: max(room, 0)]
    if ask:
        first = [bodies[j] for i, j in ask]
        second = [bodies[i] for i, j in ask]
        try:
            fwd, model = models.nli(first, second)
            back, _ = models.nli(second, first) if fwd is not None else (None, model)
        except Exception as exc:
            if not device.is_oom(exc):
                raise
            device.empty_cache()
            fwd, back, model = None, None, "unavailable"
        ok_model = fwd is not None and back is not None
        read: list[tuple[float, int, tuple[str, str, str, str, str]]] = []
        for k, (i, j) in enumerate(ask):
            basis = "/".join(b for b, a, c in (("sender", who[i], who[j]), ("topic", topics[i], topics[j]), ("area", areas[i], areas[j])) if a and a == c)
            score = round(float(min(fwd[k, 1], back[k, 1])), 3) if ok_model else 0.0
            if ok_model and score >= (LOOSE_NLI_LIMIT if (i, j) in loose else NLI_LIMIT):
                read.append((score, k, (ids[i], ids[j], "may contradict", basis, f"contradiction {score:.2f}")))
            elif (i, j) in swapped:
                agree = ok_model and min(fwd[k, 0], back[k, 0]) >= NLI_LIMIT and _english(bodies[i]) and _english(bodies[j])
                if not agree:
                    found.append((ids[i], ids[j], "changes a word", basis, swapped[(i, j)]))
        found += [f for _, _, f in sorted(read, key=lambda x: (-x[0], x[1]))]
    return found, capped, model


def _same_subject(a: tuple[str, str, str], b: tuple[str, str, str]) -> bool:
    """(sender, topic, area) of two statements: the same topic and the same area, or the same sender and the same
    topic or area (each named on both and equal), with no named topic or area that differs."""
    same = [bool(x) and x == y for x, y in zip(a, b)]
    differ = any(x and y and x != y for x, y in zip(a[1:], b[1:]))
    return not differ and ((same[1] and same[2]) or (same[0] and (same[1] or same[2])))


def _shared_places(one: str, two: str, names: frozenset[str]) -> frozenset[str]:
    """Names two statements share, less those of a sign-off both end with ('Pinemont County OEM.', 'Sunshine
    Power.'): a sender's own name in every statement says nothing about the subject."""
    if not names:
        return names
    tails = [text_lib.sentences(x)[-1].strip().casefold() if text_lib.sentences(x) else "" for x in (one, two)]
    if tails[0] and tails[0] == tails[1]:
        names = names - {w.lower() for w in re.findall(r"[A-Z][a-z]+", text_lib.sentences(one)[-1])}
    return names


def _named_apart(a: tuple[str, str], b: tuple[str, str]) -> bool:
    """(topic, area) of two statements: a topic or area named on both that differs."""
    return any(x and y and x != y for x, y in zip(a, b))


def _english(body: str) -> bool:
    """True when at least a quarter of the words are English function words (the, is, are, in, ...): the only
    language the contradiction model reads."""
    words = text_lib.tokens(body, drop_stop=False)
    return bool(words) and sum(w in text_lib.STOPWORDS for w in words) >= 0.25 * len(words)


def _overlaps(final: pd.DataFrame, live: np.ndarray, new_ids: list[str], limit: float) -> tuple[list[tuple[str, str, float, str]], str]:
    """New statements that read almost like a different statement still in force: (new id, other id, cosine, what
    differs). `what differs` is '' for a near repeat of the same thing, else the topic or named ids that differ
    (another zone's order: both stay in force, and replacing one with the other would be wrong).

    Two current statements that differ only in a figure are exactly the confusion altered messages exploit, so
    the issuer is told. Embeddings and the top-k search run on the compute device (GPU when present).
    """
    ids = [_s(v) for v in final["statement_id"].tolist()]
    bodies = [_s(v) for v in final["text"].tolist()]
    keys = [signing.normalize_text(b).casefold() for b in bodies]
    fresh = set(new_ids)
    areas = [_s(v).casefold() for v in final["area"].tolist()] if "area" in final.columns else [""] * len(ids)
    topics = [_s(v) for v in final["topic"].tolist()] if "topic" in final.columns else [""] * len(ids)
    slot: dict[str, int] = {}
    sample: list[str] = []
    holders: dict[str, list[int]] = {}
    for i, key in enumerate(keys):
        if not live[i]:
            continue
        if key not in slot:
            slot[key] = len(sample)
            sample.append(bodies[i])
        holders.setdefault(key, []).append(i)
    if not sample:
        return [], None
    vecs, backend = models.embed(sample)
    corpus_keys = [k for k in slot if k in holders]
    query_keys = list(dict.fromkeys(keys[i] for i in range(len(ids)) if ids[i] in fresh and live[i]))
    if not corpus_keys or not query_keys:
        return [], backend
    scores, index = sim.topk(vecs[[slot[k] for k in query_keys]], vecs[[slot[k] for k in corpus_keys]], 3)
    near: dict[str, list[tuple[str, float]]] = {}
    for row, key in enumerate(query_keys):
        near[key] = [
            (corpus_keys[col], float(score))
            for score, col in zip(scores[row].tolist(), index[row].tolist())
            if corpus_keys[col] != key and score >= limit
        ]
    found: list[tuple[str, str, float, str]] = []
    for i in range(len(ids)):
        if ids[i] not in fresh or not live[i]:
            continue
        for other, score in near.get(keys[i], []):
            j = next((h for h in holders[other] if h != i and not (areas[i] and areas[h] and areas[i] != areas[h])), None)
            if j is None:
                continue
            mine, theirs = text_lib.id_tokens(bodies[i]), text_lib.id_tokens(bodies[j])
            differs = ""
            if set(mine) != set(theirs):
                a = [t for t in mine if t not in theirs] or ["none"]
                b = [t for t in theirs if t not in mine] or ["none"]
                differs = f"names {{{', '.join(a[:3])}}} instead of {{{', '.join(b[:3])}}}"
            elif topics[i] and topics[j] and topics[i].casefold() != topics[j].casefold():
                differs = f"has topic '{topics[i]}' instead of '{topics[j]}'"
            found.append((ids[i], ids[j], score, differs))
            break
    return found, backend


def _advise(final: pd.DataFrame, fresh: list[dict[str, Any]], plan: _Plan) -> tuple[list[dict[str, str]], str | None]:
    """Conflict and near-repeat warnings (added to plan.warnings); returns (conflicts, embedding backend)."""
    new_ids = [d["statement_id"] for d in fresh]
    when = {d["statement_id"]: iso(d["time"]) for d in fresh}
    live = _in_force(final, set(new_ids))
    found, capped, model = _conflicts(final, live, new_ids)
    redo = "sign it again with the same text, sender, channel, time='{t}' and supersedes='{b}' (the link is added to {a}; nothing is signed twice)"
    verbs = {
        "negates": "negates",
        "changes a status": "changes a status in",
        "changes a figure": "changes a figure in",
        "may contradict": "reads as contradicting",
        "changes a word": "changes one word of",
    }
    for kind in ("negates", "changes a status", "changes a figure", "may contradict", "changes a word", "repeats word for word"):
        hits = [f for f in found if f[2] == kind]
        if not hits:
            continue
        a, b, _, basis, change = hits[0]
        how = redo.format(a=a, b=b, t=when[a])
        if kind == "repeats word for word":
            plan.warnings.append(
                f"{len({h[0] for h in hits})} new statement(s) repeat a statement still in force, e.g. {a} repeats {b} word for word as a new statement "
                f"(same {basis} and channel): both are now current. If {a} replaces {b}, {how}."
            )
        else:
            plan.warnings.append(
                f"{len({h[0] for h in hits})} new statement(s) may contradict a statement still in force, e.g. {a} {verbs[kind]} {b}{f' ({change})' if change else ''} (same {basis}): "
                f"both are now current. If {a} replaces {b}, {how}; otherwise reword one of them."
            )
    if model == "unavailable":
        plan.warnings.append("contradiction model unavailable: close wordings were checked for negation, status words, figures and one-word changes only")
    if capped:
        plan.warnings.append(
            f"conflict check stopped at its limit ({MAX_PAIRS:,} statement pairs or {MAX_SCAN:,} candidates): later new statements "
            "were not compared word by word; sign large batches in smaller parts to check them all"
        )
    backend = None
    try:
        limit = float(pack("redflags").get("limits", {}).get("match_similarity", 0.95))
    except (ToolFail, TypeError, ValueError, AttributeError):
        limit = 0.95
    try:
        near, backend = _overlaps(final, live, new_ids, limit)
    except Exception as exc:
        if not device.is_oom(exc):
            raise
        device.empty_cache()
        near = []
        plan.warnings.append("near-duplicate check skipped: the GPU ran out of memory (the statements are signed and recorded)")
    told = {(f[0], f[1]) for f in found}
    same = [x for x in near if not x[3] and (x[0], x[1]) not in told]
    other = [x for x in near if x[3] and (x[0], x[1]) not in told]
    if same:
        a, b, score, _ = same[0]
        plan.warnings.append(
            f"{len(same)} new statement(s) read almost like a different statement still in force, e.g. {a} ~ {b} "
            f"(similarity {score:.2f}): both stay current. To make {a} replace {b}, {redo.format(a=a, b=b, t=when[a])}."
        )
    if other:
        a, b, _, differs = other[0]
        plan.warnings.append(f"{a} reads like {b} but {differs}: both stay in force; check the zone{f' ({len(other)} such statements)' if len(other) > 1 else ''}")
    conflicts = [{"new": a, "existing": b, "kind": kind, **({"change": snippet(change, 40)} if change else {})} for a, b, kind, _, change in found]
    return conflicts, backend


@tool
def sign_message(
    text: Annotated[
        str | None,
        Field(description='The message exactly as it will be published; needs sender.'),
    ] = None,
    statements: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Batch instead of text: text and sender, optional channel, time, topic, area, kind, supersedes, expires_at, statement_id; other columns are kept unsigned.'),
    ] = None,
    sender: Annotated[
        str | None,
        Field(description="Official sender id (domain, handle, short code or phone), e.g. 'SUNPWR'; in a batch, fills rows with none."),
    ] = None,
    channel: Annotated[
        Literal["web", "app", "sms", "email", "social", "ivr", "press"],
        Field(description='Publishing channel; in a batch, fills rows with none.'),
    ] = "web",
    topic: Annotated[str | None, Field(description="What it is about, e.g. 'restoration', 'safety'.")] = None,
    area: Annotated[str | None, Field(description="Area it applies to, e.g. 'Brightwater'.")] = None,
    supersedes: Annotated[
        str | None,
        Field(description='statement_id it replaces, already in the registry and issued no later; single message only (batch: a supersedes column). Re-signing an issued message with it adds the link.'),
    ] = None,
    expires_at: Annotated[
        str | None, Field(description='Time after which it no longer applies.')
    ] = None,
    time: Annotated[
        str | None,
        Field(description='Issue time. Default: now (the only non-deterministic input; pass it for reproducible signatures).'),
    ] = None,
    registry: Annotated[
        str, Field(description='Official registry handle to append to; created when missing.')
    ] = "official",
    key_id: Annotated[
        str, Field(description='Signing key; created in the workspace on first use.')
    ] = "default",
    top_k: Annotated[int, Field(description='Batch: signed rows to show.', ge=1, le=50)] = 10,
    kind: Annotated[
        str | None,
        Field(description="Statement level, recorded unsigned, e.g. 'ORDER', 'WARNING', 'ALL_CLEAR'; in a batch, fills rows with none."),
    ] = None,
    allow_new_sender: Annotated[
        bool, Field(description='Sign under a sender that resembles a registered one (refused by default).')
    ] = False,
) -> dict[str, Any]:
    """Sign an official message (Ed25519), give it a short verify code customers can text in, and record it in the
    official registry.

    Returns statement_id, verify_code and signature (batch: a count and the first rows) and the registry handle.
    Refuses look-alike senders and links to later statements; warns on new senders, scam wording and
    contradictions. Not for checking a received message (use check_authenticity).
    """
    batch = statements is not None
    if batch and text is not None:
        raise ToolFail("both text and statements were given", hint="Pass text= (one message) or statements= (a batch), not both.")
    if batch and supersedes:
        raise ToolFail("supersedes applies to a single message", hint="For a batch, put a supersedes column in statements.")
    if not batch and not _s(text):
        raise ToolFail(
            "nothing to sign",
            hint="Pass text='...' and sender='...' for one message, or statements=<handle, file or records with text and sender>.",
        )
    if not batch and not re.search(r"\s", _s(text)) and (Path(_s(text)).suffix.lower() in DATA_EXT or ("/" in _s(text) and _is_file(_s(text)))):
        raise ToolFail(
            "text is a file path, not the wording of a message",
            hint="Pass the wording itself as text='...'. To sign a table of statements from a file, pass statements='<path>'.",
        )
    if not batch and not _s(sender):
        raise ToolFail("sender is required", hint="Pass the official sender id the message goes out under, e.g. sender='SUNPWR'.")
    channel = _s(channel).lower()
    if channel not in CHANNELS:
        raise ToolFail(f"unknown channel '{channel}'", hint=f"Valid channels: {list(CHANNELS)}.")

    name, old, save_kind = _open_registry(registry)
    stamp = _when(time, "time")
    lapse = _when(expires_at, "expires_at")
    now = pd.Timestamp.now(tz="UTC").floor("s")
    used: dict[str, str] | None = None
    warnings: list[str] = []
    assumptions: list[str] = []
    carried: list[str] = []

    if batch:
        frame = resolve(statements, what="statements")
        found = roles(frame)
        cols: dict[str, str | None] = {
            "text": "text" if "text" in frame.columns else found.text,
            "sender": "sender" if "sender" in frame.columns else found.source,
            "channel": "channel" if "channel" in frame.columns else found.source_type,
            "time": "time" if "time" in frame.columns else found.time,
        }
        cols.update({c: (c if c in frame.columns else None) for c in ("topic", "area", "supersedes", "expires_at", "statement_id")})
        cols["kind"] = "kind" if "kind" in frame.columns else ("level" if "level" in frame.columns else None)
        if cols["time"] == cols["expires_at"]:
            cols["time"] = None
        if not cols["text"]:
            raise ToolFail(
                "statements has no text column",
                hint=f"Columns: {list(map(str, frame.columns))[:20]}. Name the statement column 'text'; expected columns: {COLUMNS[:9]}.",
            )
        if not cols["sender"] and not _s(sender):
            raise ToolFail("statements has no sender column", hint="Add a sender column, or pass sender='SUNPWR' to use one sender for every row.")
        used = {k: v for k, v in cols.items() if v}
        taken = set(used.values())
        carried = [str(c) for c in frame.columns if c not in taken and str(c) not in COLUMNS]
        fold = {c.casefold() for c in COLUMNS}
        clash = [c for c in carried if c.casefold() in fold]
        if clash:
            raise ToolFail(
                f"statements column(s) {clash[:5]} clash with the registry's own fields",
                hint=f"Rename or drop {clash[:5]}: the registry fields are {COLUMNS}. Nothing was signed.",
            )
        replaced = [c for c in SIGNED_FIELDS if c in frame.columns and frame[c].map(_s).ne("").any()]
        if replaced:
            assumptions.append(f"{replaced} in statements replaced by this signing (key '{key_id}')")
        if carried:
            assumptions.append(f"kept unsigned columns: {carried[:10]}{f' (+{len(carried) - 10} more)' if len(carried) > 10 else ''}")
        if cols["kind"] is None:
            lower = {c.casefold(): c for c in carried}
            source = next((lower[n] for n in _KIND_SOURCES if n in lower and frame[lower[n]].map(_s).ne("").any()), None)
            if source is not None:
                cols["kind"] = used["kind"] = source
                assumptions.append(f"kind read from column '{source}' (kept as well)")
        records = frame.to_dict("records")
    else:
        cols = {c: c for c in ("text", "sender", "channel", "time", "topic", "area", "supersedes", "expires_at", "kind")}
        cols["statement_id"] = None
        records = [{"text": text, "sender": sender, "channel": channel, "time": stamp, "topic": topic, "area": area, "supersedes": supersedes, "expires_at": lapse, "kind": kind}]

    def cell(rec: dict[str, Any], fld: str) -> Any:
        return rec.get(cols[fld]) if cols[fld] else None

    drafts: list[dict[str, Any]] = []
    skipped, defaulted, bad_channels = 0, 0, set()
    for row, rec in enumerate(records, 1):
        body, who = _s(cell(rec, "text")), _s(cell(rec, "sender")) or _s(sender)
        if not body or not who:
            skipped += 1
            continue
        via = _s(cell(rec, "channel")).lower() or channel
        if via not in CHANNELS:
            bad_channels.add(via)
            continue
        issued = _when(cell(rec, "time"), "time") or stamp
        if issued is None:
            issued, defaulted = now, defaulted + 1
        until = _when(cell(rec, "expires_at"), "expires_at") or lapse
        if until is not None and until <= issued:
            raise ToolFail(
                f"expires_at {iso(until)} is not after the issue time {iso(issued)}{f' (statements row {row})' if batch else ''}",
                hint="Set expires_at later than time, or leave it out for a statement with no expiry. Nothing was signed.",
            )
        d = {
            "statement_id": _s(cell(rec, "statement_id")),
            "time": issued,
            "channel": via,
            "sender": who,
            "text": body,
            "topic": _s(cell(rec, "topic")) or _s(topic) or None,
            "area": _s(cell(rec, "area")) or _s(area) or None,
            "supersedes": _s(cell(rec, "supersedes")) or None,
            "expires_at": until,
            "kind": _s(cell(rec, "kind")) or _s(kind) or None,
        }
        for c in carried:
            v = rec.get(c)
            d[c] = None if not isinstance(v, (list, dict)) and _s(v) == "" else v
        drafts.append(d)
    if bad_channels:
        raise ToolFail(f"unknown channel(s) {sorted(bad_channels)[:5]} in statements", hint=f"Valid channels: {list(CHANNELS)}. Nothing was signed.")
    if skipped:
        warnings.append(f"{skipped} rows skipped: no text or no sender")
    if defaulted:
        assumptions.append(f"time not given for {defaulted} statement(s): stamped with the current UTC time {iso(now)} (not reproducible)")

    for d in drafts:
        d.update(signing.sign(d["text"], d["channel"], d["sender"], d["time"], key_id))

    opts = dict(name=name, key_id=key_id, allow_new_sender=bool(allow_new_sender), carried=carried)
    plan = _plan(old, drafts, **opts)
    store = get_store()
    handle = name if store.has(name) else None
    if plan.final is not None:

        def rebuild(current: pd.DataFrame) -> pd.DataFrame:
            nonlocal plan
            base = _registry_frame(current, name)
            plan = _plan(base, drafts, **opts)
            return plan.final if plan.final is not None else current

        handle = store.update(name, rebuild, kind=save_kind, note=f"official statements signed with key '{key_id}'")
    warnings += plan.warnings
    fresh, total = plan.fresh, plan.total
    kindless = [d["statement_id"] for d in fresh if not _s(d.get("kind"))]
    if kindless:
        some = f" ({', '.join(kindless[:3])}{', ...' if len(kindless) > 3 else ''})" if batch else ""
        assumptions.append(
            f"no kind given for {_count(len(kindless))}{some}: build_timeline cannot tell an ORDER from an ALL_CLEAR there; "
            "pass kind= (e.g. 'ORDER', 'WARNING', 'ALL_CLEAR') or a kind column"
        )

    backend = None
    conflicts: list[dict[str, str]] = []
    if fresh and plan.final is not None:
        advice = _Plan()
        conflicts, backend = _advise(plan.final, fresh, advice)
        warnings += advice.warnings
    key_path = signing.public_key_path(key_id)
    if fresh and key_path is None:
        warnings.append("workspace is memory-only: the signing key is not saved to disk and is lost on restart")
    shown_conflicts, more_conflicts = cap(conflicts, SHOW)
    flags = sorted({f for fl in plan.red_flags.values() for f in fl})
    extra = dict(
        new_sender=True if plan.new_senders else None,
        red_flags=flags or None,
        conflicts=shown_conflicts or None,
        more_conflicts=more_conflicts or None,
    )

    if not batch:
        if fresh:
            d = fresh[0]
            summary = f"Signed {d['statement_id']} ({d['channel']}, {snippet(d['sender'], 30)}): verify code {d['verify_code']}; registry '{handle}' now holds {_count(total)}"
        else:
            d = {**drafts[0], "statement_id": plan.repeats[0]}
            note = f"now recorded: {', '.join(plan.amended[d['statement_id']])}" if d["statement_id"] in plan.amended else "nothing added"
            summary = f"Already issued as {d['statement_id']}: {note}; verify code {d['verify_code']}; registry '{handle}' holds {_count(total)}"
        return ok(
            snippet(summary, 160),
            statement_id=d["statement_id"],
            verify_code=d["verify_code"],
            signature=d["signature"],
            key_id=key_id,
            time=iso(d["time"]),
            handle=handle,
            statements=total,
            public_key_path=key_path,
            backend=backend,
            **extra,
            warnings=warnings or None,
            assumptions=assumptions or None,
        )

    rows = [
        {"statement_id": d["statement_id"], "verify_code": d["verify_code"], "channel": d["channel"], "sender": snippet(d["sender"], 30), "text": snippet(d["text"], 60)}
        for d in fresh
    ]
    shown, more = cap(rows, top_k)
    if plan.repeats:
        warnings.append(f"{len(plan.repeats)} rows were already issued (same text, channel, sender and time): not added again")
    if plan.amended:
        first = next(iter(plan.amended))
        warnings.append(f"{len(plan.amended)} statement(s) already issued now carry the supersedes or expires_at given here, e.g. {first}: {', '.join(plan.amended[first])}")
    if fresh:
        span = fresh[0]["statement_id"] if len(fresh) == 1 else f"{fresh[0]['statement_id']}..{fresh[-1]['statement_id']}"
        summary = f"Signed {_count(len(fresh))} ({span}) with key '{key_id}'; registry '{handle}' now holds {total:,}"
    else:
        summary = f"0 statements signed; registry '{name}' holds {total:,}"
    if skipped or plan.repeats:
        summary += f"; {skipped} skipped, {len(plan.repeats)} already issued"
    return ok(
        snippet(summary, 160),
        count=len(fresh),
        rows=shown,
        more=more,
        handle=handle,
        statements=total,
        public_key_path=key_path,
        used=used,
        backend=backend,
        **extra,
        hint=None if fresh else "Each row needs text and a sender (column or sender=); rows already in the registry are not signed twice.",
        warnings=warnings or None,
        assumptions=assumptions or None,
    )
