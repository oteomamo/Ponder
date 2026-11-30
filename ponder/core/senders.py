"""Senders and red flags: is a message's sender an official one, a look-alike of one, or unknown; and which
warning signs (payment request, gift card, urgency, disconnection threat, unofficial link) its wording carries.

Shared by check_authenticity and sign_message. Behaviour is that of check_authenticity's own helpers, moved
here unchanged except that label_senders takes the list of official senders (not a registry object),
official_domains also collects the hosts of links found in official statement bodies, and text_flags
takes `danger` (the text reports a danger to life) as a required keyword: urgency is normal in a safety
warning, so URGENCY_PRESSURE is never raised there.

These labels compare names and wording only: they never say who sent a message, and a flag never proves fraud.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

import numpy as np
import torch

from . import device
from .packs import pack
from .result import ToolFail

_PHONE = re.compile(r"^[+\d\s().-]{5,}$")
_ADDRESS = re.compile(r"<([^<>\s]+@[^<>\s]+)>")
_DOMAIN = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}$")
_SCHEME = re.compile(r"^(?:https?|mailto|sms|tel):(?://)?")
MAX_SENDER = 64
FAR = 1 << 20
_DEFAULT_LINK = r"(?:https?://|www\.)([a-z0-9][a-z0-9.-]*\.[a-z]{2,})"
PACK_HINT = "Fix the redflags pack: patterns are regular expressions (in JSON a backslash is written \\\\), limits are numbers."


@dataclass(frozen=True)
class SenderRules:
    """How sender ids are compared: confusable characters (multi-character first, then single), edit room, embedding."""

    multi: tuple[tuple[str, str], ...]
    single: dict[int, str]
    max_edit: int
    min_embedded: int


@dataclass(frozen=True)
class FlagRules:
    """Red-flag families (name, compiled pattern), the link finder and the official domains named by the pack."""

    families: tuple[tuple[str, re.Pattern[str]], ...]
    link: re.Pattern[str]
    domains: frozenset[str]


def redflags_pack(ref: Any = None) -> dict[str, Any]:
    """The default redflags pack overlaid section by section with a named, file or inline pack.

    Dict sections are merged key by key, except 'families', which a pack replaces whole; other values replace.
    """
    base = pack("redflags")
    merged = dict(base)
    if ref not in (None, "", "default"):
        over = pack("redflags", ref)
        if not isinstance(over, dict):
            raise ToolFail("redflags pack must be a JSON object", hint=PACK_HINT)
        for key, value in over.items():
            both = isinstance(value, dict) and isinstance(base.get(key), dict) and key != "families"
            merged[key] = {**base[key], **value} if both else value
    return merged


def _section(cfg: dict[str, Any], key: str) -> dict[str, Any]:
    value = cfg.get(key) or {}
    if not isinstance(value, dict):
        raise ToolFail(f"redflags pack is malformed: '{key}' must be an object", hint=PACK_HINT)
    return value


def sender_rules(cfg: dict[str, Any]) -> SenderRules:
    """The 'sender' section of a (merged) redflags pack as SenderRules."""
    try:
        sender = _section(cfg, "sender")
        confusables = {str(k).lower(): str(v).lower() for k, v in (sender.get("confusables") or {}).items()}
        return SenderRules(
            multi=tuple(sorted(((k, v) for k, v in confusables.items() if len(k) > 1), key=lambda kv: (-len(kv[0]), kv[0]))),
            single={ord(k): v for k, v in confusables.items() if len(k) == 1},
            max_edit=int(sender.get("max_edit_distance", 2)),
            min_embedded=max(2, int(sender.get("min_embedded_length", 4))),
        )
    except (TypeError, ValueError, AttributeError) as exc:
        raise ToolFail(f"redflags pack is malformed: {exc}", hint=PACK_HINT) from exc


def flag_rules(cfg: dict[str, Any]) -> FlagRules:
    """The 'families' and 'links' sections of a (merged) redflags pack as FlagRules."""
    try:
        families = []
        for name, spec in (cfg.get("families") or {}).items():
            patterns = spec.get("patterns", []) if isinstance(spec, dict) else spec
            if isinstance(patterns, str):
                patterns = [patterns]
            if patterns:
                families.append((str(name), re.compile("|".join(f"(?:{p})" for p in patterns), re.I)))
        links = _section(cfg, "links")
        return FlagRules(
            families=tuple(families),
            link=re.compile(str(links.get("pattern") or _DEFAULT_LINK), re.I),
            domains=frozenset(str(d).lower().removeprefix("www.") for d in links.get("official_domains", []) if str(d).strip()),
        )
    except re.error as exc:
        raise ToolFail(f"redflags pack has an invalid pattern: {exc}", hint=PACK_HINT) from exc
    except (TypeError, ValueError, AttributeError) as exc:
        raise ToolFail(f"redflags pack is malformed: {exc}", hint=PACK_HINT) from exc


def sender_key(sender: Any) -> str:
    """A sender id in comparable form: lower case, e-mail address out of a display name, phone numbers as digits."""
    s = unicodedata.normalize("NFKC", "" if sender is None else str(sender)).strip().lower()
    address = _ADDRESS.search(s)
    if address:
        s = address.group(1)
    s = _SCHEME.sub("", s)
    if _PHONE.match(s) and sum(ch.isdigit() for ch in s) >= 5:
        digits = re.sub(r"\D", "", s)
        return digits[1:] if len(digits) == 11 and digits[0] == "1" else digits
    s = s.lstrip("@")
    host = s.split("/", 1)[0].rstrip(".")
    if _DOMAIN.match(host):
        return host.removeprefix("www.")
    return s


def is_domain(key: str) -> bool:
    """True when a sender key (or host) is shaped like a web domain."""
    return bool(_DOMAIN.match(key))


def under(key: str, domains: Iterable[str]) -> bool:
    """True when a sender key is a mailbox at, or a sub-domain of, one of the bare domains."""
    host = key.rsplit("@", 1)[-1]
    return bool(_DOMAIN.match(host)) and any(host == d or host.endswith("." + d) for d in domains)


def skeleton(key: str, rules: SenderRules) -> str:
    """Map confusable characters (0/o, 1/l/i, rn/m, vv/w, ...) to one form so look-alike spellings compare equal."""
    for src, dst in rules.multi:
        key = key.replace(src, dst)
    return key.translate(rules.single)


def _encode(items: list[str], width: int, pad: int) -> tuple[np.ndarray, np.ndarray]:
    codes = np.full((len(items), width), pad, dtype=np.int32)
    for i, item in enumerate(items):
        points = [ord(c) for c in item[:width]]
        codes[i, : len(points)] = points
    return codes, np.array([min(len(item), width) for item in items], dtype=np.int64)


def nearest_by_edits(a: list[str], b: list[str], allowed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """For each string in `a`, the closest string in `b` by Levenshtein distance among those within `allowed[b]` edits.

    Returns (distance, index into b); distance is FAR and index -1 when none qualifies. Every (a, b) pair is one
    cell of a batched dynamic programme on the compute device: one tensor step per character of `a`, with the
    insertion recurrence resolved by a running minimum, so there is no Python loop over pairs. Strings are
    compared on their first MAX_SENDER characters.
    """
    best = np.full(len(a), FAR, dtype=np.int64)
    arg = np.full(len(a), -1, dtype=np.int64)
    if not a or not b:
        return best, arg
    width = max(1, min(MAX_SENDER, max(len(s) for s in a + b)))
    a_codes, a_len = _encode(a, width, -1)
    b_codes, b_len = _encode(b, width, -2)
    bt, bl = device.tensor(b_codes, dtype=None), device.tensor(b_len, dtype=None)
    room = device.tensor(np.asarray(allowed, dtype=np.int64), dtype=None)
    cols = torch.arange(width + 1, device=bt.device, dtype=torch.int32)
    step = device.row_chunk(len(b) * (width + 1) * 8, itemsize=4)
    for start in range(0, len(a), step):
        at = device.tensor(a_codes[start : start + step], dtype=None)
        al = device.tensor(a_len[start : start + step], dtype=None)
        rows = at.shape[0]
        prev = cols.expand(rows, len(b), width + 1).clone()
        for i in range(1, int(al.max()) + 1):
            cost = (at[:, i - 1, None, None] != bt[None, :, :]).to(torch.int32)
            row = torch.cat(
                [torch.full((rows, len(b), 1), i, dtype=torch.int32, device=bt.device), torch.minimum(prev[..., 1:] + 1, prev[..., :-1] + cost)],
                dim=2,
            )
            row = torch.cummin(row - cols, dim=2).values + cols
            prev = torch.where((al >= i)[:, None, None], row, prev)
        dist = prev.gather(2, bl[None, :, None].expand(rows, len(b), 1)).squeeze(2).to(torch.int64)
        dist = torch.where(dist <= room[None, :], dist, torch.full_like(dist, FAR))
        low = dist.min(dim=1)
        best[start : start + step] = device.numpy(low.values)
        arg[start : start + step] = device.numpy(torch.where(low.values < FAR, low.indices, torch.full_like(low.indices, -1)))
    return best, arg


def label_senders(senders: Sequence[str], official_senders: Sequence[str], rules: SenderRules) -> dict[str, tuple[str, str | None]]:
    """sender as written -> ('official' | 'lookalike' | 'unknown', the official sender it resembles or None).

    official: the sender (in comparable form) is one of official_senders, or a mailbox / sub-domain of an
    official sender that is a bare domain. lookalike: after confusables are mapped, within max_edit edits of
    an official sender (one edit per three characters at most), or an official name of at least min_embedded
    characters sits inside it. Anything else, and any sender when there are no official senders: unknown.
    """
    official: dict[str, str] = {}
    for s in official_senders:
        s = "" if s is None else str(s)
        if s.strip():
            official.setdefault(sender_key(s), s)
    official.pop("", None)
    domains = {k for k in official if _DOMAIN.match(k)}
    out: dict[str, tuple[str, str | None]] = {}
    todo: dict[str, list[str]] = {}
    for s in dict.fromkeys(senders):
        key = sender_key(s) if s else ""
        if not key or not official:
            out[s] = ("unknown", None)
        elif key in official or under(key, domains):
            out[s] = ("official", None)
        else:
            todo.setdefault(key, []).append(s)
    if not todo:
        return out
    names = sorted(official)
    shapes = [skeleton(k, rules) for k in names]
    keys = list(todo)
    forms = [skeleton(k, rules) for k in keys]
    allowed = np.minimum(rules.max_edit, np.array([len(f) // 3 for f in shapes], dtype=np.int64))
    dist, arg = nearest_by_edits(forms, shapes, allowed)
    inside = [f for f in sorted(set(shapes), key=lambda f: (-len(f), f)) if len(f) >= rules.min_embedded]
    embedded = re.compile("|".join(map(re.escape, inside))) if inside else None
    by_shape = {f: names[i] for i, f in reversed(list(enumerate(shapes)))}
    for i, key in enumerate(keys):
        like = None
        if arg[i] >= 0 and (dist[i] > 0 or forms[i] == shapes[arg[i]]):
            like = names[arg[i]]
        elif embedded is not None:
            hit = embedded.search(forms[i])
            like = by_shape[hit.group(0)] if hit else None
        for s in todo[key]:
            out[s] = ("lookalike", official[like]) if like else ("unknown", None)
    return out


def link_host(m: re.Match[str]) -> str:
    """The host of a link found by the pack's link pattern: the first group that matched, lower case, no 'www.'."""
    host = next((g for g in m.groups() if g), m.group(0))
    return host.lower().removeprefix("www.").strip(".")


def official_domains(senders: Iterable[str], rules: FlagRules, bodies: Iterable[str] = ()) -> set[str]:
    """Official web domains: the pack's official_domains, official senders shaped like a domain or an e-mail
    address (its domain), and the hosts of links found in official statement bodies."""
    out = set(rules.domains)
    for s in set("" if s is None else str(s) for s in senders):
        key = sender_key(s).rsplit("@", 1)[-1]
        if _DOMAIN.match(key):
            out.add(key.removeprefix("www."))
    for body in bodies:
        if not body:
            continue
        for m in rules.link.finditer(str(body)):
            host = link_host(m)
            if host and _DOMAIN.match(host):
                out.add(host)
    return out


def text_flags(body: str, rules: FlagRules, domains: Iterable[str], *, danger: bool) -> list[str]:
    """Red-flag family names raised by the wording, in pack order. URGENCY_PRESSURE is skipped when the text
    reports a danger to life (danger=True); UNOFFICIAL_LINK is added for a link whose host is not under one of
    `domains` (only when the pack defines that family and some domain is known)."""
    domains = set(domains)
    body = "" if body is None else str(body)
    flags = [name for name, rx in rules.families if rx.search(body) and not (danger and name == "URGENCY_PRESSURE")]
    if domains and "UNOFFICIAL_LINK" not in flags and any(name == "UNOFFICIAL_LINK" for name, _ in rules.families):
        for m in rules.link.finditer(body):
            host = link_host(m)
            if not any(host == d or host.endswith("." + d) for d in domains):
                flags.append("UNOFFICIAL_LINK")
                break
    return flags
