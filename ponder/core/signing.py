"""Signing official messages (Ed25519) and deriving the short code a customer can text in.

One scheme, shared by sign_message (issue), check_authenticity (verify) and
generate_scenario (so synthetic official statements verify like real ones).

What is signed is a canonical form of (text, channel, sender, time), so the
signature survives re-wrapping and extra whitespace but not a changed word,
number, sender or date. Keys live in the workspace under `keys/<key_id>.pem`
(private) and `keys/<key_id>.pub.pem` (public: safe to publish, and all that a
verifier needs). A workspace kept in memory only holds its keys in memory.

This proves a message came from the key holder. It says nothing about whether
an unsigned message is fake: absence of a signature is "unverified", never "forged".
"""

from __future__ import annotations

import base64
import hashlib
import math
import numbers
import re
import threading
import unicodedata
from pathlib import Path
from typing import Any

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

from .result import ToolFail, iso
from .store import get_store

_KEY_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$")
_lock = threading.Lock()
_memory: dict[str, Ed25519PrivateKey] = {}


def _key_dir() -> Path | None:
    store = get_store()
    if not store.persist or store.root is None:
        return None
    path = store.root / "keys"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _check_id(key_id: str) -> str:
    if not _KEY_ID.match(key_id or ""):
        raise ToolFail(f"invalid key_id '{key_id}'", hint="Use letters, digits, '_' or '-', e.g. 'default'.")
    return key_id


def private_key(key_id: str = "default", create: bool = True) -> Ed25519PrivateKey:
    """Load the signing key, creating it on first use."""
    key_id = _check_id(key_id)
    with _lock:
        folder = _key_dir()
        if folder is None:
            if key_id not in _memory:
                if not create:
                    raise ToolFail(f"no signing key '{key_id}'", hint="Issue a message with sign_message first.")
                _memory[key_id] = Ed25519PrivateKey.generate()
            return _memory[key_id]
        path = folder / f"{key_id}.pem"
        if path.exists():
            return serialization.load_pem_private_key(path.read_bytes(), password=None)  # type: ignore[return-value]
        if not create:
            raise ToolFail(f"no signing key '{key_id}'", hint="Issue a message with sign_message first.")
        key = Ed25519PrivateKey.generate()
        path.write_bytes(
            key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        )
        path.chmod(0o600)
        (folder / f"{key_id}.pub.pem").write_bytes(
            key.public_key().public_bytes(serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)
        )
        return key


def public_key(key_id: str = "default") -> Ed25519PublicKey:
    """The verification key. Reads the published `.pub.pem` when present, so a verifier never needs the private key."""
    key_id = _check_id(key_id)
    folder = _key_dir()
    if folder is not None:
        pub = folder / f"{key_id}.pub.pem"
        if pub.exists():
            return serialization.load_pem_public_key(pub.read_bytes())  # type: ignore[return-value]
    return private_key(key_id, create=False).public_key()


_PRIVATE_SUFFIXES = (".pem", ".key", ".p8", ".pk8", ".der")


def is_private_key_file(path: str | Path, peek: bool = False) -> bool:
    """True when `path` is a signing key no tool may read as data: a private key of this workspace
    (keys/<key_id>.pem; the published keys/<key_id>.pub.pem is not one), or, with peek=True, any key-like file
    (.pem, .key, .p8, .der) whose first bytes say 'PRIVATE KEY'. Whoever reads the key can sign anything so that
    check_authenticity calls it verified_official. Resolves symlinks first; never raises."""
    try:
        resolved = Path(str(path).strip()).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError):
        return False
    name = resolved.name.lower()
    if name.endswith(".pub.pem"):
        return False
    try:
        store = get_store()
        folder = (store.root / "keys").resolve() if store.persist and store.root is not None else None
    except Exception:  # noqa: BLE001
        folder = None
    if folder is not None and resolved.parent == folder and name.endswith(".pem"):
        return True
    if peek and name.endswith(_PRIVATE_SUFFIXES):
        try:
            with open(resolved, "rb") as fh:
                head = fh.read(256)
        except OSError:
            return False
        return b"PRIVATE KEY" in head
    return False


def public_key_path(key_id: str = "default") -> str | None:
    folder = _key_dir()
    if folder is None:
        return None
    path = folder / f"{_check_id(key_id)}.pub.pem"
    return str(path.resolve()) if path.exists() else None


def normalize_text(text: Any) -> str:
    """Canonical text: Unicode NFKC, single spaces, trimmed. Case and punctuation are kept (they carry meaning)."""
    s = unicodedata.normalize("NFKC", "" if text is None else str(text))
    return re.sub(r"\s+", " ", s).strip()


def canonical(text: Any, channel: Any = "", sender: Any = "", time: Any = None) -> bytes:
    """The exact bytes that are signed."""
    when = iso(time) or ""
    parts = [normalize_text(text), str(channel or "").strip().lower(), str(sender or "").strip().lower(), when]
    return "\n".join(parts).encode("utf-8")


def verify_code(signature_b64: str) -> str:
    """Six-character code derived from the signature (base32 without look-alike padding), for a 'text to verify' line."""
    digest = hashlib.sha256(signature_b64.encode("ascii", "ignore")).digest()
    return base64.b32encode(digest).decode("ascii")[:6]


_code_of = verify_code


def sign(text: Any, channel: Any = "", sender: Any = "", time: Any = None, key_id: str = "default") -> dict[str, str]:
    """Sign a message. Returns {signature (base64), key_id, verify_code}."""
    sig = private_key(key_id).sign(canonical(text, channel, sender, time))
    b64 = base64.b64encode(sig).decode("ascii")
    return {"signature": b64, "key_id": key_id, "verify_code": verify_code(b64)}


def verify(text: Any, channel: Any, sender: Any, time: Any, signature_b64: Any, key_id: str = "default") -> bool:
    """True only if the signature is valid for exactly this text, channel, sender and time under `key_id`."""
    if not signature_b64 or not isinstance(signature_b64, str):
        return False
    try:
        raw = base64.b64decode(signature_b64, validate=True)
        public_key(key_id).verify(raw, canonical(text, channel, sender, time))
        return True
    except (InvalidSignature, ValueError, ToolFail):
        return False


VALID, INVALID, UNSIGNED, UNCHECKED = "valid", "invalid", "unsigned", "unchecked"
_CODE_CHARS = re.compile(r"^[A-Z2-7]{6}$")
_STATE_CACHE: dict[tuple[bytes, bytes, str, str], str] = {}
_STATE_CACHE_MAX = 50_000


def _cell(value: Any) -> str:
    """A cell as a stripped string; '' for None, NaN, NaT."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    try:
        import pandas as pd

        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _when(time: Any) -> Any:
    """A time for canonical(): numbers are epoch seconds (pd.Timestamp would read them as nanoseconds)."""
    if isinstance(time, numbers.Real) and not isinstance(time, bool):
        import pandas as pd

        value = float(time)
        try:
            return pd.Timestamp(value, unit="s", tz="UTC") if math.isfinite(value) else None
        except (OverflowError, ValueError):
            return None
    return time


def normalize_code(value: Any) -> str:
    """A verify code as typed by a person: upper case, separators dropped, and the digits base32 never uses
    mapped to the letters they look like (0 -> O, 1 -> I, 8 -> B). normalize_code('k7q-2mx') == 'K7Q2MX'."""
    s = unicodedata.normalize("NFKC", _cell(value))
    return re.sub(r"[^A-Z0-9]", "", s.upper()).translate({ord("0"): "O", ord("1"): "I", ord("8"): "B"})


def is_code(value: Any) -> bool:
    """True when the value reads as a verify code: six characters of A-Z and 2-7 after normalize_code."""
    return bool(_CODE_CHARS.match(normalize_code(value)))


def row_state(text: Any, channel: Any, sender: Any, time: Any, signature: Any, key_id: Any = "default", verify_code: Any = "") -> str:
    """How far a registry row (or a message) can be trusted: 'valid' | 'invalid' | 'unsigned' | 'unchecked'.

    unsigned: no signature. unchecked: the public key `key_id` (default 'default') is not in this workspace,
    the key id is not a valid name, or the key file is unreadable or not an Ed25519 key, so nothing can be
    proven either way (never read as valid, never as forged). valid: the signature verifies for
    exactly this text, channel, sender and time, and the verify code, when one is given, is the code of that
    signature. Anything else (tampered text or signature, wrong envelope, code mismatch): invalid.
    `time` may be an ISO string, a Timestamp or epoch seconds. Valid and invalid results are cached per
    (public key, canonical bytes, signature, code); unchecked is never cached, so a key copied in later counts.
    """
    signed = _cell(signature)
    if not signed:
        return UNSIGNED
    kid = _cell(key_id) or "default"
    try:
        key = public_key(kid)
        if not isinstance(key, Ed25519PublicKey):
            return UNCHECKED
        raw_key = key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    except (ToolFail, ValueError, TypeError, OSError):
        return UNCHECKED
    code = normalize_code(verify_code)
    body = canonical(text, channel, sender, _when(time))
    probe = (raw_key, body, signed, code)
    found = _STATE_CACHE.get(probe)
    if found is not None:
        return found
    try:
        key.verify(base64.b64decode(signed, validate=True), body)
        good = True
    except (InvalidSignature, ValueError):
        good = False
    state = VALID if good and (not code or code == _code_of(signed)) else INVALID
    with _lock:
        if len(_STATE_CACHE) >= _STATE_CACHE_MAX:
            _STATE_CACHE.clear()
        _STATE_CACHE[probe] = state
    return state


def registries() -> list[str]:
    """Handles that hold official statements: written by sign_message (kind 'official') or named '<prefix>.official'."""
    return [row["handle"] for row in get_store().list() if row["kind"] == "official" or str(row["handle"]).split(".")[-1] == "official"]


def find_code(code: Any) -> list[dict[str, Any]]:
    """Every registry row whose verify code equals `code` (both normalised), across all registries in the workspace.

    Returns [{handle, statement_id, text, sender, time}] in registry order, then row order; time is ISO UTC or None.
    A code that normalises to nothing finds nothing.
    """
    want = normalize_code(code)
    if not want:
        return []
    out: list[dict[str, Any]] = []
    store = get_store()
    for handle in registries():
        try:
            table = store.get(handle)
        except ToolFail:
            continue
        if "verify_code" not in table.columns:
            continue
        codes = [normalize_code(v) for v in table["verify_code"].tolist()]
        hits = [i for i, c in enumerate(codes) if c == want]
        if not hits:
            continue

        def col(name: str) -> list[Any]:
            return table[name].tolist() if name in table.columns else [None] * len(table)

        ids, bodies, senders, times = col("statement_id"), col("text"), col("sender"), col("time")
        for i in hits:
            out.append(
                {
                    "handle": handle,
                    "statement_id": _cell(ids[i]) or None,
                    "text": _cell(bodies[i]),
                    "sender": _cell(senders[i]) or None,
                    "time": iso(_when(times[i])) if _cell(times[i]) else None,
                }
            )
    return out
