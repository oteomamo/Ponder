"""Editable policy and vocabulary packs.

Anything that is a judgement call (a lexicon, triage rules, channel limits,
source-type priors, message templates) lives in a JSON file under
`ponder/packs/`, named `<kind>.<name>.json`, so people who do not write
code can change policy. A tool takes a pack reference that may be:

    None / "default"   the built-in `<kind>.default.json`
    "water"            a named pack: `<kind>.water.json`
    "/path/x.json"     any JSON file (system folders and paths outside PONDER_DATA_ROOTS are refused)
    {...}              an inline object

`merged(kind, ref)` applies inheritance: an inline object is merged over the default pack
(dicts key by key, lists and scalars replaced) unless it carries "replace": true; a named or
path pack merges over the pack named by its "extends" key.

`PONDER_PACKS` names a directory searched before the built-in one.
"""

from __future__ import annotations

import copy
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

from .paths import check_read_path
from .result import ToolFail, note_private

BUILTIN = Path(__file__).resolve().parent.parent / "packs"


def _dirs() -> list[Path]:
    extra = os.environ.get("PONDER_PACKS", "").strip()
    out = [Path(extra).expanduser()] if extra else []
    out.append(BUILTIN)
    return out


def available(kind: str) -> list[str]:
    names = set()
    for d in _dirs():
        if d.is_dir():
            names.update(p.name[len(kind) + 1 : -5] for p in d.glob(f"{kind}.*.json"))
    return sorted(names)


@lru_cache(maxsize=64)
def _read(path: str, stamp: tuple[int, int]) -> Any:
    return json.loads(Path(path).read_text())


def _stamp(path: Path) -> tuple[int, int]:
    st = path.stat()
    return (st.st_mtime_ns, st.st_size)


def _pack_hint(kind: str) -> str:
    return f"Fix the file, or pass a pack name (available: {', '.join(available(kind)) or 'none'}) or an inline object."


def _is_path_ref(name: str) -> bool:
    return name.lower().endswith(".json") or "/" in name or "\\" in name


def pack(kind: str, ref: Any = None) -> dict[str, Any]:
    """Load a pack of the given kind. See module docstring for what `ref` may be.

    A path reference (ending in .json or containing '/') must be a .json file and passes
    core.paths.check_read_path (system folders, PONDER_DATA_ROOTS) before it is opened.
    Named packs (PONDER_PACKS and the built-in folder) are operator-configured and exempt.
    The result is always a deep copy, so a caller may edit it freely.
    """
    if isinstance(ref, dict):
        return copy.deepcopy(ref)
    name = "default" if ref in (None, "", "default") else str(ref).strip()
    candidates: list[Path] = []
    if _is_path_ref(name):
        if not name.lower().endswith(".json"):
            raise ToolFail(
                f"pack path must be a .json file: {name[:200]}",
                hint=f"Available {kind} packs: {', '.join(available(kind)) or 'none'}; or an inline object.",
            )
        candidates.append(check_read_path(name, f"{kind} pack"))
    else:
        candidates += [d / f"{kind}.{name}.json" for d in _dirs()]
    for path in candidates:
        try:
            if not path.is_file():
                continue
            data = _read(str(path), _stamp(path))
        except json.JSONDecodeError as exc:
            raise ToolFail(f"pack {path.name} is not valid JSON at line {exc.lineno} column {exc.colno}", hint=_pack_hint(kind)) from exc
        except (OSError, UnicodeDecodeError) as exc:
            raise ToolFail(f"pack {path.name} cannot be read: {type(exc).__name__}", hint=_pack_hint(kind)) from exc
        if not isinstance(data, dict):
            raise ToolFail(f"pack {path.name} must be a JSON object", hint=_pack_hint(kind))
        if _is_path_ref(name):
            note_private(_private_strings(kind, data))
            if not _shares_keys(kind, data):
                raise ToolFail(
                    f"{path.name} is not a {kind} pack: most of its top-level keys are not {kind} pack keys",
                    hint=f"Pass a {kind} pack (start from a copy of {kind}.default.json), add \"extends\": \"default\", or use a pack name ({', '.join(available(kind)) or 'none'}).",
                )
        return copy.deepcopy(data)
    raise ToolFail(
        f"no {kind} pack named '{name[:200]}'",
        hint=f"Available {kind} packs: {available(kind) or 'none'}. Or pass a path to a .json file or an inline object.",
    )


_OPEN_KINDS = frozenset({"limits"})


def _default_of(kind: str) -> dict[str, Any] | None:
    default = BUILTIN / f"{kind}.default.json"
    try:
        base = _read(str(default), _stamp(default))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    return base if isinstance(base, dict) else None


_PLAIN_KEY = re.compile(r"^[a-z]{1,6}$")


def _strings(obj: Any, out: set[str], depth: int = 0, keys_all: bool = True) -> set[str]:
    """Every key and scalar value inside obj (as text), at most 12 levels down. With keys_all=False, nested keys that
    are short plain words are left out (messages say 'value' and 'kind' themselves); top-level keys are always kept."""
    if depth > 12:
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            if keys_all or depth == 0 or not _PLAIN_KEY.match(str(k)):
                out.add(str(k))
            _strings(v, out, depth + 1, keys_all)
    elif isinstance(obj, list):
        for v in obj:
            _strings(v, out, depth + 1, keys_all)
    elif obj is not None and not isinstance(obj, bool):
        out.add(str(obj))
    return out


def _private_strings(kind: str, data: dict[str, Any]) -> list[Any]:
    """Keys and values of a pack file that the built-in default pack of its kind does not hold (pack vocabulary
    such as 'weights' or 'reliability' stays readable in messages)."""
    known = _strings(_default_of(kind) or {}, set())
    known |= set(_CONTROL)
    return sorted(_strings(data, set(), keys_all=False) - known, key=str)


def _shares_keys(kind: str, data: dict[str, Any]) -> bool:
    """True when a pack file read by path looks like a pack of this kind: it has a control key, or at least half of
    its top-level keys (those not starting with '_') are keys of the built-in default pack (when there is none,
    every object passes). A config file that happens to share 'defaults' or 'weights' with a pack is refused."""
    if not data or any(k in data for k in _CONTROL):
        return True
    if kind in _OPEN_KINDS:
        return all(isinstance(v, dict) for k, v in data.items() if not str(k).startswith("_"))
    base = _default_of(kind)
    if base is None:
        return True
    keys = [str(k) for k in data if not str(k).startswith("_")]
    if not keys:
        return True
    known = sum(k in base for k in keys)
    return known > 0 and known * 2 >= len(keys)


_CONTROL = ("extends", "replace")
MAX_EXTENDS = 3


def deep_merge(base: dict[str, Any], over: dict[str, Any]) -> dict[str, Any]:
    """`over` merged into a copy of `base`: dicts merge key by key (recursively); lists and scalars replace."""
    out = copy.deepcopy(base)
    for key, value in over.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def merged(kind: str, ref: Any = None, _depth: int = 0) -> tuple[dict[str, Any], str]:
    """A pack with its inheritance applied, and a label saying what it was built from.

    None / 'default' -> (the default pack, 'default'). An inline object extends 'default' unless it
    says otherwise ("extends": "<name>"); a named or path pack extends only when it carries
    "extends". Dicts merge key by key, lists and scalars replace (deep_merge); "replace": true skips
    the merge. The control keys are removed. Labels: 'default+inline', 'default+water', 'water'.
    Returns a deep copy.
    """
    if ref is None or (isinstance(ref, str) and ref.strip() in ("", "default")):
        out = pack(kind)
        for key in _CONTROL:
            out.pop(key, None)
        return out, "default"
    if isinstance(ref, dict):
        over = copy.deepcopy(ref)
        label, default_base = "inline", "default"
    else:
        over = pack(kind, ref)
        text = str(ref).strip()
        label, default_base = (Path(text).name if _is_path_ref(text) else text), None
    replace = over.pop("replace", False)
    if isinstance(replace, str):
        replace = replace.strip().lower() in ("true", "yes", "1", "y")
    replace = bool(replace)
    extends = over.pop("extends", default_base)
    if replace or extends in (None, False, ""):
        return over, label
    if not isinstance(extends, str):
        raise ToolFail(
            f"{kind} pack '{label}': extends must be a pack name",
            hint=f"Set \"extends\" to one of {available(kind) or ['default']}, or remove it.",
        )
    if _depth >= MAX_EXTENDS:
        raise ToolFail(
            f"{kind} pack '{label}' extends other packs more than {MAX_EXTENDS} levels deep",
            hint="Shorten the extends chain (a pack that extends itself loops), or set \"replace\": true.",
        )
    base, base_label = merged(kind, extends, _depth + 1)
    return deep_merge(base, over), f"{base_label}+{label}"
