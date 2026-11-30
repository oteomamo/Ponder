"""Where tools may read files from and write files to.

    PONDER_DATA_ROOTS   os.pathsep-separated folders; when set, data files, pack
                              files and output files must lie under one of them

System folders (/etc, /proc, /sys, /dev, /boot, /root, ~/.ssh, ~/.gnupg, ~/.aws) are
always refused, even when PONDER_DATA_ROOTS is unset; so, while it is unset, are the hidden
folders and files directly under the home directory (~/.config, ~/.docker, ~/.netrc: settings and
credentials), except the workspace itself. Paths are expanded and
resolved (symlinks followed) BEFORE anything probes them, so a refused file is never
opened and nothing from it can reach an error message.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

from .result import ToolFail

_SYSTEM = ("/etc", "/proc", "/sys", "/dev", "/boot", "/root")
_PRIVATE = ("~/.ssh", "~/.gnupg", "~/.aws")
SYSTEM_HINT = "Pass a data file from your own folders, a handle, or inline records."
ROOTS_HINT = "Move the file under an allowed root, or use a named pack / inline object."
DATA_ROOTS_HINT = "Move the file under an allowed root (PONDER_DATA_ROOTS), or pass a handle or inline records."
PACK_SYSTEM_HINT = "Pass a pack file from your own folders, a named pack, or an inline object."
HIDDEN_HINT = (
    "Files in hidden folders of the home directory (settings, keys, credentials) are not read. Copy the file to "
    "a normal folder, or set PONDER_DATA_ROOTS to a folder that holds it."
)


def _is_pack(what: str) -> bool:
    return str(what).strip().lower().endswith("pack")


def allowed_roots() -> list[Path]:
    """The folders named by PONDER_DATA_ROOTS (resolved); empty when it is unset."""
    raw = os.environ.get("PONDER_DATA_ROOTS", "").strip()
    out: list[Path] = []
    for part in raw.split(os.pathsep):
        if part.strip():
            try:
                out.append(Path(part.strip()).expanduser().resolve())
            except (OSError, RuntimeError, ValueError):
                continue
    return out


def _system_folders() -> list[Path]:
    out: list[Path] = []
    for raw in _SYSTEM + _PRIVATE:
        try:
            p = Path(raw).expanduser()
        except (RuntimeError, OSError):
            continue
        out.append(p)
        try:
            real = p.resolve()
        except (OSError, RuntimeError):
            continue
        if real != p:
            out.append(real)
    return out


def _under(path: Path, folders: Iterable[Path]) -> bool:
    return any(path == f or f in path.parents for f in folders)


def in_system_folder(path: Path) -> bool:
    """True when the resolved `path` is one of the always-refused system folders or inside one."""
    return _under(path, _system_folders())


def _resolve(path: str | Path, what: str) -> Path:
    try:
        return Path(str(path).strip()).expanduser().resolve(strict=False)
    except (OSError, RuntimeError, ValueError) as exc:
        raise ToolFail(f"{what} is not a usable path: {exc}"[:300], hint="Pass an absolute path to an existing file, or a handle.") from exc


def check_read_path(path: str | Path, what: str = "file") -> Path:
    """The resolved path of a file a tool is about to read, or ToolFail when it may not be read.

    Expands '~' and resolves symlinks first, then refuses system folders (always) and, when
    PONDER_DATA_ROOTS is set, anything outside those roots. Never opens the file.
    """
    resolved = _resolve(path, what)
    pack = _is_pack(what)
    if in_system_folder(resolved):
        raise ToolFail(f"{what} is in a system folder: {path}", hint=PACK_SYSTEM_HINT if pack else SYSTEM_HINT)
    roots = allowed_roots()
    if roots and not _under(resolved, roots):
        raise ToolFail(f"{what} outside PONDER_DATA_ROOTS: {path}", hint=ROOTS_HINT if pack else DATA_ROOTS_HINT)
    if not roots and in_hidden_home_folder(resolved):
        raise ToolFail(f"{what} is in a hidden folder of the home directory: {path}", hint=HIDDEN_HINT)
    return resolved


def _workspace_root() -> Path | None:
    try:
        from .store import get_store

        ws = get_store().workspace_dir()
        return ws.resolve() if ws is not None else None
    except Exception:  # noqa: BLE001
        return None


def in_hidden_home_folder(path: Path) -> bool:
    """True when the resolved `path` lies in a dot-folder (or is a dot-file) directly under the home directory
    (~/.config, ~/.docker, ~/.netrc, ...), where settings and credentials live. The workspace itself
    (PONDER_HOME, by default ~/.ponder) is exempt. Only applied while PONDER_DATA_ROOTS is
    unset: an operator who sets the roots decides what may be read."""
    try:
        home = Path("~").expanduser().resolve()
    except (OSError, RuntimeError):
        return False
    try:
        rel = path.relative_to(home)
    except ValueError:
        return False
    if not rel.parts or not rel.parts[0].startswith("."):
        return False
    ws = _workspace_root()
    if ws is not None and (path == ws or ws in path.parents):
        return False
    return True


def as_input_file(source: Any) -> Path | None:
    """The resolved file a data argument names, when it names an existing file (a handle or inline records give None)."""
    from .store import get_store, handle_name

    if not isinstance(source, (str, Path)):
        return None
    text = str(source)
    if len(text) > 4096:
        return None
    try:
        if get_store().has(handle_name(text)):
            return None
        p = Path(text.strip()).expanduser()
        return p.resolve() if p.is_file() else None
    except (OSError, ValueError, RuntimeError):
        return None


_as_file = as_input_file


def output_path(value: str | Path, *, folder: str, what: str, example: str, inputs: Iterable[Any] = ()) -> Path:
    """Where a tool may write a file it was asked to write (`what` names the argument, e.g. 'export_to').

    A relative value lands under `<workspace>/<folder>/` and may not climb out of it; an absolute
    path is allowed (it is explicit), but never into a system folder, never into the folder that
    holds the workspace's own handle files, never outside PONDER_DATA_ROOTS (the workspace
    counts as allowed), never over a file named in `inputs`, and never onto a directory. Callers
    keep their own file-extension checks.
    """
    from .store import get_store

    raw = str(value).strip()
    if not raw:
        raise ToolFail(f"{what} is empty", hint=f"Pass a file name such as '{example}' (written under the workspace {folder} folder).")
    store = get_store()
    ws = store.workspace_dir()
    home: Path | None = None
    try:
        home = ws.resolve() if ws is not None else None
        path = Path(raw).expanduser()
        if not path.is_absolute():
            if home is None:
                raise ToolFail(
                    f"{what} needs an absolute path: this workspace keeps nothing on disk, so it has no {folder} folder",
                    hint=f"Pass an absolute path, e.g. {what}='/tmp/{example}'.",
                )
            base = (home / folder).resolve()
            path = (base / path).resolve()
            if base != path.parent and base not in path.parents:
                raise ToolFail(
                    f"{what}='{value}' climbs out of the {folder} folder",
                    hint=f"Pass a bare file name such as '{example}' (written under the workspace {folder} folder), or an absolute path to write elsewhere.",
                )
        path = path.resolve()
    except OSError as exc:
        raise ToolFail(
            f"{what} is not a usable path: {exc}",
            hint=f"Pass a bare file name such as '{example}'. Check the folder exists and is writable.",
        ) from exc
    if any(as_input_file(source) == path for source in inputs):
        raise ToolFail(f"{what} is the file being read", hint="Choose another file name: an input file is never written over.")
    if in_system_folder(path):
        raise ToolFail(f"{what} is in a system folder: {path}", hint=f"Pass a bare file name such as '{example}' (written under the workspace {folder} folder) or a path in your own folders.")
    roots = allowed_roots()
    if roots and not any(root == path.parent or root in path.parents for root in roots + ([home] if home is not None else [])):
        raise ToolFail(
            f"{what} is outside PONDER_DATA_ROOTS: {path}",
            hint=f"Pass a bare file name (written under the workspace {folder} folder) or a path under an allowed root.",
        )
    if not roots and in_hidden_home_folder(path):
        raise ToolFail(
            f"{what} is in a hidden folder of the home directory: {path}",
            hint=f"Pass a bare file name such as '{example}' (written under the workspace {folder} folder) or a path in a normal folder.",
        )
    if home is not None and (path.parent == home or path.parent in (home / ".locks", home / ".embeddings")):
        raise ToolFail(
            f"{what} points into the folder that holds the workspace's own handle files",
            hint=f"Pass a bare file name such as '{example}' (written under {folder}/) or another directory.",
        )
    if path.is_dir():
        raise ToolFail(f"{what} is a directory: {path}", hint=f"Add a file name, e.g. {example}.")
    return path
