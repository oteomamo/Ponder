"""One module per tool.

Convention: `ponder/tools/<name>.py` defines a function called `<name>`,
decorated with `@tool`, whose docstring is the description the model sees and
whose parameters are `Annotated[type, Field(description=...)]`. The server
registers every such function automatically; nothing else needs editing.

A module may set `READ_ONLY = True` when the tool changes nothing (no handle
saved, no file written).
"""

from __future__ import annotations

import importlib
import logging
import pkgutil
from typing import Any, Callable

log = logging.getLogger("ponder.tools")

FAILED: dict[str, str] = {}
"""Tool modules that could not be imported: name -> reason. One broken tool never takes the server down."""


def discover() -> dict[str, tuple[Callable[..., Any], bool]]:
    """Map tool name -> (function, read_only) for every tool module in this package."""
    found: dict[str, tuple[Callable[..., Any], bool]] = {}
    for info in sorted(pkgutil.iter_modules(__path__), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        try:
            module = importlib.import_module(f"{__name__}.{info.name}")
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"[:200]
            if FAILED.get(info.name) != reason:
                log.warning("tool module %s failed to import: %s", info.name, reason)
            FAILED[info.name] = reason
            continue
        FAILED.pop(info.name, None)
        fn = getattr(module, info.name, None)
        if callable(fn) and getattr(fn, "__ponder_tool__", False):
            found[info.name] = (fn, bool(getattr(module, "READ_ONLY", False)))
    return found
