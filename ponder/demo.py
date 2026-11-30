"""Run a scenario end to end from the command line: no MCP client, no LLM, no network.

    ponder demo --scenario hurricane_misinfo --seed 42 --size small --board /tmp/board.html

Generates the synthetic scenario, runs its playbook through run_pipeline, prints one
line per step and the scoreboard, and optionally writes the HTML status board. This
is the fallback for a live demonstration and the fastest way to rehearse one.
"""

from __future__ import annotations

import sys
from typing import Any

from .core import ToolFail, device
from .core.packs import available, pack
from .playbooks import fill_params, param_defaults


def _say(text: str = "") -> None:
    sys.stdout.write(text + "\n")


def run_demo(scenario: str, seed: int = 42, size: str = "small", board: str | None = None) -> int:
    from .tools import discover

    tools = {name: fn for name, (fn, _ro) in discover().items()}
    books = available("playbook")
    if scenario not in books:
        _say(f"No playbook named '{scenario}'. Available: {', '.join(books) or 'none'}")
        return 2
    book: dict[str, Any] = pack("playbook", scenario)
    _say(f"ponder demo: {book.get('title', scenario)}  [device {device.name()}]")
    _say(str(book.get("problem", "")))
    _say()
    if book.get("generate", scenario) in (None, "none"):
        _say(f"'{scenario}' has no generator: load its tables ({', '.join(book.get('data') or [])}) with load_data, then run "
             f"run_pipeline(scenario='{scenario}'). The README names a fictional example.")
        return 2
    try:
        kind = book.get("generate", scenario)
        gen = tools["generate_scenario"](kind=kind, size=size, seed=seed)
        _say(f" 0. generate_scenario   {gen['summary']}  ({gen.get('ms')} ms)")
        run = tools["run_pipeline"](scenario=scenario, stop_on_error=False)
    except ToolFail as exc:
        _say(f"FAILED: {exc.error}")
        if exc.hint:
            _say(f"  hint: {exc.hint}")
        for line in exc.extra.get("completed", []):
            _say(f"  done: {line.get('tool') or line.get('as')}: {line.get('summary')}")
        return 1
    for line in run["steps"]:
        status = line.get("summary") or ("ok" if line.get("ok") else f"FAILED: {line.get('error')}")
        _say(f"{line['step']:2d}. {line.get('tool') or line.get('as') or '':<19s} {status}  ({line.get('ms', '-')} ms)")
    _say()
    for label, value in (run.get("kpis") or {}).items():
        _say(f"  {label:<34s} {value}")
    _say()
    _say(f"{run['summary']}  ({(run.get('ms') or 0) / 1000:.1f} s)")
    for warning in run.get("warnings") or []:
        _say(f"  warning: {warning}")
    for failure in run.get("failed") or []:
        _say(f"  step {failure['step']} {failure['tool']}: {failure['error']}  hint: {failure.get('hint')}")
    if board and "render_board" in tools:
        shared = run.get("handles_prefix") or ""
        handles = {label: shared + str(h) for label, h in (run.get("handles") or {}).items()}
        params = fill_params(param_defaults(book))

        def resolve(ref: Any) -> Any:
            """'{prefix}.assets' -> 'storm.assets'; '$ver' -> the handle that step saved (None if it failed)."""
            if not isinstance(ref, str):
                return ref
            for key, value in params.items():
                ref = ref.replace("{" + key + "}", str(value))
            return handles.get(ref[1:].split(".")[0]) if ref.startswith("$") else ref

        args = {key: value for key, value in ((k, resolve(v)) for k, v in (book.get("board") or {}).items()) if value is not None}
        kpis = {k: v for k, v in (run.get("kpis") or {}).items() if v is not None}
        order = [k for k in book.get("headline") or [] if k in kpis] + [k for k in kpis if k not in (book.get("headline") or [])]
        tiles = {k: kpis[k] for k in order[:12]}
        try:
            out = tools["render_board"](**args, kpis=tiles or None, title=book.get("title", scenario), out_path=board)
            _say(f"board: {out['path']}  ({out['summary']})")
        except ToolFail as exc:
            _say(f"board not written: {exc.error}")
    return 1 if run.get("failed") else 0
