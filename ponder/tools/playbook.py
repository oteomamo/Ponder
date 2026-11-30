"""playbook: which tools to chain for a problem, with exact arguments."""

from __future__ import annotations

import inspect
import json
import re
from typing import Annotated, Any

import torch
from pydantic import Field

from ..core import ToolFail, dumps, models, ok, snippet, text, tool
from ..core import packs as _packs
from ..playbooks import book_kinds as _book_kinds
from ..playbooks import book_needs as _book_needs
from ..playbooks import book_params, placeholders, run_call
from ..playbooks import plan_steps as _plan

READ_ONLY = True

FAMILIES: dict[str, list[str]] = {
    "data": ["load_data", "query_data", "list_data", "generate_scenario"],
    "find": ["retrieve", "extract_signals"],
    "analyse": ["correlate", "detect_anomalies", "cluster_reports", "detect_coordination", "forecast_trend", "compare_values", "build_timeline"],
    "grid and place": ["resolve_assets", "infer_outage", "storm_context", "crosscheck_reports"],
    "truth": ["score_sources", "assess_stance", "verify_claims", "check_authenticity", "sign_message"],
    "act": ["triage", "allocate", "decide", "compose_brief", "render_board"],
    "measure": ["assess_efficiency", "evaluate_predictions"],
    "orchestrate": ["playbook", "run_pipeline"],
}

RESULT_CHARS = 3900
PACK_CHARS = 3300
_TOKEN = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _purposes(width: int = 110) -> dict[str, str]:
    from . import discover

    out = {}
    for name, (fn, _ro) in discover().items():
        doc = " ".join((inspect.getdoc(fn) or "").split())
        first = doc.split(". ")[0].rstrip(".")
        out[name] = snippet(first, width)
    return out


ASKS: dict[str, str] = {
    "load_data": "open a file, read a csv, profile new data, what columns does it have",
    "query_data": "filter rows, count per group, join two tables, pivot, counts per time bucket, read rows back",
    "list_data": "what tables do I have, list handles, delete a table",
    "generate_scenario": "make synthetic test data, simulate a storm, practice drill with ground truth",
    "retrieve": "find or search reports mentioning something, look up an id, keyword search, semantic search, RAG context, which documents say",
    "extract_signals": "what hazard does each report describe, pull out asset ids, places, urgency, life-safety flags from text",
    "correlate": "correlate two measurements, does one move with another, lead or lag, which sensors stopped tracking, relationship between variables",
    "detect_anomalies": "spoofed, stuck, replayed or impossible sensor readings, outliers, false data injection",
    "cluster_reports": "duplicates, many reports of the same incident, group reports, how many distinct incidents",
    "detect_coordination": "accounts posting the same thing at the same time, copy-paste campaign, amplification",
    "forecast_trend": "is a rumour growing or fading, how fast are calls rising, did our rebuttal slow it, projection",
    "compare_values": "check a number in a claim, rates tripled, up 40 percent, before versus after, is group A higher than group B",
    "build_timeline": "order of events, what happened when, sequence that makes no sense, superseded statements",
    "resolve_assets": "which transformer or feeder does a report belong to, map an address or coordinates to equipment, customers downstream",
    "infer_outage": "which transformers or feeders are actually out, smart meter last gasp, where is power off",
    "storm_context": "wind speed at a place and time, is it safe for crews to work, plausibility of wind damage",
    "crosscheck_reports": "does the report agree with the meters, SCADA, crew notes or weather, physical evidence for a claim",
    "score_sources": "which sources or accounts are reliable, track record, who has been wrong before",
    "assess_stance": "does this text support or contradict the claim, do official statements refute the rumour",
    "verify_claims": "is the claim true, how likely, combine all evidence into a verdict, what needs human review",
    "check_authenticity": "is this message really from the utility, scam, phishing, fake alert, impersonation, reused photo",
    "sign_message": "issue an official statement people can verify, verification code, prove a message is ours",
    "triage": "what to handle first, prioritise incidents, life safety first, ranking",
    "allocate": "which crew goes where, assign crews to jobs, dispatch plan, estimated arrival",
    "decide": "should we dispatch, wait or check first, cost of being wrong, expected loss, value of one more check",
    "compose_brief": "write a public update, correction, rumour control post, text alert, crew task lines, executive summary",
    "render_board": "status map, dashboard, visual board of verified incidents for the operations room or the public",
    "assess_efficiency": "how efficient is the current or proposed process, bottleneck, faster or cheaper, capacity, backlog, savings, return on investment",
    "evaluate_predictions": "how accurate were the verdicts, precision and recall, calibration, score against ground truth",
    "playbook": "which tools should I use, plan the steps",
    "run_pipeline": "run all the steps in one call",
}

_GENERIC = {"data", "detect", "build", "assess", "check", "compose", "generate", "run", "load", "list", "query", "render", "score", "resolve", "infer", "extract", "compare", "evaluate", "reports", "values", "message"}


def _same_word(a: str, b: str) -> bool:
    """True when two words share a stem: equal, or a common prefix of five letters (correlate / correlation)."""
    if a == b:
        return True
    short = min(len(a), len(b))
    return short >= 5 and a[: max(5, short - 2)] == b[: max(5, short - 2)]


def _overlap(problem: str, name: str, doc: str, name_weight: float, share_weight: float) -> float:
    """name_weight when the problem uses a word of `name`, plus share_weight x the share of problem words found in `doc`."""
    words = set(text.tokens(problem))
    doc_words = set(text.tokens(doc))
    name_hit = any(_same_word(w, part) for part in name.split("_") if part not in _GENERIC for w in words)
    share = sum(any(_same_word(w, d) for d in doc_words) for w in words) / max(1, len(words))
    return name_weight * name_hit + share_weight * share


def _word_boost(problem: str, tool_names: list[str]) -> list[float]:
    """Up to +0.45 per tool: +0.2 when the problem uses a word of the tool's name, plus the share of problem words in its description."""
    from . import discover

    found = discover()
    return [
        _overlap(problem, name, ((inspect.getdoc(found[name][0]) or "") + " " + ASKS.get(name, "")) if name in found else "", 0.2, 0.25)
        for name in tool_names
    ]


def _book_text(book: dict[str, Any], name: str) -> str:
    words = " ".join(str(k) for k in (book.get("keywords") or []))
    return f"{book.get('title', name)}. {book.get('problem', '')} {words}".strip()


def _coverage(book: dict[str, Any], owned: set[str] | None) -> float:
    if owned is None:
        return 0.0
    needs = [n for n in _book_needs(book) if n != "truth"]
    return sum(n in owned for n in needs) / len(needs) if needs else 0.0


def _short(value: Any, width: int) -> Any:
    if isinstance(value, str):
        return snippet(value, width)
    flat = json.dumps(value, separators=(",", ":"), default=str)
    return value if len(flat) <= width else snippet(flat, width)


def _compact(steps: list[dict[str, Any]], why: int, width: int) -> list[dict[str, Any]]:
    out = []
    for s in steps:
        row: dict[str, Any] = {"step": s["step"], "tool": s["tool"], "as": s["as"]}
        if width > 0:
            row["args"] = {k: _short(v, width) for k, v in s["args"].items()}
        elif width == 0:
            row["args"] = sorted(s["args"])
        if why > 0 and s.get("why"):
            row["why"] = snippet(s["why"], why)
        out.append(row)
    return out


def _pack_kinds() -> list[str]:
    kinds: set[str] = set()
    for d in _packs._dirs():
        if d.is_dir():
            kinds.update(p.name.split(".")[0] for p in d.glob("*.*.json"))
    return sorted(kinds)


def _fit_section(value: Any, limit: int) -> tuple[Any, list[str]]:
    """The section whole when it fits `limit` characters; else its first keys that fit, and the keys left out."""
    if len(dumps(value)) <= limit:
        return value, []
    if isinstance(value, dict):
        shown: dict[str, Any] = {}
        omitted: list[str] = []
        used = 2
        for key, item in value.items():
            size = len(dumps({key: item}))
            if used + size <= limit:
                shown[key] = item
                used += size
            else:
                omitted.append(str(key))
        return shown, omitted
    if isinstance(value, list):
        shown_list: list[Any] = []
        used = 2
        for i, item in enumerate(value):
            size = len(dumps(item)) + 1
            if used + size > limit:
                return shown_list, [f"[{j}]" for j in range(i, len(value))]
            shown_list.append(item)
            used += size
        return shown_list, []
    return snippet(str(value), limit), []


def _read_pack(ref: str) -> dict[str, Any]:
    parts = str(ref).strip().split(".")
    kinds = _pack_kinds()
    if not parts or not all(_TOKEN.match(p) for p in parts):
        raise ToolFail(f"pack='{snippet(str(ref), 60)}' is not a pack name", hint=f"Use kind.name or kind.name.section, e.g. 'policy.water' or 'lexicon.default.hazards'. Kinds: {kinds}")
    kind = parts[0]
    if kind not in kinds:
        raise ToolFail(f"no pack kind '{kind}'", hint=f"Kinds: {kinds}. Example: pack='policy.default'.")
    name = parts[1] if len(parts) > 1 else "default"
    names = _packs.available(kind)
    if name not in names:
        raise ToolFail(f"no {kind} pack named '{name}'", hint=f"{kind} packs: {names}. Example: pack='{kind}.{names[0] if names else 'default'}'.")
    data: Any = _packs.pack(kind, name)
    extends = data.get("extends") if isinstance(data, dict) else None
    path = parts[2:]
    for depth, key in enumerate(path):
        if isinstance(data, dict) and key in data:
            data = data[key]
        elif isinstance(data, list) and key.isdigit() and int(key) < len(data):
            data = data[int(key)]
        else:
            here = ".".join([kind, name] + path[:depth])
            keys = list(data)[:30] if isinstance(data, dict) else f"a {type(data).__name__}"
            raise ToolFail(f"{here} has no section '{key}'", hint=f"Sections of {here}: {keys}")
    label = ".".join([kind, name] + path)
    content, omitted = _fit_section(data, PACK_CHARS)
    size = f"{len(data)} keys" if isinstance(data, dict) else (f"{len(data)} items" if isinstance(data, list) else "a value")
    summary = f"{label}: {size}" + (f", {len(omitted)} not shown (read one with pack='{label}.<key>')" if omitted else "")
    return ok(
        snippet(summary, 160),
        pack=label,
        extends=f"{extends}: sections not written here come from {kind}.{extends}" if isinstance(extends, str) and not path else None,
        content=content,
        omitted=omitted[:40] or None,
        more=len(omitted),
        hint="An inline pack passed to a tool is merged over the default pack; send only the keys you change." if not path else None,
    )


@tool
def playbook(
    scenario: Annotated[
        str | None,
        Field(description="Saved playbook name, e.g. 'hurricane_misinfo'. Omit everything to list tools and playbooks."),
    ] = None,
    problem: Annotated[
        str | None,
        Field(description='The problem in your own words when no saved playbook fits.'),
    ] = None,
    have: Annotated[
        list[str] | None,
        Field(description="Kinds of data you have, e.g. ['reports', 'meters', 'assets']; steps needing anything else are skipped. Also weighs the match for problem=."),
    ] = None,
    step: Annotated[int | None, Field(description='With scenario: only this step (1-based), with its full arguments.')] = None,
    pack: Annotated[
        str | None,
        Field(description="A pack to read: kind.name or kind.name.section, e.g. 'policy.water' or 'lexicon.default.hazards'."),
    ] = None,
) -> dict[str, Any]:
    """Plan which ponder tools to chain for a problem: ordered steps with arguments, params with defaults and
    meanings, the human approval gates, and the call that runs the chain.

    No arguments: every tool by job and every saved playbook. `problem` picks the closest playbook and the most
    relevant tools; `pack` shows a policy or vocabulary pack. Not for executing the chain (use run_pipeline).
    """
    if pack:
        return _read_pack(pack)
    names = _packs.available("playbook")
    if step is not None and not scenario and not problem:
        raise ToolFail("step= needs a playbook", hint=f"Pass scenario= with step=, e.g. playbook(scenario='{names[0] if names else 'hurricane_misinfo'}', step=3).")
    warnings: list[str] = []
    owned: set[str] | None = None
    if have is not None:
        owned = {str(h).strip().lower() for h in have}
        accepted = sorted(
            {n for b in names for n in _book_needs(_packs.pack("playbook", b))}
            | {str(d).split("(")[0].strip().lower() for b in names for d in (_packs.pack("playbook", b).get("data") or []) if str(d).strip()}
        )
        odd = sorted(h for h in owned if h not in accepted)
        if odd:
            warnings.append(f"have values no playbook reads: {odd}; accepted: {accepted}")

    if not scenario and not problem:
        purposes = _purposes(70)
        seen = set()
        tools_by_job = {}
        for family, members in FAMILIES.items():
            rows = {t: purposes[t] for t in members if t in purposes}
            seen.update(rows)
            if rows:
                tools_by_job[family] = rows
        other = {t: p for t, p in purposes.items() if t not in seen}
        if other:
            tools_by_job["other"] = other
        books = []
        for n in names:
            b = _packs.pack("playbook", n)
            books.append({"scenario": n, "title": b.get("title", n), "problem": snippet(b.get("problem", ""), 90)})
        return ok(
            f"{len(purposes)} tools in {len(tools_by_job)} groups; {len(names)} playbooks: {', '.join(names) or 'none'}",
            tools=tools_by_job,
            playbooks=books,
            hint="Call playbook(scenario=...) for exact steps, or playbook(problem='...') to match a new problem.",
            warnings=warnings or None,
        )

    also: list[dict[str, Any]] = []
    match = runner_up = None
    if scenario:
        if scenario not in names:
            raise ToolFail(f"no playbook named '{snippet(str(scenario), 60)}'", hint=f"Playbooks: {names or 'none'}. Or describe it with problem=.")
        chosen = scenario
    else:
        purposes = _purposes()
        tool_names = list(purposes)
        books = [_packs.pack("playbook", n) for n in names]
        book_texts = [_book_text(b, n) for b, n in zip(books, names)]
        tool_texts = [f"{t}: {purposes[t]}. {ASKS.get(t, '')}" for t in tool_names]
        vecs, backend = models.embed([str(problem)] + book_texts + tool_texts, is_query=False)
        sims = (vecs[0:1] @ vecs[1:].T).reshape(-1).float().cpu()
        book_sims = [float(x) for x in sims[: len(names)]]
        tool_sims = sims[len(names) :] + torch.tensor(_word_boost(str(problem), tool_names), dtype=sims.dtype)
        chosen = None
        if names:
            scores = [
                round(s + _overlap(str(problem), n, t, 0.1, 0.2) + 0.25 * _coverage(b, owned), 6)
                for s, n, t, b in zip(book_sims, names, book_texts, books)
            ]
            ranked = sorted(range(len(names)), key=lambda i: (-scores[i], names[i]))
            best = ranked[0]
            match = round(scores[best], 2)
            if len(ranked) > 1:
                runner_up = {"scenario": names[ranked[1]], "match": round(scores[ranked[1]], 2)}
            floor = 0.5 if backend != "hash-ngram" else 0.15
            chosen = names[best] if book_sims[best] >= floor else None
        order = torch.argsort(tool_sims, descending=True, stable=True)[:8].tolist()
        also = [{"tool": tool_names[i], "does": snippet(purposes[tool_names[i]], 90)} for i in order if tool_names[i] not in ("playbook", "run_pipeline")][:6]
        if chosen is None:
            return ok(
                f"no saved playbook fits closely (best match {match}); {len(also)} relevant tools listed",
                playbook=None,
                runner_up={"scenario": names[best], "match": match} if names else None,
                consider=also,
                hint="Chain them yourself: load_data, then the listed tools, passing each result's handle to the next. Typical order: extract/cluster -> crosscheck or assess_stance -> verify_claims -> triage -> act.",
                warnings=warnings or None,
            )

    book = _packs.pack("playbook", chosen)
    kept, skipped, kpis, dropped = _plan(book, have)
    total = len([s for s in book.get("steps") or [] if isinstance(s, dict)])
    if step is not None:
        if not 1 <= int(step) <= total:
            raise ToolFail(f"step={step} is not a step of {chosen}", hint=f"Pass a number from 1 to {total}.")
        one = [s for s in kept if s["step"] == int(step)]
        if not one:
            why = next((s for s in skipped if s["step"] == int(step)), {})
            through = f" (it uses {', '.join(why['uses'])}, a step skipped for lack of it)" if why.get("uses") else ""
            raise ToolFail(f"step {step} of {chosen} is skipped for the data in have", hint=f"Drop have=, or add the data it needs to have=: {why.get('needs')}{through}.")
        s = one[0]
        return ok(
            f"{book.get('title', chosen)}: step {step} of {total}, {s['tool']} as ${s['as']}",
            playbook=chosen,
            steps=[{**s, "params": placeholders(s["args"]) or None}],
            warnings=warnings or None,
        )
    params = [{k: v for k, v in p.items() if k != "synthetic_only" or v} for p in book_params(book)]
    used = {t["tool"] for t in kept}
    head = f"{book.get('title', chosen)}: {len(kept)} steps" + (f", {len(skipped)} skipped for missing data" if skipped else "") + (f" (match {match})" if match is not None else "")
    result: dict[str, Any] = {}
    for why, width in ((80, 40), (60, 30), (40, 24), (0, 24), (0, 0), (0, -1)):
        result = ok(
            snippet(head, 160),
            playbook=chosen,
            match=match,
            runner_up=runner_up,
            problem=snippet(book.get("problem", ""), 200),
            needs=book.get("data"),
            params=params or None,
            steps=_compact(kept, why, width),
            skipped=skipped or None,
            gates=book.get("gates"),
            kpis=list(kpis) or None,
            kpis_dropped=dropped or None,
            run=run_call(chosen, book, [k for k in _book_kinds(book) if k in owned] if skipped and owned is not None else None),
            hint=(
                f"Full arguments of one step: playbook(scenario='{chosen}', step=N)."
                + (" `run` runs the kept steps only." if skipped else "")
            ),
            consider=[a for a in also if a["tool"] not in used][:4] or None,
            warnings=warnings or None,
        )
        if len(dumps(result)) <= RESULT_CHARS:
            break
    return result
