"""extract_signals: turn messy report text into structured fields with an editable lexicon.

The engine (pack compiling, the three passes, read_sides) lives in core.lexicon so that every tool reads text the
same way; this module is the tool around it. sig_life_safety is three-valued: True, False or empty (unknown).
"""

from __future__ import annotations

import json
import re
from typing import Annotated, Any

import numpy as np
import pandas as pd
from pydantic import Field

from ..core import (
    ToolFail, arrival_column, arrival_seconds, cap, cut_as_of, device, ensure_id, fit_summary, get_store, iso, models, ok, parse_time, pct, resolve,
    roles, save, seconds, sig, sim, snippet, tool,
)
from ..core import texts as column_texts
from ..core.data import looks_like_path
from ..core.lexicon import (  # noqa: F401
    CLAIM_TYPES,
    COLUMNS,
    EVIDENTIALITY,
    MAX_LIST,
    _Cue,
    _Lex,
    _norm,
    _stems,
    assumptions,
    extract,
    gazetteer,
    languages,
    lexicon_for,
    lexicon_name,
    read_sides,
)
from ..core.store import handle_name

_extract = extract
_gazetteer = gazetteer
_assumptions = assumptions

INLINE_LEXICON_WARNING = "inline lexicon: later tools cannot reload it by name; pass lexicon= to assess_stance explicitly"
STANDALONE_WARNING = (
    "inline lexicon stands alone (no 'extends'): sections it omits are empty (no generic life-safety hazards such as "
    "entrapment, no languages); set \"extends\": \"default\" (or \"water\")"
)
NO_LANGUAGES_WARNING = (
    "lexicon has no languages section: no text can be told to be English, so every report the lexicon matched gets "
    "life safety unknown, never false; add a languages section or \"extends\": \"default\""
)


def _pack_warnings(ref: Any, lex: Any) -> list[str]:
    """Warnings about a pack that silently weakens the life-safety reading (standalone inline pack, no languages)."""
    out: list[str] = []
    inline = ref
    if isinstance(ref, str) and ref.strip()[:1] == "{":
        try:
            inline = json.loads(ref)
        except json.JSONDecodeError:
            inline = None
    if isinstance(inline, dict) and "extends" in inline and not inline.get("extends"):
        out.append(STANDALONE_WARNING)
    if not getattr(lex, "langs", None):
        out.append(NO_LANGUAGES_WARNING)
    return out


NOT_CUT = "as_of not applied: the table has no known_at, received_time or time column (set time_field); every row was read"
UNKNOWN = "unknown"

_PARTS = re.compile(
    r"([.!?;:,()\n]|\b(?:but|however|although|though|yet|and|while|whereas|except|plus|also|then|so|"
    r"pero|aunque|sino|y|e|mientras|tambien|también|luego)\b)"
)
_CONTRAST = frozenset({"but", "however", "although", "though", "yet", "except", "whereas", "pero", "aunque", "sino"})
_EMBED_NOTE = re.compile(r";?\s*hazard~embedding (\d+(?:\.\d+)?)")
DENIAL_NOTE = (
    "{n} denial{s} kept as denial{s}: a text whose every clause denies a problem or says things are normal "
    "('has not lost power, running normally') is not given a hazard or life safety by embedding resemblance"
)


def _clauses(value: Any) -> list[tuple[str, bool]]:
    """(clause, opened by a contrast word) for every clause of a text that holds a word."""
    pieces = _PARTS.split(_norm(value))
    out: list[tuple[str, bool]] = []
    for at in range(0, len(pieces), 2):
        clause = pieces[at].strip()
        if re.search(r"[a-zà-ÿ]{2,}", clause):
            out.append((clause, at > 0 and pieces[at - 1].strip() in _CONTRAST))
    return out


def _has_negation(clause: str, lex: Any) -> bool:
    """A negation word anywhere in the clause ('not', "n't", 'nobody', 'is false', ...)."""
    return "n't" in clause or any(rx is not None and rx.search(clause) for rx in (lex.neg_before, lex.neg_after))


def _denial_only(texts_in: list[str], lex: Any) -> list[bool]:
    """Per text: every clause denies a problem or says things are normal, and no other clause looks like danger.

    Each clause is read by the lexicon alone (no embedding). A clause fails the text when it asserts a problem
    or is life safety (a term or core.safety's danger words), and when it denies a hazard the pack does not turn
    into a restoration ('the pumps cannot stop the flood', 'it is not flooded'): the lexicon keeps life safety on
    a denied life-safety mention, and the embedding has read the text as one. A denial passes only as a restoration
    ('has not lost power', 'power is back'), an all-clear ('running normally') or a denied claim type. A clause
    that is neither (side 0) fails when it holds a negation the lexicon could not place ('it is not normal at
    all') or is opened by a contrast word ('but ...'), and otherwise must not resemble any life-safety hazard
    description by itself.
    """
    flips = {h["name"] for h in lex.hazards if h["flip"]}
    parts = [_clauses(value) for value in texts_in]
    flat = [c for cl in parts for c, _ in cl]
    if not flat:
        return [False] * len(texts_in)
    cols, meta = extract(flat, lex, classify=False)
    verdict: list[bool] = []
    neutral: list[tuple[int, str]] = []
    k = 0
    for t, cl in enumerate(parts):
        denies, fails = False, not cl
        for c, contrast in cl:
            side, _, cues, normal = meta["sides"][k]
            denied_hazards = [name for name in cues if not name.startswith("type:") and name not in flips]
            if cols["sig_life_safety"][k] is True or side > 0 or denied_hazards:
                fails = True
            elif side < 0:
                if cols["sig_claim_type"][k] == "restored" or normal or any(name.startswith("type:") and neg for name, neg in cues.items()):
                    denies = True
                else:
                    fails = True
            elif contrast or _has_negation(c, lex):
                fails = True
            else:
                neutral.append((t, c))
            k += 1
        verdict.append(denies and not fails)
    described = [h for h in lex.hazards if h["describe"] and h["ls"]]
    todo = [(t, c) for t, c in neutral if verdict[t]]
    if todo and described:
        vectors, backend = models.embed([c for _, c in todo])
        if backend == "hash-ngram":
            for t, _ in todo:
                verdict[t] = False
        else:
            anchors, _ = models.embed([h["describe"] for h in described])
            scores, _ = sim.topk(vectors, anchors, 1)
            best = np.asarray(device.numpy(device.tensor(scores[:, 0])), dtype=float)
            for (t, _), s in zip(todo, best):
                if s >= lex.min_sim - 0.05:
                    verdict[t] = False
    return verdict


def _keep_denials(
    raw: list[Any], cols: dict[str, list[Any]], meta: dict[str, Any], lex: Any, *,
    record_s: np.ndarray | None = None, repost: np.ndarray | None = None, gazetteer: Any = None,
) -> int:
    """Undo the embedding pass on texts that only deny a problem; returns how many rows were restored.

    The embedding compares a whole text with each hazard description, and 'the water plant has not lost power'
    resembles flooding near energized equipment, so the denial can read as an asserted life-safety hazard. A row
    is restored to the lexicon's own reading (hazard, claim type, negation, life safety, urgency) when the
    lexicon read it as a denial or all-clear (side -1) that is not life safety, the embedding changed it, and
    _denial_only holds. Anything the lexicon read as life safety or unknown is never touched.
    """
    cand = [
        i for i, why in enumerate(cols["sig_why"])
        if "hazard~embedding" in str(why) and meta["sides"][i][0] < 0
    ]
    if not cand:
        return 0
    sub = [str(raw[i]) for i in cand]
    plain, _ = extract(
        sub, lex, classify=False,
        record_s=record_s[cand] if record_s is not None else None,
        repost=repost[cand] if repost is not None else None,
        gazetteer=gazetteer,
    )
    keep = [j for j in range(len(cand)) if plain["sig_life_safety"][j] is False and plain["sig_hazard"][j] == "none"]
    if not keep:
        return 0
    ok_rows = _denial_only([sub[j] for j in keep], lex)
    done = 0
    for j, good in zip(keep, ok_rows):
        if not good:
            continue
        i = cand[j]
        was, m = cols["sig_hazard"][i], _EMBED_NOTE.search(str(cols["sig_why"][i]))
        for name in COLUMNS:
            value = plain[name][j]
            cols[name][i] = list(value) if isinstance(value, list) else value
        note = f"{was}~embedding {m.group(1) if m else ''} set aside: the text denies a problem".replace("  ", " ")
        cols["sig_why"][i] = snippet("; ".join(w for w in (str(cols["sig_why"][i] or ""), note) if w), 140)
        done += 1
    meta["classified"] = max(0, int(meta.get("classified") or 0) - done)
    return done


def _shown(flag: Any) -> Any:
    """A life-safety flag as a result shows it: true, false or 'unknown' (every core reader takes 'unknown' as unknown)."""
    return flag if isinstance(flag, bool) else UNKNOWN


def _compact(row: dict[str, Any]) -> dict[str, Any]:
    """An example row without the fields that say nothing (false flags, empty lists). Unknown life safety is shown."""
    keep = ("sig_hazard", "sig_claim_type", "sig_urgency", "sig_certainty", "sig_lang")
    out: dict[str, Any] = {}
    for k, v in row.items():
        if k == "sig_life_safety":
            if v is not False:
                out[k] = _shown(v)
        elif k in keep or (v not in (False, None, "unknown", "") and v != []):
            out[k] = sig(v, 3) if isinstance(v, float) else v
    return out


def _life_word(flag: Any) -> str:
    """How a life-safety flag reads in a one-line summary."""
    if flag is True:
        return "life-safety, "
    if flag is None:
        return "life-safety unknown, "
    return ""


@tool
def extract_signals(
    data: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Table of texts (give this or text).'),
    ] = None,
    text: Annotated[
        str | None,
        Field(description="One string instead of a table, e.g. 'Wire down on Elm St, power is NOT back'."),
    ] = None,
    text_field: Annotated[str | None, Field(description='Text column.')] = None,
    lexicon: Annotated[
        str | dict[str, Any] | None,
        Field(description="Lexicon pack: 'default' (power grid), 'water', a .json path, or inline (sections it omits come from its 'extends' pack)."),
    ] = None,
    gazetteer: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Assets or facilities (name, asset_id): names found fill sig_places and add the asset id; without it no place is reported.'),
    ] = None,
    classify: Annotated[
        bool,
        Field(description='Also match each text to hazard descriptions by embedding: names the hazard where no term matched and can add a life-safety hazard the terms missed.'),
    ] = True,
    top_k: Annotated[int, Field(description='Example rows to return, most urgent first.', ge=1, le=50)] = 5,
    save_as: Annotated[str | None, Field(description='Handle for the enriched table.')] = None,
    time_field: Annotated[
        str | None,
        Field(description="Record time column, used to resolve 'in 2 hours' or 'by 6pm'."),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description='Replay: read only rows that had arrived by this time.'),
    ] = None,
) -> dict[str, Any]:
    """Extract structured signals from report text (one string or a table) with an editable lexicon pack: hazard,
    claim type, life safety (true, false or 'unknown'), public health, urgency, certainty, evidentiality,
    negation, asset ids, places, numbers, times, language.

    Returns counts per hazard and claim type, life-safety and unknown counts, unmatched_share, examples and a
    handle to the table with sig_* columns (text=: the record). Not for grouping reports into claims
    (use cluster_reports).
    """
    if (data is None) == (text is None):
        raise ToolFail("pass exactly one of data or text", hint="Use text='...' for one string, or data=<handle | file path | records> for a table.")
    lex = lexicon_for(lexicon)
    pack_notes = _pack_warnings(lexicon, lex)
    places = used_gazetteer = None
    if gazetteer is not None:
        index, longest, used_gazetteer = _gazetteer(gazetteer)
        places = (index, longest)

    if text is not None:
        if not str(text).strip():
            raise ToolFail("text is empty", hint="Pass the string to analyse, or data= for a table.")
        cols, meta = _extract([str(text)], lex, gazetteer=places, classify=classify)
        kept_denials = _keep_denials([str(text)], cols, meta, lex, gazetteer=places) if classify else 0
        record = {c: cols[c][0] for c in COLUMNS}
        life_flag = record["sig_life_safety"]
        record["sig_life_safety"] = _shown(life_flag)
        label = f"hazard {record['sig_hazard']}, claim {record['sig_claim_type']}{' (negated cue)' if record['sig_negated'] else ''}"
        health = "public-health, " if record["sig_public_health"] else ""
        return ok(
            snippet(f"{label}; {_life_word(life_flag)}{health}urgency {sig(record['sig_urgency'], 2)}, certainty {sig(record['sig_certainty'], 2)}, lang {record['sig_lang']}", 160),
            signals=record,
            classified=meta["classified"] if classify else None,
            backend=meta.get("backend"),
            used={"gazetteer": used_gazetteer} if used_gazetteer else None,
            assumptions=_assumptions(meta, lex, int(record["sig_negated"])) + ([DENIAL_NOTE.format(n=1, s="")] if kept_denials else []),
            warnings=list(meta["warnings"]) + pack_notes + (["as_of applies to a table (data=), not to text="] if as_of else []) or None,
        )

    if isinstance(data, str) and " " in data.strip() and not get_store().has(handle_name(data)) and not looks_like_path(data) and data.strip()[:1] not in "[{":
        raise ToolFail("data is not a handle or a file", hint="To analyse one string pass it as text=, not data=.")
    frame = resolve(data)
    found = roles(frame, text=text_field, time=time_field)
    if not found.text:
        raise ToolFail("no text column found", hint=f"Set text_field. Columns: {list(map(str, frame.columns))[:40]}")
    cutoff = parse_time(as_of, "as_of") if as_of else None
    if not len(frame):
        return ok("0 texts: nothing to extract", total=0, hint="The table is empty: check the handle or the filter that produced it.")
    replay_notes: list[str] = []
    n_before = len(frame)
    if as_of:
        arrival = arrival_column(frame, found.time)
        if arrival is None:
            replay_notes.append(NOT_CUT)
        else:
            untimed = int(np.isnan(arrival_seconds(frame, found.time)).sum())
            frame = cut_as_of(frame, as_of, found.time)
            if len(frame) < n_before:
                replay_notes.append(f"{n_before - len(frame):,} of {n_before:,} rows arrived after as_of ({arrival}) and were left out")
            if untimed:
                replay_notes.append(f"{untimed:,} rows have no arrival time ({arrival} empty or unreadable) and were kept: they may have arrived after as_of")
        if not len(frame):
            return ok(
                f"0 of {n_before:,} texts had arrived by {as_of}", total=0, as_of=iso(cutoff),
                hint="No row is that early: use a later as_of.", warnings=replay_notes or None,
            )
    frame, id_col = ensure_id(frame.copy())
    used = {"id": id_col, "text": found.text}
    record_s = None
    time_note = None
    if found.time and pd.api.types.is_datetime64_any_dtype(frame[found.time]):
        record_s = seconds(frame[found.time])
        used["time"] = found.time
    elif found.time:
        time_note = f"column '{found.time}' does not hold timestamps: relative times ('in 2 hours', 'by 6pm') are left as written"
    else:
        time_note = "no timestamp column: relative times ('in 2 hours', 'by 6pm') are left as written (set time_field)"
    repost = None
    if "repost_of" in frame.columns:
        repost = np.array([bool(v) for v in column_texts(frame, "repost_of")], dtype=bool)
        used["repost"] = "repost_of"
    if used_gazetteer:
        used["gazetteer"] = used_gazetteer

    raw = column_texts(frame, found.text)
    cols, meta = _extract(raw, lex, record_s=record_s, repost=repost, gazetteer=places, classify=classify)
    kept_denials = _keep_denials(raw, cols, meta, lex, record_s=record_s, repost=repost, gazetteer=places) if classify else 0
    life_flags = cols["sig_life_safety"]
    for name in COLUMNS:
        if name == "sig_life_safety":
            frame[name] = pd.Series(pd.array([v if isinstance(v, bool) else None for v in life_flags], dtype="boolean"), index=frame.index)
        elif name == "sig_public_health":
            frame[name] = pd.Series([bool(v) for v in cols[name]], index=frame.index, dtype=bool)
        else:
            frame[name] = pd.Series(cols[name], index=frame.index, dtype=object if any(isinstance(v, list) for v in cols[name][:1]) else None)
    lex_name = lexicon_name(lexicon)
    frame.attrs["lexicon"] = lex_name
    handle = save(frame, save_as=save_as, source=data, suffix="signals", note=f"extract_signals as of {iso(cutoff)}" if as_of and replay_notes[:1] != [NOT_CUT] else "extract_signals", roles_map={**found.as_dict(), "id": id_col})

    has_text = meta["has_text"]
    n_text = int(has_text.sum())
    hazards = frame.loc[has_text, "sig_hazard"].value_counts()
    claims = frame.loc[has_text, "sig_claim_type"].value_counts()
    unmatched = has_text & (frame["sig_hazard"] == "none").to_numpy() & (frame["sig_claim_type"] == "other").to_numpy()
    share = float(unmatched.sum()) / n_text if n_text else 0.0
    is_life = np.array([v is True for v in life_flags], dtype=bool)
    is_unknown = np.array([v is None for v in life_flags], dtype=bool) & has_text
    is_health = np.array([bool(v) for v in cols["sig_public_health"]], dtype=bool)
    life, unknown, health = int(is_life.sum()), int(is_unknown.sum()), int((is_health & has_text).sum())
    kept_flag = np.array(["flag kept" in why for why in cols["sig_why"]], dtype=bool)
    order = np.lexsort((np.arange(len(frame)), -np.asarray(cols["sig_urgency"], dtype=float), ~is_health, kept_flag, ~is_life))
    order = [int(i) for i in order if has_text[i]]
    kinds = pd.Series([(cols["sig_hazard"][i], cols["sig_claim_type"][i]) for i in order])
    first = (~kinds.duplicated()).to_numpy() if len(order) else np.zeros(0, dtype=bool)
    ranked, more = cap([i for i, f in zip(order, first) if f] + [i for i, f in zip(order, first) if not f], top_k)
    ids = frame[id_col].tolist()
    shown = [{"id": ids[i], "text": snippet(raw[i], 80), **_compact({c: cols[c][i] for c in COLUMNS})} for i in ranked]
    warnings = list(meta["warnings"])
    if n_text < len(frame):
        warnings.append(f"{len(frame) - n_text} rows have no text: their signals are empty")
    if time_note and any(cols["sig_times"]):
        warnings.append(time_note)
    if lex_name == "inline":
        warnings.append(INLINE_LEXICON_WARNING)
    warnings.extend(pack_notes)
    warnings.extend(replay_notes)
    hint = None
    if n_text == 0:
        hint = f"Column '{found.text}' holds no text: set text_field."
    elif share > 0.25:
        top_lang = frame.loc[unmatched, "sig_lang"].value_counts().index[0]
        hint = f"{pct(share)}% of texts matched nothing (mostly lang={top_lang}): add terms to a lexicon pack and pass lexicon=, or check text_field."
    top_claims = ", ".join([f"{v:,} {k}" for k, v in claims.items() if k != "other"][:4])
    clauses = [f"{life:,} life-safety, {unknown:,} unknown", f"{pct(share)}% unmatched"]
    if health:
        clauses.append(f"{health:,} public-health")
    if meta["classified"]:
        clauses.append(f"{meta['classified']} hazard{'' if meta['classified'] == 1 else 's'} by embedding")
    summary = fit_summary(f"{n_text:,} text{'' if n_text == 1 else 's'}: {top_claims or 'no claim type matched'}", clauses)
    negated = int(frame["sig_negated"].sum())
    return ok(
        summary,
        handle=handle,
        total=len(frame),
        used=used,
        lexicon=lex_name,
        hazards={str(k): int(v) for k, v in hazards.items()},
        claim_types={str(k): int(v) for k, v in claims.items()},
        life_safety=life,
        life_safety_unknown=unknown,
        public_health=health,
        negated=negated,
        unmatched_share=sig(share, 3),
        unmatched_langs={str(k): int(v) for k, v in frame.loc[unmatched, "sig_lang"].value_counts().items()} or None,
        langs={str(k): int(v) for k, v in frame.loc[has_text, "sig_lang"].value_counts().items()},
        classified=meta["classified"] if classify else None,
        backend=meta.get("backend"),
        examples=shown,
        more=more,
        hint=hint,
        assumptions=_assumptions(meta, lex, negated) + ([DENIAL_NOTE.format(n=f'{kept_denials:,}', s='' if kept_denials == 1 else 's')] if kept_denials else []),
        warnings=warnings or None,
    )
