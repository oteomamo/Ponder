"""load_data: bring records into the workspace and say what they are."""

from __future__ import annotations

import base64
import difflib
import re
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, cap, device, get_store, guard_save, iso, numeric, ok, pct, read_file, resolve, roles, seconds, sig, signing, snippet, tool, warn
from ..core.data import _ROLE_NAMES, EMPTY_FILE_HINT, _missing_ids, _parse_times, looks_like_path
from ..core.result import current_call, row_value
from ..core.store import Store, handle_name
from ..core.tables import field_type

ROLE_NAMES = tuple(_ROLE_NAMES)
ARRIVAL = ("known_at", "received_time")


def _n(k: int, word: str) -> str:
    return f"{k:,} {word}{'' if k == 1 else 's'}"


def _min_max_mean(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = device.tensor(mat)
    nan = torch.isnan(x)
    lo = torch.where(nan, torch.full_like(x, float("inf")), x).amin(0)
    hi = torch.where(nan, torch.full_like(x, float("-inf")), x).amax(0)
    mean = torch.nanmean(x, dim=0)
    return device.numpy(lo), device.numpy(hi), device.numpy(mean)


def _numeric_stats(df: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """min / max / mean of every numeric column in one pass on the compute device.

    The table is already saved when this runs, so a full GPU must not fail the call: the pass moves to
    another device (core.device.retry_elsewhere) and says so. Integer columns report their exact min and max
    (an account number 12345678901234567 is not 1.23456789e16).
    """
    try:
        mat, names = numeric(df)
    except ToolFail:
        return {}
    if not len(mat):
        return {}
    (lo, hi, mean), moved = device.retry_elsewhere(_min_max_mean, mat)
    if moved:
        warn(f"column statistics ran on {moved}: GPU memory was full")
    out: dict[str, dict[str, Any]] = {}
    for i, n in enumerate(names):
        if not np.isfinite(lo[i]):
            continue
        s = df[n]
        if pd.api.types.is_integer_dtype(s) and not pd.api.types.is_bool_dtype(s):
            filled = s.dropna()
            low, high = int(filled.min()), int(filled.max())
        else:
            low, high = row_value(float(lo[i])), row_value(float(hi[i]))
        out[n] = {"min": low, "max": high, "mean": row_value(float(mean[i]))}
    return out


def _competing(df: pd.DataFrame, picked: dict[str, str]) -> list[str]:
    """Roles where more than one column could have been picked; the warning names the real parameter, roles_map."""
    lower = {str(c).lower(): str(c) for c in df.columns}
    notes = []
    for role in ("time", "text", "source", "entity"):
        if role not in picked:
            continue
        hits = [lower[n] for n in _ROLE_NAMES[role] if n in lower]
        if role == "time":
            hits += [str(c) for c in df.columns if pd.api.types.is_datetime64_any_dtype(df[c]) and str(c) not in hits]
            hits = [h for h in hits if h.lower() not in ARRIVAL and not re.search(r"expir|until", h.lower())]
        others = [h for h in dict.fromkeys(hits) if h != picked[role]]
        if not others:
            continue
        both = " (both timestamps)" if role == "time" and all(pd.api.types.is_datetime64_any_dtype(df[h]) for h in [picked[role], *others[:3]]) else ""
        notes.append(f"{role}: using '{picked[role]}', also saw {others[:3]}{both}; pass roles_map={{'{role}': ...}} to change")
    return notes


def _unused_id_columns(df: pd.DataFrame, used: dict[str, str]) -> list[str]:
    """An id-named column that was passed over because its values repeat."""
    if "id" in used or not len(df):
        return []
    notes = []
    lower = {str(c).lower(): str(c) for c in df.columns}
    for name in _ROLE_NAMES["id"]:
        col = lower.get(name)
        if col is None:
            continue
        filled = df[col][~_missing_ids(df[col])]
        try:
            dup = int(filled.duplicated().sum())
        except TypeError:
            continue
        if dup:
            notes.append(
                f"'{col}' has {dup:,} duplicate values, so it is not used as the row id; pass roles_map={{'id': '{col}'}} to force it"
            )
            break
    return notes


def _is_registry(handle: str, meta: dict[str, Any]) -> bool:
    return str(meta.get("kind") or "") == "official" or handle.rsplit(".", 1)[-1].lower() == "official"


def _statement_table(meta: dict[str, Any]) -> bool:
    """A table of signed statements whatever its name: a statement_id column next to a signature column.

    An inbound message feed that holds one relayed signed message is not a registry: it keeps taking plain rows."""
    cols = {str(c).lower() for c in meta.get("columns") or []}
    return {"statement_id", "signature"} <= cols


def _looks_like_registry(df: pd.DataFrame, handle: str) -> list[str]:
    """A warning when plain rows look like official statements (statement_id, text, sender, signature or verify_code)
    but are saved under a name that is not a protected registry."""
    lower = {str(c).lower() for c in df.columns}
    if not ({"statement_id", "text", "sender"} <= lower and lower & {"signature", "verify_code"}):
        return []
    if handle.rsplit(".", 1)[-1].lower() == "official":
        return []
    return [
        f"these rows look like official statements (statement_id, text, sender, {'signature' if 'signature' in lower else 'verify_code'}) "
        f"but '{handle}' is not a protected registry: rows whose signature does not verify here prove nothing; "
        "issue statements with sign_message"
    ]


_PLAUSIBLE_S = (pd.Timestamp("1900-01-01", tz="UTC").timestamp(), pd.Timestamp("2200-01-01", tz="UTC").timestamp())


def _iso4(value: Any) -> str | None:
    """ISO-8601 with a four-digit year ('0001-01-01T00:00:00Z') and the fraction of a second when there is one
    ('14:00:00.250Z': two events 500 ms apart must not read as one)."""
    return iso(value, exact=True)


def _signed_batch(store: Store, handle: str, batch: pd.DataFrame) -> list[str]:
    """Check rows appended to an official registry: each must carry a signature that is not forged.

    A registry that holds signed statements (kind 'official', or any row with a signature) takes a batch only
    when no row is unsigned, malformed or fails its signature check. A row signed under a key this workspace
    does not hold cannot be proven either way: it is taken (with a warning) only when the registry already holds
    rows of that key, i.e. the same feed continuing; a key new to the registry is refused. A registry with no
    signatures at all (notices loaded from a file) takes plain rows. Returns the warnings.
    """
    meta = store.meta(handle)
    base = store.get(handle)
    signed_base = "signature" in base.columns and bool(base["signature"].map(lambda v: isinstance(v, str) and bool(v.strip())).any())
    if not (_is_registry(handle, meta) or _statement_table(meta)) or (str(meta.get("kind") or "") != "official" and not signed_base):
        return []
    cols = {str(c).lower(): c for c in batch.columns}

    def col(name: str) -> list[Any]:
        return batch[cols[name]].tolist() if name in cols else [None] * len(batch)

    ids = [str(v) for v in col("statement_id")] if "statement_id" in cols else [f"row {i + 1}" for i in range(len(batch))]
    states = [
        signing.row_state(t, ch, se, tm, sg, k or "default", vc)
        for t, ch, se, tm, sg, k, vc in zip(col("text"), col("channel"), col("sender"), col("time"), col("signature"), col("key_id"), col("verify_code"))
    ]
    def malformed(value: Any) -> bool:
        try:
            return len(base64.b64decode(str(value).strip(), validate=True)) != 64
        except (ValueError, TypeError):
            return True

    held = {str(k).strip() or "default" for k in (base["key_id"].dropna().tolist() if "key_id" in base.columns else [])}
    keys = [str(k).strip() if isinstance(k, str) and k.strip() else "default" for k in col("key_id")]
    for n_row, (st, sg, k) in enumerate(zip(states, col("signature"), keys)):
        if st == signing.UNCHECKED and (malformed(sg) or k not in held):
            states[n_row] = "malformed" if malformed(sg) else "new_key"
    seen = _signed_envelopes(base)
    for other, other_seen in _other_registries(store, handle):
        for mark, env in other_seen.items():
            seen.setdefault(mark, env)
    for n_row, (st, t, ch, se, tm, sg, vc) in enumerate(zip(states, col("text"), col("channel"), col("sender"), col("time"), col("signature"), col("verify_code"))):
        if st != signing.UNCHECKED:
            continue
        env = _envelope(t, ch, se, tm)
        copied = None
        for mark in (_cell(sg), signing.normalize_code(vc) if _cell(vc) else ""):
            if mark and mark in seen and seen[mark] != env:
                copied = mark
                break
        if copied is not None:
            states[n_row] = "copied"
            continue
        for mark in (_cell(sg), signing.normalize_code(vc) if _cell(vc) else ""):
            if mark:
                seen.setdefault(mark, env)
    bad = [(i, st) for i, st in zip(ids, states) if st in (signing.UNSIGNED, signing.INVALID, "malformed", "new_key", "copied")]
    if bad:
        what = {
            signing.UNSIGNED: "unsigned", signing.INVALID: "fails its signature check", "malformed": "malformed signature",
            "new_key": "signed with a key this registry and workspace do not hold",
            "copied": "carries the signature or verify code of a statement already held, with a different text, sender, channel or time",
        }
        shown = ", ".join(f"{i} ({what[st]})" for i, st in bad[:4]) + (f" (+{len(bad) - 4} more)" if len(bad) > 4 else "")
        if all(st == signing.UNSIGNED for _i, st in bad):
            hint = (f"Append only rows whose signature checks, or issue new statements with sign_message(statements=<these rows>, registry='{handle}'), "
                    "or load the rows under another name. Nothing was appended.")
        else:
            hint = ("Leave out the rows named: a signature that fails, or one copied from another statement, shows the text was not issued "
                    "as signed. To examine them, load them under another name and pass them to check_authenticity as messages; only "
                    f"the issuer's own new statements go in through sign_message(registry='{handle}'). Nothing was appended.")
        raise ToolFail(
            f"'{handle}' is an official registry and {len(bad)} of {len(batch)} appended rows are not signed statements: {shown}",
            hint=hint,
        )
    unchecked = sorted({k for k, st in zip(keys, states) if st == signing.UNCHECKED})
    if not unchecked:
        return []
    n = sum(st == signing.UNCHECKED for st in states)
    return [
        f"{_n(n, 'appended row')} signed with key {unchecked[:3]}, which this workspace does not hold: recorded, but check_authenticity "
        f"cannot prove {'it' if n == 1 else 'them'} until that public key is copied in as keys/<key_id>.pub.pem"
    ]


def _cell(v: Any) -> str:
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return ""
    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass
    return str(v).strip()


def _envelope(text: Any, channel: Any, sender: Any, time: Any) -> bytes:
    """What a signature binds (core.signing.canonical): text, channel, sender and time, as signed."""
    when = time if isinstance(time, pd.Timestamp) else (_parse_times(pd.Series([time]))[0] if _cell(time) else None)
    return signing.canonical(text, channel, sender, None if when is None or when is pd.NaT else when)


def _signed_envelopes(base: pd.DataFrame) -> dict[str, bytes]:
    """{signature or verify code: the envelope it was stored with} for every signed row of a registry."""
    if "signature" not in base.columns and "verify_code" not in base.columns:
        return {}
    pick = lambda c: base[c].tolist() if c in base.columns else [None] * len(base)  # noqa: E731
    out: dict[str, bytes] = {}
    for t, ch, se, tm, sg, vc in zip(pick("text"), pick("channel"), pick("sender"), pick("time"), pick("signature"), pick("verify_code")):
        env = _envelope(t, ch, se, tm)
        if _cell(sg):
            out.setdefault(_cell(sg), env)
        if _cell(vc):
            out.setdefault(signing.normalize_code(vc), env)
    return out


REGISTRY_SCAN = 20


def _other_registries(store: Store, handle: str) -> list[tuple[str, dict[str, bytes]]]:
    """(handle, _signed_envelopes) of the workspace's other statement registries: a signature copied from a statement
    in 'live.official' onto a forged text appended to 'fin.reg4' is a copy too."""
    out = []
    for name in store.names():
        if name == handle or len(out) >= REGISTRY_SCAN:
            continue
        try:
            meta = store.meta(name)
            if not (_is_registry(name, meta) or _statement_table(meta)):
                continue
            out.append((name, _signed_envelopes(store.get(name))))
        except ToolFail:
            continue
    return out


def _shared_signatures(store: Store, handle: str, df: pd.DataFrame) -> list[str]:
    """A warning when a table of statements loaded with name= holds a signature or verify code that another statement
    (in it, or in another registry of the workspace) carries with a different text, sender, channel or time (one of
    the two is a copy; with the key absent nothing proves which)."""
    cols = {str(c).lower() for c in df.columns}
    if not ({"statement_id", "signature"} <= cols or {"statement_id", "verify_code"} <= cols) or not len(df):
        return []
    seen: dict[str, tuple[str, bytes]] = {}
    for other, other_seen in _other_registries(store, handle):
        for mark, env in other_seen.items():
            seen.setdefault(mark, (other, env))
    pick = lambda c: df[c].tolist() if c in df.columns else [None] * len(df)  # noqa: E731
    clashes: list[str] = []
    for sid, t, ch, se, tm, sg, vc in zip(pick("statement_id"), pick("text"), pick("channel"), pick("sender"), pick("time"), pick("signature"), pick("verify_code")):
        env = _envelope(t, ch, se, tm)
        for mark in (_cell(sg), signing.normalize_code(vc) if _cell(vc) else ""):
            if not mark:
                continue
            where, first = seen.setdefault(mark, (f"{handle}:{_cell(sid)}", env))
            if first != env:
                clashes.append(f"{_cell(sid)} (same {'signature' if mark == _cell(sg) else 'verify code'} as {where})")
                break
    if not clashes:
        return []
    shown = ", ".join(clashes[:3]) + (f" (+{len(clashes) - 3} more)" if len(clashes) > 3 else "")
    return [f"{_n(len(clashes), 'statement')} carr{'ies' if len(clashes) == 1 else 'y'} the signature or verify code of another statement "
            f"with a different text, sender, channel or time: {shown}. One of each pair is a copy; until the signing key is in "
            "this workspace nothing proves which, so do not treat either as official"]


def _refuse_registry(handle: str, replacing: bool = False) -> ToolFail:
    hint = f"Issue the statement with sign_message(text, sender, channel, registry='{handle}'), or load other rows under a different name."
    if replacing:
        hint += f" To reload it from scratch, remove it first with list_data(drop='{handle}')."
    return ToolFail(f"'{handle}' is an official registry: rows can only be added by sign_message", hint=hint)


_INT_TEXT = re.compile(r"^\s*[+-]?\d{1,18}\s*$")


def _as_key(v: Any) -> str:
    """One spelling per id value, so 7, 7.0 and '7' compare equal."""
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)) and np.isfinite(v) and float(v).is_integer():
        return str(int(v))
    return str(v).strip()


def _fill_ids(batch: pd.DataFrame, id_col: str, handle: str, base: pd.DataFrame) -> pd.DataFrame:
    """Give appended rows without an id a new one; warn about ids that repeat earlier rows.

    New ids are '<handle>#<row number>', or the next free integer when the handle's ids are integers
    (so the column stays numeric and filters such as id == 7 keep working).
    """
    base_ids = base[id_col] if id_col in base.columns else pd.Series([], dtype=object)
    base_ids = base_ids[~_missing_ids(base_ids)] if len(base_ids) else base_ids
    taken = {_as_key(v) for v in base_ids.tolist()}
    if id_col in batch.columns:
        miss = _missing_ids(batch[id_col])
        values = list(batch[id_col].tolist())
    else:
        miss = np.ones(len(batch), dtype=bool)
        values = [None] * len(batch)
    integer_ids = bool(len(base_ids)) and pd.api.types.is_integer_dtype(base[id_col])
    if integer_ids:
        values = [int(v) if not m and isinstance(v, str) and _INT_TEXT.match(v) else v for v, m in zip(values, miss)]
    repeats = sum(1 for v, m in zip(values, miss) if not m and _as_key(v) in taken)
    if repeats:
        warn(f"{_n(repeats, 'appended id')} already exist{'s' if repeats == 1 else ''} in {handle}")
    out = batch.copy()
    if not miss.any():
        if integer_ids:
            out[id_col] = pd.Series(values, index=out.index, dtype=object).infer_objects()
        return out
    taken |= {_as_key(v) for v, m in zip(values, miss) if not m}
    given: list[Any] = []
    if integer_ids:
        ints = [int(k) for k in taken if _INT_TEXT.match(k)]
        nxt = max(ints, default=0) + 1
        for pos in np.flatnonzero(miss).tolist():
            values[pos] = nxt
            given.append(nxt)
            nxt += 1
    else:
        for pos in np.flatnonzero(miss).tolist():
            new = f"{handle}#{len(base) + pos + 1}"
            k = 1
            while new in taken:
                k += 1
                new = f"{handle}#{len(base) + pos + 1}.{k}"
            taken.add(new)
            values[pos] = new
            given.append(new)
    column = pd.Series(values, index=out.index, dtype=object)
    out[id_col] = column.infer_objects() if integer_ids else column
    warn(f"{_n(len(given), 'appended row')} had no {id_col}; given ids {given[0]}..")
    return out


def _align_types(part: pd.DataFrame, base: pd.DataFrame) -> pd.DataFrame:
    """Read each appended column the way the handle already stores it, so a column keeps one type."""
    out = part
    for col in part.columns:
        if col not in base.columns or not len(base) or base[col].isna().all():
            continue
        old, new = base[col], part[col]
        fix = None
        if pd.api.types.is_datetime64_any_dtype(old) and not pd.api.types.is_datetime64_any_dtype(new):
            fix = _parse_times(new)
        elif pd.api.types.is_datetime64_any_dtype(new) and not pd.api.types.is_datetime64_any_dtype(old):
            fix = pd.Series([iso(v, exact=True) if pd.notna(v) else None for v in new.tolist()], index=new.index, dtype=object)
        elif (
            pd.api.types.is_numeric_dtype(old)
            and not pd.api.types.is_bool_dtype(old)
            and not pd.api.types.is_numeric_dtype(new)
            and not pd.api.types.is_datetime64_any_dtype(new)
        ):
            filled = new.notna() & ~new.astype(str).str.strip().str.lower().isin(["", "nan", "none", "null", "n/a", "na"])
            numbers = pd.to_numeric(new.where(filled), errors="coerce")
            bad = int((filled & numbers.isna()).sum())
            if bad:
                warn(f"'{col}' holds numbers but {_n(bad, 'appended value')} {'is' if bad == 1 else 'are'} not a number: kept as text, so the column now mixes types")
            else:
                fix = numbers
        if fix is not None:
            out = out.copy() if out is part else out
            out[col] = fix
    return out


def _append(store: Store, handle: str, batch: pd.DataFrame, explicit: dict[str, str], note: str) -> tuple[pd.DataFrame, int]:
    """Append `batch` to `handle` under its lock, keeping the handle's role map. Returns (combined table, rows added)."""
    meta = store.meta(handle)
    result: dict[str, Any] = {}

    def merge(base: pd.DataFrame) -> pd.DataFrame:
        base_roles = roles(base).as_dict() if len(base.columns) else {}
        if len(base.columns) and not set(map(str, batch.columns)) & set(map(str, base.columns)):
            raise ToolFail(
                f"the new rows share no column with '{handle}'",
                hint=f"Its columns are {[str(c) for c in base.columns][:20]}; rename the batch's fields to match, or load it as a new handle with name=.",
            )
        _check_roles_map(explicit, [*map(str, base.columns), *(str(c) for c in batch.columns if c not in base.columns)])
        keep = {**base_roles, **explicit}
        time_col = keep.get("time")
        if time_col and time_col not in batch.columns:
            raise ToolFail(
                f"the batch has no column '{time_col}', which '{handle}' uses for time",
                hint="Add that column to the batch, or pass roles_map={'time': '<column>'} to change the handle's time role.",
            )
        part = batch
        id_col = keep.get("id")
        if id_col:
            part = _fill_ids(part, id_col, handle, base)
        lacking = [r if r == c else f"{r} ('{c}')" for r, c in keep.items() if r not in ("id", "time") and c not in part.columns]
        if lacking:
            warn(f"the batch has no column for {', '.join(lacking[:5])}: {'that row holds' if len(part) == 1 else f'those {len(part):,} rows hold'} no value there")
        missing_arrival = [c for c in ARRIVAL if c in base.columns and c not in part.columns]
        if missing_arrival:
            warn(f"the batch has no '{missing_arrival[0]}': its rows count as known at their event time in as_of replays; add the column to fix that")
        new_cols = [str(c) for c in part.columns if c not in base.columns]
        if new_cols and len(base.columns):
            warn(f"{len(new_cols)} new columns added: {new_cols[:8]}")
        for col, role in ((c, r) for r, c in explicit.items()):
            if len(base) and col not in base.columns:
                warn(f"'{col}' ({role}) is new: the {len(base):,} earlier rows have no value there")
        part = _align_types(part, base)
        if time_col and time_col in part.columns:
            raw = batch[time_col]
            unread = part[time_col].isna().to_numpy() & ~_missing_ids(raw.astype(object).where(raw.notna(), None))
            if unread.any():
                first = snippet(str(raw[unread].iloc[0]), 30)
                warn(f"{_n(int(unread.sum()), 'appended row')} {'has' if unread.sum() == 1 else 'have'} a {time_col} that could not be read (e.g. '{first}'): as_of replays cannot place {'it' if unread.sum() == 1 else 'them'} in time")
        combined = pd.concat([base, part], ignore_index=True) if len(base.columns) else part.reset_index(drop=True).copy()
        saved = {**base_roles, **explicit}
        combined.attrs = {k: v for k, v in base.attrs.items() if k != "roles"}
        combined.attrs["roles"] = {k: v for k, v in saved.items() if v in combined.columns}
        result["frame"] = combined
        return combined

    store.update(handle, merge, kind=str(meta.get("kind") or "records"), note=str(meta.get("note") or note), create=False)
    return result["frame"], len(batch)


def _check_roles_map(explicit: dict[str, str], columns: list[str]) -> None:
    """Every column named in roles_map must exist; the error names the parameter the caller used."""
    for role, col in explicit.items():
        if col and str(col) not in columns:
            close = difflib.get_close_matches(str(col), columns, n=3, cutoff=0.5)
            raise ToolFail(
                f"roles_map {role}='{col}' is not a column",
                hint=f"{'Did you mean ' + ', '.join(close) + '? ' if close else ''}Columns: {columns[:30]}",
            )


def _guarded_name(handle: str, source: Any) -> str:
    """guard_save for load_data, with its messages naming load_data's parameter (name=, not save_as=)."""
    ctx = current_call()
    before = len(ctx.warnings) if ctx is not None else 0
    try:
        out = guard_save(handle, kind="records", source=source if isinstance(source, str) else None, reader="load_data")
    except ToolFail as exc:
        raise ToolFail(exc.error.replace("save_as=", "name="), hint=exc.hint) from exc
    if ctx is not None:
        ctx.warnings[before:] = [w.replace("save_as replaced", "name= replaced") for w in ctx.warnings[before:]]
    return out


@tool
def load_data(
    source: Annotated[
        str | list[dict[str, Any]],
        Field(description='File path (csv, tsv, json, jsonl, txt, md, log), inline records, or an existing handle to re-profile.'),
    ],
    name: Annotated[
        str | None,
        Field(description='Handle to save under. Default: the file name without extension.'),
    ] = None,
    roles_map: Annotated[
        dict[str, str] | None,
        Field(description="Fix auto-detected column roles, e.g. {'time': 'posted', 'text': 'body'}. Roles: id, text, time, lat, lon, source, source_type, entity, value, label."),
    ] = None,
    append_to: Annotated[
        str | None,
        Field(description='Existing handle to append these rows to (incremental feeds); it keeps its column roles; an empty batch is a no-op.'),
    ] = None,
    format: Annotated[
        Literal["auto", "csv", "tsv", "json", "jsonl", "txt", "md", "log"],
        Field(description="Force a file format when the extension is missing or wrong."),
    ] = "auto",
    top_k: Annotated[int, Field(description='Fields to describe.', ge=1, le=60)] = 20,
) -> dict[str, Any]:
    """Load a file or inline records into the workspace and profile it. Use first on any new data.

    Returns a `handle` every tool accepts, the detected column roles (`used`) and a compact profile (one line per
    field, time range and cadence, two sample rows). Prose files (txt, md) become one record per passage, ready
    for retrieve. Not for reading rows back out of a handle (use query_data).
    """
    store = get_store()
    overrides = dict(roles_map or {})
    bad = sorted(set(overrides) - set(ROLE_NAMES))
    if bad:
        raise ToolFail(f"unknown role(s) {bad}", hint=f"Valid roles: {list(ROLE_NAMES)}")

    target = Store.check_name(handle_name(append_to)) if append_to else None
    registry_target = False
    if target is not None:
        meta = store.meta(target)
        registry_target = _is_registry(target, meta) or _statement_table(meta)

    is_handle = isinstance(source, str) and store.has(handle_name(source))
    empty_ok = target is not None
    try:
        if isinstance(source, str) and not is_handle and format != "auto":
            df = read_file(source, format, empty_ok=empty_ok)
        else:
            df = resolve(source, what="source", empty_ok=empty_ok)
    except ToolFail as exc:
        if exc.error.endswith("contains no records") and not empty_ok:
            raise ToolFail(exc.error, hint=EMPTY_FILE_HINT) from None
        raise
    note = f"loaded from {snippet(source, 60) if isinstance(source, str) else 'inline records'}"

    appended = None
    warnings: list[str] = []
    if target is not None:
        if not len(df):
            n = int(store.meta(target).get("rows") or 0)
            stored = dict(store.meta(target).get("roles") or {}) or roles(store.get(target)).as_dict()
            ignored = None
            if overrides:
                ignored = [f"roles_map was not applied: the batch is empty; to change roles, call load_data(source='{target}', roles_map=...)"]
            return ok(
                f"0 rows appended; {target} still holds {_n(n, 'row')}",
                handle=target, rows=n, appended=0, used=stored, warnings=ignored, path=store.path(target),
            )
        if registry_target:
            warnings += _signed_batch(store, target, df)
        df, appended = _append(store, target, df, overrides, note=f"{note} (appended)")
        handle = target
        used = roles(df, **overrides).as_dict()
    else:
        _check_roles_map(overrides, [str(c) for c in df.columns])
        used = roles(df, **overrides).as_dict()
        if is_handle and (not name or handle_name(name) == handle_name(str(source))):
            handle = handle_name(str(source))
            meta = store.meta(handle)
            if overrides and {k: v for k, v in used.items() if v in df.columns} != dict(meta.get("roles") or {}):
                new_roles = {k: v for k, v in used.items() if v in df.columns}

                def set_roles(base: pd.DataFrame) -> pd.DataFrame:
                    out = base.copy(deep=False)
                    out.attrs = {**base.attrs, "roles": new_roles}
                    return out

                store.update(handle, set_roles, kind=str(meta.get("kind") or "records"), note=str(meta.get("note") or note), create=False)
        else:
            if name:
                handle = Store.check_name(handle_name(name))
            elif isinstance(source, str) and looks_like_path(source):
                handle = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(source).stem)[:64] or None
                handle = handle if handle and re.match(r"^[A-Za-z0-9]", handle) else (f"data_{handle}"[:64] if handle else None)
            else:
                handle = None
            if handle and store.has(handle):
                if _is_registry(handle, store.meta(handle)):
                    raise _refuse_registry(handle, replacing=True)
                handle = _guarded_name(handle, source)
            df = df.copy()
            df.attrs["roles"] = {k: v for k, v in used.items() if v in df.columns}
            handle = store.put(df, handle, prefix="data", kind="records", note=note)
        warnings += _competing(df, {k: v for k, v in used.items() if k not in overrides})
        warnings += _unused_id_columns(df, used)
        warnings += _looks_like_registry(df, handle)
        warnings += _shared_signatures(store, handle, df)

    stats = _numeric_stats(df)
    role_of = {v: k for k, v in used.items()}
    fields = []
    odd_times: list[str] = []
    for col in df.columns:
        s = df[col]
        kind = field_type(s)
        entry: dict[str, Any] = {"name": str(col), "type": kind}
        if col in role_of:
            entry["role"] = role_of[col]
        missing = float(s.isna().mean()) if len(s) else 0.0
        if missing:
            entry["missing_pct"] = pct(missing)
        if col in stats and kind in ("integer", "number"):
            entry.update(stats[col])
        elif kind == "category":
            top = s.value_counts(dropna=True).head(5)
            entry["top"] = {str(k): int(v) for k, v in top.items()}
        elif kind == "text":
            lengths = s.dropna().astype(str).str.len()
            entry["avg_chars"] = int(lengths.mean()) if len(lengths) else 0
        elif kind == "time":
            entry["min"], entry["max"] = _iso4(s.min()), _iso4(s.max())
            if col != used.get("time") and pd.api.types.is_datetime64_any_dtype(s):
                other = seconds(s)
                bad = int(((other < _PLAUSIBLE_S[0]) | (other >= _PLAUSIBLE_S[1])).sum())
                if bad:
                    odd_times.append(f"{_n(bad, 'value')} of '{col}'")
        fields.append(entry)
    shown, more = cap(fields, top_k)
    if odd_times:
        warnings.append(f"times outside 1900-2199 in {', '.join(odd_times[:3])}: most likely placeholders; times compared with them are meaningless. Clear or correct them and load again")

    summary = f"{handle}: {len(df):,} rows x {len(df.columns)} cols"
    if appended is not None:
        summary = f"{handle}: {_n(appended, 'row')} appended, now {len(df):,} rows x {len(df.columns)} cols"
    time_range = None
    cadence_s = None
    if "time" in used:
        secs = seconds(df[used["time"]])
        finite = np.sort(secs[np.isfinite(secs)])
        if len(finite):
            if pd.api.types.is_datetime64_any_dtype(df[used["time"]]):
                tcol = df[used["time"]]
                time_range = [_iso4(tcol.min()), _iso4(tcol.max())]
                summary += f"; {time_range[0]} to {time_range[1]}"
                odd = (finite < _PLAUSIBLE_S[0]) | (finite >= _PLAUSIBLE_S[1])
                if odd.any():
                    k = int(odd.sum())
                    example = _iso4(tcol[(secs < _PLAUSIBLE_S[0]) | (secs >= _PLAUSIBLE_S[1])].min())
                    warnings.append(
                        f"{_n(k, 'row')} {'has' if k == 1 else 'have'} a {used['time']} outside 1900-2199 (e.g. {example}): "
                        f"most likely a placeholder; waits, ages and as_of replays built on {'it' if k == 1 else 'them'} are meaningless. "
                        f"Clear or correct {'it' if k == 1 else 'them'} and load again"
                    )
            gaps = np.diff(finite)
            gaps = gaps[gaps > 0]
            cadence_s = sig(float(np.median(gaps)), 3) if len(gaps) else None
        unparsed = int((~np.isfinite(secs)).sum())
        if unparsed:
            warnings.append(f"{unparsed} rows have no usable time")
    if "id" in used:
        dup = int(df[used["id"]].astype(str).duplicated().sum())
        if dup and appended is None:
            warnings.append(f"{dup} duplicate ids in '{used['id']}'")
    missing_roles = [r for r in ("text", "time") if r not in used]
    if missing_roles:
        summary += f"; no {' or '.join(missing_roles)} column detected"

    sample = [
        {k: (snippet(v, 100) if isinstance(v, str) else (_iso4(v) if isinstance(v, pd.Timestamp) and v is not pd.NaT else row_value(v))) for k, v in row.items()}
        for row in df.head(2).to_dict("records")
    ]
    return ok(
        summary,
        handle=handle,
        rows=len(df),
        appended=appended,
        used=used,
        fields=shown,
        more=more,
        time_range=time_range,
        cadence_s=cadence_s,
        sample=sample,
        warnings=warnings or None,
        path=store.path(handle),
    )
