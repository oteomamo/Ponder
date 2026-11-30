"""Stable claim identity and evidence merging.

Positional claim ids (C1, C2, ... renumbered on every clustering run) would credit evidence rows keyed by
claim_id to a different incident after a re-run. Instead:

- `stable_claim_id` derives a claim id from the incident's anchor (its earliest-arriving report id), so the
  same incident keeps the same id across runs and sessions.
- `claim_fingerprint` hashes what a claim says (its type and text); evidence rows carry it as `claim_fp`.
- `merge_evidence` appends new evidence to an evidence table, dropping rows that a re-run replaces and
  rows written for a claim whose content has changed since (stale).

Deterministic CPU work (hashlib); the same on every machine.
"""

from __future__ import annotations

import hashlib
from typing import Any, Sequence

import numpy as np
import pandas as pd

__all__ = ["stable_claim_id", "claim_fingerprint", "merge_evidence"]


def _missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    try:
        return bool(isinstance(value, float) and np.isnan(value))
    except TypeError:
        return False


def _id_text(value: Any) -> str:
    """An id as text: a whole-number float is written as an integer (7.0 -> '7'), so an id column that
    turned float because a later batch had a gap keeps the same ids."""
    if isinstance(value, (float, np.floating)) and np.isfinite(value) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()


def _utf8(text: str) -> bytes:
    return text.encode("utf-8", "surrogatepass")


def stable_claim_id(anchor_ids: Sequence[Any]) -> list[str]:
    """'C' + 10 hex characters of blake2b(anchor id) per anchor; a repeat inside one call gets '-2', '-3'
    in input order. Ids match ^C[0-9a-f]{10}(-\\d+)?$. The anchor is read as text with surrounding spaces
    dropped and whole-number floats written as integers (7, 7.0 and '7' give the same id)."""
    out: list[str] = []
    seen: dict[str, int] = {}
    for a in anchor_ids:
        base = "C" + hashlib.blake2b(_utf8(_id_text(a)), digest_size=8).hexdigest()[:10]
        k = seen.get(base, 0) + 1
        seen[base] = k
        out.append(base if k == 1 else f"{base}-{k}")
    return out


def _clean(value: Any) -> str:
    if _missing(value):
        return ""
    return " ".join(str(value).lower().split())


def claim_fingerprint(df: pd.DataFrame, id_col: str | None = None) -> pd.Series:
    """A short hash of what each claim says: blake2b(digest_size=6) of '<claim type>|<text>'.

    text: the 'text' column, else the detected text role; lower-cased, whitespace collapsed ('' when missing).
    type: 'claim_type', else 'sig_claim_type', else ''. The id (id_col) never enters the hash, so the
    fingerprint changes only when the claim's text or type changes. Returns strings indexed like df.
    """
    text_col: str | None = "text" if "text" in df.columns else None
    if text_col is None and len(df.columns):
        from .data import roles

        try:
            text_col = roles(df).text
        except Exception:  # noqa: BLE001
            text_col = None
        if text_col is not None and id_col is not None and text_col == id_col:
            text_col = None
    type_col = next((c for c in ("claim_type", "sig_claim_type") if c in df.columns), None)
    texts = df[text_col].tolist() if text_col else [""] * len(df)
    types = df[type_col].tolist() if type_col else [""] * len(df)
    fps = [
        hashlib.blake2b(_utf8(f"{_clean(t)}|{_clean(x)}"), digest_size=6).hexdigest()
        for t, x in zip(types, texts)
    ]
    return pd.Series(fps, index=df.index, dtype=object, name="claim_fp")


def merge_evidence(
    base: pd.DataFrame | None,
    new: pd.DataFrame,
    *,
    replace_mask: np.ndarray | None = None,
    current_fp: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, int, int, list[str]]:
    """Append new evidence rows to base. Returns (frame, replaced, stale, stale_ids).

    replaced: base rows dropped because replace_mask is true for them (a re-run of the same layer or pair).
    stale: base rows dropped because their claim_fp is set, their claim_id is in current_fp and the claim's
    current fingerprint differs (the claim now says something else). stale_ids: the distinct claim ids of
    those rows, first 10 sorted. Rows without claim_fp (older handles, hand-built evidence) are never stale.
    The result has the union of the columns (base's order first) and a fresh index.
    """
    new = new if new is not None else pd.DataFrame()
    if base is None or len(base.columns) == 0:
        return new.reset_index(drop=True).copy(), 0, 0, []
    n = len(base)
    drop = np.zeros(n, dtype=bool)
    replaced = 0
    if replace_mask is not None:
        mask = np.asarray(replace_mask, dtype=bool).reshape(-1)
        if mask.shape[0] != n:
            raise ValueError(f"replace_mask has {mask.shape[0]} entries for {n} base rows")
        drop |= mask
        replaced = int(mask.sum())
    stale_mask = np.zeros(n, dtype=bool)
    current = {_id_text(k): str(v).strip() for k, v in (current_fp or {}).items() if not _missing(v)}
    if current and "claim_fp" in base.columns and "claim_id" in base.columns:
        fps = base["claim_fp"].tolist()
        ids = base["claim_id"].tolist()
        for i, (fp, cid) in enumerate(zip(fps, ids)):
            if drop[i] or _missing(fp) or str(fp).strip() == "" or _missing(cid):
                continue
            key = _id_text(cid)
            if key in current and current[key] != str(fp).strip():
                stale_mask[i] = True
    drop |= stale_mask
    stale = int(stale_mask.sum())
    stale_ids = sorted({_id_text(c) for c in base.loc[stale_mask, "claim_id"].tolist()})[:10] if stale else []
    kept = base.loc[~drop]
    columns = list(base.columns) + [c for c in new.columns if c not in base.columns]
    parts = [p.reindex(columns=columns) for p in (kept, new) if len(p)]
    if not parts:
        frame = pd.DataFrame(columns=columns)
    elif len(parts) == 1:
        frame = parts[0].reset_index(drop=True).copy()
    else:
        frame = pd.concat(parts, ignore_index=True)
    return frame, replaced, stale, stale_ids
