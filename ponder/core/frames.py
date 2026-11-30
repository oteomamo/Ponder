"""Building tables from JSON-style records without losing numbers.

`pd.DataFrame(records)` turns an integer column with a gap into float64, which
silently rounds any value above 2**53 (account numbers, meter serials, 64-bit
ids). `frame_from_records` builds the frame exactly as pandas does and then
rebuilds only those columns as nullable Int64 from the raw values.

The rule is deliberately narrow: small integers with gaps stay float64 as they
always have, so code that calls `.to_numpy(dtype=float)` keeps working.
"""

from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
import pandas as pd

_EXACT = 2**53
_I64_MAX = 2**63 - 1


def _is_null(v: Any) -> bool:
    if v is None or v is pd.NA or v is pd.NaT:
        return True
    return isinstance(v, float) and math.isnan(v)


def frame_from_records(records: Sequence[Any], columns: Sequence[str] | None = None) -> pd.DataFrame:
    """`pd.DataFrame(records, columns=columns)`, with big integers kept exact.

    A float64 column holding NaN whose non-null raw values are all Python ints
    (not bool) and include a magnitude above 2**53 becomes a nullable Int64
    column built from the raw values (no float round trip).
    """
    rows = list(records)
    frame = pd.DataFrame(rows, columns=list(columns) if columns is not None else None)
    if not len(frame) or not rows or not all(isinstance(r, dict) for r in rows):
        return frame
    for col in frame.columns:
        s = frame[col]
        if s.dtype != np.float64 or not s.isna().any():
            continue
        raw = [r.get(col) for r in rows]
        filled = [v for v in raw if not _is_null(v)]
        if not filled or not all(type(v) is int for v in filled):
            continue
        if not any(abs(v) > _EXACT for v in filled) or any(abs(v) > _I64_MAX for v in filled):
            continue
        frame[col] = pd.array([None if _is_null(v) else v for v in raw], dtype="Int64")
    return frame
