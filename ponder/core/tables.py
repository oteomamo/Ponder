"""Table shape: the type word of a column, and whether a table is several series interleaved on one time axis.

Shared by load_data and list_data (field_type) and correlate (is_panel, panel_key). Bookkeeping in pandas on the CPU.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

MAX_PANEL_KEYS = 1000


def field_type(s: pd.Series) -> str:
    """One word for what a column holds: time, boolean, integer, number, json, category or text.

    Object columns whose values are all booleans (True / False with gaps) are 'boolean'; nullable Int64, and a
    float column with gaps whose filled values are all whole numbers within 2**53, are 'integer'; columns holding lists, dicts or other non-text values are 'json'; short repeated strings
    (distinct <= max(20, 5% of filled) and mean length <= 40) are 'category'; other text is 'text'.
    """
    if pd.api.types.is_datetime64_any_dtype(s):
        return "time"
    if pd.api.types.is_bool_dtype(s):
        return "boolean"
    if pd.api.types.is_integer_dtype(s):
        return "integer"
    if pd.api.types.is_numeric_dtype(s):
        if pd.api.types.is_float_dtype(s) and bool(s.isna().any()):
            filled = pd.to_numeric(s.dropna(), errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
            if len(filled) and bool(np.isfinite(filled).all()) and bool((np.abs(filled) <= 2.0**53).all()) and bool((filled == np.floor(filled)).all()):
                return "integer"
        return "number"
    sample = s.dropna().head(200)
    if len(sample) and not all(isinstance(v, str) for v in sample):
        if all(isinstance(v, (bool, np.bool_)) for v in sample):
            return "boolean"
        if all(isinstance(v, (int, np.integer)) and not isinstance(v, (bool, np.bool_)) for v in sample):
            return "integer"
        return "json"
    try:
        filled, distinct = int(s.notna().sum()), int(s.nunique(dropna=True))
    except TypeError:
        return "json"
    mean_len = float(sample.str.len().mean()) if len(sample) else 0.0
    return "category" if filled and distinct <= max(20, 0.05 * filled) and mean_len <= 40 else "text"


def is_panel(df: pd.DataFrame, time_col: str, key: str) -> bool:
    """True when the rows are several series interleaved on one time axis and `key` tells the series apart.

    That is: on average at least two rows per timestamp, every timed row has a
    `key`, there are at least two keys, and (key, time) is nearly unique. Label
    and timestamp bookkeeping, done by pandas on the CPU.
    """
    timed = df[time_col].notna()
    n = int(timed.sum())
    if n < 4 or df.loc[timed, time_col].nunique() > n // 2:
        return False
    labels = df.loc[timed, key]
    if bool(labels.isna().any()) or labels.nunique() < 2:
        return False
    return int(df.loc[timed, [key, time_col]].duplicated().sum()) <= 0.05 * n


def _key_candidate(s: pd.Series, n_rows: int) -> int | None:
    """Distinct values of a column that could tell series apart, or None when it cannot be a series key."""
    if pd.api.types.is_datetime64_any_dtype(s) or pd.api.types.is_bool_dtype(s):
        return None
    try:
        distinct = int(s.nunique(dropna=True))
    except TypeError:
        return None
    if not 2 <= distinct <= n_rows // 2:
        return None
    if pd.api.types.is_numeric_dtype(s):
        if distinct > MAX_PANEL_KEYS:
            return None
        values = pd.to_numeric(s, errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
        values = values[np.isfinite(values)]
        if not len(values) or not bool(np.all(values == np.round(values))):
            return None
    else:
        sample = s.dropna().head(200)
        if len(sample) and all(isinstance(v, (bool, np.bool_)) for v in sample):
            return None
    return distinct


def panel_key(df: pd.DataFrame, time_col: str, exclude: Iterable[str] = ()) -> str | None:
    """The column that tells interleaved series apart on `time_col` (e.g. 'zone' in a zone x hour table), or None.

    Candidates: columns other than time_col and `exclude`, not times or booleans, either non-numeric or integer-valued
    with at most 1,000 distinct values, and 2 <= distinct <= rows // 2. A series key has about as many labels as
    rows share one timestamp, so an integer candidate with more than 2 x the largest number of rows at one timestamp
    is a reading that passed the uniqueness test by chance (crews_out 0..60 beside two rows per hour) and is skipped.
    Text labels are not held to that: a panel whose series report at staggered times keeps its key.
    The candidate with the fewest distinct values for which is_panel holds wins; ties go to the earlier column.
    """
    if time_col not in df.columns or list(df.columns).count(time_col) > 1 or len(df) < 4:
        return None
    if isinstance(exclude, str):
        exclude = [exclude]
    skip = {str(c) for c in exclude} | {str(time_col)}
    timed = df[time_col].dropna()
    width = int(timed.value_counts().max()) if len(timed) else 0
    found: list[tuple[int, int, str]] = []
    repeated = df.columns.duplicated(keep=False)
    for pos, col in enumerate(df.columns):
        if str(col) in skip or repeated[pos]:
            continue
        distinct = _key_candidate(df[col], len(df))
        if distinct is None:
            continue
        if distinct > 2 * width and pd.api.types.is_numeric_dtype(df[col]):
            continue
        found.append((distinct, pos, col))
    for _, _, col in sorted(found, key=lambda x: (x[0], x[1])):
        if is_panel(df, time_col, col):
            return col
    return None
